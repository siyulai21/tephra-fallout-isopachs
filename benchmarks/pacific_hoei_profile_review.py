"""Reduce, retain and verify the 15 Hōei profile controls and explain the posterior log field."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import json_bytes
from benchmarks.pacific_hoei_components import decompose
from benchmarks.pacific_hoei_ground import SAMPLES, SOURCES, Surface, unpack
from benchmarks.pacific_hoei_origin import (
    BACKEND, BIND, ENGINE, NEW, OUT, PANELS, SCRATCH, WORK, digest, obtain, require,
)
from benchmarks.pacific_hoei_profiles import LEVELS, VERSION, grid, query_grid, signature
from benchmarks.pacific_hoei_review import compare_numbers, packed, rows_of

CONTRASTS = [("core", k) for k in NEW]+[("release-at-opening", "release")]+[
    ("candidate", "origin-"+k) for k in ("original", "crater-ii", "crater-iii", "glo30")]


def contrasts(docs):
    """Opening minus comparator in km³, partitioned by radius or geographic masks."""
    def compare(action, loss1, loss2):
        lost_change = loss1-loss2
        d = (total1-loss1)-(total2-loss2)
        require(abs(change-d-lost_change) <= 1.e-9*(1.+abs(change)), "Signed volume balance")
        return dict(opening=case, comparator=other, level=level, action=action, original_km3=change,
                    loss_difference_km3=lost_change, remaining_difference_km3=d,
                    magnitude_decreased=bool(abs(d) < abs(change)), verified=bool(valid))
    for case, other in CONTRASTS:
        x, y = docs[case], docs[other]
        valid = x["passed"] and y["passed"]
        a, b = (v["rules"][v["final"]] for v in (x, y))
        for i, level in enumerate(LEVELS):
            total1, total2 = (v["summary"][level+"_map_km3"] for v in (x, y))
            change = total1-total2
            for name in ("km1", "km2", "km3", "km4"):
                yield compare("drop_"+name, a["cumulative"][name][i], b["cumulative"][name][i])
            for p, q in zip(a["changes"], b["changes"], strict=True):
                require((p["treatment"], p["level"]) == (q["treatment"], q["level"]), "Paired controls")
                if p["level"] == level:
                    yield compare(p["treatment"], p["loss_km3"], q["loss_km3"])


def records(name, case, terrain, base, scratch, tables):
    summary = case["summary"]
    final = case["final"]
    accepted = case["passed"]
    site_rows = case["anchors"]
    data, meta, post, summary_again, _ = obtain(name, base, scratch)
    compare_numbers(summary_again, {k:summary[k] for k in summary_again}, "recovered posterior")
    vent = meta["vent_lonlat"]
    lon, lat = np.array([(r["lon"], r["lat"]) for r in site_rows]).T
    for zoom in (13, 14):
        elev, slope = terrain.query(zoom, lon, lat)
        require(np.array_equal(elev, [r[f"elev{zoom}_m"] for r in site_rows]) and
                np.allclose(slope, [r[f"slope{zoom}_deg"] for r in site_rows], atol=1.e-9, rtol=1.e-10),
                "Stale geographic controls")
    parts, weights = decompose(post, data, vent, site_rows)
    tables["panels"].append(dict(**summary, rule=final, passed=accepted))
    for label, values in (("controls", site_rows), ("components", parts), ("weights", weights)):
        tables[label].extend(dict(panel=name, **r) for r in values)
    tables["checks"].extend(dict(panel=name, comparison=k, **r) for k, r in case["resolution"].items())
    for rule, result in case["rules"].items():
        xy = grid(vent, summary["inner_km"], rule)[0]
        query_grid(terrain, vent, xy)  # Include exactly these height controls in the compact replay.
        key = dict(panel=name, rule=rule, final=(rule == final), verified=accepted)
        for table in ("rings", "changes"):
            tables[table].extend(dict(**key, **r) for r in result[table])
        for i, level in enumerate(LEVELS):
            total = summary[level+"_map_km3"]
            for label, vals in result["cumulative"].items():
                tables["cumulative"].append(dict(**key, level=level, radius=label,
                                                 integral_km3=vals[i], share=vals[i]/total))


def products(base, scratch, terrain):
    docs, geometry, tables = {}, {}, defaultdict(list)
    for name in PANELS:
        record = json.loads((scratch/"profiles"/(name+".json")).read_bytes())
        require(record["identity"] == signature(name, base, scratch, terrain), "Changed profile inputs")
        docs[name] = case = record["result"]
        records(name, case, terrain, base, scratch, tables)
        geometry[name] = case["geometry"]
    tables["contrasts"] = list(contrasts(docs))
    files = {k+".csv": packed(rows) for k, rows in tables.items()}
    files[SAMPLES], info = terrain.pack()
    files[SOURCES] = json_bytes(info)
    files["geometry.json"] = json_bytes(geometry)
    receipt = dict(version=VERSION, engine_sha256=ENGINE, numerical_backend=BACKEND,
                   inputs={p.name:v for p, v in BIND.items()},
                   panels=len(docs), failed=[k for k, v in docs.items() if not v["passed"]],
                   products={k:sha256(v).hexdigest() for k, v in files.items()})
    files["receipt.json"] = json_bytes(receipt)
    return files


def verify(folder, files):
    archived = json.loads((folder/"receipt.json").read_bytes())
    fresh = json.loads(files["receipt.json"])
    expected = archived.pop("products")
    require(fresh.pop("products").keys() == expected.keys() and fresh == archived, "Profile manifest changed")
    for name, checksum in expected.items():
        a = (folder/name).read_bytes()
        b = files[name]
        require(sha256(a).hexdigest() == checksum, "Archived file changed "+name)
        if name == SAMPLES:
            left, right = unpack(a), unpack(b)
            require(all(np.array_equal(left[z], right[z]) for z in left), "Changed GSI cells")
        elif name == SOURCES:
            p, q = json.loads(a), json.loads(b)
            require(p.pop("samples_sha256") == digest(folder/SAMPLES) and
                    q.pop("samples_sha256") == sha256(files[SAMPLES]).hexdigest() and p == q, "GSI versions")
        elif name.endswith(".json"):
            compare_numbers(json.loads(a), json.loads(b), name)
        else:
            compare_numbers(rows_of(name, a), rows_of(name, b), name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=WORK)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--tiles", type=Path, help="Check native GSI tiles in this directory.")
    parser.add_argument("--out", type=Path, default=SCRATCH/"summary")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = products(args.base, args.scratch, Surface(args.tiles))
    if args.verify:
        verify(args.out, files)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            (args.out/name).write_bytes(body)
    receipt = json.loads(files["receipt.json"])
    print(receipt["panels"], "profile panels. Unverified", receipt["failed"])


if __name__ == "__main__":
    main()
