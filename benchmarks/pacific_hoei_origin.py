"""Recover eleven original fits and rotate only the 93 core sites' common origin for four others."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.european_airfall import csv_bytes, read_csv
from benchmarks.pacific_fuji_sensitivity import alternate, effective, summarize
from benchmarks.pacific_hoei_miyaji import REVIEW, require
from benchmarks.pacific_hoei_study import (
    ENGINE, WORK, atomic_json, complete, digest, elapsed, engine_sha256, identity, inputs_for, plan, using_numerics,
)
from src.empirical_isopach.core.observations import read_observations

OUT = REVIEW/"opening-profiles"
SCRATCH = WORK.parent/"profiles"
REGISTERED = "27243f95502c89dc1022e6a1d2c7a8c9f2ccf458dbc3997f2f78a3f6f99feef4"
SYMBOLS = REVIEW/"baba-2022/symbols.csv"
TSUYA = REVIEW/"tsuya-1955/survey.csv"
BIND = {
    OUT/"DESIGN.md": REGISTERED,
    SYMBOLS: "9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780",
    TSUYA: "b244e1222e2e147a8005041cec1b4a2272b2a1271e76377d31aa47c18ef7d4c8",
}
NEW = {"core-original": "original", "core-ii": "II", "core-iii": "III", "core-i": "I"}
OLD = ("core", "release", "release-at-opening", "candidate", "origin-original", "origin-crater-ii",
       "origin-crater-iii", "origin-glo30", "split-only", "proximal-split", "outside-four")
PANELS = ("core", *NEW, *OLD[1:])
BACKEND = "accelerated"


def layout():
    for path, expected in BIND.items():
        require(digest(path) == expected, f"Changed protocol or controls at {path}")
    designs, folds = plan()
    ll = {row["symbol"]: (float(row["longitude"]), float(row["latitude"])) for row in read_csv(SYMBOLS)}
    ll["original"] = tuple(designs["release"]["vent_lonlat"])
    for row in read_csv(TSUYA):
        if int(row["number"]) <= 3:
            ll[row["id"]] = (float(row["longitude"]), float(row["latitude"]))
    require(len(ll) == 20 and len(set(ll.values())) == len(ll), "Anchor identity")
    for key, src in zip(("opening", "II", "III"), ("core", "origin-crater-ii", "origin-crater-iii"), strict=True):
        require(tuple(designs[src]["vent_lonlat"]) == ll[key], "Origin mismatch")
    return designs, folds, ll


def core_bytes(work, name):
    designs, _, ll = layout()
    p = work/"inputs/core.csv"
    require(digest(p) == designs["core"]["fitting_sha256"], "Modified core")
    base = read_csv(p)
    require(len(base) == 93 and csv_bytes(list(base[0]), base) == p.read_bytes(), "Core round-trip")
    lon, lat = ll[NEW[name]]
    rows = [row | {"Vent Lon": f"{lon:.9f}", "Vent Lat": f"{lat:.9f}"} for row in base]
    return csv_bytes(list(base[0]), rows)


def extra(name, base, scratch, *, create):
    folder = scratch/"fields"/name
    contents = core_bytes(base, name)
    p = folder/"input.csv"
    checksum = sha256(contents).hexdigest()
    key = dict(engine_sha256=ENGINE, design_sha256=REGISTERED, numerical_backend=BACKEND,
               input_sha256=checksum, case=name)
    lock = folder/"identity.json"
    if create and not lock.exists():
        folder.mkdir(exist_ok=True, parents=True)
        require(not (folder/"fit.json").exists(), "Unidentified fit")
        p.write_bytes(contents)
        atomic_json(lock, key)
    require(json.loads(lock.read_bytes()) == key and p.read_bytes() == contents, "Stale origin")
    data, meta = read_observations(p)
    require(meta["input_sha256"] == checksum and len(data.xy) == 93 and not data.censored.any(),
            "Changed station data")
    return data, meta, folder, key


def obtain(name, base=WORK, scratch=SCRATCH, *, create=False):
    """Rebuild only where explicitly requested. No writing into first-study folders."""
    require(engine_sha256() == ENGINE, "Pin original engine before loading posterior")
    if name in NEW:
        data, meta, folder, key = extra(name, base, scratch, create=create)
        if not create:
            check = json.loads((folder/"complete.json").read_bytes())
            require(check["identity"] == key and
                    check["fit"] == digest(folder/"fit.json") and check["integral"] == digest(folder/"integral.json"),
                    "Corrupt posterior")
    else:
        designs, folds, _ = layout()
        folder = base/"runs"/BACKEND/name
        require(name in OLD and complete(folder, identity(name, BACKEND, designs, folds)),
                f"Run benchmarks.pacific_hoei_study {name} first")
        data, meta, _, _ = inputs_for(base, name, designs, folds)
    if not create or name in OLD:
        require(all((folder/file).is_file() for file in ("fit.json", "field.npz", "integral.json")),
                "Missing previously computed field")
    with using_numerics(BACKEND):
        post, detail, volume = alternate(data, meta, folder, True)
    require(post.source is None and not data.censored.any(), "Unexpected local excess or censoring")
    summary = summarize(name, data, meta, detail, volume, BACKEND)
    require(effective(data, meta) == post.regional.continuation.mode == summary["continuation"],
            "Changed continuation")
    first = np.array(volume["rules"][-1]["annulus_quartile_volumes_km3"][0])
    require(volume["annulus_edges_km"][:2] == [0., 3.] and (first > 0.).all(), "Earth grid")
    if create and name in NEW:
        atomic_json(folder/"complete.json", dict(identity=key, fit=digest(folder/"fit.json"),
                                                integral=digest(folder/"integral.json"), summary=summary))
    return data, meta, post, summary, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="New core origin comparisons, default all four.")
    parser.add_argument("--base", type=Path, default=WORK)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    args = parser.parse_args()
    require(set(args.cases) <= set(NEW) and len(args.cases) == len(set(args.cases)), "Invalid case")
    for name in args.cases or NEW:
        t0 = process_time(), perf_counter()
        print(name, sha256(core_bytes(args.base, name)).hexdigest(), flush=True)
        _, _, _, result, _ = obtain(name, args.base, args.scratch, create=True)
        print(name, result["median_map_km3"], result["regional_numerics_passed"], result["integration_passed"],
              elapsed(t0), flush=True)


if __name__ == "__main__":
    main()
