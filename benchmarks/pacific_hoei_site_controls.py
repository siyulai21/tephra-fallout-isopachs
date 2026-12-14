"""Explore Hōei registration and exposure stresses at fixed 93-site origin fits."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_baba_map import DIGESTS, RECEIPT, ll, locations
from benchmarks.pacific_hoei_ground import membership, shapes
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, require
from benchmarks.pacific_hoei_origin import (
    BIND, ENGINE, NEW, OUT, WORK, SCRATCH, TSUYA, digest, layout, obtain,
)
from benchmarks.pacific_hoei_profiles import LEVELS, field
from benchmarks.pacific_hoei_review import packed, verify
from benchmarks.pacific_hoei_tsuya import (
    DIGESTS as TS_INPUTS, TERRAIN, check, controls, seed, station_solutions,
)
from benchmarks.pacific_hoei_variants import GEOD
from src.Laea import make_laea_transform

RESULT = OUT/"additional"
DATA = BASE/"opening-profiles/kuroda.csv"
STRATA = REVIEW/"baba-2022/field.csv"
STATIONS = REVIEW/"tsuya-1955/stations.csv"
PROBES = OUT/"results/controls.csv"
INPUTS = {
    **BIND, **DIGESTS, **TS_INPUTS,
    OUT/"ADDITIONAL.md": "05bca1bbcad28f772d51680abb3cf1998133f3d25daebfa82830b93ce739dcc1",
    STRATA: "8476196dca1b513938a52faeb39efc40df00e3aaf3233d00f0310c3ae105723b",
    STATIONS: "74096ca5a91408c46d85c289d4e94561dca8510abb30fa5d2a508de199e76709",
    DATA: "f8c0d94977e478b2209e7a61d06a4b7648da91c3177710a9fb428f377b277905",
    PROBES: "351ce5c104601173229a75c8eaaeb541bae773c359526ad4705bfcd0b7f7985f",
}
KURODA = "f6787777d78a6ff7431e1f651db2dd214e12d3c4823b17e280376905ec47b017"
NAMES = [f"TS55-0{i}" for i in range(1, 4)]+[f"Loc{i}" for i in range(1, 6)]
CASES = ("core", *NEW)


def terrain_compare():
    check(INPUTS)
    info = shapes(layout()[-1]["opening"])[1]["craters"]
    for r in read_csv(DATA):
        k = r["crater"]
        e = np.pi*float(r["long_m"])*float(r["short_m"])*.25e-6
        p = info[k]
        a = sum(p["valid_areas_km2"])-p["overlap_previous_km2"]
        v = float(r["lower_saddle_m"])-float(r["floor_m"]) if r["lower_saddle_m"] else ""
        yield dict(**r, rise_to_lower_saddle_m=v, ellipse_km2=e,
                   gsj_km2_excluding_overlap=a, area_ratio=a/e)


def benchmarks():
    obs = {k: {} for k in NAMES}
    for row in read_csv(TSUYA)[:3]:
        if row["acidic_status"] == "reported":
            obs[row["id"]]["acidic"] = float(row["acidic_cm"])
    strata = {(r["loc"], r["unit"]): r for r in read_csv(STRATA)}
    for k in ("Loc1", "Loc2"):
        a = strata[k, "1"]
        higher = [strata[k, j] for j in ("3", "4")]
        require(a["relation"] == "range" and strata[k, "2"]["relation"] == "unconfirmed" and
                all(r["relation"] == "about" for r in higher), "Contact evidence changed")
        obs[k]["basal"] = float(a["to_cm"])
        obs[k]["stack"] = obs[k]["basal"]+sum(float(r["to_cm"]) for r in higher)
    require(obs == {"TS55-01": {}, "TS55-02": {"acidic": 100.}, "TS55-03": {"acidic": 10.},
                    "Loc1": {"basal": 40., "stack": 310.}, "Loc2": {"basal": 12., "stack": 1002.},
                    "Loc3": {}, "Loc4": {}, "Loc5": {}}, "Thresholds")
    return obs


def trial_sites():
    check(INPUTS)
    coords = layout()[-1]
    fits = json.loads(TERRAIN.read_bytes())["fits"]
    older = station_solutions(seed(controls()["fig4"]), fits)
    newer = {k: locations(v["components"]) for k, v in json.loads(RECEIPT.read_bytes())["fits"].items()}
    require(len(older) == 11 and len(newer) == 9, "Map variants")
    station = read_csv(STATIONS)
    for i, k in enumerate(NAMES):
        x, y = coords[k]
        def emit(family, mode, a, b):
            az, _, metres = GEOD.inv(x, y, a, b)
            return dict(site=k, family=family, mode=mode, lon=a, lat=b, shift_m=metres,
                        azimuth_deg=az % 360 if metres > .1 else "")
        yield emit("nominal", "nominal", x, y)
        if k.startswith("TS"):
            variants = {key: arr[i] for key, arr in older.items()}
            central, offsets = "affine", (100, 250, 500)
        else:
            variants = {key: ll(locs[k]) for key, locs in newer.items()}
            central, offsets = "similarity", (25, 50, 100)
        for key, (a, b) in variants.items():
            row = emit("registration", key, a, b)
            if key == central:
                require(row["shift_m"] < .02, "Failed registration replay")
            elif k.startswith("TS"):
                require(abs(row["shift_m"]-float(station[i][key+"_m"])) < .051, "Earlier transfer differs")
            yield row
        for radius in offsets:
            for az in range(0, 360, 10):
                a, b, _ = GEOD.fwd(x, y, az, radius)
                row = emit(f"ring_{radius}m", str(az), a, b)
                require(abs(row["shift_m"]-radius) < 1.e-6, "Radial stress")
                yield row


def group_summary(rows, observations):
    """The printed thresholds are fixed for every geographic probe, never used for fitting."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["site"], r["family"]].append(r)
    require(len(groups) == 40, "Site families")
    for (site, family), cluster in groups.items():
        unobserved = {"none": ""}
        for label in LEVELS:
            values = np.asarray([r[label+"_cm"] for r in cluster])
            i, j = int(values.argmin()), int(values.argmax())
            clipped = np.array([r["in_crater"] for r in cluster], dtype=bool)
            for name, cm in (observations[site] or unobserved).items():
                yield dict(site=site, family=family, level=label, n=len(cluster), inside=int(clipped.sum()),
                           min_cm=values[i], min_mode=cluster[i]["mode"], max_cm=values[j],
                           max_mode=cluster[j]["mode"], criterion=name, threshold_cm=cm,
                           above=int((values > cm).sum()) if cm != "" else "",
                           above_inside=int(((values > cm) & clipped).sum()) if cm != "" else "")


def run(name, locs, base, scratch):
    _, meta, post, _, _ = obtain(name, base, scratch)
    vent = tuple(meta["vent_lonlat"])
    fwd = make_laea_transform(*vent)[0]
    xy = np.column_stack(fwd.transform(*np.array([[r["lon"], r["lat"]] for r in locs]).T))
    in_crater, _ = membership(shapes(vent)[0], xy)
    depths = field(post, xy)
    original = {r["site"]: r for r in read_csv(PROBES) if r["panel"] == name}
    rows = []
    for i, r in enumerate(locs):
        out = dict(panel=name, **r, in_crater=bool(in_crater[i]),
                   **{k+"_cm": depths[j, i] for j, k in enumerate(LEVELS)})
        if r["family"] == "nominal":
            prev = original[r["site"]]
            require(all(np.isclose(out[k+"_cm"], float(prev[k+"_cm"]), rtol=1.e-8, atol=1.e-9)
                        for k in LEVELS) and str(bool(in_crater[i])) == prev["in_crater"], "Nominal reproduction")
        rows.append(out)
    return rows, meta["input_sha256"]


def products(base, scratch):
    locs = list(trial_sites())
    limits = benchmarks()
    require(len(locs) == 950, "Station probe count")
    summary, probes, training = [], [], {}
    for name in CASES:
        rows, training[name] = run(name, locs, base, scratch)
        summary.extend(dict(panel=name, **r) for r in group_summary(rows, limits))
        probes.extend(rows)
    files = {"sensitivity.csv": packed(summary), "predictions.csv.gz": packed(probes, compress=True),
             "craters.csv": packed(list(terrain_compare()))}
    files["receipt.json"] = json_bytes(dict(
        training=training, engine_sha256=ENGINE, kuroda1976=KURODA,
        inputs={str(p.relative_to(REVIEW.parents[2])): h for p, h in INPUTS.items()},
        products={k:sha256(v).hexdigest() for k, v in files.items()}))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=WORK)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--kuroda", type=Path, help="Check identity of the original PDF.")
    parser.add_argument("--out", type=Path, default=SCRATCH/"additional")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.kuroda:
        require(digest(args.kuroda) == KURODA, "Check Kuroda (1976) source edition")
    tables = products(args.base, args.scratch)
    if args.verify:
        verify(args.out, tables)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for key, data in tables.items():
            (args.out/key).write_bytes(data)
    print("Verified geographic contrasts at", len(CASES), "fixed core fits")


if __name__ == "__main__":
    main()
