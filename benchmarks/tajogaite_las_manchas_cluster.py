"""Freeze and verify geographic exclusions around six published Las Manchas targets.

Builds designs using source identity, geography and survey metadata only.
No holdout scores or fits are loaded here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks import tajogaite_las_manchas as lm


DEST = lm.DEST / "cluster"
TARGETS = ("LM", "LP35", "S004", "S415", "LP34", "S268")
FAMILIES = ("Shatto", "Bonadonna", "Romero", "Dayton")
GROUPED = ("lm-500m", "union-500m", "union-1500m", "union-3000m")
ALIAS = {"union-500m": "lm-500m"}
INDIVIDUAL = tuple("one-"+s for s in TARGETS)
PLANS = (*INDIVIDUAL, *GROUPED)
DESIGN = "5eb24a8ec13cba57a59b48f6d7d77f9104da33291c9eb4391c6d3fe0ebcae212"
ENGINE = "f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29"


def family(r):
    name = r["EvidenceID"]
    if name == "LM":
        origin = "Dayton"
    elif name.startswith("LP"):
        origin = "Bonadonna"
    elif name.startswith("S"):
        origin = "Shatto"
    elif name.startswith("R"):
        origin = "Romero"
    else:
        raise ValueError(f"Unrecognized ID {name}")
    if origin not in r["Reference"]:
        raise ValueError(f"Mismatched lineage for {name}")
    return origin


def distance(r, s):
    return float(lm.GEOD.inv(float(r["Lon"]), float(r["Lat"]), float(s["Lon"]), float(s["Lat"]))[2])


def source():
    """Start from the measured-section design. Never substitute the lower-event edition."""
    if lm.digest((lm.DEST/"design.json").read_bytes()) != DESIGN:
        raise ValueError("Original source design differs")
    tables = lm.scenario_tables()
    records = lm.read_csv_from_bytes(tables["section"][1])
    indexed = {r["EvidenceID"]: r for r in records}
    if (len(records) != len(indexed) or Counter(map(family, records)) !=
            {"Dayton": 1, "Shatto": 253, "Bonadonna": 9, "Romero": 20}):
        raise ValueError("Unexpected family or repeat")
    if any(r["Kind"] != "measurement" or bool(r[lm.MARKER]) != (family(r) == "Romero") for r in records):
        raise ValueError("All previous minima must retain their point coding")
    if set(TARGETS) != {k for k, r in indexed.items() if not r[lm.MARKER] and distance(indexed["LM"], r) <= 500.}:
        raise ValueError("Check the complete set of totals within 500 m")
    return indexed


def exclusions(indexed, distances):
    """Masks apply to all records including the 20 early minima. No rounding."""
    omitted = {name: {target, "LM"} for name, target in zip(INDIVIDUAL, TARGETS, strict=True)}
    focal = distances["LM"]
    nearest = {key: min(d[key] for d in distances.values()) for key in indexed}
    for name, radius in zip(GROUPED, (500., 500., 1500., 3000.), strict=True):
        metric = focal if name == GROUPED[0] else nearest
        omitted[name] = {k for k in indexed if metric[k] <= radius}
    if not set(TARGETS) <= omitted[GROUPED[0]] == omitted[GROUPED[1]] < omitted[GROUPED[2]] < omitted[GROUPED[3]]:
        raise ValueError("Non-nested geographic exclusions")
    if any("LM" not in ids for ids in omitted.values()):
        raise ValueError("LM is never a training observation")
    return omitted


def scope(plan, target):
    if plan in GROUPED:
        return "group holdout"
    if plan == "one-"+target:
        return "individual holdout"
    if plan == "one-LM":
        return "training comparison"
    return "unscored"


def fitting_blob(indexed, omitted):
    return lm.csv_bytes([*lm.COLUMNS, lm.MARKER], [r for key, r in indexed.items() if key not in omitted])


def target_blob(indexed):
    return lm.csv_bytes([*lm.COLUMNS, lm.MARKER], [indexed[k] for k in TARGETS])


def identify(blob):
    """Tabulate effective continuation, training support and exact byte identity."""
    data, meta, geometry = lm.load_table(blob)
    rho = lm.EarthDomain.wgs84(lm.VENT[1]).rho(data.xy)
    if (len(np.unique(data.xy, axis=0)) != len(rho) or np.any(data.censored)
            or np.any(data.log_sd) or np.min(rho) <= 0.):
        raise ValueError("Review duplicate, bounded or zero-radius observation")
    return dict(fit_sha256=meta["input_sha256"], n=len(rho), minima_as_points=int(data.reported_minimum.sum()),
                mode=geometry.mode, protocol=lm.protocol(geometry.mode),
                min_training_radius_km=round(float(np.min(rho)), 5),
                max_training_radius_km=round(float(np.max(rho)), 5))


def geography(indexed, distances, omitted):
    rows = []
    for key, r in indexed.items():
        target = min(TARGETS, key=lambda t: distances[t][key])
        row = dict(id=key, source=family(r), lon=r["Lon"], lat=r["Lat"],
                   reported_kind="lower_limit" if r[lm.MARKER] else "measurement",
                   value_cm=r["Thickness"], nearest_probe=target)
        row.update({f"{t}_m": f"{distances[t][key]:.3f}" for t in TARGETS})
        row.update({p: "held" if key in omitted[p] else "train" for p in PLANS})
        rows.append(row)
    return rows


def neighbours(indexed, distances, omitted):
    """One row for every site by design, including explicitly unscored combinations."""
    rows = []
    for plan in PLANS:
        training = [k for k in indexed if k not in omitted[plan]]
        for t in TARGETS:
            d = distances[t]
            row = dict(plan=plan, target=t, source=family(indexed[t]), scope=scope(plan, t),
                       target_in_training=t in training)
            for group in ("any", *FAMILIES):
                candidates = [k for k in training if k != t and (group == "any" or family(indexed[k]) == group)]
                row[f"other_{group}_n"] = len(candidates)
                closest = min(candidates, key=d.get) if candidates else ""
                row[f"other_{group}_id"] = closest
                row[f"other_{group}_m"] = f"{d[closest]:.3f}" if closest else ""
            rows.append(row)
    return rows


def build():
    indexed = source()
    distances = {t: {k: distance(indexed[t], r) for k, r in indexed.items()} for t in TARGETS}
    omitted = exclusions(indexed, distances)
    fits = {p: fitting_blob(indexed, omitted[p]) for p in PLANS}
    if any(fits[alias] != fits[origin] for alias, origin in ALIAS.items()):
        raise ValueError("Unexpected geographic-mask identity")
    if fits["one-LM"] != lm.FITTING.read_bytes():
        raise ValueError("Control fit differs from the published 282")
    positions = geography(indexed, distances, omitted)
    nearby = neighbours(indexed, distances, omitted)
    membership = lm.csv_bytes(list(positions[0]), positions)
    exposure = lm.csv_bytes(list(nearby[0]), nearby)
    target = target_blob(indexed)
    design = dict(source_design_sha256=DESIGN, engine_sha256=ENGINE, membership_sha256=lm.digest(membership),
                  exposure_sha256=lm.digest(exposure), targets=TARGETS, targets_sha256=lm.digest(target),
                  main_comparison="lm-500m", reuse_identical=ALIAS,
                  masks={p: identify(blob) for p, blob in fits.items()})
    return {"masks.csv": membership, "exposure.csv": exposure, "design.json": lm.json_bytes(design)}, fits, target


def run(write=False, export=None, folder=DEST):
    package, fits, target = build()
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    for name, content in package.items():
        path = folder / name
        if write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError(f"Cluster design differs for {name}")
    if export:
        export.mkdir(parents=True, exist_ok=True)
        for name, content in {**fits, "targets": target}.items():
            (export / f"{name}.csv").write_bytes(content)
    return fits, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    run(args.write, args.export)
    print("Checked source identities, cluster exclusions, support and exposure")
