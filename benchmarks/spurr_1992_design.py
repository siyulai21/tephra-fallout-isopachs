"""Diagnose the geometry of small Crater Peak surveys without producing any forecasts."""
import argparse
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks import spurr_1992 as field
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.core import validation as core
from src.empirical_isopach.models.wrapped_angular import validation as outer

HERE = field.AUDIT / "design"
FRACTIONS = (1., .5, .25, 0.)


def summary(xy, prefix):
    rank = int(np.linalg.matrix_rank(xy-xy.mean(axis=0))) if len(xy) else 0
    unique = len(np.unique(xy, axis=0))
    return {prefix+"_n": len(xy), prefix+"_distinct": unique,
            prefix+"_rank": rank, prefix+"_eligible": int(len(xy) >= 6 and unique >= 4 and rank == 2)}


def support(rows, vent):
    coords = [(float(r["Lon"]), float(r["Lat"])) for r in rows]
    values = [field.geo.GEOD.inv(*vent, *p) for p in coords]
    angles = sorted(v[0] % 360 for v in values)
    radii = [v[-1] / 1000 for v in values]
    gaps = np.diff(angles+[angles[0]+360])
    i = int(np.argmax(gaps))
    return dict(closest_km=f"{min(radii):.3f}", farthest_km=f"{max(radii):.3f}",
                first_bearing=f"{angles[(i+1)%len(angles)]:.2f}", last_bearing=f"{angles[i]:.2f}",
                occupied_arc_deg=f"{360-gaps[i]:.2f}", largest_gap_deg=f"{gaps[i]:.2f}")


def diagnose(month, data, meta, rows):
    """Recreate candidate memberships from locations and event kinds alone."""
    names = dict(enumerate((r["EvidenceID"] for r in rows), start=2))
    if len(set(names.values())) != len(rows) or any(set(group) & set(names.values()) for group in outer.LINKED):
        raise ValueError("Unexpected linked evidence in the Spurr station list")
    if len(data.xy) != len(rows) or set(names) != set(data.row_ids):
        raise ValueError("Expected one model row for every accepted station")
    locations = np.array([(float(rows[n-2]["Lon"]), float(rows[n-2]["Lat"])) for n in data.row_ids])
    radius = np.array([field.geo.GEOD.inv(*meta["vent_lonlat"], *p)[2] for p in locations])
    far = radius >= np.quantile(radius, .75)
    unique, inv = np.unique(data.xy, axis=0, return_inverse=True)
    d = cdist(unique, unique)
    np.fill_diagonal(d, np.inf)
    spacing = float(np.median(d.min(axis=1)))
    slots = []
    attempts = []
    candidates = {}

    def record(scope, train, test, design, i, parent=""):
        empty = train is None
        if train is None:
            train = scope.subset(np.zeros(len(scope.xy), dtype=bool))
        excluded = set() if empty else set(scope.row_ids) - set(train.row_ids) - set(test.row_ids)
        if not set(train.row_ids).isdisjoint(test.row_ids):
            raise ValueError("Training leakage")
        gap = cdist(train.xy, test.xy)
        if gap.size and gap.min() <= buffer:
            raise ValueError("Geographic buffer violated")
        join = lambda ids: " ".join(sorted(names[n] for n in ids))
        point = ~train.censored
        measured = point & ~train.reported_minimum
        finite = measured | np.isfinite(train.interval_log_upper)
        event = dict(month=month, fraction=f"{fraction:g}", buffer_km=f"{buffer:.6f}",
                     design=design, outer_fold=parent, fold=i,
                     status=("empty test" if not len(test.xy) else "empty training"
                             if not len(train.xy) else "populated"),
                     **summary(train.xy[point], "point"),
                     **summary(train.xy[measured], "measured"),
                     **summary(train.xy[finite], "finite"),
                     **summary(train.xy, "all"),
                     test_n=len(test.xy), test_measured=int((~test.censored & ~test.reported_minimum).sum()),
                     test_intervals=int(np.isfinite(test.interval_log_upper).sum()),
                     excluded_n=len(excluded), nearest_km=f"{gap.min():.6f}" if gap.size else "",
                     train=join(train.row_ids), test=join(test.row_ids), excluded=join(excluded))
        if bool(event["point_eligible"]) != bool(core.valid_training(train)):
            raise ValueError("Mismatch with historical training support")
        slots.append(event)
        return event

    def feasible(events, key):
        return all(r["test_n"] and r[key+"_eligible"] for r in events)

    def strict(events):
        return feasible(events, "point") and feasible(events, "measured")

    for fraction in FRACTIONS:
        buffer = spacing*fraction
        geo, inner, quadrants = [], [], []
        for strategy, group in (("geographic", geo), ("quadrants", quadrants)):
            for fold, train, test in outer.spatial_blocks(data, meta["vent_lonlat"][1], strategy, buffer):
                group.append(record(data, train, test, strategy, fold))
                if strategy == "geographic" and train is not None and len(train.xy) >= 3:
                    labels = core.spatial_folds(train.xy, 3)
                    for k in range(3):
                        tr, te = core.training_mask(train, labels, k, buffer)
                        inner.append(record(train, train.subset(tr), train.subset(te), "inner", k, fold))
        tr, te = core.training_mask(data, far, True, buffer)
        distal = record(data, data.subset(tr), data.subset(te), "distal", 0)
        checks = dict(month=month, fraction=f"{fraction:g}", buffer_km=f"{buffer:.6f}",
                      historical_nested=int(len(inner) == 12 and feasible(inner+geo, "point")),
                      historical_min_inner_points=min(r["point_n"] for r in inner),
                      outer_measured=int(strict(geo)), min_geographic_points=min(r["measured_n"] for r in geo),
                      outer_finite=int(feasible(geo, "finite")), min_geographic_finite=min(r["finite_n"] for r in geo),
                      quadrants_occupied=sum(r["test_n"] > 0 for r in quadrants),
                      quadrants_nonempty=sum(r["test_n"] > 0 and r["all_n"] > 0 for r in quadrants),
                      quadrants_strict=sum(r["test_n"] > 0 and r["measured_eligible"] for r in quadrants),
                      distal_points=distal["measured_n"], distal_strict=distal["measured_eligible"],
                      leave_location_out="", min_location_points="")
        attempts.append(checks)
        for key in ("historical_nested", "outer_measured", "outer_finite"):
            if checks[key]:
                candidates.setdefault(key, checks["buffer_km"])

    try:
        historical, _ = core.automatic_buffer(data)
    except ValueError as exc:
        if "Not enough measurements" not in str(exc):
            raise
        historical = None
    expected = candidates.get("historical_nested")
    if (None if historical is None else f"{historical:.6f}") != expected:
        raise ValueError("Production feasibility and diagnostic disagree")
    if "outer_measured" not in candidates:
        for chk, fraction in zip(attempts, FRACTIONS, strict=True):
            buffer = spacing*fraction
            single = []
            for fold in range(len(unique)):
                tr, te = core.training_mask(data, inv, fold, buffer)
                single.append(record(data, data.subset(tr), data.subset(te), "location", fold))
            chk["leave_location_out"] = int(strict(single))
            chk["min_location_points"] = min(r["measured_n"] for r in single)
            if chk["leave_location_out"]:
                candidates.setdefault("leave_location_out", chk["buffer_km"])
    plan = next((s for s in ("historical_nested", "outer_measured", "leave_location_out")
                 if s in candidates), "unsupported")
    choice = dict(month=month, n=len(data.xy), points=int((~data.censored).sum()),
                  intervals=int(np.isfinite(data.interval_log_upper).sum()),
                  nearest_median_km=f"{spacing:.6f}", **support(rows, meta["vent_lonlat"]),
                  historical="feasible" if expected is not None else "infeasible",
                  exploratory_plan=plan, exploratory_buffer_km=candidates.get(plan, ""),
                  finite_only_diagnostic_km=candidates.get("outer_finite", ""))
    return attempts, slots, choice


def overlap(slots, plans):
    """Check auxiliary transfer tests against the four geographic holdouts.

    The June geographic diagnostic uses its own two-sided buffer, separate
    from leave-one-location-out. The latter never estimates block transfer.
    """
    for plan in plans:
        date = plan["month"]
        two_sided = plan["exploratory_plan"] == "leave_location_out"
        spacing = plan["finite_only_diagnostic_km"] if two_sided else plan["exploratory_buffer_km"]
        events = [r for r in slots if r["month"] == date and r["buffer_km"] == spacing]
        geography = [r for r in events if r["design"] == "geographic"]
        if len(geography) != 4:
            raise ValueError(f"Need to reconsider geographic diagnostic for {date}")
        for r in events:
            if r["design"] not in ("distal", "quadrants"):
                continue
            test = set(r["test"].split())
            for other in geography:
                held = set(other["test"].split())
                yield dict(month=date, geographic_support="finite" if two_sided else "measured",
                           buffer_km=spacing, geographic_fold=other["fold"], geo_n=len(held),
                           auxiliary=r["design"], auxiliary_fold=r["fold"], auxiliary_status=r["status"],
                           auxiliary_measured_eligible=r["measured_eligible"],
                           auxiliary_finite_eligible=r["finite_eligible"], auxiliary_n=len(test),
                           n_shared=len(test & held), n_union=len(test | held),
                           identical_masks=int(all(other[k] == r[k] for k in ("train", "excluded", "test"))),
                           shared=" ".join(sorted(test & held)))


def build():
    attempts, slots, plans, inputs = [], [], [], {}
    for fig in field.DATE:
        month = field.geo.MONTH[fig]
        path = field.filenames(fig)[1]
        data, meta = read_observations(path)
        checks, records, plan = diagnose(month, data, meta, read_csv(path))
        attempts.extend(checks)
        slots.extend(records)
        plans.append(plan)
        inputs[month] = sha256(path.read_bytes()).hexdigest()
    files = {HERE / "geometry.csv": field.table(plans), HERE / "eligibility.csv": field.table(attempts),
             HERE / "masks.csv": field.table(slots), HERE / "overlap.csv": field.table(overlap(slots, plans))}
    files[HERE / "receipt.json"] = json_bytes(dict(inputs=inputs, kind="geometry and event classes only",
        evaluated_masks=len(slots), output_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()},
        implementation=[str(p.relative_to(ROOT)) for p in
                        (ROOT / "src/empirical_isopach/core/validation.py",
                         ROOT / "src/empirical_isopach/models/wrapped_angular/validation.py")]))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = build()
    for file, content in files.items():
        if args.verify:
            if file.read_bytes() != content:
                raise SystemExit(f"Changed split audit {file}")
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
    print(files[HERE / "geometry.csv"].decode(), end="")


if __name__ == "__main__":
    main()
