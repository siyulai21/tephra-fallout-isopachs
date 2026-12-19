"""Reconcile the El Reventador equations, contour extrapolations and outer survey predictions."""
import argparse
import csv
import gzip
from math import exp, log
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.reventador import AUDIT, INPUT, SLUG, TABLE, read_csv
from benchmarks.reventador_sensitivity import ENGINE, EXPECTED, LEVELS, PACKET

# Table 3, four individual isopach rows. Listed area in km², in ascending depth order.
PAPER = (4311.90, 1799.39, 848.31, 187.75)


def decompact(x, fraction, exponent):
    """Explicit reconstruction hypothesis. Fraction of layer affected, in [0,1]."""
    u = 3.8316*x**exponent if fraction == 1 else x*(1 + fraction/.60)
    return u, .13905*u**1.47185


def compaction():
    """Count rounding-compatible pairs and intersect wet-row exponent intervals."""
    low, high = [], []
    for row in read_csv(TABLE):
        if row["raw_mm"].startswith("<") or float(row["raw_mm"]) == 0:
            continue
        x, u, r, pct = (float(row[k]) for k in ("raw_mm", "loose_mm", "rain_mm", "fraction_pct"))
        predicted = decompact(x, pct/100, .6673)
        printed = decompact(x, pct/100, .6773)
        if pct == 100:
            # x > 1 mm for all 35 wet rows. Both U and R must round from the same U.
            lo = max(u-.05, ((r-.05)/.13905)**(1/1.47185))
            hi = min(u+.05, ((r+.05)/.13905)**(1/1.47185))
            low.append(log(lo/3.8316)/log(x))
            high.append(log(hi/3.8316)/log(x))
        yield dict(id=row["id"], fraction=pct/100, raw_mm=x, loose_mm=u, rain_mm=r,
                   printed_loose_mm=printed[0], printed_rain_mm=printed[1],
                   within_loose_rounding=abs(printed[0]-u) <= .05+1.e-12,
                   trial_loose_mm=predicted[0], trial_rain_mm=predicted[1],
                   trial_both=bool(max(abs(predicted[0]-u), abs(predicted[1]-r)) <= .05+1.e-12))
    print("Compatible exponent range assuming exact raw mm:", max(low), min(high))


def exponential(areas):
    """Log-linear least squares on four levels. Volumes are in million m³."""
    if np.any(np.diff(areas) >= 0) or min(areas) <= 0:
        raise ValueError("Need four distinct positive decreasing areas")
    x = np.sqrt(areas)
    mm = 10*np.asarray(LEVELS)
    slope, intercept = np.polyfit(x, np.log(mm), 1)
    k, t0 = -slope, exp(intercept)
    # dA = 2x dx. One square kilometre times one mm is 0.001 million m³.
    tail_factor = .002*(1+k*x[0])/k**2
    return dict(slope_per_km=k, intercept_mm=t0, whole=.002*t0/k**2,
                outside_3mm_area=t0*exp(-k*x[0])*tail_factor,
                anchored_3mm_tail=mm[0]*tail_factor)


def laws():
    yield dict(run="Table 3", **exponential(PAPER))
    for row in read_csv(AUDIT/"sensitivity.csv"):
        areas = [float(row[f"area_{level}_km2"]) for level in LEVELS]
        yield dict(run=row["run"], **(exponential(areas) if min(areas) > 0 else {}))


def forecasts():
    """Same row, separate archived preserved-bed probabilities for the two training designs."""
    with gzip.open(PACKET/"heldout.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    geo = {int(r["row_id"]): r for r in rows if r["design"] == "geographic"}
    inputs = dict(enumerate(read_csv(INPUT), 2))
    for r in rows:
        if r["design"] != "distal":
            continue
        i = int(r["row_id"])
        t, g = inputs[i], geo[i]
        if g["kind"] != r["kind"]:
            raise ValueError("Different field events")
        yield dict(row_id=i, id=t["EvidenceID"], kind=r["kind"], geographic_fold=int(g["fold"]),
                   geographic_cm=float(g["bed_median_cm"]), distal_cm=float(r["bed_median_cm"]),
                   geographic_cdf=float(g["cdf"]), distal_cdf=float(r["cdf"]),
                   geographic_loss=-float(g["log_score"]), distal_loss=-float(r["log_score"]),
                   change=float(g["log_score"])-float(r["log_score"]))


def distal(folder):
    """One additional development fold. Reuse the original engine and verify native predictions."""
    from benchmarks.distal_maps import engine_sha256, grid_path, reconstruct
    from benchmarks.distal_tails import survey

    if engine_sha256() != ENGINE:
        raise ValueError("Recover the original numerical engine as specified in DISTAL.md")
    if not grid_path(folder, SLUG, None).exists():
        reconstruct(folder, SLUG, EXPECTED)
    row, sites = survey(folder, SLUG, EXPECTED)
    if not row["passed"] or row["max_log_archive_gap"] > .001 or row["training"] != 51:
        raise ValueError("Check distal training reconstruction")
    return {"outer-law": pd.DataFrame([row]), "outer-sites": sites}


def compare():
    return {"compaction": pd.DataFrame(compaction()), "laws": pd.DataFrame(laws()),
            "forecasts": pd.DataFrame(forecasts())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, help="Also reconstruct or verify the original outer holdout")
    parser.add_argument("--output", type=Path, help="Write to a new folder, otherwise verify published CSVs")
    args = parser.parse_args()
    tables = compare()
    if args.training:
        tables.update(distal(args.training))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        file = f"{name}.csv"
        if args.output:
            frame.to_csv(args.output/file, index=False, float_format="%.12g")
        else:
            pd.testing.assert_frame_equal(frame, pd.read_csv(AUDIT/file), check_dtype=False,
                                          check_exact=False, rtol=1.e-8, atol=1.e-10)
        print(name, len(frame))
    if not args.training:
        print("Training-only grid check skipped. See DISTAL.md.")
