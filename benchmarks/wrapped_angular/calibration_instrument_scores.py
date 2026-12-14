"""Paired scores for a frozen synthetic instrument and its full-resolution controls."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from . import calibration_metrics as scoring
from . import calibration_instrument_limits as post
from .calibration_instrument_replay import trial, design, verified, require

STUDY = trial.runs.STUDY / "instrument"
FINGERPRINT = "2b96698f95f4ce7e016fc21d2004cb52a7106e041b207fc621368d675dd945ab"
CONTRASTS = ("capped", "inspected")
ARMS = ("event", *CONTRASTS)
OUTCOMES = (
    "ratio",
    "log_error",
    "abs_log_error",
    "covered",
    "log_width",
    "interval_score",
    "tail_error",
    "iou_0.5",
    "iou_1",
    "iou_8",
    "iou_32",
    "coverage95",
    "passed",
)


def paired(shape, seed, left, right, comparator):
    """Positive deltas mean a larger *number*. For losses this is worse."""
    require(left["arm"] == "event" and right["arm"] == comparator, "Unexpected contrast")
    for x in (left, right):
        require((x["shape"], x["seed"]) == (shape, seed), "Paired block")
    for k in ["sites", "upper", "truth_km3", "max_radius_km", "true_beyond_km3", "effective_mode"]:
        require(left[k] == right[k], "Changed pair scope: " + k)
    deltas = {k: left[k] - right[k] for k in OUTCOMES}
    return dict(
        shape=shape,
        seed=seed,
        comparator=comparator,
        both=int(bool(left["passed"] and right["passed"])),
        **deltas,
    )


def summary(pairs):
    keys = [(r["shape"], r["seed"], r["comparator"]) for r in pairs]
    expect = {(s, z, a) for s in design.FIELDS for z in design.SEEDS for a in CONTRASTS}
    require(len(keys) == len(expect) and set(keys) == expect, "Missing or repeated pair")
    for arm in CONTRASTS:
        allrows = [r for r in pairs if r["comparator"] == arm]
        for subset, rows in [("all", allrows), ("passing", [r for r in allrows if r["both"]])]:
            for k in OUTCOMES:
                vals = [r[k] for r in rows]
                require(all(math.isfinite(x) for x in vals), "Unresolved difference")
                yield dict(
                    comparator=arm,
                    subset=subset,
                    metric=k,
                    n=len(vals),
                    negative=sum(x < 0 for x in vals),
                    zero=sum(x == 0 for x in vals),
                    positive=sum(x > 0 for x in vals),
                    mean=fmean(vals) if vals else "",
                    minimum=min(vals, default=""),
                    maximum=max(vals, default=""),
                )


def row(shape, seed, arm, packet, xy, weights):
    r, z = packet
    score = scoring.score(shape, seed, r, z["log_cm"], xy, weights)
    fit = r["fit_checks"]
    truth = score["truth_km3"]
    outside = score["map_beyond_km3"] - score["true_beyond_km3"]
    inside = score["map_km3"] - truth - outside
    return dict(
        shape=shape,
        seed=seed,
        arm=arm,
        survey_sha256=r["identity"]["survey_sha256"],
        effective_mode=r["mode"],
        sites=r["sites"],
        upper=r["upper"],
        lower=r.get("lower", 0),
        minima=r["minima"],
        inside_error_km3=inside,
        outside_error_km3=outside,
        max_radius_km=r["max_radius_km"],
        fit_ok=int(fit["passed"]),
        map_ok=int(r["map_passed"]),
        draw_ok=int(r["joint_volume"]["passed"]),
        **{k: v for k, v in fit.items() if k != "passed"},
        max_map_relative_change=max(r["map_error"]),
        **r["tail"],
        map_q25_km3=r["volumes_km3"][0],
        map_q75_km3=r["volumes_km3"][2],
        ratio=score["map_km3"] / truth,
        **score,
    )


def study(packet, base):
    _, units, reference, xy, weights = verified(packet, base, FINGERPRINT)
    trials = []
    contrasts = []
    limits = []
    resolution = []
    for shape in design.FIELDS:
        for seed in design.SEEDS:
            key = f"{shape}-{seed}-capped"
            packets = (units[key], reference[key], reference[f"{shape}-{seed}-inspected"])
            block = [row(shape, seed, a, p, xy, weights) for a, p in zip(ARMS, packets, strict=True)]
            trials.extend(block)
            for trialrow, (r, z) in zip(block, packets, strict=True):
                limits.extend(post.count(trialrow, z["draws"]))
                resolution.append(post.resolution(trialrow, r, z["log_cm"], xy, weights))
            for other in block[1:]:
                contrasts.append(paired(shape, seed, block[0], other, other["arm"]))
    return {
        "units": trials,
        "pairs": contrasts,
        "contrasts": list(summary(contrasts)),
        "counts": limits,
        "resolution": resolution,
    }


def portable(values):
    """Retain readable precision. Check floating scores separately from counts and identities."""

    def fmt(x):
        if isinstance(x, (float, np.floating)):
            require(math.isfinite(x), "Nonfinite value")
            return format(x, ".12g")
        return x

    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: fmt(v) for k, v in record.items()} for record in values)
    return stream.getvalue().encode("utf-8")


def compare(values, raw):
    reader = csv.reader(io.StringIO(raw.decode()))
    fields = list(values[0])
    require(next(reader) == fields, "Changed columns")
    for record, line in zip(values, reader, strict=True):
        for k, v in zip(fields, line, strict=True):
            expected = record[k]
            if isinstance(expected, (float, np.floating)):
                require(math.isclose(expected, float(v), abs_tol=1e-10, rel_tol=1e-9), "Changed score " + k)
            else:
                require(str(expected) == v, "Changed counts or identity " + k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=STUDY / "instrument.zip")
    parser.add_argument("--base", type=Path, default=trial.runs.STUDY / "synthetic")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-new", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tables = study(args.packet, args.base)
    if args.write_new:
        args.write_new.mkdir()
    for label, values in tables.items():
        path = (args.write_new or STUDY) / (label + ".csv")
        if args.write_new:
            data = portable(values)
            compare(values, data)
            path.write_bytes(data)
        else:
            compare(values, path.read_bytes())
        print(path.name, len(values), "rows")


if __name__ == "__main__":
    main()
