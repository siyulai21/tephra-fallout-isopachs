"""Run the full roster of geographic prediction tests in phase-fields/winds."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from .phase_wind_maps import (area, check_geometry, maps, transferred_volume, truth_contours)
from .phase_winds import (CORE, HERE, LEVELS, METHODS, WORLDS, fit, score, targets, truth,
                          truth_volume)

PRIORS = (.5, .2)
KEY = ("world", "long", "mask", "fold", "repeat", "method")


def cases():
    for world, long, mask, fold, repeat in product(WORLDS, PRIORS, range(2), range(4), range(4)):
        yield world, long, mask, fold, repeat


def experiments():
    for world, long, mask, fold, repeat in cases():
        r, theta = targets(fold)
        t, share = truth(world, r, theta)
        posts = fit(world, mask, fold, repeat, long)
        for method in METHODS if long == .5 else CORE:
            post = posts[method]
            record = dict(world=world, long=long, mask=mask, fold=fold, repeat=repeat, method=method)
            record.update(score(post, r, theta, t, share, truth_volume(world)))
            record.update(maps(world, post.total))
            yield record


def identities(rows):
    expected = [case+(m,) for case in cases() for m in (METHODS if case[1] == .5 else CORE)]
    if [tuple(row[k] for k in KEY) for row in rows] != expected:
        raise ValueError("Incomplete or reordered roster")
    for row in rows:
        for k, value in row.items():
            if k == "share_pp" and row["method"] not in ("joint", "free", "proximal"):
                if value != "":
                    raise ValueError("Unexpected phase prediction")
            elif k not in KEY and not np.isfinite(value):
                raise ValueError(f"Invalid {k}")
        if min(row["crps"], row["volume_crps"]) < 0:
            raise ValueError("Negative CRPS")


def mean(rows, key):
    return sum(row[key] for row in rows)/len(rows)


def summaries(rows):
    by_key = {}
    for row in rows:
        by_key.setdefault((row["world"], row["long"], row["method"]), []).append(row)
    for (world, long, method), group in by_key.items():
        out = dict(world=world, long=long, method=method)
        for k in ("crps", "absolute_log", "signed_log", "near_log", "far_log", "coverage",
                  "width_log", "share_pp", "truth_km3", "mean_km3", "median_km3", "volume_crps",
                  "volume_hit", "map_km3", "map_error", "iou1", "iou10"):
            out[k] = mean(group, k) if group[0][k] != "" else ""
        out["overlap"] = (out["iou1"]+out["iou10"])/2
        yield out


def decision(delta):
    """Positive means the joint forecast has lower CRPS."""
    masks = delta.mean(axis=(1, 2))
    folds = delta.mean(axis=(0, 2))
    leave = (folds.sum() - folds)/3
    passed = delta.mean() >= .01 and min(masks) > 0 and sum(folds > 0) >= 3 and min(leave) > 0
    return dict(gain=delta.mean(), **{f"mask{i}": v for i, v in enumerate(masks)},
                **{f"fold{i}": v for i, v in enumerate(folds)},
                worst_drop_one=min(leave), passes=int(passed))


def comparisons(rows, summary):
    by_group = {(r["world"], r["long"], r["method"]): r for r in summary}
    def loss(w, p, m):
        return np.array([r["crps"] for r in rows if (r["world"], r["long"], r["method"]) ==
                         (w, p, m)]).reshape(2, 4, 4)
    for w, m in product(WORLDS, CORE[1:]):
        both = []
        for p in PRIORS:
            joint, other = (by_group[w, p, k] for k in ("joint", m))
            check = decision(loss(w, p, m)-loss(w, p, "joint"))
            both.append(dict(world=w, versus=m, long=p, **check,
                             coverage_drop=other["coverage"]-joint["coverage"],
                             map_error_rise=joint["map_error"]-other["map_error"],
                             overlap_drop=other["overlap"]-joint["overlap"]))
        for row in both:
            row["both_pass"] = int(all(r["passes"] for r in both))
            row["warning"] = int(row["coverage_drop"] > .05 or row["map_error_rise"] > .05
                                 or row["overlap_drop"] > .02)
            yield row


def reference():
    for w in WORLDS:
        areas = area(truth_contours(w, 1536))
        yield dict(world=w, truth_km3=truth_volume(w),
                   **{f"area_{h}cm_km2": value for h, value in zip(LEVELS, areas, strict=True)})


def save_or_check(name, rows, output):
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        with (output/name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})
    else:
        with (HERE/name).open(encoding="utf-8", newline="") as stream:
            stored = list(csv.DictReader(stream))
        for line, (old, new) in enumerate(zip(stored, rows, strict=True), 2):
            if list(old) != list(new):
                raise ValueError(f"Check columns in {name}")
            for k, v in new.items():
                if k in KEY or isinstance(v, (str, int)):
                    ok = old[k] == str(v)
                else:
                    ok = np.isclose(float(old[k]), v, rtol=2e-8, atol=1e-9)
                if not ok:
                    raise ValueError(f"Check {name} line {line} column {k}: {old[k]} vs {v}")
    print(name, len(rows), flush=True)


def run(output=None):
    print("Max relative volume quadrature error", check_geometry(WORLDS), flush=True)
    print("Transfer km³ and fraction of B", transferred_volume(), flush=True)
    rows = list(experiments())
    identities(rows)
    summary = list(summaries(rows))
    for name, data in [("reference.csv", list(reference())), ("scores.csv", rows),
                       ("means.csv", summary), ("comparisons.csv", list(comparisons(rows, summary)))]:
        save_or_check(name, data, output)
    print("Refined, unstable", sum(r["refined"] for r in rows), sum(r["unstable"] for r in rows))
    print("Max final changes", max(r["last_dv"] for r in rows), max(r["last_diou"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--output", type=Path)
    run(parser.parse_args().output)
