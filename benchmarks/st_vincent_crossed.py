"""Exploratory support and conditioning checks. See st-vincent/FOLLOWUP.md."""
import argparse
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.phase_projection import predict
from benchmarks.st_vincent_phase_gaps import OUT, folds, observations, survey

INDEX = ["phase_gap_m", "sum_gap_m", "group", "id", "panel"]
COORD = INDEX[:3]


def crossed(sites):
    """Widen each exclusion independently on the same fixed test groups."""
    rosters = {(group, gap): (train, test) for group, gap, train, test in folds(sites)}
    for (group, p), (near, test) in rosters.items():
        for s in (1000, 4000):
            far, other = rosters[group, s]
            if not test.equals(other):
                raise ValueError("Different targets at the two distances")
            train = near[sites.near.loc[near]].union(far[~sites.near.loc[far]])
            yield group, p, s, train, test


def run(order, degree):
    sites = survey()
    rows = []
    for group, p, s, train, test in crossed(sites):
        masks = ["omit", "literal1", "literal2", "u1", "u2"]
        if p == s:
            masks.append("extended")
        for mask in masks:
            xy, depths = observations(sites, train, test, mask)
            variants = ["joint", "first", "fractions"] if mask in ("u1", "u2") else ["control"]
            if mask == "extended":
                variants = ["joint", "first"]
            for variant in variants:
                pred = predict(xy, *depths, law="joint" if variant in ("first", "joint") else "fractions",
                               order=order, degree=degree, phase_first=variant == "first")
                np.testing.assert_array_equal(pred.index, np.arange(len(xy)-len(test), len(xy)))
                name = mask if variant == "control" else f"{variant}_{mask}"
                for i, y, z in zip(test, pred.log_sum, pred.log_ratio, strict=True):
                    u1, u2 = sites.loc[i, ["u1", "u2"]]
                    rows.append((p, s, group, i, name, y, z, (y-np.log(u1+u2))**2, (z-np.log(u1/u2))**2))
    data = pd.DataFrame(rows, columns=INDEX+["log_sum", "log_ratio", "sum_loss", "ratio_loss"])
    if len(data) != 58*(4*9+2*2) or data.duplicated(INDEX).any():
        raise ValueError("Incomplete crossing")
    return data


def check_diagonal(frame, archived):
    old = pd.read_csv(archived)
    new = frame[(frame.phase_gap_m == frame.sum_gap_m) & ~frame.panel.str.startswith("first_")]
    key = ["gap_m", "group", "id", "panel"]
    align = new.rename(columns={"sum_gap_m": "gap_m"}).set_index(key)
    other = old[old.case == "base"].set_index(key).loc[align.index]
    fields = ["log_sum", "log_ratio"]
    np.testing.assert_allclose(align[fields], other[fields], rtol=0., atol=1.e-7)


def gains(frame):
    """Compare losses with identical support for each treatment and control."""
    scores = frame.groupby(COORD+["panel"]).sum_loss.mean().unstack()
    rows = []
    for (p, s), part in scores.groupby(level=[0, 1]):
        def compare(panel, ref):
            diff = part[ref]-part[panel]
            worst = (diff.sum()-diff.max())/(len(diff)-1)
            rows.append((p, s, panel, ref, part[panel].mean(), part[ref].mean(), diff.mean(),
                         worst, diff.mean() >= .02 and worst > 0.))
        for unit, model in product((1, 2), ("joint", "first", "fractions")):
            name = f"{model}_u{unit}"
            compare(name, "omit")
            compare(name, f"literal{unit}")
            if model == "first":
                compare(name, f"joint_u{unit}")
                compare(name, f"fractions_u{unit}")
        if p == s:
            compare("first_extended", "joint_extended")
    return pd.DataFrame(rows, columns=COORD[:2]+["panel", "reference", "loss", "reference_loss",
                                                "gain", "min_deleted", "passes"])


def effects(frame):
    """Compute the two orders of removal separately in each test group."""
    scores = frame.groupby(COORD+["panel"]).sum_loss.mean().unstack()
    rows = []
    for unit, model in product((1, 2), ("joint", "first", "fractions")):
        name = f"{model}_u{unit}"
        d = (scores["omit"]-scores[name]).unstack(level=[0, 1])
        base, sums, phases, both = (d[p, s] for p, s in product((1000, 4000), repeat=2))
        u, v = phases-base, both-sums
        w, x = sums-base, both-phases
        np.testing.assert_allclose((u+v+w+x)/2., both-base, rtol=0., atol=1.e-12)
        for g in d.index:
            rows.append((name, g, base[g], phases[g], sums[g], both[g], u[g], v[g], w[g], x[g],
                         (u[g]+v[g])/2., (w[g]+x[g])/2., v[g]-u[g]))
    return pd.DataFrame(rows, columns=["panel", "group", "D11", "D41", "D14", "D44", "phase_first",
                                      "phase_last", "sum_first", "sum_last", "phase_mean", "sum_mean",
                                      "interaction"])


def check_precision(lo, hi):
    pd.testing.assert_frame_equal(lo[INDEX], hi[INDEX])
    a, b = gains(lo), gains(hi)
    pd.testing.assert_frame_equal(a.iloc[:, :4], b.iloc[:, :4])
    cols = ["log_sum", "log_ratio", "sum_loss", "ratio_loss"]
    diff = (hi[cols]-lo[cols]).abs()
    if not np.isfinite(diff).all().all():
        raise ArithmeticError("Nonfinite forecast or loss")
    max_loss = diff[cols[2:]].groupby([hi[k] for k in COORD+["panel"]]).mean().max()
    return pd.DataFrame([{**diff[cols[:2]].max(), **max_loss, "gain_change": abs(a.gain-b.gain).max(),
                          "flips": int((a.passes != b.passes).sum())}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    lo, hi = run(40, 20), run(80, 40)
    check_diagonal(hi, args.output/"forecasts.csv")
    precision = check_precision(lo, hi)
    tables = dict(crossed=hi, effects=effects(hi), crossed_gains=gains(hi), crossed_precision=precision)
    for name, frame in tables.items():
        path = args.output/f"{name}.csv"
        content = frame.to_csv(index=False, float_format="%.11g", lineterminator="\n")
        if args.write:
            path.write_text(content, encoding="utf-8")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(StringIO(content)), rtol=0., atol=1.e-8)
    print(len(hi), "forecasts at each resolution")
    print(precision.to_string(index=False))
    if precision.to_numpy().max() >= .001:
        raise ArithmeticError("Investigate refinement")


if __name__ == "__main__":
    main()
