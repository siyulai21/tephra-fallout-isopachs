"""Alternate arithmetic for saved posterior-sensitivity blocks, with no study imports.

This checker deliberately uses ordinary Gaussian tails, scaled probabilities
and direct differences. It checks aggregate absolute errors. It cannot
resolve every small weighted component or replace the logarithmic bounds.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr


def total(x):
    return np.sum(x, dtype=np.longdouble)


def normalize(log_low, log_high):
    shift = log_high.max()
    z = float(np.log(total(np.exp(log_low-shift))))
    w = float(np.log(total(np.exp(log_high-shift))))
    a, b = log_low-shift-w, np.minimum(0., log_high-shift-z)
    if not np.isfinite([a, b]).all() or np.any(a > b+1.e-12):
        raise ArithmeticError("Require positive label masses in ordered intervals")
    return a, b


def direct(log_p, log_q, d):
    """Maximize separately in each label, with explicit jump decisions."""
    left = log_q > log_p
    x = left.astype(float)
    y = x.copy()
    moving = d > 0.
    distance = d[moving]
    threshold = (log_p[moving]-log_q[moving])/distance+.5*distance
    x[moving] = ndtr(-threshold)
    y[moving] = ndtr(distance-threshold)
    a = np.exp(log_p)*x
    b = np.exp(log_q)*y
    # The optimizers should never contribute materially negative values.
    difference = b-a
    if difference.min() < -1.e-14:
        raise ArithmeticError("Negative probability excess")
    return float(total(difference)), float(total(a))


def replay(logs, d, variation, candidates, subdivisions):
    i, j = {0: (0, 0), 64: (1, 2), 256: (3, 4)}[subdivisions]
    p, q = [normalize(x[:, :, i].ravel(), x[:, :, j].ravel()) for x in logs]
    deltas = []

    def check(value, ref):
        error = abs(float(value)-float(ref))
        if not np.isfinite(error) or error > 1.e-8:
            raise ArithmeticError(f"Discrepancy {error} above sensitivity in probability")
        deltas.append(error)

    def positive(a, b):
        return total(np.maximum(0., np.exp(b)-np.exp(a)))

    floor = max(positive(p[1], q[0]), positive(q[1], p[0]))
    ceiling = min(1., positive(p[0], q[1]), positive(q[0], p[1]))
    check(floor, variation["label_low"])
    check(ceiling, variation["label_high"])
    check(total(np.exp(.5*(p[0]+q[0])-d*d/8.)), variation["affinity_floor"])
    check(direct(p[0], q[1], d)[0], variation["forward"])
    check(direct(q[0], p[1], d)[0], variation["reverse"])
    if len(candidates) != 12:
        raise ValueError("Incomplete multipliers")
    source, target = (p[0], q[1]) if subdivisions else (q[0], p[1])
    for r in candidates:
        z = float(r["log_lambda"])
        inc, mass = direct(source+z, target, d)
        check(inc, r["excess"])
        # Even a last-bit change at an exact zero-shift mass tie can
        # change the selected mass. The objective is unchanged there.
        if not np.any((d == 0.) & (np.abs(target-source-z) < 1.e-10)):
            check(mass/np.exp(z), r["source_mass"])
    return dict(checks=len(deltas), maximum_error=max(deltas),
                underflow_p=int((np.exp(p[0]) == 0.).sum()), underflow_q=int((np.exp(q[0]) == 0.).sum()))


def load(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit(folder):
    tables = load(folder/"variation.csv")
    multipliers = load(folder/"multipliers.csv")
    surveys = load(folder/"surveys.csv")
    if (len(tables), len(multipliers), len(surveys)) != (5, 60, 3):
        raise ValueError("Incomplete study archive")
    for slug in ("mocho-enco", "mocho-huilo", "sakurajima-satsuma"):
        header, = [row for row in surveys if row["slug"] == slug]
        path = folder/"blocks"/(slug+".npz")
        if sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Changed numerical inputs")
        with np.load(path, allow_pickle=False) as f:
            identities, _ = json.loads(f["info"].item())
            if identities["slug"] != slug or identities["checkpoint"] != header["checkpoint"]:
                raise ValueError("Different survey or application")
            logs, d = f["logs"], f["shifts"].ravel()
        if logs.shape != (2, 256, 882, 6) or d.shape != (225792,) or not np.isfinite(d).all() or d.min() < 0.:
            raise ValueError("Incomplete label coverage")
        for steps in ((0,) if slug == "mocho-enco" else (64, 256)):
            def select(data):
                return [r for r in data if r["slug"] == slug and int(r["subdivisions"]) == steps]
            variation, = select(tables)
            result = replay(logs, d, variation, select(multipliers), steps)
            yield dict(slug=slug, subdivisions=steps, components=len(d), **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    folder = cli.parse_args().input
    records = list(audit(folder))
    with (folder/"arithmetic.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Recalculated probability comparisons", sum(x["checks"] for x in records))
