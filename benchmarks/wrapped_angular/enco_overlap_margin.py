"""Post hoc absolute sensitivity to changing the *source* probability ceilings.

A multiplier can amplify an absolute input change. First retain all old
prices at all surveys. Also rerun the same price search for four Enco rows
since that survey has lower endpoints available for consecutive bands.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .enco_overlap import TOL, Weights, transfer
from .enco_overlap_data import GROUPS, SHAPES, SLUG, POINT
from .enco_overlap_verify import direct, load


KEYS = ("slug", "subdivisions", "direction", "threshold_km3")


def summary(folder):
    block = folder/"blocks"/(SLUG+".npz")
    if sha256(block.read_bytes()).hexdigest() != block.with_suffix(".sha256").read_text().strip():
        raise ValueError("Incomplete or changed Enco calculation")
    header, = [x for x in load(folder/"surveys.csv") if x["slug"] == SLUG]
    with np.load(block, allow_pickle=False) as f:
        record, _ = json.loads(f["info"].item())
        if record["checkpoint"] != header["checkpoint"] or record["slug"] != SLUG:
            raise ValueError("Different point-only survey")
        logs, d = f["logs"], f["shifts"].ravel()
    if logs.shape != (2, GROUPS, SHAPES, 6) or len(d) != GROUPS*SHAPES:
        raise ValueError("Missing components")
    p, q = [Weights.from_logs(x, x) for x in logs[:, :, :, POINT].reshape(2, -1)]
    costs = load(folder/"multipliers.csv")
    old = load(folder/"transfers.csv")
    if len(costs) != 60 or len(old) != 20:
        raise ValueError("Incomplete transfer data")
    previous = None
    report, updated = [], []
    for row in old:
        key = {k: row[k] for k in KEYS}
        prices = [x for x in costs if all(x[k] == value for k, value in key.items())]
        if {x["proposal"] for x in prices} != {"left", "right", "unit"} or len(prices) != 3:
            raise ValueError("Expected three candidates")
        limit = float(row["limit"])+TOL
        additive = float(row["additive"])+2.*TOL
        lower = max(0., float(row["old_target_lower"])-TOL)
        options = [np.exp(float(x["log_lambda"]))*limit+float(x["excess"])+TOL for x in prices]
        fixed = min(1., additive, *options)
        if fixed < float(row["best"])-1.e-13 or limit >= 1.:
            raise ArithmeticError("Inconsistent stress case")
        upper, gap = fixed, None
        if row["slug"] == SLUG:
            if row["direction"] != "q_to_p" or row["subdivisions"] != "0":
                raise ValueError("Unexpected source for Enco")
            # The additive term is considered separately above. Pass one
            # as the trivial variation ceiling to the search.
            _, candidates = transfer(q, p, d, limit, 1.)
            for x in candidates:
                a, _ = direct(q.low+x["log_lambda"], p.high, d)
                err = abs(a-x["excess"])
                if err > TOL or not np.isfinite(err):
                    raise ArithmeticError("Disagreement in changed-budget prices")
                updated.append(dict(**key, **x, direct_error=err))
                upper = min(upper, x["objective"]+TOL)
            gap = None if previous is None else previous-upper
            previous = lower
        decision = "above" if lower > .025 else "at most" if upper < .025 else "unresolved"
        report.append(dict(**key, source=limit, floor=lower, fixed=fixed, upper=upper, adjacent_gap=gap,
                           percentile_975=decision, changed=decision != row["percentile_975"]))
    if len(updated) != 12:
        raise ValueError("Expected all four Enco thresholds")
    return report, updated


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    folder = cli.parse_args().input
    for name, rows in zip(("sensitivity", "stress_prices"), summary(folder), strict=True):
        with (folder/(name+".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
