"""Summarize one or all of the 27 fixed replication comparisons after label replay.

Individual computations are restartable. Only a complete roster supplies the
tables used in the study. Use --verify to compare without writing.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from time import process_time

import numpy as np

from . import volume_summary as pilot
from .volume_betting import BUDGET, P_TOL, X_TOL, WeightedCDF
from .volume_proposal import PROBABILITIES, THRESHOLDS, SHIFTS
from .volume_replication import N, read_stream
from .volume_trial import CASES, MODES, ROSTER, STREAMS, task

ROOT = pilot.ROOT / "replication"
TARGETS = (*pilot.Q_NAMES, *pilot.T_NAMES)
MODELS = {
    f"{task(i, j)}-{prior}": (i, j, prior) for i, j in ROSTER for prior in (*pilot.CONTROLS[j], *SHIFTS)
}
TABLES = ("estimates", "sensitivity", "intervals")


def csv_bytes(rows):
    """Use round-trip precision for outward and inward bracket edges."""
    body = StringIO()
    writer = csv.DictWriter(body, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return body.getvalue().encode()


def compare_or_create(path, body, verify):
    if verify or path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Mismatch at {path}. Keep both sets in separate directories.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(body)


def position(name, lo, hi):
    if name not in ("gt100", "log_q975"):
        return ""
    cut = 0.025 if name == "gt100" else math.log(100.0)
    return "above" if lo > cut else "below" if hi < cut else "unresolved"


def endpoints(target, bracket, original, estimate):
    q = target in pilot.Q_NAMES
    tol = X_TOL if q else P_TOL
    left, right = bracket.interval
    if not left <= estimate <= right:
        raise ArithmeticError("Point estimate outside confidence interval")
    row = dict(
        target=target,
        pilot=original,
        estimate=estimate,
        estimate_minus_pilot=estimate - original,
        lower=left,
        upper=right,
        contains_pilot=bool(left <= original <= right),
        side=position(target, left, right),
    )
    for k, side in enumerate(("left", "right")):
        inside = bracket.inner[k]
        outside = bracket.interval[k]
        pair = bracket.margins[k]
        if not left <= inside <= right:
            raise ArithmeticError("Invalid ordering in bracket")
        if pair is None:
            if outside != ((-math.inf, math.inf) if q else (0.0, 1.0))[k]:
                raise ArithmeticError("Edge widened to wrong limit")
        elif not (pair[0] < 0 <= pair[1] and abs(inside - outside) <= tol):
            raise ArithmeticError("Lost inversion boundary")
        row[side + "_inner"] = inside
        row[side + "_accept_margin"] = None if pair is None else pair[0]
        row[side + "_reject_margin"] = None if pair is None else pair[1]
    if bracket.inner[0] > bracket.inner[1]:
        raise ArithmeticError("Inverted acceptance interval")
    return row


def compare_cdf(all_draws, name, key, pooled, old):
    law = WeightedCDF.from_draws(all_draws, name)
    intervals = []
    for label, value in zip(TARGETS, (*PROBABILITIES, *THRESHOLDS), strict=True):
        if label in pilot.Q_NAMES:
            x = law.quantile(value)
            result = law.quantile_set(value)
        else:
            x = law.mass(value, True).sum() / law.sum_w
            result = law.survival_set(value)
        discrepancy = x - pooled[label]
        if not np.isfinite(discrepancy) or abs(discrepancy) > 1.0e-8:
            raise ArithmeticError("Independent pooled calculations disagree")
        r = endpoints(label, result, float(old[label]), pooled[label])
        intervals.append(dict(**key, **r, second_minus_first=discrepancy))
    return intervals


def inputs(pilot_dir, draws, model):
    i, j, name = MODELS[model]
    key = dict(case=CASES[i][0], shape=MODES[j], prior=name)
    _, info = pilot.read(pilot_dir / "draws", i, j)
    source = pilot_dir / "estimates.csv"
    with source.open(encoding="utf-8", newline="") as f:
        (old,) = [
            r
            for r in csv.DictReader(f)
            if r["stream"] == "all" and r["resolution"] == "final" and all(r[k] == v for k, v in key.items())
        ]
    blocks, identities = [], []
    for s in range(STREAMS):
        block, meta = read_stream(draws, i, j, s)
        if meta["plateaus"] != info["plateaus"] or meta["checks"] != info["checks"]:
            raise ValueError(f"Changed label diagnostics for {model}")
        blocks.append(block)
        identities.append(meta["sha256"])
    return (
        key,
        info,
        old,
        blocks,
        dict(
            model=model,
            pilot=sha256(source.read_bytes()).hexdigest(),
            pilot_draws=info["sha256"],
            draws=identities,
        ),
    )


def study(key, info, old, blocks):
    name = key["prior"]
    if len(blocks) != STREAMS:
        raise ValueError("Need all four streams")
    merged = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    final = pilot.estimate(merged, info, name, "final")
    coarse = pilot.estimate(merged, info, name, "coarse")
    cases = [pilot.estimate(block, info, name, "final") for block in blocks]
    sensitivity = pilot.ranges(key, final, cases, coarse, stream_size=N)
    results = []
    for stream, resolution, r in [
        ("all", "final", final),
        ("all", "coarse", coarse),
        *((str(s), "final", r) for s, r in enumerate(cases)),
    ]:
        results.append(dict(**key, stream=stream, resolution=resolution, **r, relative_ess=r["ess"] / r["n"]))
    intervals = compare_cdf(merged, name, key, final, old)
    return {"estimates": results, "sensitivity": [sensitivity], "intervals": intervals}


def tables(data):
    if set(data) != set(MODELS) or len(data) * len(TARGETS) != BUDGET:
        raise ValueError("Only the complete set can make pooled reports")
    result = {k: [] for k in TABLES}
    for model, (i, j, name) in MODELS.items():
        entry = data[model]
        if entry["source"]["model"] != model or [r["target"] for r in entry["intervals"]] != list(TARGETS):
            raise ValueError("Mismatched trial or target")
        if len(entry["sensitivity"]) != 1 or [(r["stream"], r["resolution"]) for r in entry["estimates"]] != [
            ("all", "final"),
            ("all", "coarse"),
            *((str(s), "final") for s in range(STREAMS)),
        ]:
            raise ValueError("Incomplete estimates")
        for k in TABLES:
            for row in entry[k]:
                if (row["case"], row["shape"], row["prior"]) != (CASES[i][0], MODES[j], name):
                    raise ValueError("Wrong model in report")
                result[k].append(row)
    result["comparisons"] = pilot.relative(result["estimates"])
    return result


def serialize(data):
    """Keep missing outward quantile limits without encoding a nonstandard JSON number."""

    def scalar(x):
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, float) and math.isinf(x):
            return str(x)
        return x

    content = {"source": data["source"]}
    for key in TABLES:
        content[key] = [{k: scalar(x) for k, x in row.items()} for row in data[key]]
    return (json.dumps(content, allow_nan=False, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=pilot.ROOT)
    parser.add_argument("--draws", type=Path, default=ROOT / "draws")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument(
        "--verify", action="store_true", help="Recompute from scalar draws and compare each byte"
    )
    parser.add_argument("--only", choices=MODELS)
    args = parser.parse_args()
    report = {}
    for model in [args.only] if args.only else MODELS:
        start = process_time()
        key, info, old, blocks, source = inputs(args.pilot, args.draws, model)
        entry = args.output / "models" / (model + ".json")
        if args.verify or not entry.exists():
            body = serialize(dict(source=source, **study(key, info, old, blocks)))
            compare_or_create(entry, body, args.verify)
        saved = json.loads(entry.read_bytes())
        if saved["source"] != source:
            raise ValueError(f"Model or stream byte identities changed for {model}")
        report[model] = saved
        print(model, "checked", round(process_time() - start, 3), "CPU seconds", flush=True)
    if args.only is None:
        for key, tab in tables(report).items():
            compare_or_create(args.output / (key + ".csv"), csv_bytes(tab), args.verify)


if __name__ == "__main__":
    main()
