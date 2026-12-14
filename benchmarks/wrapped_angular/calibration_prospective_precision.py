"""Apply the fixed numerical precision protocol only to a complete prospective release."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration_checkpoint import progress
from .calibration_design import LATITUDE, MODES
from .calibration_inputs import read
from .calibration_receipts import replay, require
from .calibration_runs import STUDY, digest, write_json
from .calibration_simulation_limits import LIMIT, METRICS, RUNS, TARGETS, trial_limits
from .calibration_summary import tables

PLAN = STUDY / "monte-carlo/PROSPECTIVE.md"
PLAN_SHA256 = "41bdcdcfd4af6604d9a677ca4436f6328bb4b185febc18756105270034448a7d"
FILES = ("trials.csv", "pairs.csv", "summary.csv", "contrasts.csv")
KEYS = ("shape", "seed", "arm", "mode")


def complete(release):
    require(digest(PLAN) == PLAN_SHA256, "Different numerical protocol")
    groups = progress(release, release=True)
    done = sum(row["passed"]+row["warning"] for row in groups.values())
    require(done == RUNS and done == sum(row.total() for row in groups.values()),
            "Unverified or incomplete prospective release")


def individual(release, registered):
    indexed = registered.set_index(list(KEYS))
    trials, xy, _ = read(release / "inputs.npz")
    inputs = [(name, data) for name, _, _, _, data in trials]
    labels = {name: (shape, seed, arm) for name, shape, seed, arm, _ in trials}
    for mode in MODES:
        for name, receipt, raw in replay(release / f"{mode}.zip", inputs, LATITUDE, mode, xy):
            key = (*labels[name], mode)
            row = indexed.loc[key, :]
            check = trial_limits(raw["draws"], receipt["joint_volume"]["refinement"], row.truth_km3)
            yield dict(
                **dict(zip(KEYS, key, strict=True)), passed=int(row.passed), draws=raw["draws"].size,
                archive_sha256=receipt["archive_sha256"], truth_km3=row.truth_km3,
                **{m: row[m] for m in METRICS}, **check,
            )


def opposite(left, right, metric):
    return (left[f"{metric}_lower"]-right[f"{metric}_upper"],
            left[f"{metric}_upper"]-right[f"{metric}_lower"])


def paired(trials, registered_pairs):
    indexed = trials.set_index(list(KEYS))
    require(indexed.index.is_unique, "Duplicate case in numerical check")
    for row in registered_pairs.to_dict("records"):
        shape, seed, arm, mode = (row[key] for key in KEYS)
        left = indexed.loc[(shape, seed, arm, mode), :]
        if row["effect"] == "sampling":
            right = indexed.loc[(shape, seed, row["control"], mode), :]
        else:
            require(row["effect"] == "transport", "Unknown pair type")
            right = indexed.loc[(shape, seed, arm, row["control"]), :]
        require(int(left.passed and right.passed) == row["both_pass"], "Different pair eligibility")
        data = {key: row[key] for key in (*KEYS, "effect", "control", "both_pass")}
        data["failure"] = int(left.status == "failure" or right.status == "failure")
        for metric in METRICS:
            difference = f"delta_{metric}"
            np.testing.assert_allclose(row[difference], left[metric]-right[metric], rtol=1.e-10, atol=1.e-13)
            data[difference] = row[difference]
            data[f"{difference}_lower"], data[f"{difference}_upper"] = opposite(left, right, metric)
        yield data


def summaries(table, registered, pairs=False):
    columns = ["effect", "mode", "arm", "control"] if pairs else ["mode", "arm"]
    status = "both_pass" if pairs else "passed"
    prefix = "delta_" if pairs else ""
    index = registered.set_index([*columns, "subset"])
    for labels, group in table.groupby(columns, sort=False):
        for subset, part in (("all", group), ("converged", group.loc[group[status] == 1])):
            expected = index.loc[(*labels, subset), :]
            require(len(part) == expected.blocks, "Different numerical summary size")
            result = dict(**dict(zip(columns, labels, strict=True)), subset=subset, blocks=len(part))
            result["failures"] = int(part.failure.sum() if pairs else (part.status == "failure").sum())
            if not pairs:
                result["unresolved"] = int((part.status == "unresolved").sum())
            for metric in METRICS:
                name = f"{prefix}{metric}"
                low, high = (f"{name}_{key}" for key in ("lower", "upper"))
                for key in (name, low, high):
                    values = part[key].to_numpy(dtype=float)
                    result[key] = values.mean() if len(part) else np.nan
                    if metric == "covered":
                        result[f"{key}_count"] = int(values.sum()) if len(part) else np.nan
                np.testing.assert_allclose(result[name], expected[name], rtol=1.e-10, atol=1.e-13)
                if pairs and len(part):
                    result[f"{name}_sign"] = (
                        "positive" if result[low] > 0. else "negative" if result[high] < 0. else "unresolved"
                    )
            yield result


def study(release):
    # Do not call any truth-scoring routines until every receipt has passed
    # the independent checkpoint audit, including provisional fits.
    complete(release)
    registered = tables(release)
    trials = pd.DataFrame(individual(release, registered["trials"]))
    pairs = pd.DataFrame(paired(trials, registered["pairs"]))
    summary = pd.DataFrame(summaries(trials, registered["summary"]))
    differences = pd.DataFrame(summaries(pairs, registered["contrasts"], pairs=True))
    require([len(t) for t in (trials, pairs, summary, differences)] == [252, 384, 42, 64],
            "Incomplete numerical comparison")
    return trials, pairs, summary, differences


def run(release, output, verify):
    require(not output.resolve().is_relative_to(release.resolve()) and
            not release.resolve().is_relative_to(output.resolve()), "Keep precision and primary archives separate")
    results = study(release)
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
    for key, table in zip(FILES, results, strict=True):
        path = output / key
        if verify:
            pd.testing.assert_frame_equal(table, pd.read_csv(path), rtol=1.e-9, atol=1.e-11, check_dtype=False)
        else:
            table.to_csv(path, index=False, float_format="%.16g", lineterminator="\n")
    primary = ("inputs.npz", *(f"{mode}.zip" for mode in MODES), *FILES)
    failures = int((results[0].status == "failure").sum())
    receipt = dict(plan_sha256=PLAN_SHA256, targets=TARGETS, penalty=float(LIMIT), failures=failures,
                   inputs={key: digest(release / key) for key in primary},
                   files={key: digest(output / key) for key in FILES})
    if verify:
        require(receipt == json.loads((output / "receipt.json").read_text()), "Changed numerical receipt")
    else:
        write_json(output / "receipt.json", receipt)
    require(failures == 0, f"Investigate {failures} inapplicable or failed calculations before joint inference")
    print(f"Verified {RUNS} trials and {len(results[1])} paired numerical comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=STUDY / "synthetic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.release, args.output, args.verify)
