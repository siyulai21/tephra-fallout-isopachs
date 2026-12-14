"""Quantify stratified simulation uncertainty conditional on each retained model and grid."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy

from .calibration_design import MODES
from .calibration_receipts import check_draws, replay, require
from .calibration_replay import historical_table, inputs
from .calibration_runs import STUDY, digest
from .enco_draws import LABELS, QUANTILES, RELEASE_BUDGETS, chernoff_interval, sampling_ranges

PLAN = STUDY / "monte-carlo/PLAN.md"
PLAN_SHA256 = "5fbe5bc4beab8cc7d8e9c9ce79ac159748e6c3149ddaee346087816080e32c69"
ALPHA = .05


def penalty(thresholds):
    return np.log(2 * len(RELEASE_BUDGETS) * thresholds / ALPHA)


@lru_cache(maxsize=None)
def ranks(n, p, thresholds):
    """Cross-check the CDF inversion using integer counts at a fixed true quantile.

    If the true quantile has at least L but at most U-1 values below it,
    order statistics L and U bracket it. Use 0 and infinity at the edges.
    """
    require(n > 0 and 0. < p < 1. and thresholds > 0, "Invalid sample size, probability or multiplicity")
    k = np.arange(n+1)
    kl = xlogy(k, k / (n*p)) + xlogy(n-k, (n-k) / (n*(1-p)))
    admissible = np.flatnonzero(kl <= penalty(thresholds))
    return int(admissible.min()), int(admissible.max()) + 1


def quantile_limits(draws, cases):
    """Protect three probabilities, all potential stopping budgets and each included case."""
    values = np.sort(draws.ravel())
    n = len(values)
    bank = np.column_stack([np.ones((n, 2)), values])
    ranges = sampling_ranges(bank, error=ALPHA/cases, budgets=len(RELEASE_BUDGETS))
    checked = []
    for p, (low, high) in zip(QUANTILES, ranges, strict=True):
        i, j = ranks(n, p, len(QUANTILES)*cases)
        require(low == (values[i-1] if i else 0.) and high == (values[j-1] if j <= n else None),
                "Independent order-statistic and CDF limits disagree")
        q = np.quantile(values, p)
        factor = max(q / low, high / q) if low and high is not None else np.inf
        checked.append(dict(lower_rank=i, upper_rank=j, lower_km3=low, upper_km3=high, factor=factor))
    return checked


def truth_limits(count, n, thresholds):
    """Test inclusion at a fixed target independently of the reported interpolated quantiles."""
    lo, hi = chernoff_interval(count, n, penalty(thresholds))
    left, _, right = QUANTILES
    if lo >= left and hi <= right:
        status = "inside"
    elif hi < left:
        status = "below"
    elif lo > right:
        status = "above"
    else:
        status = "unresolved"
    return dict(cdf_lower=lo, cdf_upper=hi, status=status)


def joint_limits(record):
    return {f"simultaneous_{k}": v for k, v in record.items()}


def archive_records(root):
    data = json.loads((root / "data/datasets.json").read_text())["datasets"]
    require(len(data) == len({r["slug"] for r in data}) == 29, "Expected the 29-case edition")
    for row in sorted(data, key=lambda r: r["slug"]):
        slug = row["slug"]
        path = root / "eruptions" / slug / "results/wrapped-angular-covariance"
        report = json.loads((path / "report.json").read_text())
        integrals = path / "earth-integrals.json"
        require(digest(integrals) == report["artifacts_sha256"]["earth-integrals.json"]
                and digest(root / "data" / row["file"]) == report["input_sha256"],
                f"Different inputs or drawn volumes at {slug}")
        joint = json.loads(integrals.read_text())["joint_volume"]
        require(report["observation_model"] == "all-site"
                and report["joint_volume_refinement"] == joint["refinement"]
                and report["draw_checks_passed"] == joint["passed"]
                and all(d["maximum_source_refinement_km3"] == 0. for d in joint["refinement"]),
                f"Unexpected draw method or history at {slug}")
        require(tuple(s["regional_draws_per_population"] for s in joint["refinement"])
                == RELEASE_BUDGETS[:len(joint["refinement"])], "Unexpected sequence of draw budgets")
        draws = np.array(joint["final_draws_km3"])
        check_draws(joint, draws)
        q = joint["quantiles_km3"]
        np.testing.assert_allclose([q[0], q[-1]], report["conditional_interval95_km3"], rtol=1e-11, atol=0.)
        ordinary, simultaneous = [quantile_limits(draws, n) for n in (1, len(data))]
        for i, key in enumerate(LABELS):
            yield dict(
                survey=slug, protocol=report["protocol"], mode=report["fit"]["continuation"],
                input_sha256=report["input_sha256"], earth_integrals_sha256=digest(integrals),
                draws=draws.size, draw_checks_passed=joint["passed"], endpoint=key,
                probability=QUANTILES[i], reported_km3=q[i], **ordinary[i], **joint_limits(simultaneous[i]),
            )


def historical_records(release):
    table = historical_table(release)
    require(len(table) == 42, "Expected all 42 target and method combinations")
    for mode in MODES:
        for name, record, raw in replay(release / f"{mode}.zip", inputs(), 0., mode):
            draws = raw["draws"]
            low, _, high = record["joint_volume"]["quantiles_km3"]
            targets = table.loc[(table["mode"] == mode) & (table.survey == name)]
            for row in targets.itertuples():
                total = row.truth_km3
                count = np.count_nonzero(draws <= total)
                require(bool(row.covered) == (low <= total <= high), "Inconsistent historical classification")
                yield dict(
                    survey=name, truth=row.truth, mode=mode, effective=record["mode"],
                    input_sha256=row.observations_sha256, draw_archive_sha256=record["archive_sha256"],
                    truth_km3=total, lower_km3=low, upper_km3=high, covered=row.covered,
                    passed=record["passed"], draws=draws.size, at_or_below=count,
                    independent_at_or_below=np.count_nonzero(draws <= row.independent_truth_km3),
                    estimated_cdf=count/draws.size, **truth_limits(count, draws.size, 1),
                    **joint_limits(truth_limits(count, draws.size, len(table))),
                )


def run(root, release, output, verify):
    require(digest(PLAN) == PLAN_SHA256, "Precision plan changed")
    tables = {"quantiles": pd.DataFrame(archive_records(root)), "truth": pd.DataFrame(historical_records(release))}
    for name, frame in tables.items():
        path = output / f"{name}.csv"
        if verify:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1e-11, atol=1e-13, check_dtype=False)
        else:
            output.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False, float_format="%.15g", lineterminator="\n")
        print(f"{name} {len(frame)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Reference inputs and earth-integrals archives")
    parser.add_argument("--historical", type=Path, default=STUDY / "historical")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.root, args.historical, args.output, args.verify)
