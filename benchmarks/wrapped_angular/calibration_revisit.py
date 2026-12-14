"""Compare adaptive repeat readings with extending a survey to the two missing rings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.geometry import NOISES, local_kernel
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES
from .calibration_design import METRIC, SCATTER, SEEDS, THRESHOLD, layout
from .calibration_identifiability import FACTORS, pair, sources
from .calibration_indicators import binary
from .calibration_receipts import require
from .calibration_replicates import allocation, full_information, gaussian_tv
from .calibration_runs import STUDY, digest, write_json

PLAN = STUDY / "identifiability/REPEAT.md"
PLAN_SHA256 = "d63e6e72b7de118c7893e20352311f9ed0a38acfc87eb5be8f3003c46e680303"
PARENT = STUDY / "identifiability/distances.csv"
DISTANCES_SHA256 = "288feebe9dbb47e441cc1f56982e93743ed59ca5b6ad2b28f22d6b4922f07c29"
DISPERSIONS = (.30, .40, .55, .90, 1.40)
EIGHTH = (.20, .10, .40)
PAD = 1.e-8
FILES = ("allocations.csv", "positions.csv", "thresholds.csv", "summary.csv")
FAILURES = (AssertionError, ValueError, ArithmeticError, np.linalg.LinAlgError)


def fixed():
    sources()
    require(digest(PLAN) == PLAN_SHA256 and digest(PARENT) == DISTANCES_SHA256, "Changed study or control")
    settings = [(fraction, scale) for fraction, scale, _ in ARCHIVES]
    require(settings == [(0., 1.), (.5, 3.), (.5, 30.), (.5, 300.)]
            and tuple(sorted((*NOISES, SCATTER))) == DISPERSIONS, "Different candidate grid")
    return pd.read_csv(PARENT).set_index(["factor", "layout", "arm"])


def designs(factor, seed, fraction, length):
    mu, nu, masks, _ = pair(factor, seed)
    _, xy, _, _, _ = layout(seed)
    require(np.array_equal(masks["truncated"], np.arange(len(mu)) < 72)
            and len(xy) == 96, "Different ring order")
    kernel = local_kernel(xy*METRIC, xy*METRIC, length) if fraction else np.eye(len(xy))
    np.testing.assert_allclose(kernel, kernel.T, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(np.diag(kernel), 1., atol=1.e-13, rtol=0.)
    difference = nu-mu
    full = full_information(difference, fraction*kernel, 1.-fraction, [])
    summary, ledger = allocation(difference[:72], kernel[:72, :72], fraction, 24)
    require(full >= summary["base_q"]*(1.-1.e-10), "Full information smaller than its subset")
    correlation = fraction*kernel[72:, 72:]+(1.-fraction)*np.eye(24)
    require(np.linalg.cholesky(correlation).shape == (24, 24), "Invalid extension covariance")
    return dict(**summary, full_q=full), ledger, (mu[72:], nu[72:], correlation)


def distances(summary, sd):
    before, full, all_at_one, repeat = [gaussian_tv(summary[key], sd) for key in
                                        ("base_q", "full_q", "single_q", "upper_q")]
    return dict(before_tv=before, full_tv=full, single_upper=min(1., all_at_one+PAD),
                repeat_upper=min(1., repeat+PAD))


def compare(case, summary, outer, control):
    """All distances on the two sides concern the same two fields and error assumptions."""
    mu, nu, correlation = outer
    sd = case["scatter"]
    positions = case["layout"]
    eighth = case["eighth_cm"]
    cutoff = np.log(np.repeat([THRESHOLD, eighth], 12))
    detail = []
    for name, rule in (("visibility", cutoff), ("midpoint", np.maximum(cutoff, .5*(mu+nu)))):
        detail.append(dict(**case, rule=name, **binary(mu, nu, rule, sd, correlation)))
    best = max(detail, key=lambda row: row["lower"])
    upper = distances(summary, sd)
    require(best["lower"] <= upper["full_tv"]+PAD, "Binary information exceeds uncensored distance")
    if not case["shared_fraction"] and sd == SCATTER:
        original = [control.loc[(case["factor"], positions, arm), :] for arm in ("truncated", "inspected")]
        np.testing.assert_allclose([upper["before_tv"], upper["full_tv"]],
                                   [v.gaussian_tv for v in original], atol=1.e-10, rtol=0.)
        if eighth == THRESHOLD:
            require(best["lower"] <= original[1].refined_ceiling+PAD, "Exceeds parent distance ceiling")
    bound = max(0., best["lower"]-PAD)
    gap = bound-upper["repeat_upper"]
    result = dict(
        **case, **upper, extension_lower=bound, best_rule=best["rule"], best_statistic=best["best"],
        single_separated=bound > upper["single_upper"], separation_gap=gap,
        decision="separated" if gap > 0. else "unresolved", optimizer_success=summary["optimizer_success"],
    )
    return result, detail


def study():
    control = fixed()
    allocations, sites, indicators, outcomes = [], [], [], []
    for factor in FACTORS:
        for seed in SEEDS:
            print(f"Repeat comparison, layout {seed}, scale ratio {factor}", flush=True)
            for fraction, length, _ in ARCHIVES:
                case = dict(factor=factor, layout=seed, shared_fraction=fraction, length_km=length if fraction else 0.)
                error = None
                try:
                    result, ledger, outer = designs(factor, seed, fraction, length)
                    allocations.append(dict(**case, **result))
                    for i in range(72):
                        sites.append(dict(**case, row=i+1, all_here_q=ledger["single"][i],
                                          greedy_extra=ledger["greedy"][i], relaxed_extra=ledger["continuous"][i]))
                except FAILURES as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    allocations.append(dict(**case, error=error))
                for sd in DISPERSIONS:
                    for eighth in EIGHTH:
                        setting = dict(**case, scatter=sd, eighth_cm=eighth)
                        try:
                            if error:
                                raise ValueError(error)
                            row, details = compare(setting, result, outer, control)
                            indicators.extend(details)
                            outcomes.append(row)
                        except FAILURES as exc:
                            outcomes.append(dict(**setting, error=str(exc), decision="failure"))
    return [pd.DataFrame(group) for group in (allocations, sites, indicators, outcomes)]


def run(output, verify):
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
    tables = study()
    for key, table in zip(FILES, tables, strict=True):
        path = output / key
        if verify:
            pd.testing.assert_frame_equal(table, pd.read_csv(path), rtol=1.e-9, atol=1.e-10, check_dtype=False)
        else:
            table.to_csv(path, index=False, float_format="%.16g", lineterminator="\n")
    valid = bool((tables[-1].decision != "failure").all())
    receipt = dict(plan_sha256=PLAN_SHA256, control_sha256=DISTANCES_SHA256, valid=valid,
                   files={key: digest(output / key) for key in FILES})
    if verify:
        require(receipt == json.loads((output / "receipt.json").read_text()), "Different experiment receipt")
    else:
        write_json(output / "receipt.json", receipt)
    require(valid and [len(t) for t in tables] == [36, 2592, 1080, 540], "Unresolved numerical or design failure")
    print(f"Verified {len(tables[-1])} cases against all repeat allocations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.output, args.verify)
