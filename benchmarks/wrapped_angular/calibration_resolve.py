"""Sharpen ten inconclusive two-point design comparisons with a monotone binary event."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from src.empirical_isopach.models.wrapped_angular.geometry import local_kernel
from .calibration_design import METRIC, THRESHOLD, layout
from .calibration_identifiability import ROUNDING, STEPS, pair
from .calibration_overlap_bounds import (
    MASS_TOL, PAD, affinity, bracket, combine, direct_affinity, normal_interval, single,
)
from .calibration_receipts import require
from .calibration_revisit import FAILURES, fixed
from .calibration_runs import STUDY, digest, write_json
from .enco_draws import chernoff_interval

PLAN = STUDY / "identifiability/RESOLVE.md"
PLAN_SHA256 = "e380a65444a3a983a7a6345dcdb0478fd1dc548176a01eaaa1d065f051f3997c"
PARENT = STUDY / "identifiability/replicates/summary.csv"
PARENT_SHA256 = "cdee3af7d7df9c84a4b29a9f081029a96e4b8ae204d04d1ba1fe71f3f3d654d2"
SEED, N, BLOCK = 316313, 131072, 2048
PENALTY = np.log(10/.05)
FILES = ("decisions.csv", "blocks.csv", "brackets.csv")


def unresolved():
    fixed()
    require(digest(PLAN) == PLAN_SHA256 and digest(PARENT) == PARENT_SHA256, "Changed supplement or scenarios")
    keys = ["factor", "layout", "length_km", "scatter"]
    table = pd.read_csv(PARENT)
    rows = table.loc[table.decision == "unresolved"].sort_values(keys)
    require(len(rows) == 10 and rows.eighth_cm.eq(.4).all() and rows.shared_fraction.eq(0.).sum() == 6
            and not rows.duplicated(keys).any(), "Different unresolved cases")
    return rows


def scores(noisy, mean, shift, threshold, atom):
    """Each exact log reading is rounded before deciding whether to emit a flag."""
    rounded = noisy.round(10)
    return np.where(rounded < threshold, atom, shift*(rounded-mean))


def simulate(case, mu, nu, sd, threshold, correlation):
    """Shared errors give nested decisions and a Bernoulli difference under the two laws."""
    factor = np.linalg.cholesky(correlation)
    mid, shift = .5*(mu+nu), (nu-mu)/(sd*sd)
    atom = log_ndtr((threshold-nu)/sd)-log_ndtr((threshold-mu)/sd)
    for block in range(N//BLOCK):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, case, block])))
        noise = (rng.standard_normal((BLOCK, len(mu))) @ factor.T)*sd
        s0 = scores(mu+noise, mid, shift, threshold, atom)
        s1 = scores(nu+noise, mid, shift, threshold, atom)
        d0, d1 = s0.sum(axis=1) >= 0., s1.sum(axis=1) >= 0.
        yield dict(case=case, block=block, n=BLOCK, both0=int((~d0 & ~d1).sum()),
                   changes=int((~d0 & d1).sum()), both1=int((d0 & d1).sum()), reversed=int((d0 & ~d1).sum()),
                   minimum_score_change=float(np.min(s1-s0)))


def event_limit(blocks):
    require(len(blocks) == N//BLOCK and [r["block"] for r in blocks] == list(range(N//BLOCK)),
            "Missing paired simulation blocks")
    for row in blocks:
        counts = [row[key] for key in ("both0", "changes", "both1", "reversed")]
        require(min(counts) >= 0 and sum(counts) == row["n"] == BLOCK
                and row["reversed"] == 0 and row["minimum_score_change"] >= 0., "Decision nesting failed")
    changes = sum(r["changes"] for r in blocks)
    lower = chernoff_interval(changes, N, PENALTY)[0]
    return dict(changes=changes, paired_rate=changes/N, paired_lower=max(0., lower-PAD))


def best_repeat(mu, nu, sd, threshold):
    """Use only the known hypothesis pair to pick a feasible repeat location."""
    middle = np.maximum(threshold, .5*(mu+nu))
    a, b = (middle-mu)/sd, (middle-nu)/sd
    distances = normal_interval(np.minimum(a, b), np.maximum(a, b))
    return int(np.argmax(distances))


def grid_controls(mu, nu, sd, threshold):
    exact, independent = [], []
    for x, y, a in zip(mu, nu, threshold, strict=True):
        exact.append(affinity(x, y, sd, a, np.inf))
        independent.append(direct_affinity(x, y, sd, a, np.inf))
    difference = np.max(np.abs(np.subtract(exact, independent)))
    require(difference < MASS_TOL, "Disagreement with direct affinity calculation")
    value = min(1., np.prod(exact))
    gaussian = 2.*np.exp(log_ndtr(np.linalg.norm(nu-mu)/(2.*sd)))-1.
    return dict(max_affinity_error=difference, analytic_lower=1.-value,
                analytic_upper=min(gaussian, np.sqrt((1.-value)*(1.+value))))


def independent_bounds(case, design, mu, nu, sd, threshold):
    checks = grid_controls(mu, nu, sd, threshold)
    scans = []
    for step in STEPS:
        blocks = [single(x, y, sd, a, np.inf, step) for x, y, a in zip(mu, nu, threshold, strict=True)]
        values = bracket(combine(blocks), len(mu), step)
        require(values["tv_low"] <= checks["analytic_upper"]+PAD
                and values["tv_high"] >= checks["analytic_lower"]-PAD, "Incompatible analytic bounds")
        scans.append(dict(case=case, design=design, **values, **checks))
    require(max(r["tv_low"] for r in scans) <= min(r["tv_high"] for r in scans)+PAD,
            "Inconsistent likelihood-ratio grids")
    radius = ROUNDING*np.sum(np.abs(nu-mu))/(sd*sd)
    crossings = 4.*len(mu)*ROUNDING/(sd*np.sqrt(2.*np.pi))
    for row in scans:
        row.update(score_radius=radius, threshold_penalty=crossings,
                   rounded_lower=max(0., row["tv_low"]-np.expm1(radius)-crossings-PAD),
                   rounded_upper=min(1., row["tv_high"]+crossings+PAD))
    return scans


def compare(case, trial, blocks, grids):
    mu, nu, masks, _ = pair(trial.factor, trial.layout)
    sd = trial.scatter
    limit = np.r_[np.full(84, np.log(THRESHOLD)), np.full(12, np.log(trial.eighth_cm))]
    correlation = np.eye(len(mu))
    if trial.shared_fraction:
        xy = layout(trial.layout)[1]*METRIC
        k = local_kernel(xy, xy, trial.length_km)
        correlation = trial.shared_fraction*k+(1.-trial.shared_fraction)*correlation
    draw = list(simulate(case, mu, nu, sd, limit, correlation))
    blocks.extend(draw)
    result = event_limit(draw)
    extension_lower = max(trial.extension_lower, result["paired_lower"])
    extension_upper = min(1., trial.full_tv+PAD)
    repeat_lower = 0.
    if not trial.shared_fraction:
        initial = np.flatnonzero(masks["truncated"])
        chosen = initial[best_repeat(mu[initial], nu[initial], sd, limit[initial])]
        result.update(repeat_row=chosen+1)
        for name, ix in (("extension", np.arange(96)), ("repeat", np.r_[initial, np.full(24, chosen)])):
            rows = independent_bounds(case, name, mu[ix], nu[ix], sd, limit[ix])
            grids.extend(rows)
            last = rows[-1]
            if name == "extension":
                extension_lower = max(extension_lower, last["rounded_lower"])
                extension_upper = min(extension_upper, last["rounded_upper"])
            else:
                repeat_lower = last["rounded_lower"]
                result.update(fixed_repeat_upper=last["rounded_upper"])
    require(0. <= extension_lower <= extension_upper <= 1. and 0. <= repeat_lower <= trial.repeat_upper <= 1.,
            "Incompatible bounds for a survey")
    outcome = "unresolved"
    if extension_lower > trial.repeat_upper:
        outcome = "extension"
    elif repeat_lower > extension_upper:
        outcome = "repeat"
    return dict(**result, extension_lower=extension_lower, extension_upper=extension_upper,
                repeat_lower=repeat_lower, decision=outcome)


def study():
    scenarios = unresolved()
    decisions, blocks, grids = [], [], []
    for case, row in enumerate(scenarios.itertuples()):
        print(f"Paired comparison {case+1} of {len(scenarios)}", flush=True)
        try:
            outcome = compare(case, row, blocks, grids)
        except FAILURES as exc:
            outcome = dict(decision="failure", error=f"{type(exc).__name__}: {exc}")
        decisions.append(dict(case=case, factor=row.factor, layout=row.layout, length_km=row.length_km,
                              scatter=row.scatter, previous_lower=row.extension_lower, repeat_upper=row.repeat_upper,
                              **outcome))
    return [pd.DataFrame(rows) for rows in (decisions, blocks, grids)]


def run(output, verify):
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
    tables = study()
    for key, table in zip(FILES, tables, strict=True):
        path = output / key
        if verify:
            pd.testing.assert_frame_equal(table, pd.read_csv(path), rtol=1.e-10, atol=1.e-12, check_dtype=False)
        else:
            table.to_csv(path, index=False, float_format="%.16g", lineterminator="\n")
    valid = bool((tables[0].decision != "failure").all())
    receipt = dict(plan_sha256=PLAN_SHA256, control_sha256=PARENT_SHA256, seed=SEED, draws=N, block=BLOCK,
                   valid=valid, files={key: digest(output / key) for key in FILES})
    if verify:
        require(receipt == json.loads((output / "receipt.json").read_text()), "Different supplement receipt")
    else:
        write_json(output / "receipt.json", receipt)
    require(valid and [len(t) for t in tables] == [10, 640, 24], "Investigate the saved numerical failures")
    print(f"Verified {len(tables[0])*N} paired comparisons and {len(tables[2])} grid brackets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.output, args.verify)
