"""Check optimized ratios without sorting, keeping every excluded label separate."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .enco_convex import TOL
from .enco_convex_study import EXACT, HISTORY, controls, load, signature


def residual(low, high, value, proposal):
    """Signed log discrepancy at the extremizer of sum w_i(u_i−q) for proposed q.

    The interval endpoints, component values and candidate are all supplied as
    natural logarithms. At q = 0 the exact answer must vanish on every label
    of possible positive mass. When every lower mass is zero, concentrate on
    a single highest-valued label with positive possible mass.
    """
    low, high, value = (np.asarray(x, dtype=float) for x in (low, high, value))
    if (low.shape != high.shape or value.shape != high.shape or low.ndim != 1
            or (low > high).any() or not np.isfinite(high).any()
            or any(np.isnan(x).any() or np.isposinf(x).any() for x in (low, high, value))
            or np.isnan(proposal) or proposal > TOL or (value > TOL).any()):
        raise ValueError("Invalid probability or mass interval")
    possible = np.isfinite(high)
    if not np.isfinite(value[possible]).any():
        return 0. if np.isneginf(proposal) else -np.inf
    if np.isneginf(proposal):
        return np.inf
    if not np.isfinite(low).any():
        return value[possible].max()-proposal
    weights = np.where(value >= proposal, high, low)
    weights -= weights.max()
    return logsumexp(weights+value)-logsumexp(weights)-proposal


def verify(folder, slug):
    """Check the four nested label sets against the local unsummarized arrays."""
    path = folder/"parts"/(slug+".npz")
    with np.load(path, allow_pickle=False) as stored:
        membership, levels = stored["membership"], stored["levels"]
    evidence, _, values, _ = load(path, signature(slug), membership, levels)
    _, counts = controls(slug)
    table = pd.read_csv(folder/"bounds.csv")
    table = table[table.slug == slug]
    if (membership.shape != (256, 882) or evidence.shape != (*membership.shape, 4)
            or not np.isin(membership, np.arange(4)).all() or len(levels) != 4 or len(values) != 18
            or len(table) != 288 or set(table.population) != set(EXACT) or set(table.method) != set(values)):
        raise ValueError("Incomplete or mismatched label-level archive")
    kept = membership >= 2
    errors = []
    for method, limits in values.items():
        for j, threshold in enumerate(levels):
            # Use all unit-valued omitted labels as individual mass intervals.
            log_value = np.zeros(membership.shape)
            log_value[kept] = limits[:, j]
            part = table[(table.method == method)
                         & np.isclose(table.threshold_km3, threshold, rtol=1.e-12, atol=0.)]
            for i, law in enumerate(EXACT):
                active = membership >= i
                if active.sum() != counts.loc[law, "components"]:
                    raise ArithmeticError("Prior membership count changed")
                proposal = part.loc[part.population == law, "log_robust"].item()
                gap = residual(evidence[..., 1][active], evidence[..., 2][active], log_value[active], proposal)
                if not np.isfinite(gap) or abs(gap) > TOL:
                    raise ArithmeticError(f"Ratio check failed at {slug}, {law}, {threshold}, {method}, {gap}")
                errors.append((abs(gap), law, threshold, method))
    gap, law, threshold, method = max(errors)
    digest, packet, *_ = HISTORY[slug]
    return dict(slug=slug, input_sha256=digest, posterior_sha256=packet,
                comparisons=len(errors), max_abs_log_residual=gap,
                population=law, threshold_km3=threshold, method=method)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    args = cli.parse_args()
    table = pd.DataFrame(verify(args.input, slug) for slug in HISTORY)
    table.to_csv(args.input/"ratio-checks.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
