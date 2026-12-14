"""Separate spatial quadrature error from Monte Carlo error on the frozen Enco fit.

The released simulation is replayed first. An independent calculation stratifies
by the core radii of the mixture and restores the exact probability of each
stratum. No weight is removed, capped, or learned from a simulated volume.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import t

from src.empirical_isopach.core.earth import earth_cells
from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, basis, transported_mean
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from .enco_tail import archived

QUANTILES = (.025, .5, .975)
LABELS = ("lower", "median", "upper")
REFINED = (28, 192, .625)
BUDGETS = (4096, 16384)  # per scale, per independent replicate
REPLICATES = 8
SEED = 361723
RELEASE_BUDGETS = (256, 1024, 4096, 16384, 65536)  # per population


@dataclass
class Fields:
    """Coefficient vectors and their mixture settings, kept together across grids."""

    design: np.ndarray
    shape: np.ndarray
    beta: np.ndarray
    weights: np.ndarray

    def subset(self, index):
        return Fields(self.design[index], self.shape[index], self.beta[index], self.weights[index])


def empty_fields(n, dimension):
    return Fields(np.zeros((n, 3)), np.zeros(n, dtype=int), np.zeros((n, dimension)), np.zeros(n))


def legacy(regional, count):
    """Replay the original two-population coefficient logic, including its seed."""
    bank = regional.coherent(count, 72821)
    sample = empty_fields(2*count, bank.groups[0][-1].shape[1])
    for pop, rows, design, shape, beta in bank.groups:
        ix = pop*count + rows
        sample.design[ix] = design
        sample.shape[ix] = shape
        sample.beta[ix] = beta
        sample.weights[ix] = .5/count
    np.testing.assert_allclose(sample.weights.sum(), 1.)
    return sample


def stratified(regional, count, replicate, seed=SEED):
    """One independent stratified posterior sample with a Cholesky square root."""
    if count < 1 or replicate < 0:
        raise ValueError("Invalid stratum sample size or replicate")
    scales = sorted({g.design[0] for g in regional.groups})
    sample = empty_fields(len(scales) * count, regional.groups[0].beta.shape[1])
    for h, scale in enumerate(scales):
        groups = [g for g in regional.groups if g.design[0] == scale]
        owner = np.repeat(np.arange(len(groups)), [len(g.index) for g in groups])
        row = np.concatenate([np.arange(len(g.index)) for g in groups])
        ix = np.concatenate([g.index for g in groups])
        # Keep similar transport shapes together; randomize within probability
        # bins, without coupling the four scales or the independent replicates.
        order = np.argsort(np.concatenate([g.shape for g in groups]), kind="stable")
        weights = regional.weights[ix[order]]
        mass = weights.sum()
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, count, replicate, h])))
        u = (np.arange(count) + rng.random(count))/count
        chosen = order[np.searchsorted(np.cumsum(weights)/mass, u).clip(max=len(order)-1)]
        for k, g in enumerate(groups):
            local = np.flatnonzero(owner[chosen] == k)
            if not len(local):
                continue
            rows = row[chosen[local]]
            chol = np.linalg.cholesky(g.covariance)
            out = h*count + local
            sample.design[out] = g.design
            sample.shape[out] = g.shape[rows]
            sample.beta[out] = g.beta[rows] + rng.standard_normal((len(rows), len(chol))) @ chol.T
            sample.weights[out] = mass / count
    np.testing.assert_allclose(sample.weights.sum(), 1.)
    if not np.all(sample.weights > 0):
        raise ArithmeticError("Missing or nonpositive field weight")
    return sample


def quadrature(regional, sample, domain, edges, rule):
    """Return all annuli, using a bounded batch of coefficient-by-node products."""
    order, bearings, phase = rule
    result = np.zeros((len(sample.weights), len(edges)-1))
    settings, owners = np.unique(sample.design, axis=0, return_inverse=True)
    groups = [(design, np.flatnonzero(owners == k)) for k, design in enumerate(settings)]
    surface = 0.
    for j, (xy, area) in enumerate(earth_cells(domain, edges, order, bearings, 8., phase)):
        current = None
        surface += area.sum()
        for design, rows in groups:
            scale = design[0]
            if current != scale:
                kernel = transported_mean(xy, regional.axis, scale, regional.continuation)
                current = scale
            b = basis(xy, regional.axis, *design, regional.covariance, regional.continuation)
            batch = max(1, min(1024, 1_048_576 // len(xy)))
            for start in range(0, len(rows), batch):
                ix = rows[start:start+batch]
                z = sample.beta[ix] @ b.T
                z += kernel[sample.shape[ix]]
                result[ix, j] = np.exp(z, out=z) @ area * 1.e-5
    np.testing.assert_allclose(surface, np.pi * domain.rho_max**2, rtol=5.e-6)
    if not np.isfinite(result).all() or not (result.sum(axis=1) > 0).all():
        raise ArithmeticError("Nonfinite or nonpositive global draw")
    return result


def quantile(volumes, weights, probabilities=QUANTILES):
    """Inverse of the weighted empirical CDF, including its two endpoint limits."""
    values, w = np.asarray(volumes), np.asarray(weights)
    p = np.asarray(probabilities)
    if (values.ndim != 1 or values.shape != w.shape or not len(values)
            or not np.isfinite(values).all() or not np.isfinite(w).all() or not (w > 0).all()
            or not np.all((0 <= p) & (p <= 1))):
        raise ValueError("Expected finite values, positive weights and valid probabilities")
    order = np.argsort(values)
    cdf = np.cumsum(w[order])
    return values[order[np.searchsorted(cdf, p*cdf[-1])]]


def replay(regional, domain, edges, original):
    """Check the old release against regenerated fields and cross the two rules."""
    sample = legacy(regional, original.shape[1])
    coarse, fine = (quadrature(regional, sample, domain, edges, rule).sum(axis=1) for rule in RULES)
    relative = np.abs(coarse/fine - 1.)
    # The old eigendecomposition can select different bases for degenerate
    # eigenspaces across BLAS releases. Check raw draws before attributing IDs.
    matched = np.allclose(fine, original.ravel(), rtol=1.e-7, atol=0.)
    selected = relative >= .005
    subset = sample.subset(selected)
    if not len(subset.weights):
        raise ArithmeticError("No sensitive fields for the crossed-rule investigation")
    rad, ang, ref = [quadrature(regional, subset, domain, edges, r).sum(axis=1)
                     for r in ((20, 72, .5), (12, 144, .25), REFINED)]
    return dict(
        draws=len(fine), matches_archived_draws=bool(matched),
        max_draw_replay_difference=float(np.max(np.abs(fine/original.ravel() - 1.))),
        old_rule_max_difference=float(relative.max()), above_one_percent=int(np.sum(relative >= .01)),
        crossed_fields_at_least_half_percent=int(selected.sum()),
        max_error_against_28x192={
            label: float(np.max(np.abs(value/ref - 1.)))
            for label, value in (("12x72", coarse[selected]), ("20x72", rad),
                                 ("12x144", ang), ("20x144", fine[selected]))
        },
        coarse_quantiles_km3=np.quantile(coarse, QUANTILES).tolist(),
        fine_quantiles_km3=np.quantile(fine, QUANTILES).tolist(),
        archived_quantiles_km3=np.quantile(original, QUANTILES).tolist(),
    )


def resample(regional, domain, edges, count, replicate):
    sample = stratified(regional, count, replicate)
    a = quadrature(regional, sample, domain, edges, RULES[-1]).sum(axis=1)
    b = quadrature(regional, sample, domain, edges, REFINED)
    v = b.sum(axis=1)
    result = dict(per_scale=count, replicate=replicate, draws=len(v),
                  max_relative_difference=np.max(np.abs(a / v - 1.)),
                  above_one_percent=np.sum(np.abs(a / v - 1.) >= .01))
    for label, values in (("original_grid", a), ("refined_grid", v)):
        result.update({f"{label}_{k}_km3": x for k, x in zip(LABELS, quantile(values, sample.weights), strict=True)})
    return result, np.column_stack((sample.weights, sample.design[:, 0], v, b[:, -1]/v))


def chernoff_interval(k, n, penalty):
    """Outward inversion of n KL(k/n || p) <= penalty for Bernoulli counts.

    This Chernoff bound also holds for independent non-identical Bernoulli
    trials, with p the average probability, by concavity of their log mgf.
    """
    if not 0 <= k <= n or n < 1 or not np.isfinite(penalty) or penalty <= 0.:
        raise ValueError("Invalid count or tail penalty")
    observed = k / n

    def endpoint(outside):
        inside = observed
        for _ in range(55):
            mid = (inside + outside)/2.
            if mid in (inside, outside):
                break
            kl = rel_entr(observed, mid) + rel_entr(1.-observed, 1.-mid)
            if n*kl > penalty:
                outside = mid
            else:
                inside = mid
        return outside

    return endpoint(0.), endpoint(1.)


def sampling_ranges(fields, *, error=.05, budgets=len(BUDGETS)):
    """Simultaneous conservative Monte Carlo ranges by stratified CDF inversion.

    Each core contributes independent probability bins with equal weights.
    Bound its CDF at the three *true* quantiles, then use monotonicity. The
    union bound also covers both prespecified draw budgets. No grid, model,
    screening or data uncertainty is included here.
    """
    weights, scales, values = fields[:, :3].T
    if (not 0. < error < 1. or budgets < 1 or not np.isfinite(fields).all()
            or not len(values) or not (weights > 0).all() or not (values > 0).all()):
        raise ValueError("Expected finite positive weighted draws and a valid error budget")
    strata = []
    for scale in np.unique(scales):
        ix = scales == scale
        if not np.all(weights[ix] == weights[ix][0]):
            raise ValueError("Samples within a core stratum must have equal weights")
        strata.append((weights[ix].sum()/weights.sum(), np.sort(values[ix])))
    penalty = np.log(2.*len(strata)*len(QUANTILES)*budgets/error)
    grid = np.sort(values)

    def bounds(x):
        lo = hi = 0.
        for mass, sample in strata:
            k = np.searchsorted(sample, x, side="right")
            lower, upper = chernoff_interval(k, len(sample), penalty)
            lo += mass*lower
            hi += mass*upper
        return lo, hi

    def inverse(p, lower):
        def reached(x):
            lo, hi = bounds(x)
            return hi >= p if lower else lo > p

        if reached(0.):
            return 0.
        if not reached(grid[-1]):
            return None  # no finite upper confidence bound from this budget
        left, right = -1, len(grid)-1
        while right-left > 1:
            mid = (left+right)//2
            if reached(grid[mid]):
                right = mid
            else:
                left = mid
        return float(grid[right])

    return [[inverse(p, True), inverse(p, False)] for p in QUANTILES]


def combined(rows):
    """Pool complete replicates and estimate numerical variation by deleting one at a time."""
    if len(rows) < 3:
        raise ValueError("At least three independent replicates are required")

    def estimate(data):
        return quantile(data[:, 2], data[:, 0])

    all_fields = np.vstack(rows)
    q = estimate(all_fields)
    loo = np.array([estimate(np.vstack(rows[:i] + rows[i+1:])) for i in range(len(rows))])
    se = np.log(loo).std(axis=0, ddof=0) * np.sqrt(len(rows)-1)
    half_width = t.ppf(.975, len(rows)-1) * se
    # Summarize only the upper tail, preserving actual weights at its edge.
    w, scale, v, distal = all_fields.T
    upper = v >= q[-1]
    fraction = w[upper] / w[upper].sum()
    return dict(
        replicates=len(rows), draws=len(v), weighted_quantiles_km3=q.tolist(),
        simultaneous_95pct_mc_ranges_km3=sampling_ranges(all_fields),
        jackknife_log_standard_errors=se.tolist(),
        approximate_mc_ranges_km3=np.column_stack((q*np.exp(-half_width), q*np.exp(half_width))).tolist(),
        upper_tail_core_fractions={str(s): float(fraction[scale[upper] == s].sum()) for s in SCALES},
        upper_tail_median_fraction_beyond_300_km=float(quantile(distal[upper], fraction, [.5])[0]),
    )


def packet_receipt(folder, report, values):
    """Keep original map and draw summaries beside the independent numerical check."""
    integrated = json.loads((folder / "earth-integrals.json").read_text())
    np.testing.assert_allclose(integrated["probabilities"], [.25, .5, .75])
    joint = integrated["joint_volume"]
    np.testing.assert_allclose(joint["probabilities"], QUANTILES)
    np.testing.assert_allclose(joint["quantiles_km3"], np.quantile(values, QUANTILES))
    counts = tuple(s["regional_draws_per_population"] for s in joint["refinement"])
    if counts != RELEASE_BUDGETS[:len(counts)] or values.shape != (2, counts[-1]):
        raise ValueError("Unexpected archived draw refinement or population sizes")
    # The original two independent populations repeat equal-probability bins
    # over the whole mixture. Protect all five budgets to cover adaptive stopping.
    released = np.column_stack((np.ones((values.size, 2)), values.ravel()))
    return dict(mode=report["fit"]["continuation"], input_sha256=report["input_sha256"],
                earth_integrals_sha256=report["artifacts_sha256"]["earth-integrals.json"],
                draws=values.size, draw_checks_passed=report["draw_checks_passed"],
                reported_quantiles_km3=joint["quantiles_km3"],
                simultaneous_95pct_mc_ranges_km3=sampling_ranges(released, budgets=len(RELEASE_BUDGETS)),
                integrated_pointwise_quartiles_km3=integrated["volumes_km3"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--packet", type=Path, help="Alternative Enco fit on the identical observations")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", choices=("legacy", "stratified", "both"), default="both")
    args = parser.parse_args()
    folder = args.root / "eruptions" / "mocho-enco" / "results" / FAMILY
    if args.packet:
        if args.run != "stratified":
            parser.error("Use --run stratified with a candidate packet")
        reference = json.loads((folder / "report.json").read_text())
        folder = args.packet
    regional, domain, edges, report, original = archived(folder)
    if args.packet and (any(reference[k] != report[k] for k in ("input_sha256", "vent_lonlat"))
                        or reference["fit"]["training_rows"] != report["fit"]["training_rows"]):
        raise ValueError("The candidate packet has different Enco observations or a different vent")
    if edges[-2] != 300. or set(g.design[0] for g in regional.groups) != set(SCALES):
        raise ValueError("This replay requires Enco's four-scale posterior and outer annulus")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.run != "stratified":
        result = replay(regional, domain, edges, original)
        result["posterior_sha256"] = report["artifacts_sha256"]["posterior.npz"]
        (args.output / "legacy-replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(result, flush=True)
    if args.run == "legacy":
        return
    details, totals = [], {"packet": packet_receipt(folder, report, original),
                           "posterior_sha256": report["artifacts_sha256"]["posterior.npz"]}
    for count in BUDGETS:
        rows = []
        for replicate in range(REPLICATES):
            info, values = resample(regional, domain, edges, count, replicate)
            details.append(info)
            rows.append(values)
            print(info, flush=True)
        totals[str(count)] = combined(rows)
        pd.DataFrame(details).to_csv(args.output / "replicates.csv", index=False, float_format="%.12g")
        (args.output / "stratified.json").write_text(json.dumps(totals, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
