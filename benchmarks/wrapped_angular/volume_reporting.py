"""Gaussian observations with two-sided reporting limits on the open diffuse layouts.

Only the noisy readings determine which limits fire. A row always contributes
one likelihood term per station, including all non-detections.
"""

from itertools import product
from math import log, pi, sqrt

import numpy as np
from scipy.special import log_ndtr, logsumexp

from .calibration_design import CAP, SCATTER, SEEDS, THRESHOLD
from .calibration_identifiability import pair
from .volume_diffuse import rules
from .volume_diffuse_calc import check, volume_pair
from .volume_diffuse_direct import direct
from .volume_diffuse_profiles import REPORTS, Reports
from .volume_proposal import VAR

BATCH = 1024
BATCHES = 64
N = BATCH * BATCHES
ERROR = 1e-7
GRID = np.arange(-120, 121) * 0.02
MODELS = ("oracle", "shared", "independent")
MASKS = {"truncated": 72, "uncensored": 96}
KEYS = tuple(product(MASKS, REPORTS, MODELS))


def geometry(seed):
    check(seed in SEEDS, "Unknown survey")
    first, second, masks, _ = pair(2.0, seed)
    fields = np.stack([first, second])
    check(fields.shape == (2, 96) and np.isfinite(fields).all(), "Invalid fields")
    check(np.array_equal(masks["truncated"], np.arange(96) < 72), "Changed inner survey")
    check((SCATTER, THRESHOLD, CAP, VAR) == (0.4, 0.2, 100.0, 16.0), "Changed noise, prior or thresholds")
    return fields


def draws(seed, batch):
    check(seed in SEEDS and batch in range(BATCHES), "Unknown block")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([241214, 4387, seed, batch])))
    return rng.standard_normal((BATCH, 96))


def choices():
    return {r.model: r for r in rules(volume_pair(2)) if r.shift == "reference" and r.model in MODELS[1:]}


def prior(grid, rule, shape):
    z = grid[:, None] + rule.anchors[shape] - rule.centres
    return logsumexp(-0.5 * z**2 / VAR, axis=1) - log(len(rule.centres) * sqrt(2 * pi * VAR))


def lattice_bound(n, step):
    """Fourier aliasing bound valid at every completion, before truncation."""
    v = 1 / (n / SCATTER**2 + 1 / VAR)
    rate = np.exp(-2 * pi**2 * v / step**2)
    return float(2 * rate / (1 - rate))


def lattice(log_values, stride=1):
    """Return each log integral and a log bound on the omitted lattice tails.

    Full weight at both endpoints. Bound the sum left out relative to the
    *retained* sum, a conservative denominator. The caller supplies the log
    of a positive, log-concave integrand on GRID.
    """
    check(log_values.ndim == 2 and log_values.shape[1] == GRID.size and stride in (1, 2), "Invalid lattice")
    g = log_values[:, ::stride]
    centre = g.max(axis=1)
    check(np.isfinite(centre).all(), "Non-finite mode")
    mass = np.exp(g - centre[:, None]).sum(axis=1)
    tails = np.full_like(centre, -np.inf)
    for i, j in ((0, 1), (-1, -2)):
        log_r = g[:, i] - g[:, j]
        check(np.all(log_r < 0), "Lattice tail does not decrease")
        tails = np.logaddexp(tails, g[:, i] - centre + log_r - np.log(-np.expm1(log_r)))
    gap = float((tails - np.log(mass)).max())
    check(np.isfinite(gap) and gap <= log(1e-10), "Lattice tail too large")
    return centre + np.log(mass * (0.02 * stride)), gap


def indicators(values, limits):
    lo, hi = limits
    check(lo < hi and values.ndim == 2 and np.isfinite(values).all(), "Invalid log observations")
    upper = values < lo
    lower = values > hi
    return upper, ~(upper | lower), lower


def likelihood(y, field, limits, groups):
    """Rows by amplitude nodes. Include normalized point densities."""
    upper, point, lower = groups
    lo, hi = limits
    count = point.sum(axis=1)[:, None]
    delta = np.where(point, y - field, 0.0)
    linear = delta.sum(axis=1)[:, None]
    square = np.sum(delta**2, axis=1)[:, None]
    out = -0.5 * (square + GRID * (count * GRID - 2 * linear)) / SCATTER**2 - count * log(
        sqrt(2 * pi) * SCATTER
    )
    if upper.any():
        out += upper @ log_ndtr(((lo - field[:, None]) - GRID) / SCATTER)
    if lower.any():
        out += lower @ log_ndtr((GRID - (hi - field[:, None])) / SCATTER)
    return out


def analytic(y, field, rule, shape):
    """Full observation law by marginalizing only the sample mean."""
    delta = y - field
    if rule is None:
        return -0.5 * np.sum(delta**2, axis=1) / SCATTER**2
    x = delta.mean(axis=1)[:, None]
    remaining = np.sum((delta - x) ** 2, axis=1) / SCATTER**2
    # Constants here cancel in the between-shape odds.
    var = VAR + SCATTER**2 / delta.shape[1]
    joint = -((x + rule.anchors[shape] - rule.centres) ** 2) / (2 * var)
    return -0.5 * remaining + logsumexp(joint, axis=1)


def compare(a, b, kind):
    error = float(np.max(np.abs(a - b)))
    check(error <= ERROR, f"{kind} discrepancy {error}")
    return error


def reference(y, fields, rule, limits):
    reports = Reports.from_profile(y, limits)
    log_v = volume_pair(2)
    vals = [np.logaddexp(*direct(reports, f, log_v[i], rule, i)) for i, f in enumerate(fields)]
    return vals[1] - vals[0]


def scores(y, fields, report, models, crosscheck=False):
    limits = REPORTS[report]
    groups = indicators(y, limits)
    counts = {label: int(g.sum()) for label, g in zip(("upper", "points", "lower"), groups, strict=True)}
    fine = {}
    coarse = {}
    tail = -np.inf
    for i, field in enumerate(fields):
        ll = likelihood(y, field, limits, groups)
        fine[i, "oracle"] = ll[:, GRID.size // 2].copy()
        for label, rule in models.items():
            log_y = ll + prior(GRID, rule, i)
            fine[i, label], left = lattice(log_y)
            coarse[i, label], right = lattice(log_y, 2)
            tail = max(tail, left, right)
    odds = {label: fine[1, label] - fine[0, label] for label in MODELS}
    check(np.isfinite(list(odds.values())).all(), "Log odds non-finite")
    controls = {
        "log_tail": tail,
        "mesh": max(compare(odds[k], coarse[1, k] - coarse[0, k], "meshes") for k in models),
    }
    if report == "exact":
        controls["analytic"] = max(
            compare(
                odds[k],
                analytic(y, fields[1], models.get(k), 1) - analytic(y, fields[0], models.get(k), 0),
                "analytic",
            )
            for k in MODELS
        )
    if crosscheck:
        controls["direct"] = max(
            compare(odds[k][0], reference(y[0], fields, rule, limits), "direct") for k, rule in models.items()
        )
    return odds, counts, controls


def outcomes(odds, truth):
    """Ordinary classification, certain error and possible error. Ties go to 0."""
    check(np.isfinite(odds).all() and truth in (0, 1), "Bad decision inputs")
    wrong = (odds > 0) != (truth == 1)
    uncertain = np.abs(odds) <= ERROR
    return wrong, wrong & ~uncertain, wrong | uncertain


def surveys(fields, std, truth, models, crosscheck=False):
    """Use one common noise vector per survey for every choice."""
    logs = fields[truth] + SCATTER * std
    decisions = {}
    report_counts = {}
    diagnostics = {}
    for mask, n in MASKS.items():
        for mode in REPORTS:
            odds, counts, checks = scores(logs[:, :n], fields[:, :n], mode, models, crosscheck)
            for key, test in checks.items():
                diagnostics[key] = max(diagnostics.get(key, -np.inf), test)
            report_counts[mask, mode] = counts
            decisions.update({(mask, mode, k): x for k, x in odds.items()})
    check(tuple(decisions) == KEYS, "Condition list changed")
    return decisions, report_counts, diagnostics
