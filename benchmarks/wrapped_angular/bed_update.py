"""Sensitivity of a retained wrapped regional mixture to one additional bed report.

Only the joint law implied by a training-only Posterior is updated. Local
preservation errors can correlate between reports. The output draws describe
the primary field, without a new preservation error at every map node.
"""

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import erf, erfcx, logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.likelihood import observation_log_event
from src.empirical_isopach.models.wrapped_angular.conditioning import bounded_normal
from src.empirical_isopach.models.wrapped_angular.field import RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import basis, local_kernel, transported_mean

from .enco_draws import empty_fields
from .mixture_tails import log_tails


# The WGS84 authalic radius is independent of the vent latitude.
_RHO_MAX = EarthDomain.wgs84(0.0).rho_max


def _coordinates(xy, axis):
    if np.iscomplexobj(xy):
        raise ValueError("Expected real map coordinates")
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected a finite n by 2 array of map coordinates")
    radius = np.hypot(xy[:, 0] / axis, xy[:, 1] * axis)
    if (radius > _RHO_MAX * (1 + 1e-13)).any():
        raise ValueError("Projected coordinates outside Earth")
    return xy


@dataclass(frozen=True)
class BedUpdate:
    """Conditional primary field with weights in the order of the supplied posterior.

    A score is a log probability for a bound or interval and a log density
    in log cm for a point. Keep the original posterior fixed while using it.
    """

    log_score: float
    log_weights: np.ndarray
    _field: RegionalField
    _blocks: tuple
    _z: np.ndarray
    _limits: tuple | None

    @property
    def weights(self):
        """Ordinary probabilities for Gaussian mixture routines."""
        with np.errstate(under="ignore"):
            w = np.exp(self.log_weights)
        if (w <= 0).any():
            raise ArithmeticError("Unresolved component weight. Use log_weights and log_expected_cm.")
        return w

    def log_expected_cm(self, xy):
        """Log of the arithmetic mean of the updated primary thickness in cm.

        Supply a block of map coordinates in the fitted projection. For an
        expected volume use logsumexp with log cell areas and unit conversion.
        No preservation draw is added to the field.
        """
        r = self._field
        xy = _coordinates(xy, r.axis)
        means, designs = {}, {}
        total = np.full(len(xy), -np.inf)
        with np.errstate(under="ignore"):
            for g, gain in self._blocks:
                scale = g.design[0]
                if scale not in means:
                    means[scale] = transported_mean(xy, r.axis, scale, r.continuation)
                if g.design not in designs:
                    designs[g.design] = basis(xy, r.axis, *g.design, r.covariance, r.continuation)
                b = designs[g.design]
                # Before seeing the report the log field is mu + c Z + eta.
                # g.covariance already excludes the Z term.
                mu = means[scale][g.shape] + g.beta @ b.T
                variance = np.sum((b @ g.covariance) * b, axis=1)
                c = b @ gain
                if self._limits is None:
                    shift = self._z[g.index, None] * c
                else:
                    lo, hi = (v[g.index, None] for v in self._limits)
                    shift = _truncated_tilt(lo, hi, c)
                terms = (mu + 0.5 * variance + shift) + self.log_weights[g.index, None]
                total = np.logaddexp(total, logsumexp(terms, axis=0))
        if not np.isfinite(total).all():
            raise ArithmeticError("Unresolved log mean thickness")
        return total

    def point_field(self):
        """Gaussian mixture after adding an exact reading with its observation noise."""
        if self._limits is not None:
            raise ValueError("Use draw for a truncated observation")
        groups = [replace(g, beta=g.beta + self._z[g.index, None] * gain) for g, gain in self._blocks]
        r = self._field
        return RegionalField(r.axis, self.weights, groups, r.covariance, r.continuation)

    def draw(self, count, seed):
        """One equal-weight stratified sample for enco_draws.quadrature."""
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("Expected a positive draw count")
        rng = np.random.default_rng(seed)
        # The log CDF need not materialize every probability. A draw still
        # cannot resolve components below the spacing of the random variates.
        with np.errstate(under="ignore"):
            cdf = np.logaddexp.accumulate(self.log_weights)
        cdf -= cdf[-1]
        u = (np.arange(count) + rng.random(count)) / count
        while u[0] == 0.0:
            u[0] = rng.random() / count
        log_u = np.log(np.minimum(u, np.nextafter(1.0, 0.0)))
        chosen = np.searchsorted(cdf, log_u, side="right")
        if self._limits is None:
            z = self._z[chosen]
        else:
            a, b = (x[chosen] for x in self._limits)
            v = rng.random(count)
            while (v == 0).any():
                v[v == 0] = rng.random(np.count_nonzero(v == 0))
            z = bounded_normal(a, b, v)
            if not np.isfinite(z).all() or (z < a).any() or (z > b).any():
                raise ArithmeticError("Truncated normal draw outside the report")
        sample = empty_fields(count, self._blocks[0][0].beta.shape[1])
        # Index independent innovations by stratum. Changing one component
        # selection must not reassign the innovations of unrelated draws.
        rng.standard_normal(out=sample.beta)
        for g, gain in self._blocks:
            rows = np.flatnonzero(np.isin(chosen, g.index))
            if not len(rows):
                continue
            i = np.searchsorted(g.index, chosen[rows])
            noise = sample.beta[rows]
            sample.design[rows] = g.design
            sample.shape[rows] = g.shape[i]
            sample.beta[rows] = g.beta[i] + z[rows, None] * gain + noise @ np.linalg.cholesky(g.covariance).T
            sample.weights[rows] = 1.0 / count
        if not np.isfinite(sample.beta).all() or (sample.weights == 0).any():
            raise ArithmeticError("Invalid conditional sample")
        return sample


def _window(lo, hi, c):
    """Mode and log integral of exp(c*z - z²/2) relative to its peak.

    The common factor sqrt(pi/2) cancels from the two windows. All rows
    represent the same kind of event (upper, lower or finite interval).
    """
    root = math.sqrt(2)
    mode = np.clip(c, lo, hi)
    inside = (lo < c) & (c < hi)
    # Inside the event the mode splits the integral into two ordinary halves.
    halves = erf((mode - lo) / root) + erf((hi - mode) / root)
    d = abs(mode - c)
    end = erfcx(d / root)
    if np.isfinite(lo[0, 0]) and np.isfinite(hi[0, 0]):
        # Starting d from the unrestricted mode, integrate
        # exp(-d*t - t²/2) from zero to w. Keep the original width.
        w = hi - lo
        other = np.exp(-w * (d + w / 2)) * erfcx((d + w) / root)
        # Second-order midpoint expansion when the difference loses digits.
        small = w * (1 + d) < 1e-3
        h = np.where(small, w, 0.0)
        x = h * (d + h / 2)
        narrow = math.sqrt(2 / math.pi) * h * np.exp(-h * (d + h / 4) / 2)
        narrow *= 1 + (x**2 - h**2) / 24
        end = np.where(small, narrow, end - other)
    return mode, np.log(np.where(inside, halves, end))


def _truncated_tilt(lo, hi, c):
    """Log E[exp(c Z) | lo < Z < hi] for one report and a block of cells."""
    a, base = _window(lo, hi, 0.0)
    b, tilted = _window(lo, hi, c)
    # Cancel large common log densities before evaluating the difference.
    peak = c * b - 0.5 * (b - a) * (b + a)
    return peak + (tilted - base)


def _condition_blocks(post, field, xy, sd):
    # Given a completed training vector, beta and the new noisy bed are
    # jointly Gaussian. Regress beta on the standardized new observation.
    metric = np.array([1 / post.axis, post.axis])
    for (key, state), g in zip(post.geometry.items(), field.groups, strict=True):
        indices, _, chol, *_ = state
        if not np.array_equal(indices, g.index) or not np.all(np.diff(g.index) > 0):
            raise ValueError("Inconsistent regional component order")
        group = post.groups[key]
        b = basis(xy, post.axis, *g.design, post.covariance, post.continuation)[0]
        if group.fraction:
            local = local_kernel(post.data.xy * metric, xy * metric, group.length)[:, 0]
            h = group.basis @ b + group.fraction * group.noise**2 * local
            # The training site's residual can help predict the queried bed.
            cross = b - group.basis.T @ cho_solve((chol, True), h)
        else:
            cross = g.covariance @ b
        scale = sd[g.index[0]]
        if not np.all(sd[g.index] == scale):
            raise ArithmeticError("Inconsistent variances within a covariance group")
        gain = cross / scale
        covariance = g.covariance - np.outer(gain, gain)
        yield replace(g, covariance=covariance), gain


def condition_on_bed(posterior, report):
    """Apply one omitted Observations row to a fixed training-only regional Posterior.

    Reuse the same survey coordinates and units, checking provenance and
    split membership separately. Match the given likelihood flags: a
    reported minimum fitted as a point remains a point. Supply the result
    of report.reported_bounds() for a lower-limit sensitivity instead.
    """
    if len(report.xy) != 1 or np.isin(report.row_ids, posterior.data.row_ids).any():
        raise ValueError("Expected one row outside the training set")
    _coordinates(posterior.data.xy, posterior.axis)
    _coordinates(report.xy, posterior.axis)
    # A local kernel can decay below the binary64 range at valid distances.
    with np.errstate(under="ignore"):
        bed = posterior.distribution(report.xy, noise=True, log_sd=report.log_sd)
    if not np.isfinite(bed.weights).all() or (bed.weights <= 0).any():
        raise ValueError("Expected positive finite mixture weights")
    if not np.isfinite(bed.variances).all() or (bed.variances <= 0).any():
        raise ArithmeticError("Invalid predictive variance")
    sd = np.sqrt(bed.variances)
    z = (report.log_value - bed.means) / sd
    if not np.isfinite(z).all():
        raise ArithmeticError("Nonfinite standardized threshold")
    limits = None
    if report.censored[0]:
        low = z if report.lower_censored[0] else np.full_like(z, -np.inf)
        high = z if not report.lower_censored[0] else np.full_like(z, np.inf)
        if report.interval[0]:
            high = (report.interval_log_upper - bed.means) / sd
            if not np.isfinite(high).all() or (high <= low).any():
                raise ArithmeticError("Unresolved interval")
        limits = (low[:, 0], high[:, 0])
    with np.errstate(under="ignore"):
        likelihood = observation_log_event(report, bed.means, sd)[:, 0]
        if not np.isfinite(likelihood).all():
            raise ArithmeticError("Nonfinite component score")
        log_prior = np.log(bed.weights)
        # Shift before adding log weights, preserving relative weights even
        # when all groups assign the same very small event probability.
        peak = likelihood.max()
        terms = (likelihood - peak) + log_prior
        total = logsumexp(terms)
        log_weights = terms - total
        check = logsumexp(log_weights)
        score = peak + (total - logsumexp(log_prior))
        if limits is not None and report.interval[0]:
            # Even a CDF difference can saturate at one. Use the ignored
            # tails if their combined mass is the smaller probability.
            outside = np.logaddexp(log_tails(bed.weights, low)[0], log_tails(bed.weights, high)[1]).item()
            if outside < -math.log(2):
                score = np.log1p(-np.exp(outside))
        elif limits is not None:
            score = log_tails(bed.weights, z)[int(report.lower_censored[0])].item()
    if not np.isfinite(score) or not np.isfinite(log_weights).all() or abs(check) > 1e-12:
        raise ArithmeticError("Unresolved report score or component weight")
    field = RegionalField.from_fit(posterior)
    with np.errstate(under="ignore"):
        blocks = tuple(_condition_blocks(posterior, field, report.xy, sd[:, 0]))
    return BedUpdate(float(score), log_weights, field, blocks, z[:, 0], limits)
