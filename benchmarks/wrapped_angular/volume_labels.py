"""Exact discrete label probabilities for the independent-volume development cases."""

from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation,
    LOCAL_DIRECTION,
    NORMALIZED_TRANSPORT,
    TAPERED_ADVECTION,
    NOISES,
    SCALES,
    SHAPES,
    basis,
    local_kernel,
    transported_mean,
    log_planar_amplification,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES, screen
from .volume_proposal import Contrast
from .volume_precision import discrepancy, resolve

CONFIGS = tuple(product(SCALES, GEOMETRIES, NOISES, ARCHIVES))
N_SHAPE = 3 * len(SHAPES)
N_LABEL = len(CONFIGS) * N_SHAPE
LENGTH, ECCENTRICITY, ANGLE = np.tile(np.asarray(SHAPES).T, 3)
MODES = (LOCAL_DIRECTION, TAPERED_ADVECTION)


def shift(scale):
    return log_planar_amplification(scale, LENGTH, ECCENTRICITY)


def attributes(ids):
    """Disaggregate the production label order into interpretable physical groups."""
    g, i = np.divmod(ids, N_SHAPE)
    tab = np.array([(s, a, p, n, f, l) for s, (a, p), n, (f, l, _) in CONFIGS])
    scale, amplitude, power, noise, fraction, distance = tab[g].T
    reach = LENGTH[i]
    e = ECCENTRICITY[i]
    return dict(
        scale=scale,
        amplitude=amplitude,
        power=power,
        noise=noise,
        fraction=fraction,
        length=distance,
        reach=reach,
        e=e,
        angle=ANGLE[i],
        branch=i // len(SHAPES),
        extreme=(scale == 192.0) & (reach == 30.0) & (e == 0.98),
    )


def normalized_mass(logw):
    norm = logsumexp(logw)
    if not np.isfinite(norm):
        raise ValueError("No finite evidence")
    return logw - norm


def mass_stats(logw):
    prob = normalized_mass(logw)
    return dict(
        log_evidence=float(logsumexp(logw)),
        max_probability=float(np.exp(prob.max())),
        effective_labels=float(np.exp(-logsumexp(2 * prob))),
    )


def inversion(logw):
    """Preserve label order and diagnose mass lost to finite-precision CDF steps."""
    logp = normalized_mass(logw)
    p = np.exp(logp.astype(np.longdouble))
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    flat = np.diff(cdf, prepend=np.longdouble(0.0)) == 0.0
    lost = flat & np.isfinite(logp)
    return cdf, dict(
        positive=int(np.isfinite(logw).sum()),
        lost_count=int(lost.sum()),
        lost_log_probability=float(logsumexp(logp[lost])) if lost.any() else None,
        mantissa_bits=int(np.finfo(np.longdouble).nmant),
    )


@dataclass
class Geometry:
    data: object
    latitude: float
    mode: str

    def __post_init__(self):
        self.data = self.data.canonical()
        if self.data.censored.any() or self.mode not in MODES:
            raise ValueError("Only point likelihoods and the two distinct shapes are supported")
        self.axis = EarthDomain.wgs84(self.latitude).axis_scale
        self.continuation = Continuation.from_training(self.mode, self.data.xy, self.axis)
        xy = self.data.xy * [1.0 / self.axis, self.axis]
        self.kernels = {l: local_kernel(xy, xy, l) for f, l, _ in ARCHIVES if f}
        self.kernel_prior = self.continuation.log_shape_prior
        np.testing.assert_allclose(logsumexp(self.kernel_prior), 0.0, atol=1e-12)

    @cached_property
    def trends(self):
        return {s: transported_mean(self.data.xy, self.axis, s, self.continuation) for s in SCALES}

    @cached_property
    def translated(self):
        if self.mode != LOCAL_DIRECTION:
            return {}
        cont = Continuation.from_training(NORMALIZED_TRANSPORT, self.data.xy, self.axis)
        np.testing.assert_array_equal(cont.log_shape_prior, self.kernel_prior)
        return {s: transported_mean(self.data.xy, self.axis, s, cont) for s in SCALES}

    @cached_property
    def features(self):
        out = {}
        for s in SCALES:
            for a, p in GEOMETRIES:
                b = basis(self.data.xy, self.axis, s, a, p, "wrapped", self.continuation)
                np.testing.assert_array_equal(b[:, 0], 4.0)
                out[(s, a, p)] = b
        return out

    def group(self, g):
        scale, (a, p), noise, (f, l, w) = CONFIGS[g]
        key = (scale, a, p)
        b = self.features[key]
        independent = noise * np.sqrt(1.0 - f)
        bed = f * noise * noise * self.kernels[l] if f else 0.0
        covariance = bed + np.diag(independent**2 + self.data.log_sd**2 + 1e-9)
        return key, b, bed, independent, covariance, w

    def analyse(self):
        """Recover all point screens analytically before generating any draws."""
        fields = {
            "flat": np.empty((len(CONFIGS), N_SHAPE)),
            ("original" if self.mode == LOCAL_DIRECTION else "tapered"): np.empty((len(CONFIGS), N_SHAPE)),
        }
        if self.mode == LOCAL_DIRECTION:
            fields["planar"] = np.empty_like(fields["flat"])
        raw = {k: np.empty_like(v) for k, v in fields.items()}
        direct_scores = {k: np.empty_like(v) for k, v in fields.items()}
        log_prior = np.empty_like(fields["flat"])
        stats = {
            "min_d": np.inf,
            "max_d": 0.0,
            "screen": 0.0,
            "constant_shift": 0.0,
            "amplitude_shift": 0.0,
            "contrast": 0.0,
        }
        common = np.log(len(SCALES) * len(GEOMETRIES) * len(NOISES))
        for g in range(len(CONFIGS)):
            key, b, bed, sd, e, weight = self.group(g)
            s = key[0]
            prior = self.kernel_prior + np.log(weight) - common
            log_prior[g] = prior
            m = self.trends[s]
            base = Contrast(b[:, 1:], e, self.data.log_value - m)
            fields["flat"][g] = base.log_contrast + prior
            raw["flat"][g] = base.log_contrast
            d = float(np.sqrt(base.amplitude[1]))
            stats["min_d"] = min(stats["min_d"], d)
            stats["max_d"] = max(stats["max_d"], d)

            def match(name, mean, a0):
                score = base.log_evidence(a0)
                direct = screen(self.data, mean, b @ b.T + bed, sd)
                raw[name][g] = score
                direct_scores[name][g] = direct
                stats["screen"] = max(stats["screen"], float(np.max(np.abs(score - direct))))
                fields[name][g] = score + prior

            if self.mode == LOCAL_DIRECTION:
                off = shift(s)
                translated = self.translated[s]
                other = Contrast(b[:, 1:], e, self.data.log_value - translated)
                direct_scores["flat"][g] = other.log_contrast
                stats["constant_shift"] = max(
                    stats["constant_shift"], float(np.max(np.abs(m - off[:, None] - translated)))
                )
                stats["amplitude_shift"] = max(
                    stats["amplitude_shift"], float(np.max(np.abs(base.base_amp + off - other.base_amp)))
                )
                stats["contrast"] = max(
                    stats["contrast"], float(np.max(np.abs(base.log_contrast - other.log_contrast)))
                )
                match("original", m, 0.0)
                match("planar", translated, -off)
            else:
                match("tapered", m, 0.0)
        for k in ("constant_shift", "amplitude_shift"):
            if not stats[k] < 1.0e-8:
                raise ArithmeticError(f"Production screen discrepancy {k}: {stats[k]}")
        stats["precision"] = {}
        for name in fields:
            if name == "flat" and self.mode != LOCAL_DIRECTION:
                continue
            record = discrepancy(raw[name], direct_scores[name], log_prior)
            g, j = divmod(record["label"], N_SHAPE)
            key, b, _, _, e, _ = self.group(g)
            s = key[0]
            first = self.translated[s][j] if name == "planar" else self.trends[s][j]
            second = self.translated[s][j] if name == "flat" else first
            stats["precision"][name] = resolve(
                record, self.data.log_value, first, second, b, e, name == "flat"
            )
        return {k: v.ravel() for k, v in fields.items()}, stats

    def simulate(self, labels, normals):
        groups, index = np.divmod(labels, N_SHAPE)
        z = np.empty_like(normals)
        offset, a, d2 = np.empty((3, len(labels)))
        for g in np.unique(groups):
            where = np.flatnonzero(groups == g)
            key, b, _, _, e, _ = self.group(g)
            s = key[0]
            j = index[where]
            residual = self.data.log_value - self.trends[s][j]
            cond = Contrast(b[:, 1:], e, residual)
            z[where], a[where], d2[where] = cond.draw(np.arange(len(where)), normals[where])
            offset[where] = shift(s)[j]
        if not all(np.isfinite(row).all() for row in (offset, a, d2, z)):
            raise ArithmeticError("Non-finite conditional draw")
        return dict(z=z, offset=offset, a=a, d2=d2)
