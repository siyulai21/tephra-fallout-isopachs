"""Recover the frozen reference fields and surveys independently of the old exporter.

The historical designs and source revisions are recorded with the replay results.
Rows are checked numerically here. The exact frozen bytes still drive every fit.
"""

from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.special import roots_legendre
from scipy.stats import qmc

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations

DOMAIN = EarthDomain.wgs84(0.)
R = DOMAIN.authalic_radius_km
METRIC = np.array([1. / DOMAIN.axis_scale, DOMAIN.axis_scale])
SPHERICAL = ("diffuse_global_tail", "matched_two_fans")


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


def vertices(radius, angle):
    return np.column_stack((radius * np.sin(angle), radius * np.cos(angle))) / METRIC


def spherical(shape, physical):
    """Integrate each radial density over u = 1 - cos(central angle), from 0 to 2."""
    if shape == "matched_two_fans":
        pulses, power, fraction = [(75., .45, [1., 0.]), (180., .55, [-1., 1.])], 2.5, .4
    else:
        pulses, power, fraction = [(50., 1., [0., 0.])], .7, 1.
    z = np.sum(physical**2, axis=1) / (2. * R)**2
    unit = np.column_stack((physical * np.sqrt(1. - z)[:, None] / R, 1. - 2. * z))
    mixture = np.zeros(len(unit))
    for scale, weight, offset in pulses:
        a = np.asarray(offset) * scale / (2. * R)
        centre = np.r_[2. * a, 1. - a @ a] / (1. + a @ a)
        u = .5 * np.sum((unit - centre)**2, axis=1)
        h = (scale / R)**2
        gaussian = np.exp(-u / h) / (h * -np.expm1(-2. / h))
        b = power * h
        heavy = (1. + u / b)**(-power) / (b * ((1. + 2. / b)**(1. - power) - 1.) / (1. - power))
        mixture += weight * ((1. - fraction) * gaussian + fraction * heavy)
    return np.log(1e5 * 120. * mixture / (2. * np.pi * R**2))


def log_fields(shape, xy):
    """Return one or two log cm fields at supplied equal-area coordinates."""
    p = xy * METRIC
    t = np.arctan2(*p.T)
    r = np.linalg.norm(p, axis=1)
    if shape == "multi_lobe":
        # The original superposition was defined on the projected chart itself.
        hill = 300. * np.exp(-.5 * np.sum(((xy - [110., 110.]) / [25., 40.])**2, axis=1))
        y = np.log(np.exp(5. - np.linalg.norm(xy, axis=1) / 60.) + hill)
    elif shape == "invisible_sector":
        base = 5. - r / 60.
        d2 = np.sum((p - [100., 100.])**2, axis=1)
        hill = 2000. * np.maximum(1. - d2 / 50.**2, 0.)**3
        return np.stack([base, np.log(np.exp(base) + hill)])
    elif shape == "turning_fans":
        phase = 1.4 * r**2 / (80.**2 + r**2)
        gain = 35. + 140. * np.exp(3. * (np.cos(t - phase) - 1.)) + 82. * np.exp(5. * (np.cos(t + 1.7) - 1.))
        y = np.log(180.) - r / gain
    elif shape == "narrow_eastern_fan":
        y = np.log(100.) - r / (40. + 190. * np.exp(6. * (np.cos(t - np.pi / 2.) - 1.)))
    elif shape in SPHERICAL:
        y = spherical(shape, p)
    else:
        raise ValueError(f"Unexpected historical field {shape}")
    return y[None, :]


def stations(shape, seed):
    """Rebuild each original layout, assigning noise in the historical row order."""
    if shape in (*SPHERICAL, "multi_lobe", "invisible_sector"):
        rng = generator((91400 if shape in SPHERICAL else 47100) + seed)
        lengths = np.linspace(40., 600., 6) if shape in SPHERICAL else np.arange(30., 181., 30.)
        radius, angle = np.meshgrid(lengths, np.arange(12) * np.pi / 6.)
        xy = np.column_stack(((radius * np.cos(angle)).ravel(), (radius * np.sin(angle)).ravel()))
        jitter = 5. if shape in SPHERICAL else 3.
        xy += rng.uniform(-jitter, jitter, xy.shape)
        if shape == "invisible_sector":
            xy = xy[~np.all(xy > 0., axis=1)]
            if np.linalg.norm(xy * METRIC - [100., 100.], axis=1).min() <= 50.:
                raise ValueError("The hidden disk intersects an observation")
            rows = np.lexsort((xy[:, 1], xy[:, 0]))
            return xy[rows], rows, generator(40021 + seed)
    elif shape == "narrow_eastern_fan":
        rng = generator(seed)
        r, t = np.meshgrid(np.geomspace(30., 650., 8), np.deg2rad(np.linspace(4., 176., 7)))
        xy = vertices(r.ravel() * np.exp(rng.normal(0., .03, r.size)), t.ravel() + rng.uniform(-.03, .03, t.size))
    elif shape == "turning_fans":
        rng = generator(67703 + seed)
        xy = vertices(np.exp(rng.uniform(np.log(3.), np.log(450.), 90)), rng.uniform(0., 2. * np.pi, 90))
    else:
        raise ValueError(f"Unexpected survey design {shape}")
    return xy, np.arange(len(xy)), rng


def reconstruct(meta):
    shape = meta["design"]
    xy, rows, rng = stations(shape, meta["seed"])
    y = log_fields(shape, xy)[0] + rng.normal(0., .22 if shape == "turning_fans" else .15, len(xy))
    upper = np.zeros(len(y), bool)
    if meta.get("network") == "distant":
        # This generator was recovered from the archived simulation, including
        # an independent match to the next 32 readout deviations. See the report.
        far = generator(218731)
        theta = (np.arange(32) % 8 + far.uniform(.1, .9, 32)) * np.pi / 4
        extra = vertices(np.repeat([1200., 2400., 4800., 8500.], 8), theta)
        reading = log_fields(shape, extra)[0] + far.normal(0., .15, 32)
        xy = np.vstack((xy, extra))
        rows = np.r_[rows, np.arange(72, 104)]
        upper = np.r_[upper, reading < np.log(.01)]
        y = np.r_[y, np.maximum(reading, np.log(.01))]
    return Observations(xy, y, upper, np.zeros(len(y)), rows).canonical()


def original_hash(data, subset=slice(None)):
    """Reproduce footprint_challenges.synthetic_id at the historical revision."""
    h = sha256()
    for name in ("xy", "log_value", "log_sd", "censored", "lower_censored", "interval_log_upper", "row_ids"):
        h.update(getattr(data, name)[subset].tobytes())
    return h.hexdigest()


def check_survey(meta, frozen):
    generated = reconstruct(meta)
    if original_hash(frozen) != meta["input_sha256"]:
        raise ValueError("Frozen input fails its original survey checksum")
    if meta["design"] in SPHERICAL:
        np.testing.assert_array_equal(frozen.row_ids, meta["retained_ids"])
        np.testing.assert_array_equal(sorted(frozen.row_ids[frozen.row_ids >= 72]), meta["added_ids"])
        if original_hash(frozen, frozen.row_ids < 72) != meta["source_input_sha256"]:
            raise ValueError("Original 72-site survey changed")
    for name in ("row_ids", "censored", "lower_censored", "log_sd", "interval_log_upper", "reported_minimum"):
        np.testing.assert_array_equal(getattr(frozen, name), getattr(generated, name))
    np.testing.assert_allclose(generated.xy, frozen.xy, rtol=0., atol=1e-9)
    np.testing.assert_allclose(generated.log_value, frozen.log_value, rtol=0., atol=1e-10)


def check_grid(shape, scramble, grid):
    angle, u = qmc.Sobol(2, scramble=True, seed=scramble).random_base2(13).T
    limit = np.log1p(2. * R / 50.)
    r = 50. * np.expm1(u * limit)
    np.testing.assert_allclose(vertices(r, 2. * np.pi * angle), grid["xy"], rtol=0., atol=1e-9)
    np.testing.assert_allclose(2. * np.pi * limit * r * (r + 50.), grid["weights"], rtol=1e-11)
    np.testing.assert_allclose(log_fields(shape, grid["xy"]), grid["truth_log_cm"], rtol=0., atol=1e-10)


@lru_cache(maxsize=None)
def independent_totals(shape):
    """Product rule independent of Sobol coordinates. Integrate the hidden hill analytically."""
    if shape == "invisible_sector":
        q = 2. * R / 60.
        base = 2. * np.pi * np.exp(5.) * 60.**2 * (1. - (1. + q) * np.exp(-q)) * 1e-5
        return np.array([base, base + np.pi * 50.**2 * 2000. / 4. * 1e-5])
    volumes = []
    for n in (96, 160):
        gauss, w = roots_legendre(n)
        limit = np.log1p(2. * R / 20.)
        r = 20. * np.expm1((gauss + 1.) * limit / 2.)
        rr, theta = np.meshgrid(r, (np.arange(2 * n) + .37) * np.pi / n, indexing="ij")
        field = log_fields(shape, vertices(rr.ravel(), theta.ravel()))
        mean = np.exp(field).reshape(-1, n, 2 * n).mean(axis=2)
        volumes.append(mean @ (np.pi * limit * r * (r + 20.) * w) * 1e-5)
    np.testing.assert_allclose(*volumes, rtol=1e-9)
    return volumes[-1]
