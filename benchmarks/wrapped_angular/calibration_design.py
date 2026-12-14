"""Independent analytical fallout fields, survey designs and hashable trial inputs.

Only complete synthetic surveys are generated here. No observations in the
eruption catalogue enter any fit or any simulation in this module.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import gammainc, gammaln, i0e, logsumexp, xlogy
from scipy.stats import qmc

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from .calibration_runs import STUDY, digest, survey_hash

LATITUDE = 47.0
EARTH = EarthDomain.wgs84(LATITUDE)
METRIC = np.array([1.0 / EARTH.axis_scale, EARTH.axis_scale])
SEEDS = (72437, 191411, 333667)
SCRAMBLES = (75109, 91397)
PROBE_POWER = 11
THRESHOLD = 0.2
CAP = 100.0
SCATTER = 0.40
ARMS = ("inspected", "detected", "count-control", "capped", "random", "sector", "truncated")
MODES = ("local-direction", "normalized-transport", "tapered-advection")
CONTRASTS = (
    ("detected", "inspected"), ("detected", "count-control"),
    ("capped", "inspected"), ("random", "inspected"),
    ("sector", "random"), ("truncated", "random"),
)


@dataclass(frozen=True)
class Pulse:
    """A gamma distribution of volume over radius, von Mises over bearing."""

    volume: float
    shape: int
    scale: float
    offset: float
    turn: float
    concentration: float

    def fraction(self, radius):
        return gammainc(self.shape, radius / self.scale) / gammainc(self.shape, EARTH.rho_max / self.scale)

    def log_cm(self, radius, angle):
        x = radius / self.scale
        normalizer = (
            np.log(2.0 * np.pi * self.scale**2)
            + gammaln(self.shape)
            + np.log(gammainc(self.shape, EARTH.rho_max / self.scale))
        )
        direction = np.deg2rad(self.offset + self.turn * radius / (radius + 50.0))
        k = self.concentration * radius / (radius + 15.0) * (1.0 - (radius / EARTH.rho_max)**2)
        angular = k * (np.cos(angle - direction) - 1.0) - np.log(i0e(k))
        return np.log(1e5 * self.volume) - normalizer + xlogy(self.shape - 2, x) - x + angular


# Shapes and relative volumes fixed before looking at predictions. Vary the
# orientation with each replicate to avoid privileging model bearing knots.
FIELDS = {
    "single": (Pulse(24., 2, 30., 0., 0., 6.),),
    "fork": (Pulse(22., 2, 36., 0., 72., 10.), Pulse(15., 2, 64., 0., -74., 9.),
             Pulse(8., 2, 120., 0., 150., 1.3)),
    "secondary": (Pulse(11., 2, 19., 0., 0., 7.), Pulse(10., 11, 22., 22., 0., 16.)),
    "diffuse": (Pulse(25., 2, 28., 0., 0., 6.), Pulse(25., 2, 1250., 52., 0., .8)),
}


def true_log_cm(shape, xy, bearing):
    east, north = (np.asarray(xy) * METRIC).T
    r = np.hypot(east, north)
    theta = np.arctan2(east, north) - bearing
    return logsumexp([p.log_cm(r, theta) for p in FIELDS[shape]], axis=0)


def true_km3(shape, beyond=0.0):
    return sum(p.volume * (1 - p.fraction(beyond)) for p in FIELDS[shape])


def polar(radius, angle):
    return np.column_stack((radius * np.sin(angle), radius * np.cos(angle))) / METRIC


def layout(seed):
    random = np.random.Generator(np.random.PCG64(seed))
    bearing = random.uniform(-np.pi, np.pi)
    ring, sector = np.indices((8, 12)).reshape(2, -1)
    radii = 4.0 * 2**np.arange(8) * np.exp(random.uniform(-.18, .18, 8))
    theta = bearing + (sector + random.uniform(-.5, .5, len(ring))) * np.pi / 6
    xy = polar(radii[ring], theta).round(6)
    scatter = random.normal(0., SCATTER, len(xy))
    # Three deletions per ring with no dependence on measured thickness.
    ranks = random.random((8, 12)).argsort(axis=1).argsort(axis=1).ravel()
    permutation = random.permutation(len(xy))
    masks = dict(
        random=ranks >= 3,
        sector=~np.isin(sector, (11, 0, 1)),
        truncated=ring < 6,
    )
    return bearing, xy, scatter, masks, permutation


def surveys(shape, seed):
    bearing, xy, noise, masks, permutation = layout(seed)
    reading = (true_log_cm(shape, xy, bearing) + noise).round(10)
    upper = reading < np.log(THRESHOLD)
    observed = np.ones(len(reading), bool)
    masks["detected"] = ~upper
    masks["count-control"] = permutation >= upper.sum()
    for arm in ARMS:
        keep = masks.get(arm, observed)
        capped = (arm == "capped") & (reading >= np.log(CAP))
        reported = np.where(upper, np.log(THRESHOLD), np.where(capped, np.log(CAP), reading))
        yield arm, Observations(
            xy=xy[keep], log_value=reported[keep], censored=upper[keep],
            log_sd=np.zeros(keep.sum()), row_ids=np.flatnonzero(keep) + 1,
            reported_minimum=capped[keep],
        ).canonical()


def probes():
    """Two independent scrambles of a log-radius quadrature over the entire Earth."""
    limit = np.log1p(EARTH.rho_max / 8.0)
    nodes = []
    weights = []
    for seed in SCRAMBLES:
        u, v = qmc.Sobol(2, scramble=True, seed=seed).random_base2(PROBE_POWER).T
        r = 8.0 * np.expm1(u * limit)
        nodes.append(polar(r, 2 * np.pi * v).round(8))
        weights.append(2 * np.pi * limit * (r + 8.0) * r / len(u))
    return np.vstack(nodes), np.stack(weights).round(8)


def cases():
    for seed in SEEDS:
        for shape in FIELDS:
            for arm, data in surveys(shape, seed):
                name = f"{shape}-{seed}-{arm}"
                yield name, shape, seed, arm, data


def design_signature():
    from hashlib import sha256

    folder = Path(__file__).parent
    files = [STUDY / "DESIGN.md", Path(__file__), folder / "calibration_metrics.py"]
    xy, weights = probes()
    return dict(
        protocol={p.name: digest(p) for p in files},
        modes=MODES,
        surveys={name: survey_hash(data) for name, _, _, _, data in cases()},
        probes_sha256=sha256(np.asarray(xy, dtype="<f8").tobytes()).hexdigest(),
        weights_sha256=sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest(),
    )


def verify_design():
    actual = json.dumps(design_signature(), sort_keys=True, indent=2) + "\n"
    if (STUDY / "design.json").read_text(encoding="utf-8") != actual:
        raise ValueError("The prespecified challenge, metrics or simulated surveys changed.")
