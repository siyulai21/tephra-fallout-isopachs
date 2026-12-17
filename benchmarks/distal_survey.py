"""One additional scalar on a mixed-resolution survey. All deposits are synthetic."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.special import ndtr, ndtri, softmax

from .phase_winds import Report, lobe, unit_volume
from .phase_wind_maps import contours

SD = .30
CUTS = (.5, 1, 2, 4, 8, 16, 32)
DESIGNS = {"main": (45, CUTS), "floor": (45, (.125, .25) + CUTS),
           "angles": (30, CUTS), "nested": (15, CUTS)}
# A policy is the intended measurement, actual name error and assumed name error.
POLICIES = {
    "none": ("none", 0, 0),
    "total": ("total", 0, 0),
    "phase0": ("phase", 0, 0),
    "phase20": ("phase", .2, .2),
    "phase50": ("phase", .5, .5),
    "ignore20": ("phase", .2, 0),
    "ignore50": ("phase", .5, 0),
}


@dataclass(frozen=True)
class Deposit:
    # Scalar parameters for a fixed truth, vectors for the fitting library.
    height: float | np.ndarray
    share: float | np.ndarray
    la: float | np.ndarray
    lb: float | np.ndarray
    da: float | np.ndarray
    db: float | np.ndarray
    tail: float | np.ndarray
    transfer: bool | np.ndarray = False
    broad_turn: float = 40

    def terms(self):
        a = self.height * self.share
        b = self.height * (1 - self.share)
        return ((a, self.la, self.da, .65),
                (b * (1 - self.tail), self.lb, self.db, .65),
                (b * self.tail, 36, self.db + self.broad_turn, .45))

    def fields(self, radius, bearing):
        """Columns correspond to locations, including for a single candidate."""
        a, b, broad = (np.asarray(h)[..., None] * lobe(
            radius, bearing, np.asarray(length)[..., None], np.asarray(axis)[..., None], tilt)
            for h, length, axis, tilt in self.terms())
        total = a + b + broad
        transfer = np.asarray(self.transfer)[..., None]
        return {"A": np.where(transfer, a + broad, a),
                "B": np.where(transfer, b, b + broad), "T": total}

    def volume(self):
        return sum(h * unit_volume(length, tilt) for h, length, _, tilt in self.terms())

    def squared_radii(self, n=96):
        terms = [tuple(np.atleast_1d(x)[:, None, None] for x in (h, length, axis, tilt))
                 for h, length, axis, tilt in self.terms()]
        return contours(terms, n)**2


WORLDS = {
    "parallel": Deposit(112, .35, 10, 9, 45, 45, 0),
    "turn": Deposit(64, .65, 6, 15, 0, 135, 0),
    "tail": Deposit(112, .65, 10, 9, 270, 90, .12),
    "oblique": Deposit(88, .55, 8, 13, 19, 131, .08),
    "transfer": Deposit(112, .65, 10, 9, 270, 90, .12, True),
}


FOLLOWUP = dict(WORLDS, drift=Deposit(112, .65, 10, 9, 270, 90, .12, True, 130))


def library(step, either=False):
    bearings = range(0, 360, step)
    transfers = (False, True) if either else (False,)
    grid = product((64, 112), (.35, .65), (6, 10), (9, 15), bearings, bearings, (0, .12),
                   transfers)
    *params, owner = np.array(list(grid)).T
    return Deposit(*params, owner.astype(bool))


def draw(repeat, ray, key):
    raw = sha256(f"distal/{repeat}/{ray}/{key}".encode("ascii")).digest()
    return (int.from_bytes(raw[:4], "big") + .5) / 2**32


def survey(truth, rotation, repeat):
    reports = []
    for offset, radius in [(k, 7) for k in (4, 5, 6, 8, 9, 10)] + [(5, 26), (9, 38)]:
        ray = (offset + 3 * rotation) % 12
        label = "T"
        if radius == 7:
            label = "A" if draw(repeat, ray, "name") < .5 else "B"
        depth = truth.fields(radius, 30 * ray)[label][0]
        noise = SD * ndtri(draw(repeat, ray, radius))
        reports.append(Report(ray, radius, label, np.log(depth) + noise))
    return reports


def target_sites(rotation):
    return np.tile([8, 28, 55], 3), np.repeat((np.arange(3) + 3 * rotation) * 30, 3)


def candidate(rotation):
    return 44, (90 + 90 * rotation) % 360


def fit(model, reports):
    """The fit sees the named readings, with no simulator keys or unreported layers."""
    logp = np.zeros_like(model.height)
    for obs in reports:
        depth = model.fields(obs.radius, 30 * obs.sector)[obs.label][:, 0]
        logp -= .5 * ((obs.log_cm - np.log(depth)) / SD)**2
    return softmax(logp)


def checked(weights):
    if (not np.all(np.isfinite(weights)) or np.any(weights < 0)
            or np.max(abs(weights.sum(axis=-1) - 1)) > 1e-10):
        raise ValueError("Invalid probabilities")
    return weights


def bins(depth, cuts):
    """P(report | depth). Subtract survival functions in the right tail."""
    edge = np.log(cuts)
    z = (edge - np.log(np.asarray(depth)[..., None])) / SD
    low, high = z[..., :-1], z[..., 1:]
    mid = np.where(low >= 0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))
    return checked(np.concatenate([ndtr(z[..., :1]), mid, ndtr(-z[..., -1:])], axis=-1))


def channels(deposit, site, cuts):
    """Joint law over the requested name and returned bin, or the total bin."""
    depths = deposit.fields(*site)
    a, b, t = (bins(depths[key][..., 0], cuts) for key in "ABT")
    out = {("none", 0): np.ones_like(t[..., :1]), ("total", 0): t}
    for p in (0, .2, .5):
        out["phase", p] = checked(.5 * np.concatenate(
            [(1-p)*a + p*b, (1-p)*b + p*a], axis=-1))
    return out


@dataclass(frozen=True)
class Forecasts:
    weights: np.ndarray   # Each row conditions on one possible new report.
    predictive: np.ndarray   # Each policy mixes those rows under the fitted law.
    spans: dict

    def evaluate(self, actual):
        """Weight the same forecasts using the true law. Never used for choosing."""
        mixture = np.zeros_like(self.predictive)
        misses = []
        for row, (arm, p, assumed) in enumerate(POLICIES.values()):
            prob = actual[arm, p]
            mixture[row, self.spans[arm, assumed]] = prob
            below = prob[0] + prob[len(prob)//2] if arm == "phase" else prob[0]
            misses.append(None if arm == "none" else below)
        return checked(mixture), misses


def update(prior, likelihoods):
    # Both policies that ignore name errors use the forecasts for a perfect name.
    spans, post, probability = {}, [], {}
    start = 0
    for key, likelihood in likelihoods.items():
        joint = likelihood.T * prior
        normalizer = joint.sum(axis=1)
        if np.any(normalizer <= 0):
            raise ValueError("A possible report has no support")
        post.append(joint / normalizer[:, None])
        spans[key] = slice(start, start + len(joint))
        probability[key] = normalizer
        start += len(joint)
    predictive = np.zeros((len(POLICIES), start))
    for row, (arm, _, assumed) in enumerate(POLICIES.values()):
        predictive[row, spans[arm, assumed]] = probability[arm, assumed]
    return Forecasts(checked(np.vstack(post)), checked(predictive), spans)
