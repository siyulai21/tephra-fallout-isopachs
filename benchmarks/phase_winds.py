"""Matched-prior two-phase experiment. All observations here are synthetic."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtri

HERE = Path(__file__).resolve().parents[1] / "comparisons/phase-fields/winds"
WORLDS = ("aligned", "turned", "opposed", "oblique", "broad", "recombined", "swapped", "early")
CORE = ("joint", "free", "anonymous", "distal")
METHODS = CORE + ("proximal", "bound", "naive", "full")
SD = 0.25
RADII = (5, 11, 26, 38)
LEVELS = (1, 10)
# i indexes H and an ordered pair (u, v). j indexes the A assignment and a pair.
SCALE = np.repeat([6., 12.], 8)
BEARING = np.tile(np.arange(8)*45., 2)
U, V = np.indices((16, 16)).reshape(2, -1)
H = np.repeat([48., 80., 128.], len(U))
PAIR = np.tile(np.arange(len(U)), 3)


def lobe(r, theta, length, axis, tilt=.65):
    delta = (np.asarray(theta) - axis + 180) % 360 - 180
    return np.exp(-np.asarray(r) * (1 - tilt*np.cos(np.deg2rad(delta))) / length)


def unit_volume(length, tilt=.65):
    return 2*np.pi*1e-5*length**2 / (1-tilt**2)**1.5


def library_volumes():
    v = unit_volume(SCALE)
    return H * (.65*v[U] + .35*v[V])[PAIR]


def truth_lobes(world):
    """H (cm), L (km), bearing (degrees), tilt. Phase B can contain a thin broad tail."""
    if world not in WORLDS:
        raise ValueError(world)
    if world == "oblique":
        return [(52.2, 7, 17, .58), (37.8, 11, 128, .71)]
    if world == "broad":
        return [(52., 6, 0, .65), (25.2, 12, 90, .65), (2.8, 36, 90, .65)]
    axis = {"aligned": 0, "opposed": 180}.get(world, 90)
    return [(52., 6, 0, .65), (28., 12, axis, .65)]


def truth_volume(world):
    return sum(h*unit_volume(length, tilt) for h, length, _, tilt in truth_lobes(world))


def truth(world, r, theta):
    """Final T and A/T. Only the simulator and evaluation use this function."""
    fields = [h*lobe(r, theta, length, axis, tilt)
              for h, length, axis, tilt in truth_lobes(world)]
    total = sum(fields)
    if world == "recombined":
        a = 52*lobe(r, theta, 12, 0)
        b = 28*lobe(r, theta, 6, 180)
        return total, a/(a+b)
    return total, fields[0]/total


def noise(repeat, sector, radius):
    key = f"winds/{repeat}/{sector}/{radius}".encode("ascii")
    u = (int.from_bytes(sha256(key).digest()[:4], "big") + .5) / 2**32
    return SD * ndtri(u)


@dataclass(frozen=True)
class Report:
    sector: int
    radius: int
    label: str
    log_cm: float


def survey(world, mask, repeat, full=False):
    records = []
    for j in range(8):
        radii = [5, 11]
        if j % 2 == 0:
            radii.append(26 if j % 4 == 0 else 38)
        for r in radii:
            t, s = truth(world, r, j*45)
            y, label = t, "T"
            if not full and r <= 11:
                index = (j + mask) % 2
                y = t * (s if index == 0 else 1-s)
                if world == "swapped" and j in (2, 3):
                    index = 1-index
                label = "AB"[index]
            elif not full and world == "early":
                y = t * (s + .5*(1-s))
            records.append(Report(j, r, label, np.log(y) + noise(repeat, j, r)))
    return records


def training(records, fold):
    return [p for p in records if p.sector//2 != fold]


def targets(fold):
    sectors = [2*fold, 2*fold+1]
    angles = [45*j + shift for j in sectors for shift in (-10, 0, 10)]
    return np.tile(RADII, len(angles)), np.repeat(angles, len(RADII))


def library(r, theta):
    """Each column is one site. The split is shared across all sites in a draw."""
    g = lobe(np.asarray(r)[None, :], np.asarray(theta)[None, :], SCALE[:, None], BEARING[:, None])
    a, b = .65*g[U], .35*g[V]
    return H[:, None]*(a+b)[PAIR], np.vstack([a, b]) / np.tile(a+b, (2, 1))


def prior(long):
    p = np.where(SCALE == 12, long, 1-long)/8
    pair = p[U]*p[V]
    return pair[PAIR]/3, np.tile(pair, 2)/2


@dataclass(frozen=True)
class Posterior:
    total: np.ndarray
    share: np.ndarray | None = None


def normalized(log_mass):
    p = np.exp(log_mass - np.max(log_mass))
    if not np.all(np.isfinite(p)):
        raise ValueError("Invalid log mass")
    return p / p.sum()


def predict(records, long=.5, controls=True):
    """Marginalize a *single* share choice over the survey, including for the free model."""
    p, q = prior(long)
    log_t, share = library([s.radius for s in records], [s.sector*45 for s in records])
    log_t = np.log(log_t)
    label = np.array([s.label for s in records])
    y = np.array([s.log_cm for s in records])
    residual = y - log_t
    known = label != "T"
    prior_i = np.log(p)
    distal = prior_i - .5*np.sum((residual[:, ~known]/SD)**2, axis=1)
    result = {"distal": Posterior(normalized(distal))}
    if not known.any():
        # A total can update the joint pair and therefore its share field.
        total = result["distal"].total
        pair = np.bincount(PAIR, weights=total, minlength=len(U))
        return dict(joint=Posterior(total, np.tile(pair, 2)/2), free=Posterior(total, q),
                    anonymous=Posterior(total), distal=result["distal"])

    error = residual[:, known]
    log_fraction = np.log(np.where(label[known] == "A", share[:, known], 1-share[:, known]))
    # The coupled likelihood uses the same pair for T and S. Exchange both phase names per draw.
    jj = np.stack([PAIR, PAIR+len(U)], axis=1)
    log_reading = -.5*((error[:, None, :] - log_fraction[jj])/SD)**2

    def coupled(base):
        w = normalized(base[:, None] + log_reading.sum(axis=-1))
        return Posterior(w.sum(axis=1), np.bincount(jj.ravel(), weights=w.ravel(), minlength=len(q)))

    result["joint"] = coupled(distal)
    # Squared Euclidean distances between all total residuals and all fraction vectors.
    square = ((error*error).sum(axis=1)[:, None] + (log_fraction*log_fraction).sum(axis=1)
              - 2*(error @ log_fraction.T))
    w = normalized(distal[:, None] + np.log(q) - .5*square/SD**2)
    result["free"] = Posterior(w.sum(axis=1), w.sum(axis=0))

    # The unknown name is shared by the two proximal reports on a ray.
    sectors = np.array([s.sector for s in records])[known]
    anonymous = distal.copy()
    for j in np.unique(sectors):
        group = sectors == j
        if len(set(label[known][group])) != 1:
            raise ValueError("The anonymous survey requires one named phase per sector")
        a, b = log_reading[:, :, group].sum(axis=2).T
        anonymous += np.logaddexp(a, b) - np.log(2)
    result["anonymous"] = Posterior(normalized(anonymous))
    if controls:
        result["proximal"] = coupled(prior_i)
        result["bound"] = Posterior(normalized(distal + log_ndtr(-error/SD).sum(axis=1)))
        result["naive"] = Posterior(normalized(distal - .5*np.sum((error/SD)**2, axis=1)))
    return result


def distribution(x, weights, observed):
    """Columns are sites, rows are atoms. Use a nonnegative form of the CRPS."""
    order = np.argsort(x, axis=0, kind="stable")
    values = np.take_along_axis(x, order, axis=0)
    w = weights[order]
    cdf = w.cumsum(axis=0)
    # For two independent draws on the same side of the truth, charge the
    # closer distance once. Opposite sides contribute zero. Count ties once.
    reverse = w[::-1].cumsum(axis=0)[::-1]
    mass = np.where(values <= observed, cdf, reverse)
    crps = np.sum(abs(values-observed) * w * (2*mass-w), axis=0)
    cols = np.arange(x.shape[1])
    lo, median, hi = (values[np.argmax(cdf >= a, axis=0), cols] for a in (.05, .5, .95))
    return crps, lo, median, hi


def score(post, r, theta, actual, actual_share, volume):
    t, s = library(r, theta)
    y = np.log(actual)
    crps, lo, mid, hi = distribution(np.log(t), post.total, y)
    error = mid - y
    v = library_volumes()
    vcrps, vlow, vmed, vhigh = distribution(v[:, None], post.total, volume)
    eps = 1e-12  # include analytic coincidences on rounded binary endpoints
    row = dict(crps=crps.mean(), absolute_log=abs(error).mean(), signed_log=error.mean(),
               near_log=abs(error[r <= 11]).mean(), far_log=abs(error[r > 11]).mean(),
               coverage=((lo <= y+eps) & (y <= hi+eps)).mean(), width_log=(hi-lo).mean(),
               share_pp="" if post.share is None else 100*abs(post.share @ s-actual_share).mean(),
               truth_km3=volume, mean_km3=post.total @ v, median_km3=vmed[0],
               low_km3=vlow[0], high_km3=vhigh[0], volume_crps=vcrps[0],
               volume_hit=int(vlow[0]-eps <= volume <= vhigh[0]+eps))
    return row


def fit(world, mask, fold, repeat, long):
    """No truth or target data are passed to predict."""
    reports = training(survey(world, mask, repeat), fold)
    result = predict(reports, long, controls=long == .5)
    if long == .5:
        all_total = training(survey(world, mask, repeat, full=True), fold)
        result["full"] = predict(all_total, long)["distal"]
    return result
