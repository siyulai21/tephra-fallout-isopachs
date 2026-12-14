"""Offline numerical checks for the six Calbuco qualifier arms. No field fit.

The signed decisions contain data supplied by UKRI. The coordinate comparison
reads the existing Mingari et al. deposit (doi:10.5281/zenodo.7259531).
"""

import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.integrate import quad, quad_vec

from src.empirical_isopach.core.distributions import LogMixture
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import batched, conditioning, regional
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, DEFAULT_CONTINUATION

from .calbuco_qualifiers import scenarios

ROOT = Path(__file__).resolve().parents[2]
BASE = "data/inputs/calbuco-2015-two-pulses-observations.csv"
LEDGER = "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/ledger/decisions.csv"
FEED = "data/sources/calbuco-2015/calbuco2015.zip"
DIGESTS = {
    BASE: "2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b",
    LEDGER: "86293c0f057f6dbf2e57ce1b4ca75266c7320c33a575f3add6ef3559819409a5",
    FEED: "9b271e1a114167fca6e41bac14cc088b1783913b7a22f13e092041399bc619ac",
}
SEEDS = (176989, 817849)


def require(condition, error):
    if not condition:
        raise ValueError(error)


def checked(name):
    data = (ROOT / name).read_bytes()
    require(sha256(data).hexdigest() == DIGESTS[name], name)
    return data


def rows(data):
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))


def roster():
    """Rebuild the expected events from the frozen ledger and source IDs."""
    base = rows(checked(BASE))
    decisions = rows(checked(LEDGER))
    with ZipFile(BytesIO(checked(FEED))) as z:
        feed = rows(z.read("calbuco2015-master/POST_DATA/grl54177.csv"))
    signed = {r["evidence_id"]: r for r in decisions if r["candidate_kind"] in ("upper", "lower")}
    require(sorted(int(r["s3_row"]) for r in signed.values()) ==
            [11, 19, 20, 21, 22, 23, 27, 32, 48, 53], "Different signed rows")
    extra = [i for i, r in signed.items() if not r["prior_kind"]]
    arms, _ = scenarios()
    require(set(arms) == {"inherited", "upper", "lower", "signed", "extra", "extra-public"},
            "Unexpected treatment")
    geometry, fingerprints = {}, {}
    total = 0
    for name, (blob, data) in arms.items():
        site = [r["EvidenceID"] for r in base] + (extra if name.startswith("extra") else [])
        src = rows(blob)
        require(site == [r["EvidenceID"] for r in src], name + " source order")
        d = data.canonical()
        require(sorted(d.row_ids.tolist()) == list(range(2, len(site) + 2)), name + " row IDs")
        require(len(np.unique(d.xy, axis=0)) == len(site), name + " duplicate position")
        require(np.all(d.log_sd == 0), name + " reading error terms")
        for j, n in enumerate(d.row_ids - 2):
            ident, r = site[n], src[n]
            if n < len(base):
                require(all(r[k] == base[n][k] for k in ("Lon", "Lat", "Vent Lon", "Vent Lat")), ident)
            if ident in signed:
                v = signed[ident]
                w = feed[int(v["feed_row"]) - 2]
                require((float(w["latitude"]), float(w["longitude"])) ==
                        (float(r["Lat"]), float(r["Lon"])), ident + " feed")
                key = v["candidate_kind"]
                target = float(v[key + "_cm"])
                event = name in (key, "signed", "extra") or (name == "extra-public" and key == "upper")
                expected = key if event else "measurement"
                minimum = name == "extra-public" and key == "lower"
            else:
                expected = base[n]["Kind"]
                target = float(base[n]["Thickness" if expected == "measurement" else "Lower_cm"])
                minimum = False
            require(abs(d.log_value[j] - math.log(target)) < 1e-14, ident + " log reading")
            if expected == "interval":
                require(abs(d.interval_log_upper[j] - math.log(float(base[n]["Upper_cm"]))) < 1e-14,
                        ident + " log upper")
            else:
                require(np.isnan(d.interval_log_upper[j]), ident + " spurious endpoint")
            flags = (d.censored[j], d.lower_censored[j], d.reported_minimum[j])
            require(flags == (expected != "measurement", expected in ("lower", "interval"), minimum),
                    ident + " event")
            total += 1
        g = Continuation.from_training(
            DEFAULT_CONTINUATION, d.xy, EarthDomain.wgs84(-41.330).axis_scale, d.xy
        )
        require(g.mode == "crosswind-polar", name + " geometry")
        require(geometry.setdefault(len(site), g) == g, name + " prior changed within roster")
        fingerprints[name] = sha256(blob).hexdigest()
    require(total == 1234, "Missing event")
    a, b = geometry[205], geometry[207]
    variance_gap = np.max(abs(np.array(a.upwind_variance) - b.upwind_variance))
    shape_tv = math.fsum(abs(np.exp(a.log_shape_prior) - np.exp(b.log_shape_prior))) / 2
    require(a.inner_radius_km == b.inner_radius_km and variance_gap > 0 and 0 < shape_tv < 1,
            "Check the geometry comparison")
    return dict(rows=total, inner_km=a.inner_radius_km, angular_sup=variance_gap,
                shape_prior_tv=shape_tv, inputs=fingerprints)


def clipped_integral(lo, hi):
    """Log probability of a standard normal band by direct scaled quadrature."""
    anchor = 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
    mass, _ = quad(lambda x: math.exp((anchor - x) * (anchor + x) / 2), lo, hi,
                   epsabs=2e-14, epsrel=1e-12)
    return math.log(mass) - .5 * (anchor**2 + math.log(2 * math.pi))


def tails():
    errors = []
    u = np.array([.1, .3, .8, .9])
    for lo, hi in [(-math.inf, -45.), (45., math.inf), (42., 42.0001), (-2., 1.), (-1., 5.)]:
        direct = clipped_integral(lo, hi)
        y = conditioning.bounded_normal(np.array(lo), np.array(hi), u)
        require(np.all((lo < y) & (y < hi)), "Tail completion")
        cdf = np.array([math.exp(clipped_integral(lo, x) - direct) for x in y])
        # In positive tails the inverse interpolates the survival function.
        gap = max(abs(cdf - (1 - u if lo > 0 else u)))
        score = LogMixture([1], [[0]], [[1]]).log_score(
            [hi if lo == -math.inf else lo], [True], [lo != -math.inf],
            [hi if math.isfinite(lo) and math.isfinite(hi) else np.nan],
        )[0]
        require(gap < 1e-8 and abs(score - direct) < 1e-8, "Tail likelihood or inverse")
        errors.append(dict(lo=str(lo), hi=str(hi), probability_error=gap, log_mass_error=score-direct))
    return errors


def phi(x):
    return math.exp(-.5 * x * x) / math.sqrt(2 * math.pi)


def normal_band(lo, hi):
    return .5 * (math.erfc(-hi / math.sqrt(2)) - math.erfc(-lo / math.sqrt(2)))


def integrate_shape(mean, loading, sd):
    """Observe one density and three bands after conditioning on a single Gaussian factor."""
    def integrand(z):
        mu = mean + z * loading
        obs = phi(z) * phi((.35 - mu[0]) / sd[0]) / sd[0]
        probs, first = [], []
        for k, (lo, hi) in enumerate([(-math.inf, .1), (-.1, math.inf), (-.8, .25)], 1):
            a, b = (lo - mu[k]) / sd[k], (hi - mu[k]) / sd[k]
            p = normal_band(a, b)
            probs.append(p)
            first.append(mu[k] * p + sd[k] * (phi(a) - phi(b)))
        # Unnormalized moments avoid division by tiny band probabilities.
        joint = math.prod(probs)
        return obs * np.array([joint, joint * .35] +
                              [first[i] * math.prod(probs[:i] + probs[i+1:]) for i in range(3)])

    estimate, error = quad_vec(integrand, -np.inf, np.inf, epsrel=1e-12, epsabs=1e-13)
    require(error < 1e-10 and estimate[0] > 0, "One-factor integration")
    return estimate


def check_completed(samples):
    require(samples.shape == (4096, 4) and np.all(np.isfinite(samples)), "Sample dimension or values")
    require(np.all(samples[:, 0] == .35), "Point reading changed")
    require(np.all(samples[:, 1] <= .1), "Upper event violated")
    require(np.all(samples[:, 2] >= -.1), "Lower event violated")
    require(np.all((-.8 <= samples[:, 3]) & (samples[:, 3] <= .25)), "Interval violated")


def comparison(correlated):
    """Check the regularized Gaussian hierarchy with two retained shapes."""
    data = Observations(
        np.column_stack((np.arange(4), np.arange(4))), [.35, .1, -.1, -.8], [0, 1, 1, 1],
        [.05, .2, .3, .1], np.arange(2, 6), [0, 0, 1, 1], [np.nan, np.nan, np.nan, .25],
    )
    mean = np.array([[0., .2, .3, .5], [.1, -.2, -.2, .3]])
    diagonal = np.array([.2, .6, .55, .42])
    loading = np.array([.45, .7, -.6, .4]) if correlated else np.zeros(4)
    noise = .3
    gram = np.diag(diagonal) + np.outer(loading, loading)
    group = SimpleNamespace(mean=mean, gram=gram, independent=noise)
    prior = np.array([.35, .65])
    parts = batched.evaluate_selected(data, [group], np.arange(2), (1, 2))
    scalar = conditioning.BedConditioner(data)
    screen = regional.screen(data, mean, gram, noise)
    ep = np.array([v["logz"] for _, _, v in parts])
    for j in range(2):
        reference = scalar.evaluate(0, gram, mean[j], noise)["logz"]
        require(abs(ep[j] - reference) < 1.e-11, "Scalar versus batched EP")

    sd = np.sqrt(diagonal + noise**2 + data.log_sd**2 + 1e-9)
    exact = np.stack([integrate_shape(m, loading, sd) for m in mean])
    discrepancy = np.max(abs(screen - np.log(exact[:, 0])))
    require(np.isfinite(discrepancy), "Nonfinite screen score")
    if correlated:
        require(discrepancy > .01, "Dependent control should distinguish the marginal screen")
    else:
        require(discrepancy < 1e-12, "Independent screen should agree with direct quadrature")
    # EP adds a separate 1e-11 diagonal term on the event rows only.
    sd[1:] = np.sqrt(sd[1:]**2 + 1e-11)
    exact = np.stack([integrate_shape(m, loading, sd) for m in mean])
    normalizer, *first = prior @ exact
    expected = np.array(first) / normalizer
    shape0 = prior[0] * exact[0, 0] / normalizer
    z = prior @ np.exp(ep)
    model = SimpleNamespace(data=data, parts=parts, weights=prior * np.exp(ep) / z)
    draws = []
    for seed in SEEDS:
        states, weights, diagnostics = conditioning.correction(model, 12, seed)
        y = np.stack([x for g, j, x in states])
        check_completed(y)
        require(np.all(weights >= 0) and abs(sum(weights) - 1) < 1e-12, "Weights")
        err = np.max(abs(weights @ y - expected))
        diff = math.log(z) + diagnostics["log_evidence_correction"] - math.log(normalizer)
        gap = sum(weights[[j == 0 for g, j, x in states]]) - shape0
        require(np.max([err, abs(diff), abs(gap)]) < .01,
                ("Correction mismatch", correlated, seed, err, diff, gap))
        draws.append(dict(seed=seed, mean_log_error=err, log_evidence_error=diff, shape_error=gap))
    return dict(screen_log_gap=discrepancy, draws=draws)


if __name__ == "__main__":
    print(json.dumps(dict(roster=roster(), tails=tails(), diagonal=comparison(False),
                          dependent=comparison(True)), indent=2, allow_nan=False))

