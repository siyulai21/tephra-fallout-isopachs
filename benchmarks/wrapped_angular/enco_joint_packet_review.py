"""Post hoc review of the 1,785 historical stored-mixture probability ranges.

Read the archived arrays directly. The sole shared model dependency
provides the deterministic means and basis rows. Use the serialized
covariance group and mean-shape pair to identify slots sharing one label.
No bounded-report or original posterior recomputation is involved.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import erfc, roots_legendre

from src.empirical_isopach.models.wrapped_angular import geometry as geo


PROBES = Path(__file__).resolve().parents[2]/"comparisons/wrapped-angular-covariance/calibration/screen/marginals"
ROLES = ("near-measured", "far-measured", "vent", "angular-gap", "exterior-gap")
CUTS = ("0.5-cm", "2-cm", "8-cm", "32-cm", "q0.025", "q0.5", "q0.975")
PAIRS = list(combinations(range(5), 2))
ORDER_GUARD = 1.e-10
INTERVAL_GUARD = 1.e-8


def read(path, slug=None):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if slug is not None:
        rows = [r for r in rows if r.get("survey", r.get("slug")) == slug]
    return rows


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def grid(n):
    x, w = roots_legendre(n)
    u = .5*(x+1.)
    return 2.*u-u*u, (1.-u)*w/(2.*np.pi)


def correction(a, b, rho, weights, n):
    """Weighted bivariate probability minus the product within each slot.

    The CDF derivative in rho equals the bivariate normal density at
    (a,b). Substitute rho=sin(theta) and integrate from zero to the
    slot's signed angle. The map 2u−u² resolves the final endpoint.
    """
    if (a.shape != b.shape or a.ndim != 2 or len(a) != len(weights) or weights.shape != rho.shape
            or not all(np.isfinite(x).all() for x in (a, b, weights, rho))
            or np.any(np.abs(rho) >= 1.) or np.any(weights < 0.)):
        raise ValueError("Invalid slot score or correlation")
    alpha = np.arcsin(rho)
    t, w = grid(n)
    den = np.sin(alpha[:, None]*t[None, :])
    if not np.all(abs(den) < 1.):
        raise ArithmeticError("Angular quadrature node at singularity")
    minus, plus = .25*(a-b)**2, .25*(a+b)**2
    result = np.zeros(a.shape)
    for j, weight in enumerate(w):
        arg = minus/(1.-den[:, j, None])+plus/(1.+den[:, j, None])
        result += weight*np.exp(-arg)
    return (weights*alpha)@result


def compare(r, key, value):
    low, high = [float(r[key+"_"+e]) for e in ("low", "high")]
    if not (np.isfinite([low, high, value]).all() and low <= high):
        raise ValueError("Invalid archived range or replayed probability")
    return float(max(0., low-value, value-high))


def scores_from_archive(packet, xy, levels, *, repeat_axis):
    with np.load(packet, allow_pickle=False) as a:
        if str(a["continuation"]) != geo.CROSSWIND_POLAR or str(a["covariance"]) != "wrapped":
            raise ValueError("Different physical model")
        law = geo.Continuation(str(a["continuation"]), float(a["inner_radius_km"]),
                               tuple(a["upwind_variance"]), 0.)
        # sites.csv records the planar disk coordinates AFTER adjustment
        # by [1/axis,axis]. The native evaluators can take these directly
        # at unit axis. Applying the adjustment again reproduces the first
        # review's coordinate error and is a separate negative control.
        axis = float(a["axis"]) if repeat_axis else 1.
        w = a["weights"]
        if not np.all(w > 0.) or not abs(w.sum()-1.) < 1.e-10:
            raise ValueError("Unexpected slot mass")
        w /= w.sum()
        slot = np.full(len(w), -1, dtype=int)
        scores = np.full((len(w), 5, 7), np.nan)
        rho = np.full((len(w), 10), np.nan)
        for j, (scale, amplitude, power) in enumerate(a["designs"]):
            index, shape = a[f"index_{j}"], a[f"shape_{j}"]
            mu, c = a[f"beta_{j}"], a[f"covariance_{j}"]
            if (not np.all((index >= 0) & (index < len(w))) or len(np.unique(index)) != len(index)
                    or not np.all(slot[index] == -1) or not np.all((shape >= 0) & (shape < 882))):
                raise ValueError("Inconsistent slot labels")
            # Group numbers are used as opaque identifiers. Dispense
            # with covariance matching and verify the total label count.
            slot[index] = j*882+shape
            basis = geo.basis(xy, axis, scale, amplitude, power, "wrapped", law)
            offset = geo.transported_mean(xy, axis, scale, law)
            cov = basis@(c@basis.T)
            sd = np.sqrt(cov.diagonal())
            if not np.all(sd > 1.e-6):
                raise ArithmeticError("Clipped or invalid marginal dispersion")
            rho[index] = [cov[h, k]/(sd[h]*sd[k]) for h, k in PAIRS]
            scores[index] = ((offset[shape]+(basis@mu.T).T)[:, :, None]-levels)/sd[:, None]
    if np.any(slot < 0) or not np.isfinite(scores).all() or not np.max(abs(rho)) < 1.:
        raise ArithmeticError("Incomplete or singular historical pairs")
    return w, slot, scores, rho


def verify(root, folder, survey, *, repeat_axis=False):
    slug = survey["slug"]
    if slug not in ("mocho-enco", "mocho-huilo", "sakurajima-satsuma"):
        raise ValueError("Unregistered survey")
    sites = PROBES/"sites.csv"
    cuts = PROBES/"thresholds.csv"
    locations = {r["role"]: r for r in read(sites, slug)}
    xy = np.array([[float(locations[s][loc]) for loc in ("east_km", "north_km")] for s in ROLES])
    radius = np.array([float(locations[s]["radius_km"]) for s in ROLES])
    if not np.allclose(np.linalg.norm(xy, axis=1), radius, atol=1.e-10, rtol=0.):
        raise ValueError("Different disk coordinates")
    thresholds = {(r["role"], r["threshold"]): float(r["log_threshold_cm"]) for r in read(cuts, slug)}
    levels = np.array([[thresholds[r, t] for t in CUTS] for r in ROLES])
    packet = root/"eruptions"/slug/"results/wrapped-angular-covariance/posterior.npz"
    fingerprint = digest(packet)
    if fingerprint != survey["posterior_sha256"]:
        raise ValueError("Changed posterior packet")
    w, slot, scores, rho = scores_from_archive(packet, xy, levels, repeat_axis=repeat_axis)
    location = .5*erfc(-scores/np.sqrt(2.))
    local = np.tensordot(w, location, axes=(0, 0))
    bins, serial = np.unique(slot, return_inverse=True)
    if len(bins) != int(survey["unique_labels"]) or len(w) != int(survey["slots"]):
        raise ValueError("Unexpected label or slot count")
    mass = np.bincount(serial, weights=w)
    per_label = np.zeros((len(bins), 5, 7))
    for j, role in enumerate(ROLES):
        for k, cut in enumerate(CUTS):
            per_label[:, j, k] = np.bincount(serial, weights=w*location[:, j, k])/mass
    samples = {(r["role"], r["threshold"]): r for r in read(folder/"marginals.csv", slug)}
    errors = {"local": [compare(samples[r, t], "q", local[j, k])
                        for j, r in enumerate(ROLES) for k, t in enumerate(CUTS)]}
    records = {(r["first"], r["second"], r["threshold"]): r for r in read(folder/"pairs.csv", slug)}
    top_order, max_error = 0, 0.
    for j, (x, y) in enumerate(PAIRS):
        a, b = scores[:, x], scores[:, y]
        prev = correction(a, b, rho[:, j], w, 16)
        for n in (32, 64, 128):
            diff = correction(a, b, rho[:, j], w, n)
            err = np.max(abs(prev-diff))
            if err < ORDER_GUARD:
                break
            prev = diff
        max_error = max(max_error, err)
        top_order = max(top_order, n)
        independent = local[x]*local[y]
        shared_label = mass@(per_label[:, x]*per_label[:, y])
        shared_completion = w@(location[:, x]*location[:, y])
        joint = shared_completion+diff
        values = dict(i=independent, l=shared_label, h=shared_completion, j=joint, d=joint-independent,
                      label=shared_label-independent, completion=shared_completion-shared_label, residual=diff)
        for k, cut in enumerate(CUTS):
            record = records[ROLES[x], ROLES[y], cut]
            for key, v in values.items():
                errors.setdefault(key, []).append(compare(record, "q_"+key, v[k]))
    largest = max(max(x) for x in errors.values())
    return dict(slug=slug, repeat_axis=repeat_axis, slots=len(w), labels=len(bins),
                largest_abs_correlation=np.max(abs(rho)),
                maximum_order=top_order, order_error=max_error,
                intervals=sum(map(len, errors.values())), largest_miss=largest,
                **{"miss_"+name: max(v) for name, v in errors.items()},
                passed=bool(max_error < ORDER_GUARD and largest <= INTERVAL_GUARD),
                posterior_sha256=fingerprint, sites_sha256=digest(sites), thresholds_sha256=digest(cuts),
                pairs_sha256=digest(folder/"pairs.csv"), marginals_sha256=digest(folder/"marginals.csv"),
                surveys_sha256=digest(folder/"surveys.csv"), geometry_sha256=digest(Path(geo.__file__)),
                review_sha256=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "input", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--repeat-axis", action="store_true",
                        help="Reproduce the initial coordinate failure as a negative control")
    args = parser.parse_args()
    start = process_time()
    results = [verify(args.root, args.input, r, repeat_axis=args.repeat_axis)
               for r in read(args.input/"surveys.csv")]
    if len(results) != 3 or len({r["slug"] for r in results}) != 3:
        raise ValueError("Missing study survey")
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    if any(r["intervals"] != 595 or r["order_error"] >= ORDER_GUARD for r in results):
        raise ArithmeticError("Incomplete or numerically unresolved packet replay")
    if args.repeat_axis:
        if not all(r["miss_local"] > INTERVAL_GUARD for r in results):
            raise ArithmeticError("Negative coordinate control did not reproduce the original discrepancy")
        print("Double scaling rejected in all surveys. Maximum miss", max(r["largest_miss"] for r in results),
              "CPU s", process_time()-start)
        return
    if not all(r["passed"] for r in results):
        raise ArithmeticError("Check archived packet replay before interpreting any probabilities")
    print("1785 stored intervals checked. Maximum miss", max(r["largest_miss"] for r in results),
          "CPU s", process_time()-start)


if __name__ == "__main__":
    main()
