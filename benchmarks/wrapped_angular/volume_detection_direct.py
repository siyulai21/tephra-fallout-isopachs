"""Check the conditional information by integrating both normalized densities.

This uses the fixed fields, without the primary divergence, score or search.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtr, roots_legendre

from .volume_detection import HERE, fields

TAU = np.log(0.2)
SCALE = 0.4
STAGES = ("binary", "reported", "exact")
SUBSETS = {"inner": np.arange(72), "outer": np.arange(72, 96), "all": np.arange(96)}


def require(value, explanation):
    if not value:
        raise ValueError(explanation)


def conditional(m, n, h, nodes, weights):
    """Return indicator, above/below conditional contributions in station order."""
    u = (TAU - m) / SCALE
    v = (TAU - n) / SCALE - h
    left, right = ndtr(u), ndtr(-u)
    contrast = log_ndtr(u) - log_ndtr(v)
    reverse = log_ndtr(-u) - log_ndtr(-v)
    label = left * contrast + right * reverse

    def integrate(lo, hi, offset, mass):
        # Standardize only the integration variable. Evaluate log densities
        # from each mean and its own truncation probability.
        z = (lo + hi)[:, None] / 2 + ((hi - lo) / 2)[:, None] * nodes
        y = m[:, None] + z * SCALE
        probability = ((hi - lo) / 2)[:, None] * weights * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        require(np.max(np.abs(probability.sum(axis=1) - mass)) < 1e-11, "Branch mass")
        a = -0.5 * ((y - m[:, None]) / SCALE) ** 2
        b = -0.5 * ((y - n[:, None] - SCALE * h) / SCALE) ** 2
        return (probability * (a - b - offset[:, None])).sum(axis=1)

    require(np.all(np.abs(u) < 30), "Expand integration range")
    bound = np.full_like(u, 32.0)
    return np.column_stack((label, integrate(u, bound, reverse, right), integrate(-bound, u, contrast, left)))


def read(path, name, layout, truth):
    with (path / f"{name}.csv").open(encoding="ascii") as f:
        return [r for r in csv.DictReader(f) if int(r["layout"]) == layout and int(r["truth"]) == truth]


def replay(path=HERE, order=192):
    data = fields()
    grid = roots_legendre(order)
    worst = sum_error = minimum_error = 0.0
    stations = minima = 0
    for s, t in data:
        m, n = np.asarray(data[s, t]), np.asarray(data[s, 1 - t])
        raw = read(path, "stations", s, t)
        shifts = read(path, "shifts", s, t)
        summary = read(path, "profiled", s, t)
        require([int(r["site_index"]) for r in raw] == list(range(96)), "Station count")
        require(len(shifts) == 9 and len(summary) == 3, "Profile count")
        known = np.array([[float(r[k]) for k in ("binary", "depth", "below")] for r in raw])
        observed = conditional(m, n, 0.0, *grid)
        difference = np.abs(known - observed)
        require(np.all(difference < 1e-10), "Conditional integration")
        worst = max(worst, float(difference.max()))
        stations += len(known)
        for name, ix in SUBSETS.items():
            sum_error = max(sum_error, float(difference[ix].sum(axis=0).max()))
            (profile,) = [r for r in summary if r["mask"] == name]

            def cost(h, k):
                return conditional(m[ix], n[ix], h, *grid)[:, : k + 1].sum()

            # Search over a fixed box strictly containing all station optima.
            require(np.max(np.abs(m[ix] - n[ix])) / SCALE < 4.0, "Change search limits")
            for j, label in enumerate(STAGES):
                (row,) = [r for r in shifts if r["mask"] == name and r["experiment"] == label]
                answer = minimize_scalar(
                    cost, bounds=(-4.0, 4.0), args=(j,), method="bounded", options={"xatol": 1e-11}
                )
                require(answer.success and np.isfinite(answer.fun), "Minimizer failed")
                err = abs(float(answer.fun) - float(row["minimum"]))
                require(err < 1e-8, "Alternative minimizer")
                minimum_error = max(minimum_error, err)
                minima += 1
                if label == "reported":
                    # Recreate the three station terms at the signed reported
                    # optimum. Only the conditional detected term is also stored
                    # as a sum, so compare to the primary evaluator per station.
                    from .volume_detection import position, station, terms

                    h = float(row["h"])
                    alt = conditional(m[ix], n[ix], h, *grid)
                    ref = [terms(station(position(float(m[i]), float(n[i])), h)) for i in ix]
                    local = np.array([[r[k] for k in ("binary", "depth", "below")] for r in ref])
                    delta = np.abs(alt - local)
                    require(np.all(delta < 1e-10), "Conditional integration at shifted means")
                    worst = max(worst, float(delta.max()))
                    sum_error = max(
                        sum_error,
                        float(delta.sum(axis=0).max()),
                        abs(alt[:, 1].sum() - float(profile["conditional"])),
                    )
                    stations += len(ix)
    require((stations, minima) == (1728, 54) and sum_error < 1e-8, "Incomplete checks or aggregation error")
    return stations, minima, worst, float(sum_error), minimum_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=HERE)
    parser.add_argument("--order", type=int, default=192)
    args = parser.parse_args()
    count, n, local, group, shift = replay(args.path, args.order)
    print(f"{count} station checks, {n} rival shifts. Maximum differences in nats")
    print(f"station {local:.4g}, summed {group:.4g}, optimum {shift:.4g}")


if __name__ == "__main__":
    main()
