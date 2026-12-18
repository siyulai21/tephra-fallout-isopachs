"""Enclose the bulk volume below a thickness threshold on a released median grid."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.empirical_isopach.visualization.deposit_field import digest, read_grid

from .survey_extent import TAU, radial_integral


def restricted(r, values, mask, cutoff):
    """Integrate r exp(values) where mask < cutoff, both linear in each radial cell."""
    below = mask < cutoff
    change = below[1:] != below[:-1]
    fraction = np.zeros_like(mask[:-1])
    np.divide(cutoff - mask[:-1], np.diff(mask, axis=0), out=fraction, where=change)
    crossing = r[:-1, None] + fraction * np.diff(r)[:, None]
    y = values[:-1] + fraction * np.diff(values, axis=0)
    a = np.where(below[:-1], r[:-1, None], crossing)
    b = np.where(below[1:], r[1:, None], crossing)
    ya = np.where(below[:-1], values[:-1], y)
    yb = np.where(below[1:], values[1:], y)
    return radial_integral(a, b, ya, yb).sum()


def bounds(radii, log10_cm, level_cm, subdivisions):
    """Lower and upper km³ for a periodic log-bilinear grid, ignoring roundoff."""
    r, y = np.asarray(radii, float), np.asarray(log10_cm, float) * np.log(10.)
    if (r.ndim != 1 or len(r) < 2 or r[0] != 0 or not np.all(np.diff(r) > 0)
            or not np.isfinite(r).all() or y.ndim != 2 or not y.shape[1] or y.shape[0] != len(r)
            or not np.isfinite(y).all() or not 0 < level_cm < np.inf or subdivisions < 1):
        raise ValueError("Expected a finite polar grid, positive level and positive angular subdivision")
    threshold = np.log10(level_cm) * np.log(10.)
    following = np.roll(y, -1, axis=1)
    left = y
    low = high = 0.
    for i in range(1, subdivisions + 1):
        t = i / subdivisions
        right = (1 - t) * y + t * following
        # Bound log thickness at every radius by interpolating angular edge extrema.
        # Count the lower envelope only where even the upper one is below the level.
        lower = np.minimum(left, right)
        upper = np.maximum(left, right)
        low += restricted(r, lower, upper, threshold)
        high += restricted(r, upper, lower, threshold)
        left = right
    return np.array([low, high]) * (1.e-5 * TAU / (subdivisions * y.shape[1]))


def gauss_check(field, level_cm, order):
    """Direct tensor quadrature using the map reader, independent of radial integration."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    dr = np.diff(field.radii)[:, None]
    r = field.radii[:-1, None] + dr * nodes
    wr = (r * dr * weights).ravel()
    r = r.reshape(-1, 1)
    step = TAU / len(field.angles)
    total = thin = 0.
    for node, weight in zip(nodes, weights, strict=True):
        theta = field.angles + step * node
        cm = 10. ** field.at_xy(r * np.sin(theta) * field.axis, r * np.cos(theta) / field.axis)
        scale = weight * step * 1.e-5
        total += scale * (wr @ cm.sum(axis=1))
        thin += scale * (wr @ np.where(cm < level_cm, cm, 0.).sum(axis=1))
    return total, thin


def report(folder, level_cm=1., subdivisions=16, check_order=None):
    receipt = json.loads((folder / "deposit.json").read_bytes())
    path = folder / "median-grid.npz"
    if digest(path) != receipt["median_grid_sha256"]:
        raise ValueError("Grid differs from its publication receipt")
    field = read_grid(path)
    volume = bounds(field.radii, field.log10_cm, level_cm, subdivisions)
    result = dict(grid_sha256=receipt["median_grid_sha256"], level_cm=level_cm,
                  angular_subdivisions=subdivisions, below_km3=volume.tolist(),
                  fraction_of_map=(volume / receipt["median_map_volume_km3"]).tolist())
    if check_order is not None:
        total, thin = gauss_check(field, level_cm, check_order)
        result.update(gauss_order=check_order, gauss_map_km3=total, gauss_below_km3=thin)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Published wrapped-angular-covariance directory")
    parser.add_argument("--cm", type=float, default=1.)
    parser.add_argument("--subdivisions", type=int, default=16)
    parser.add_argument("--check-order", type=int, help="Also estimate by direct Gauss quadrature")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.cm, args.subdivisions, args.check_order), indent=2, allow_nan=False))
