"""Measure numerical resolution of the frozen spatial tests against an independent contour integral."""

import argparse
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import i0

from .calibration_design import EARTH, FIELDS, SCRAMBLES, SEEDS, layout, true_log_cm, true_km3
from .calibration_inputs import read
from .calibration_metrics import LEVELS_CM
from .calibration_runs import STUDY

SHIFT = np.pi / 16  # Half one step of the 16-bearing model grid.


def interval(a, b, level):
    """Superlevel interval of a straight segment on [0, 1]."""
    left = np.zeros_like(a)
    right = (a >= level).astype(float)
    enters = (a < level) & (b >= level)
    leaves = (a >= level) & (b < level)
    left[enters] = (level - a[enters]) / (b[enters] - a[enters])
    right[enters] = 1.
    right[leaves] = (level - a[leaves]) / (b[leaves] - a[leaves])
    return left, right


def reference(shape, n, phase):
    """Integrate in area coordinates along each bearing. Retain every superlevel interval."""
    # The complete reference is rotation invariant. Use a different radial grid,
    # direct linear thickness, integer gamma survival and unscaled Bessel functions.
    if n % 32:
        raise ValueError("A rotation of 11.25 degrees must land on an angular grid point")
    d = EARTH.rho_max
    radius = 20. * np.expm1(np.linspace(0., np.log1p(d / 20.), n + 1))
    angle = (np.arange(n) + phase) * 2. * np.pi / n
    field = np.zeros((n + 1, n))
    for p in FIELDS[shape]:
        x = radius / p.scale
        k = p.concentration * radius * (1 - (radius / d)**2) / (radius + 15.)
        turn = np.deg2rad(p.offset + p.turn * radius / (radius + 50.))
        z = d / p.scale
        probability = 1. - np.exp(-z) * sum(z**i / factorial(i) for i in range(p.shape))
        norm = 2. * np.pi * p.scale**2 * factorial(p.shape - 1) * probability
        radial = 1e5 * p.volume * x**(p.shape - 2) * np.exp(-x) / norm
        field += (radial / i0(k))[:, None] * np.exp(k[:, None] * np.cos(angle - turn[:, None]))

    cell = np.pi * np.diff(radius**2) / n
    middle = .5 * (field[:-1] + field[1:])
    total = (cell @ middle.sum(axis=1)) * 1e-5
    rows = {}
    for level in LEVELS_CM:
        inside = field >= level
        full = inside[1:] & inside[:-1]
        # Interpolate linearly in squared radius. A partially filled cell goes
        # from the threshold at one end to the larger endpoint at the other.
        crossing = inside[:-1] != inside[1:]
        i, j = np.nonzero(crossing)
        a, b = field[i, j], field[i + 1, j]
        high = np.maximum(a, b)
        portion = cell[i] * (high - level) / np.abs(a - b)
        area = cell @ full.sum(axis=1) + portion.sum()
        volume = (cell @ (full * middle).sum(axis=1) + .5 * (portion @ (high + level))) * 1e-5
        # Rotation conserves area. Intersect the two radial intervals in each
        # boundary cell, including cells meeting two different boundaries.
        shift = n // 32
        shared = full & np.roll(full, shift, axis=1)
        i, j = np.nonzero(crossing | np.roll(crossing, shift, axis=1))
        l1, r1 = interval(field[i, j], field[i + 1, j], level)
        l2, r2 = interval(field[i, j - shift], field[i + 1, j - shift], level)
        width = np.maximum(0., np.minimum(r1, r2) - np.maximum(l1, l2))
        intersection = cell @ shared.sum(axis=1) + cell[i] @ width
        overlap = intersection / (2. * area - intersection)
        rows[level] = dict(area_km2=area, volume_km3=volume, total_km3=total, rotated_iou=overlap)
    return rows


def diagnostics(path):
    _, xy, weights = read(path)
    for shape in FIELDS:
        coarse = reference(shape, 768, .21)
        fine = reference(shape, 1536, .48)
        total = true_km3(shape)
        for seed in SEEDS:
            bearing = layout(seed)[0]
            fields = [np.exp(true_log_cm(shape, xy, bearing + drift)).reshape(weights.shape)
                      for drift in (0., SHIFT, -SHIFT)]
            for scramble, w, f, plus, minus in zip(SCRAMBLES, weights, *fields, strict=True):
                for level in LEVELS_CM:
                    target = fine[level]
                    mask = f >= level
                    area = w @ mask
                    volume = w @ (f * mask) * 1e-5
                    clockwise, anticlockwise = [
                        (w @ (mask & shifted)) / (w @ (mask | shifted))
                        for shifted in (plus >= level, minus >= level)
                    ]
                    yield dict(
                        shape=shape, seed=seed, scramble=scramble, level_cm=level,
                        true_total_km3=total, **target,
                        **{f"coarse_{k}": v for k, v in coarse[level].items()},
                        true_fraction_above=target["volume_km3"] / total,
                        nodes_inside=int(mask.sum()), probe_area_km2=area, probe_volume_km3=volume,
                        probe_total_km3=w @ f * 1e-5,
                        probe_iou_clockwise=clockwise, probe_iou_anticlockwise=anticlockwise,
                        relative_area_error=area / target["area_km2"] - 1.,
                        relative_volume_error=volume / target["volume_km3"] - 1.,
                    )


def table(release, verify=False):
    rows = pd.DataFrame(diagnostics(release / "inputs.npz"))
    path = release / "resolution.csv"
    if verify:
        pd.testing.assert_frame_equal(rows, pd.read_csv(path), rtol=1e-8, atol=1e-11, check_dtype=False)
    else:
        rows.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=STUDY / "synthetic")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    table(args.release, args.verify)
