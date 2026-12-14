"""Compare equal-budget contour integrals and check transfer under the frozen resolution plan."""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .calibration_design import EARTH, FIELDS, true_km3
from .calibration_metrics import LEVELS_CM
from .calibration_receipts import require
from .calibration_resolution import SHIFT, reference
from .calibration_runs import STUDY, digest, write_json

PLAN = "d8bab7a74996460f457dfd452ac1da4b298c66b4ce548caa699aade621da111c"
BUDGETS = (2048, 8192)
POINTS = ("sobol", "lattice")
RADII = ("log8", "log64", "rational", "mixture", "power")
BASE = "sobol-log8"
DESIGNS = tuple(product(BUDGETS, (f"{p}-{r}" for p in POINTS for r in RADII)))
ORIENTATIONS = np.random.Generator(np.random.PCG64(716111)).uniform(0., 2. * np.pi, 16)
SEEDS = np.arange(620003, 620035).reshape(16, 2)
SCALES = {"gaussian-2": 2., "gaussian-20": 20., "gaussian-200": 200.}
D = EARTH.rho_max
LEVELS = np.array(LEVELS_CM)


@lru_cache(maxsize=128)
def net(n, design, seed):
    if design == "sobol":
        return qmc.Sobol(2, scramble=True, seed=int(seed)).random_base2(int(np.log2(n))).T
    if design == "lattice":
        a, b = np.random.Generator(np.random.PCG64(int(seed))).random(2)
        g = 2 * int(n * (np.sqrt(5.) - 1.) / 4.) + 1
        indices = np.arange(n)
        return (indices + a) / n, (g * indices / n + b) % 1.
    raise ValueError(f"Unexpected point design {design}")


def radial(law, u):
    """Return radius and derivative dr/du for each inverse distribution."""
    scale = 128.
    c = D / (D + scale)
    if law in ("log8", "log64"):
        offset = 8. if law == "log8" else 64.
        h = np.log1p(D / offset)
        r = offset * np.expm1(h * u)
        return r, h * (r + offset)
    if law == "rational":
        return scale * c * u / (1. - c * u), scale * c / (1. - c * u)**2
    if law == "mixture":
        h = np.log1p(D / 8.)
        lo, hi = np.zeros_like(u), np.full_like(u, D)
        for _ in range(55):
            mid = (lo + hi) / 2.
            below = .5 * (np.log1p(mid / 8.) / h + mid / (mid + scale) / c) < u
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        r = (lo + hi) / 2.
        return r, 2. / (1. / ((r + 8.) * h) + scale / ((r + scale)**2 * c))
    if law == "power":
        return D * u**4, 4. * D * u**3
    raise ValueError(f"Unexpected radial law {law}")


def grid(n, method, seed):
    design, law = method.split("-")
    u, v = net(n, design, seed)
    r, dr = radial(law, u)
    return r, 2. * np.pi * v, 2. * np.pi * r * dr / n


def target(shape):
    """Reference areas by level, rotated IoUs by level and one total volume."""
    if shape in FIELDS:
        dense = reference(shape, 1536, .48)
        return (np.array([dense[q]["area_km2"] for q in LEVELS]),
                np.array([dense[q]["rotated_iou"] for q in LEVELS]), true_km3(shape))
    s = SCALES[shape]
    radius = s * np.sqrt(2. * np.log(100. / LEVELS))
    displacement = 12. * s * np.sin(SHIFT / 2.)
    angle = np.arccos(np.minimum(1., displacement / (2. * radius)))
    lens = radius**2 * (2. * angle - np.sin(2. * angle))
    area = np.pi * radius**2
    return area, lens / (2. * area - lens), 2. * np.pi * s**2 * 100. * 1e-5


def fields(shape, radius, theta, bearing):
    angle = theta[None, :] - bearing - np.array([0., SHIFT, -SHIFT])[:, None]
    if shape in FIELDS:
        return sum(np.exp(pulse.log_cm(radius[None, :], angle)) for pulse in FIELDS[shape])
    x = radius / SCALES[shape]
    distance2 = (x - 6.)**2 + 12. * x * (1. - np.cos(angle))
    return 100. * np.exp(-.5 * distance2)


def errors(values, weights, truth):
    """One row per level. Area and volume errors are relative. IoU errors are signed differences."""
    area, overlap, volume = truth
    real, *predicted = values[:, None, :] >= LEVELS[None, :, None]
    error = np.empty((len(LEVELS), 4))
    error[:, 0] = (real @ weights) / area - 1.
    for col, forecast in enumerate(predicted, 1):
        union = (real | forecast) @ weights
        # The true sets have positive area. A missing union makes the
        # complete paired RMS undefined and prevents a passing comparison.
        ratio = np.full_like(union, np.nan)
        np.divide((real & forecast) @ weights, union, out=ratio, where=union > 0.)
        error[:, col] = ratio - overlap
    error[:, 3] = (values[0] @ weights) * 1e-5 / volume - 1.
    return error


def experiment(designs, shapes):
    truth = {shape: target(shape) for shape in shapes}
    scores = np.empty((len(designs), len(ORIENTATIONS), 2, len(shapes), len(LEVELS), 4))
    area = np.empty(scores.shape[:3])
    for i, (n, method) in enumerate(designs):
        for j, bearing in enumerate(ORIENTATIONS):
            for k, seed in enumerate(SEEDS[j]):
                r, theta, w = grid(n, method, seed)
                area[i, j, k] = w.sum() / (np.pi * D**2) - 1.
                for p, shape in enumerate(shapes):
                    scores[i, j, k, p] = errors(fields(shape, r, theta, bearing), w, truth[shape])
        print(f"{n} {method} completed", flush=True)
    return dict(errors=scores, earth_area_errors=area, seeds=SEEDS, bearings=ORIENTATIONS,
                shapes=np.array(shapes), levels_cm=LEVELS, budgets=np.array([n for n, _ in designs]),
                methods=np.array([key for _, key in designs]))


def rms(values):
    return np.sqrt(np.mean(values**2))


def summary(raw):
    averaged = raw["errors"].mean(axis=2)
    for i, (n, method) in enumerate(zip(raw["budgets"], raw["methods"], strict=True)):
        for j, shape in enumerate(["all", *raw["shapes"]]):
            part = averaged[i] if j == 0 else averaged[i, :, j - 1]
            yield dict(
                points=n, method=method, shape=shape, iou_rmse=rms(part[..., 1:3]),
                unresolved_iou=int(np.isnan(part[..., 1:3]).sum()),
                iou_max_error=np.abs(part[..., 1:3]).max(),
                rotation_difference_rmse=rms(part[..., 1] - part[..., 2]),
                area_relative_rmse=rms(part[..., 0]), volume_relative_rmse=rms(part[..., 3]),
                max_earth_relative_error=np.abs(raw["earth_area_errors"][i]).max(),
            )


def choose(results):
    choices = {}
    for n in BUDGETS:
        all_shapes = results.loc[(results.points == n) & (results["shape"] == "all")].set_index("method")
        base = all_shapes.loc[BASE]
        allowed = all_shapes.loc[
            (all_shapes.max_earth_relative_error <= .01)
            & (all_shapes.volume_relative_rmse <= max(.01, 2. * base.volume_relative_rmse))
            & (all_shapes.iou_rmse <= .9 * base.iou_rmse)
        ]
        choices[str(n)] = str(allowed.iou_rmse.idxmin()) if len(allowed) else BASE
    return choices


def transfer_tests(results, choices):
    decisions = {}
    for n in BUDGETS:
        name = choices[str(n)]
        data = results.loc[results.points == n].set_index(["method", "shape"])
        base, selected = data.loc[BASE], data.loc[name]
        checks = {"pooled_iou": bool(selected.loc["all"].iou_rmse <= .9 * base.loc["all"].iou_rmse)}
        for shape in SCALES:
            a, b = selected.loc[shape], base.loc[shape]
            checks[f"{shape}_iou"] = bool(a.iou_rmse <= 1.1 * b.iou_rmse)
            checks[f"{shape}_volume"] = bool(a.volume_relative_rmse <= max(.02, 1.1 * b.volume_relative_rmse))
        decisions[str(n)] = dict(candidate=name, checks=checks, passed=name != BASE and all(checks.values()))
    return decisions


def stage(output, *, choices=None, run=False, recalculate=False):
    development = choices is None
    designs = DESIGNS if development else tuple((n, key) for n, key in DESIGNS if key in (BASE, choices[str(n)]))
    shapes = tuple(FIELDS if development else SCALES)
    label = "development" if development else "transfer"
    raw_file = output / f"{label}.npz"
    summary_file = output / f"{label}.csv"
    decision_file = output / ("selection.json" if development else "assessment.json")
    if run:
        require(not decision_file.exists(), f"A {label} decision already exists. Use a fresh directory.")
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw_file, **experiment(designs, shapes))
    with np.load(raw_file, allow_pickle=False) as f:
        raw = dict(f)
    for key, expected in (("shapes", shapes), ("seeds", SEEDS), ("bearings", ORIENTATIONS), ("levels_cm", LEVELS),
                          ("budgets", [n for n, _ in designs]), ("methods", [key for _, key in designs])):
        np.testing.assert_array_equal(raw[key], expected)
    require(raw["errors"].shape == (len(designs), 16, 2, len(shapes), 4, 4)
            and raw["earth_area_errors"].shape == (len(designs), 16, 2), "Missing quadrature diagnostics")
    require(np.isfinite(raw["errors"][..., [0, 3]]).all() and np.isfinite(raw["earth_area_errors"]).all()
            and not np.isinf(raw["errors"]).any(), "Invalid integration errors")
    if recalculate:
        repeated = experiment(designs, shapes)
        for key in ("errors", "earth_area_errors"):
            np.testing.assert_allclose(raw[key], repeated[key], rtol=1e-9, atol=1e-12)
    results = pd.DataFrame(summary(raw))
    decision = choose(results) if development else transfer_tests(results, choices)
    record = dict(plan_sha256=PLAN, raw_sha256=digest(raw_file), decision=decision)
    if not development:
        record["selection_sha256"] = digest(output / "selection.json")
    if run:
        results.to_csv(summary_file, index=False, float_format="%.12g", lineterminator="\n")
        write_json(decision_file, record)
    else:
        require(json.loads(decision_file.read_text()) == record, f"Changed {label} decision or trace")
        pd.testing.assert_frame_equal(results, pd.read_csv(summary_file), check_dtype=False, rtol=1e-10, atol=1e-12)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["development", "transfer", "verify", "recalculate"])
    parser.add_argument("--output", type=Path, default=STUDY / "resolution")
    args = parser.parse_args()
    require(digest(STUDY / "resolution/PLAN.md") == PLAN, "Changed experimental plan")
    selected = stage(args.output, run=args.step == "development", recalculate=args.step == "recalculate")
    if args.step != "development":
        stage(args.output, choices=selected, run=args.step == "transfer", recalculate=args.step == "recalculate")
