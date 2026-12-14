"""Reconstruct component rankings from archived errors, independent of the fitting loop."""

from math import fsum, sqrt

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, SHAPES
from .calibration_design import MODES
from .calibration_oracle import ORDERS, norm_limit
from .calibration_receipts import require
from .calibration_representation import MODELS, POWERS

TOLERANCE = 1.e-7
SENSITIVITY = .02
CONDITION = 1.e11


def first_minimum(values):
    """Ties use the first shape in the registered enumeration."""
    return min(range(len(values)), key=values.__getitem__)


def length(values):
    return sqrt(fsum(float(v)**2 for v in values))


def describe(index):
    """Decode a zero-based index among 3 × 294 transported shapes."""
    block, shape = divmod(index, len(SHAPES))
    reach, eccentricity, angle = SHAPES[shape]
    return dict(dilution=("ordinary", "finite", "long")[block], reach_km=reach,
                eccentricity=eccentricity, degrees=float(np.rad2deg(angle)))


def trace_check(raw, header):
    n = header["identity"]["rings"]
    d = 126 if header["support"] else 120
    design = (len(SCALES), len(POWERS), len(MODES))
    expected = dict(radii=(n,), ring_conditions=(3, n), angular=(len(SCALES), len(ORDERS), MODELS),
                    mean_checks=(len(SCALES), len(MODES)-1), free_beta=(*design, d), ball_beta=(*design, d))
    expected.update({key: (*design, MODELS) for key in ("free", "lower", "upper")})
    require(set(raw) == set(expected), "Unexpected ranking arrays")
    for key, shape in expected.items():
        array = raw[key]
        require(array.shape == shape and np.isfinite(array).all(), f"Invalid {key} array")
        if not key.endswith("_beta"):
            require((array >= 0.).all(), f"Negative error or diagnostic in {key}")
    require(np.all(np.diff(raw["radii"]) > 0.) and (raw["ring_conditions"] >= 1.).all(),
            "Invalid grid or condition numbers")
    require(len(header["components"]) == np.prod(design), "Incomplete model records")
    np.testing.assert_allclose(raw["radii"][[0, -1]],
                               [header["grid"]["min_radius_km"], header["grid"]["max_radius_km"]])


def coupled(raw, details, key):
    """Retain each global dual minimum, primal winner and largest per-component gap."""
    seen = set()
    for row in details:
        i = SCALES.index(row["scale"])
        j = POWERS.index(row["power"])
        k = MODES.index(row["mode"])
        label = (i, j, k)
        require(label not in seen, "Duplicate scale, power and transport")
        seen.add(label)
        free, lower, upper = [raw[name][label] for name in ("free", "lower", "upper")]
        a, b, c = map(first_minimum, (free, lower, upper))
        require(a == row["free_winner"] and c == row["ball_winner"], "Wrong stored winner")
        qbeta = raw["free_beta"][label]
        bbeta = raw["ball_beta"][label]
        require(row["columns"] == len(qbeta) == len(bbeta), "Wrong coefficient dimension")
        radius = norm_limit(len(qbeta))
        np.testing.assert_allclose(
            [row["qr_norm"], row["ball_norm"], row["radius"]],
            [length(qbeta), length(bbeta), radius], rtol=1.e-12, atol=1.e-12,
        )
        gaps = np.abs(upper-lower)
        g = first_minimum(-gaps)
        free_error = max(abs(row[name]-free[a]) for name in ("qr_direct_rms", "qr_pivot_rms"))
        ball_error = max(abs(row[name]-upper[c]) for name in ("model_rms", "ball_direct_rms"))
        free_ok = (row["condition"] < CONDITION and row["qr_rank"] == row["active"]
                   and free_error <= TOLERANCE)
        ball_ok = (max(row["ball_norm"], row["max_ball_norm"]) <= radius*(1.+1.e-10)
                   and ball_error <= TOLERANCE and row["multiplier"] > 0.
                   and np.max(lower-upper) <= TOLERANCE)
        yield dict(**key, **row, free_rms=free[a], lower_winner=b, ball_lower=lower[b], ball_upper=upper[c],
                   largest_gap=gaps[g], gap_index=g, free_difference=free_error, ball_difference=ball_error,
                   free_ok=bool(free_ok), ball_ok=bool(ball_ok))


def angular(raw, key):
    for i, scale in enumerate(SCALES):
        for j, order in enumerate(ORDERS):
            values = raw["angular"][i, j]
            a = first_minimum(values)
            yield dict(**key, scale=scale, order=order, angular_winner=a, angular_rms=values[a],
                       condition=raw["ring_conditions"][j+1].max(),
                       normalization_difference=raw["mean_checks"][i, 0],
                       taper_difference=raw["mean_checks"][i, 1])


def best_of(rows, metric, winner):
    return min(rows, key=lambda row: (row[metric], row["scale"], row.get("power", 0.), row[winner]))


def floors(raw, header):
    trace_check(raw, header)
    key = {k: header["identity"][k] for k in ("shape", "seed", "rings")}
    ring = list(angular(raw, key))
    full = list(coupled(raw, header["components"], key))
    winners = [best_of([r for r in ring if r["order"] == order], "angular_rms", "angular_winner")
               for order in ORDERS]
    a3, a8 = [x["angular_rms"] for x in winners]
    control = header["grid"]
    grid_ok = (control["radial_cdf_error"] < 1.e-10 and control["angular_relative_error"] < 1.e-8
               and control["weight_error"] <= 1.e-12 and control["smallest_bearing_mass"] > 0.)
    angular_ok = (grid_ok and raw["ring_conditions"].max() < CONDITION
                  and raw["mean_checks"].max() < 1.e-8 and a8 <= a3+TOLERANCE
                  and (key["shape"] != "single" or max(a3, a8) < 1.e-8))
    models = []
    for mode in MODES:
        group = [row for row in full if row["mode"] == mode]
        q = best_of(group, "free_rms", "free_winner")
        b = best_of(group, "ball_upper", "ball_winner")
        lower = min(row["ball_lower"] for row in group)
        free_ok = grid_ok and all(row["free_ok"] for row in group)
        ball_ok = (grid_ok and all(row["ball_ok"] for row in group)
                   and abs(b["ball_upper"]-lower) <= TOLERANCE)
        nested = a8 <= q["free_rms"]+TOLERANCE and q["free_rms"] <= b["ball_upper"]+TOLERANCE
        models.append(dict(
            **key, mode=mode, angular3=a3, angular8=a8, free_rms=q["free_rms"], ball_lower=lower,
            ball_upper=b["ball_upper"], angular_ok=bool(angular_ok), free_ok=bool(free_ok),
            ball_ok=bool(ball_ok), nested=bool(nested), support=header["support"], inner_km=header["inner_km"],
            free_index=q["free_winner"], free_scale=q["scale"], free_power=q["power"],
            free_norm=q["qr_norm"], ball_index=b["ball_winner"], ball_scale=b["scale"],
            ball_power=b["power"], ball_norm=b["ball_norm"], radius=b["radius"],
            max_condition=max(row["condition"] for row in group),
            max_gap=max(row["largest_gap"] for row in group),
            **{f"ball_{k}": v for k, v in describe(b["ball_winner"]).items()},
            **{f"free_{k}": v for k, v in describe(q["free_winner"]).items()},
        ))
    constant = abs(models[0]["free_rms"]-models[1]["free_rms"])
    for row in models:
        if row["mode"] in MODES[:2] and constant > TOLERANCE:
            row["free_ok"] = False
        row["passed"] = all(row[k] for k in ("angular_ok", "free_ok", "ball_ok", "nested"))
    checks = dict(
        **key, **control, grid_ok=bool(grid_ok), max_ring_condition=raw["ring_conditions"].max(),
        max_mean_difference=raw["mean_checks"].max(), unrestricted_constant_difference=constant,
        failed_qr=sum(not row["free_ok"] for row in full),
        failed_ball=sum(not row["ball_ok"] for row in full),
        passed=all(r["passed"] for r in models),
    )
    return dict(grids=[checks], angular=ring, coupled=full, floors=models)


def refinement(rows):
    groups = {}
    for row in rows:
        label = tuple(row[k] for k in ("shape", "seed", "mode"))
        by_size = groups.setdefault(label, {})
        require(row["rings"] not in by_size, "Duplicate resolution")
        by_size[row["rings"]] = row
    for (shape, seed, mode), by_size in groups.items():
        require(set(by_size) == {24, 48}, "Incomplete resolution pair")
        low, high = by_size[24], by_size[48]
        record = dict(shape=shape, seed=seed, mode=mode, passed=low["passed"] and high["passed"])
        for name in ("angular3", "angular8", "free_rms", "ball_lower", "ball_upper"):
            change = float(high[name]-low[name])
            record[f"change_{name}"] = change
            record[f"sensitive_{name}"] = abs(change) > SENSITIVITY
        yield record
