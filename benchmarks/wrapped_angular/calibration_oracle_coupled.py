"""Evaluate the continuous coefficient-ball lower witness on the registered 12 layouts."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES
from .calibration_design import FIELDS, MODES, SEEDS, layout
from .calibration_oracle import norm_limit
from .calibration_oracle_continuum import identity as angular_identity, networks, truth_record
from .calibration_oracle_coupled_checks import check_formula
from .calibration_oracle_coupled_fit import dense, manufactured, products, right_side, solve
from .calibration_oracle_coupled_grid import (
    DILUTION, PARTITIONS, SHAPE_COUNT, Grid, allowances, angular, coefficients, corrections, radial_basis,
)
from .calibration_receipts import require
from .calibration_representation import POWERS, load, save
from .calibration_runs import STUDY, digest, write_json
from .calibration_snapshots import CANDIDATE, check_loaded

PLAN = STUDY/"representation/COUPLED.md"
PLAN_HASH = "86efbbfafd925be148eef54f5493b539f726adbbe9795688e2879c80e991f575"
SOURCES = ("coupled", "coupled_checks", "coupled_fit", "coupled_grid")
SHAPE = (len(FIELDS), len(MODES), len(POWERS))
CANCELLATION = 1.e-10


def identity(inputs):
    require(digest(PLAN) == PLAN_HASH and SHAPE == (4, 3, 2), "Changed coupled study")
    files = (Path(__file__).with_name(f"calibration_oracle_{key}.py") for key in SOURCES)
    return dict(plan=PLAN_HASH, angular=angular_identity(inputs), scripts={p.name: digest(p) for p in files},
                cancellation=CANCELLATION)


def peak_memory():
    """Linux peak resident size in KiB. Keep operational metadata out of the numerical receipts."""
    path = Path("/proc/self/status")
    if path.is_file():
        row = next((s for s in path.read_text().splitlines() if s.startswith("VmHWM:")), None)
        if row:
            return int(row.split()[1])
    return None


def label(n, seed, scale):
    return f"coupled-{n}-{seed}-{int(scale)}"


def unit(inputs, work, name, engine, action):
    path, marker = work/(name+".npz"), work/(name+".json")
    if marker.exists():
        signed = json.loads(marker.read_text())
        require(signed["identity"] == engine and signed["sha256"] == digest(path), "Changed coupled record")
    else:
        print(name, "starting", flush=True)
        start = process_time()
        arrays, details = action()
        require(all(np.isfinite(a).all() for a in arrays.values()), "Nonfinite witness")
        require(engine == identity(inputs), "Source changed during coupled study")
        save(path, arrays, dict(identity=engine, name=name, **details))
        write_json(marker, dict(identity=engine, sha256=digest(path)))
        print(name, "complete, CPU s", round(process_time()-start, 2), "peak KiB", peak_memory(), flush=True)
    arrays, details = load(path)
    require(details["identity"] == engine and details["name"] == name, "Changed coupled metadata")
    return arrays, details


def design_report(grid, name, scale, context, basis, result, data, correction):
    """Check every design's lower winner and all possible high-cancellation cases directly."""
    weights, angular_mean, target, scalar = data
    radius = norm_limit(len(basis.harmonic))
    offset, allowance = allowances(grid, name, weights.sum(axis=1), scale, context, radius)
    scores = np.maximum(0., result.low-(offset+allowance))
    winner = int(scores.argmin())
    direct = []
    special = np.flatnonzero(result.cancellation < CANCELLATION)
    for i in sorted({winner, *map(int, special)}):
        low, high = dense(weights, angular_mean, target, basis, scalar[:, :, i], correction[:, :, DILUTION[i]],
                          result.vectors[:, i], radius)
        direct.append(dict(index=i, low=low, high=high))
    return (dict(**result.diagnostics, radius=radius, winner=winner, direct=direct,
                 sensitive=len(special), norm=float(result.norms[winner]), multiplier=float(result.multipliers[winner])),
            result.vectors[:, winner])


def evaluate(full, seed, scale, contexts, raw, control):
    """One source scale in memory. Reuse the averages for four fields and three transports."""
    orientation = layout(seed)[0]
    grid = full.outer(contexts[0].inner_radius_km)
    directions = angular(grid, orientation)
    correction = corrections(grid, orientation, scale, contexts[0])
    bases = [radial_basis(grid, scale, power, contexts[0]) for power in POWERS]
    columns = len(bases[0].harmonic)
    radius = norm_limit(columns)
    scalar = [coefficients(grid, scale, mode) for mode in MODES]
    require([item.mode for item in contexts] == list(MODES), "Changed mode ordering")
    lower = np.empty((*SHAPE, SHAPE_COUNT))
    upper = np.empty_like(lower)
    vectors = np.empty((*SHAPE, columns))
    checks = []
    for f, name in enumerate(FIELDS):
        weights = raw["weights"][f, grid.start:]
        target = raw["means"][f, grid.start:]
        moments = products(weights, directions, target, correction)
        grams = [moments.gram(b) for b in bases]
        for m, mean in enumerate(scalar):
            first, square = moments.subtract_low_modes(mean)
            data = weights, directions, target, mean
            for p, basis in enumerate(bases):
                right = right_side(basis, first)
                result = solve(grams[p], right, square, radius)
                lower[f, m, p], upper[f, m, p] = result.low, result.high
                detail, vectors[f, m, p] = design_report(
                    grid, name, scale, contexts[m], basis, result, data, correction,
                )
                checks.append(dict(field=name, mode=MODES[m], power=POWERS[p], **detail))
    trace = dict(lower=lower, upper=upper, vectors=vectors)
    info = dict(seed=seed, scale=scale, rings=full.rings, bearings=grid.bearings, start=grid.start,
                orientation=orientation, columns=columns, checks=checks, control=control,
                support=contexts[0].support, inner=contexts[0].inner_radius_km,
                upwind=list(contexts[0].upwind_variance))
    return trace, info


def run(inputs, work):
    check_loaded(CANDIDATE)
    engine = identity(inputs)
    work.mkdir(parents=True, exist_ok=True)
    contexts = networks(inputs)
    examples = manufactured()
    formulas = {seed: check_formula(layout(seed)[0], contexts[seed]) for seed in SEEDS}
    print("Checked source", CANDIDATE, "protocol", PLAN_HASH, "peak KiB", peak_memory(), flush=True)
    for n, m in PARTITIONS:
        full = Grid(n, m)
        truth_name = f"coupled-truth-{n}"
        raw, header = unit(inputs, work, truth_name, engine, lambda: truth_record(full))
        for seed in SEEDS:
            control = dict(formula=formulas[seed], manufactured=examples, ratios=header["ratios"])
            for scale in SCALES:
                key = label(n, seed, scale)
                try:
                    unit(inputs, work, key, engine,
                         lambda: evaluate(full, seed, scale, contexts[seed], raw, control))
                except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
                    write_json(work/(key+".failure.json"), dict(identity=engine, reason=str(exc)))
                    print(key, type(exc).__name__, str(exc), flush=True)
    check_loaded(CANDIDATE)
    require(not list(work.glob("*.failure.json")), "Pending coupled failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY/"synthetic/inputs.npz")
    args = parser.parse_args()
    run(args.inputs, args.work)
