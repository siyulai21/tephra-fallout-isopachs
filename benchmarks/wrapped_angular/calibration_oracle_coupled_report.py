"""Reconstruct coupled continuum lower bounds and all per-grid witness diagnostics."""

import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES
from .calibration_design import FIELDS, MODES, SEEDS, layout
from .calibration_oracle import norm_limit
from .calibration_oracle_cells import density_floor
from .calibration_oracle_coupled import SHAPE, identity, label
from .calibration_oracle_coupled_checks import formulas_ok
from .calibration_oracle_coupled_fit import checked
from .calibration_oracle_coupled_grid import PARTITIONS, SHAPE_COUNT, Grid, allowances
from .calibration_oracle_rank import describe, first_minimum, length
from .calibration_receipts import require
from .calibration_representation import POWERS, load
from .calibration_runs import STUDY, digest, write_json

ARCHIVE = "coupled.zip"
TOL = 1.e-7


def members():
    for n, m in PARTITIONS:
        for seed in SEEDS:
            for scale in SCALES:
                yield label(n, seed, scale), n, m, seed, scale


def package(work, output, engine):
    require(not list(work.glob("*.failure.json")), "Unresolved coupled generation failures")
    output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output, delete=False) as handle:
        temporary = Path(handle.name)
        with ZipFile(handle, "w") as archive:
            for name, *_ in members():
                signed = json.loads((work/(name+".json")).read_text())
                body = (work/(name+".npz")).read_bytes()
                require(signed["identity"] == engine and signed["sha256"] == sha256(body).hexdigest(),
                        "Changed generating record")
                archive.writestr(ZipInfo(name+".npz"), body)
    temporary.replace(output/ARCHIVE)


def unpack(record, arrays, key, engine):
    name, n, m, seed, scale = key
    require(record["identity"] == engine and record["name"] == name and record["rings"] == n
            and record["bearings"] == m and record["seed"] == seed and record["scale"] == scale
            and record["orientation"] == layout(seed)[0], "Changed coupled case identity")
    context = SimpleNamespace(inner_radius_km=record["inner"], support=record["support"],
                              upwind_variance=record["upwind"])
    grid = Grid(n, m).outer(context.inner_radius_km)
    require(grid.start == record["start"] and 0. < context.support <= 1.
            and len(context.upwind_variance) == 16 and all(0. <= v <= 1. for v in context.upwind_variance),
            "Changed continuation or inner omission")
    require(record["columns"] == 126 and len(record["checks"]) == np.prod(SHAPE)
            and set(arrays) == {"lower", "upper", "vectors"}, "Missing coupled diagnostics")
    for k, value in arrays.items():
        expected = 126 if k == "vectors" else SHAPE_COUNT
        require(value.shape == (*SHAPE, expected) and np.isfinite(value).all()
                and (k == "vectors" or value.min() >= 0.), "Bad coupled witnesses")
    return context, grid


def controls(info):
    manufactured = info["manufactured"]
    require([x["size"] for x in manufactured] == [2., .5]
            and np.shape(info["formula"]["transport"]) == (3, 4)
            and np.shape(info["formula"]["basis"]) == (2, 4)
            and np.shape(info["formula"]["truth"]) == (4,)
            and len(info["ratios"]) == 4, "Changed coupled controls")
    valid = formulas_ok(info["formula"])
    for item in manufactured:
        target = max(0., item["size"]-.75)*np.sinc(1./8)*np.sinc(1./32)
        passed = (abs(item["exact_low"]-target) <= TOL and abs(item["exact_high"]-target) <= TOL
                  and item["lower"]-TOL <= target <= item["upper"]+TOL)
        valid = valid and passed and item["passed"]
    return bool(valid)


@lru_cache(maxsize=24)
def densities(name, grid):
    values = density_floor(name, grid)
    require(np.all(np.isfinite(values)) and np.min(values) > 0., "Nonpositive coupled density floor")
    return values


def coverage(name, grid, seed, inner, ratio):
    fractions = grid.mass(name)
    weights = densities(name, grid)*(grid.h*grid.b)
    mass = float(weights.sum())
    valid = (0. < ratio <= 1.+1.e-10 and 0. < mass <= fractions["annulus_fraction"]+1.e-10
             and fractions["first_radius"] >= inner and fractions["inner_fraction"] > 0.
             and fractions["outer_fraction"] > 0.)
    return dict(shape=name, seed=seed, rings=grid.rings+grid.start, bearings=grid.bearings, inner_km=inner,
                floor_mass=mass, **fractions, ratio=ratio, passed=valid), weights.sum(axis=1)


def witnesses(diagnostics, radius, raw_low, raw_high, vector, offset, perturb):
    """Re-rank from the original bounds and independently reconstructed integration budgets."""
    lower = np.maximum(0., raw_low-(offset+perturb))
    upper = raw_high+(offset+perturb)
    i, k = first_minimum(lower), first_minimum(upper)
    d = diagnostics
    require(i == d["winner"] and abs(d["radius"]-radius) < 1.e-12 and abs(d["norm"]-length(vector)) < 1.e-10,
            "Changed design winner or radius")
    checks = d["direct"]
    indices = [e["index"] for e in checks]
    require(i in indices and len(indices) in (d["sensitive"], d["sensitive"]+1)
            and len(indices) == len(set(indices)) and min(indices) >= 0 and max(indices) < SHAPE_COUNT,
            "Missing direct dense check")
    direct_error = max(max(abs(e["low"]-raw_low[e["index"]]), abs(e["high"]-raw_high[e["index"]]))
                       for e in checks)
    require(abs(d["worst_gap"]-(raw_high-raw_low).max()) <= 1.e-12
            and abs(d["worst_crossing"]-(raw_low-raw_high).max()) <= 1.e-12,
            "Changed primal and support limits")
    keys = ("smallest_eigenvalue", "largest_eigenvalue", "asymmetry", "clipped", "smallest_square",
            "worst_gap", "worst_crossing", "maximum_norm", "cancellation_ratio")
    details = {key: d[key] for key in keys}
    passed = checked(details, radius) and direct_error <= TOL
    summary = dict(**details, radius=radius, norm=d["norm"], multiplier=d["multiplier"],
                   sensitive=d["sensitive"], direct=len(indices), direct_error=direct_error,
                   lower=lower[i], index=i, raw_lower=raw_low[i], raw_upper=raw_high[i],
                   truth_and_mean_error=offset[i], basis_error=perturb,
                   discrete_upper=upper[k], upper_index=k, passed=passed)
    return summary, lower, upper


def summaries(record, arrays, key, context, grid, valid):
    _, n, m, seed, scale = key
    radius = norm_limit(record["columns"])
    for f, name in enumerate(FIELDS):
        fractions, ring = coverage(name, grid, seed, record["inner"], record["control"]["ratios"][f])
        offset, perturb = allowances(grid, name, ring, scale, context, radius)
        for j, mode in enumerate(MODES):
            for k, power in enumerate(POWERS):
                index = f, j, k
                d = record["checks"][np.ravel_multi_index(index, SHAPE)]
                require((name, mode, power) == (d["field"], d["mode"], d["power"]), "Changed shape ordering")
                detail, low, high = witnesses(d, radius, arrays["lower"][index], arrays["upper"][index],
                                               arrays["vectors"][index], offset, perturb)
                detail["passed"] = bool(detail["passed"] and valid and fractions["passed"])
                row = dict(shape=name, seed=seed, rings=n, bearings=m, mode=mode,
                           scale=scale, power=power, **detail)
                yield fractions, row, low, high


def rank(group):
    """Minimize in scale, power and zero-based mean order, with explicit exact tie handling."""
    require([(r["scale"], r["power"]) for r, *_ in group] == [(s, p) for s in SCALES for p in POWERS],
            "Incomplete or reordered candidate class")
    lower = np.stack([lo for _, lo, _ in group])
    upper = np.stack([hi for _, _, hi in group])
    i, j = divmod(first_minimum(lower.ravel()), SHAPE_COUNT)
    k, l = divmod(first_minimum(upper.ravel()), SHAPE_COUNT)
    winner, top = group[i][0], group[k][0]
    require(winner["index"] == j and top["upper_index"] == l, "Changed coupled lower or upper winner")
    detail = {key: winner[key] for key in (
        "shape", "seed", "mode", "rings", "bearings", "scale", "power", "index", "lower", "raw_lower",
        "raw_upper", "truth_and_mean_error", "basis_error", "norm", "radius", "multiplier", "direct_error",
    )}
    passed = all(row["passed"] for row, *_ in group)
    return (dict(**detail, **describe(j), discrete_upper=top["discrete_upper"],
                 upper_scale=top["scale"], upper_power=top["power"], upper_index=l, passed=passed),
            lower, upper)


def combine(pair, grids):
    """Take maxima within a fixed shape before minimizing across shapes."""
    coarse, fine = (grids[n] for n, _ in PARTITIONS)
    (row0, low0, _), (row1, low1, high1) = (pair[n] for n, _ in PARTITIONS)
    shape = row0["shape"]
    small = densities(shape, coarse)
    start = 2*coarse.start-fine.start
    require(start >= 0, "Fine grid omits a coarse ring")
    children = densities(shape, fine)[start:].reshape(coarse.rings, 2, coarse.bearings, 2)
    density_ratio = float((small/children.min(axis=(1, 3))).max())
    mismatch = float(max(0., np.max(low0-high1)))
    joint = np.maximum(low0, low1)
    i, j = divmod(first_minimum(joint.ravel()), SHAPE_COUNT)
    scale, power = divmod(i, len(POWERS))
    maximum = float(joint[i, j])
    require(maximum >= max(row0["lower"], row1["lower"]), "Lost a grid lower endpoint")
    passed = row0["passed"] and row1["passed"] and density_ratio <= 1.+1.e-10 and mismatch <= TOL
    return dict(shape=shape, seed=row0["seed"], mode=row0["mode"], coarse_lower=row0["lower"],
                fine_lower=row1["lower"], continuum_lower=maximum, scale=SCALES[scale], power=POWERS[power],
                index=j, **describe(j), nesting_excess=mismatch, density_ratio=density_ratio,
                passed=passed, vacuous=maximum == 0.)


def reconstruct(output, engine):
    signatures, geometry, checks, grids, batches, areas = {}, {}, {}, {}, {}, {}
    designs = []
    with ZipFile(output/ARCHIVE) as archive:
        for key in members():
            name, n, m, seed, scale = key
            part = name+".npz"
            raw = archive.read(part)
            signatures[part] = sha256(raw).hexdigest()
            arrays, record = load(BytesIO(raw))
            context, grid = unpack(record, arrays, key, engine)
            info = record["control"]
            require(geometry.setdefault(str(seed), vars(context)) == vars(context), "Support changed by scale")
            require(checks.setdefault(f"{seed}-{n}", info) == info, "Inconsistent formula checks")
            require(grids.setdefault(seed, {}).setdefault(n, grid) == grid, "Changed annulus")
            for area, row, low, high in summaries(record, arrays, key, context, grid, controls(info)):
                where = row["shape"], seed, n
                require(areas.setdefault(where, area) == area, "Changed truth mass")
                batches.setdefault((row["shape"], seed, row["mode"]), {}).setdefault(n, []).append((row, low, high))
                designs.append(row)
        require(archive.namelist() == list(signatures), "Extra or reordered coupled records")

    results, pooled = [], []
    for (_, seed, _), group in batches.items():
        require(set(group) == {n for n, _ in PARTITIONS}, "Incomplete paired calculation")
        ranked = {n: rank(chunk) for n, chunk in group.items()}
        results.extend(detail for detail, *_ in ranked.values())
        pooled.append(combine(ranked, grids[seed]))
    data = dict(areas=list(areas.values()), designs=designs, grids=results, combined=pooled)
    require([len(x) for x in data.values()] == [24, 576, 72, 36], "Incomplete coupled tables")
    return {key: pd.DataFrame(rows) for key, rows in data.items()}, dict(
        identity=engine, signatures=signatures, geometry=geometry, checks=checks,
    )


def report(output, inputs, work=None):
    engine = identity(inputs)
    if work is not None:
        package(work, output, engine)
    data, receipt = reconstruct(output, engine)
    files = {ARCHIVE: digest(output/ARCHIVE)}
    for label, frame in data.items():
        path = output/("coupled-"+label+".csv")
        if work is None:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), check_dtype=False, rtol=1.e-11, atol=1.e-13)
        else:
            frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        files[path.name] = digest(path)
    receipt.update(source=digest(Path(__file__)), files=files)
    marker = output/"coupled.json"
    if work is not None:
        write_json(marker, receipt)
    require(receipt == json.loads(marker.read_text()), "Changed coupled numerical receipt")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY/"synthetic/inputs.npz")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    values = report(args.output, args.inputs, args.bundle)["combined"]
    print(int(values.passed.sum()), "of", len(values), "coupled lower bounds passed,",
          int(values.vacuous.sum()), "vacuous")
