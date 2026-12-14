"""Repeat the unrestricted oracle after independent radial orthogonalization."""

import argparse
from csv import DictReader
from io import BytesIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, transported_mean
from .calibration_design import EARTH, MODES
from .calibration_oracle import grid
from .calibration_oracle_radial import PRECISIONS, limits, matrices
from .calibration_oracle_rank import SENSITIVITY, TOLERANCE
from .calibration_oracle_report import ARCHIVE, report
from .calibration_receipts import require
from .calibration_representation import POWERS, full_basis, geometry, jobs, load
from .calibration_runs import STUDY, digest, write_json
from .calibration_snapshots import CANDIDATE, check_loaded

PLAN = STUDY / "representation/RADIAL.md"
PLAN_HASH = "52fbfb55840f1f5008f3d4f84215581f4533b4bc7a6a06156d0d46625762896f"
GRID = ["shape", "seed", "rings"]
GROUP = [*GRID, "mode"]
KEY = [*GROUP, "scale", "power"]
NAMES = ("radial", "radial-minima", "radial-resolution")


def identity(folder):
    require(digest(PLAN) == PLAN_HASH and PRECISIONS == (48, 80), "Changed radial protocol")
    sources = [Path(__file__), Path(__file__).with_name("calibration_oracle_radial.py")]
    return dict(protocol=PLAN_HASH, archive=digest(folder/ARCHIVE), primary=digest(folder/"receipt.json"),
                sources={p.name: digest(p) for p in sources})


def design_check(r):
    decimal = (max(r["orth_48"], r["orth_80"], r["reconstruction_48"], r["reconstruction_80"]) < 1.e-25
               and r["precision_difference"] < 1.e-18)
    projection = (r["rank"] == r["active"] and r["stable_condition"] < 1.e8
                  and r["pivot_difference"] <= TOLERANCE)
    drift = (max(r["replay"], r["outside"]) <= 1.e-10
             and max(abs(r["change"]), r["ball_limit"]) <= TOLERANCE)
    return decimal and projection and drift and r["relative_matrix_error"] <= 1.e-11


def evaluate(shape, seed, rings, data, saved):
    g = grid(shape, seed, rings)
    np.testing.assert_array_equal(g.radii, saved["radii"])
    contexts = geometry(data.xy)
    for i, scale in enumerate(SCALES):
        means = [transported_mean(g.points, EARTH.axis_scale, scale, c) for c in contexts]
        for j, power in enumerate(POWERS):
            x = full_basis(g, scale, power, contexts)
            pair = matrices(g, scale, power, contexts[0], x)
            for k, mode in enumerate(MODES):
                details = limits(saved["free"][i, j, k], g.residuals(means[k]), pair)
                require(np.isfinite(list(details.values())).all(), "Nonfinite radial diagnostics")
                yield dict(shape=shape, seed=seed, rings=rings, scale=scale, power=power, mode=mode,
                           passed=design_check(details), **details)


def calculate(folder, work, inputs, engine, primary):
    """Use a separate restart directory, starting from the worst primary controls."""
    check_loaded(CANDIDATE)
    work.mkdir(parents=True, exist_ok=True)
    quality = primary["floors"].groupby(GRID).agg({"passed": "min", "max_condition": "max"})
    order = quality.sort_values(["passed", "max_condition"], ascending=[True, False]).index
    registry = {(shape, seed, rings): (label, data) for label, shape, seed, rings, data in jobs(inputs)}
    require(set(order) == set(registry), "Primary quality grid mismatch")
    with ZipFile(folder/ARCHIVE) as archive:
        for key in order:
            label, data = registry[key]
            path = work/(label+".json")
            if path.exists():
                require(json.loads(path.read_text())["identity"] == engine, "Changed sensitivity settings")
                continue
            start = process_time()
            saved, _ = load(BytesIO(archive.read(label+".npz")))
            try:
                rows = list(evaluate(*key, data, saved))
                require(engine == identity(folder), "Source changed during radial calculation")
                write_json(path, dict(identity=engine, rows=rows))
                print(label, "complete, CPU s", round(process_time()-start, 2), flush=True)
            except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
                write_json(work/(label+".failure.json"), dict(identity=engine, reason=str(exc)))
                print(label, "failed", str(exc), flush=True)
    check_loaded(CANDIDATE)
    require(not list(work.glob("*.failure.json")), "Unresolved radial diagnostic")
    return pd.DataFrame(row for label, _ in registry.values()
                        for row in json.loads((work/(label+".json")).read_text())["rows"])


def summarize(rows):
    """Take envelopes before choosing winners, so near ties cannot invalidate the limits."""
    key = rows[0]
    old = min(rows, key=lambda r: (r["original_min"], r["scale"], r["power"], r["original_index"]))
    new = min(rows, key=lambda r: (r["stable_min"], r["scale"], r["power"], r["stable_index"]))
    lower = min(r["lower"] for r in rows)
    upper = min(r["upper"] for r in rows)
    original = old["original_min"]
    stable = new["stable_min"]
    limit = max(original-lower, upper-original)
    outside = max(0., lower-stable, stable-upper)
    old_id = (old["scale"], old["power"], old["original_index"])
    new_id = (new["scale"], new["power"], new["stable_index"])
    return dict(
        **{k: key[k] for k in GROUP},
        original_scale=old_id[0], original_power=old_id[1], original_index=old_id[2],
        stable_scale=new_id[0], stable_power=new_id[1], stable_index=new_id[2], changed=old_id != new_id,
        original_min=original, stable_min=stable, change=stable-original,
        lower=lower, upper=upper, outside=outside, free_limit=limit,
        over_tolerance=limit > TOLERANCE, over_resolution=limit > SENSITIVITY,
        ball_limit=max(r["ball_limit"] for r in rows),
        passed=(all(r["passed"] for r in rows) and outside <= 1.e-10 and abs(stable-original) <= TOLERANCE),
    )


def resolution(frame):
    for (shape, seed, mode), rows in frame.groupby(["shape", "seed", "mode"], sort=False):
        grids = rows.set_index("rings")
        require(set(grids.index) == {24, 48} and len(grids) == 2, "Missing radial resolution pair")
        original = float(grids.at[48, "original_min"]-grids.at[24, "original_min"])
        stable = float(grids.at[48, "stable_min"]-grids.at[24, "stable_min"])
        a, b = (abs(change) > SENSITIVITY for change in (original, stable))
        yield dict(shape=shape, seed=seed, mode=mode, original=original, stable=stable,
                   original_sensitive=a, stable_sensitive=b, changed=a != b)


def reconstruct(primary, frame):
    """Check the old rankings and flags, and reconstruct all minima and sensitivity intervals."""
    current = frame.set_index(KEY).sort_index()
    expected = primary["coupled"].set_index(KEY).sort_index()
    require(current.index.is_unique and expected.index.is_unique, "Repeated radial groups")
    require(current.index.equals(expected.index), "Changed radial group coverage")
    require(np.isfinite(current.to_numpy(dtype=float)).all(), "Invalid radial table")
    require(current.original_index.equals(expected.free_winner), "Different primary minimizers")
    require(current.active.equals(expected.active) and current["columns"].equals(expected["columns"]),
            "Different primary dimensions")
    np.testing.assert_allclose(current.original_min, expected.free_rms, rtol=1.e-13, atol=1.e-14)
    np.testing.assert_allclose(current.condition, expected.condition, rtol=1.e-12)
    np.testing.assert_allclose(current.change, current.stable_min-current.original_min, atol=1.e-14)
    require((current.passed == [design_check(r) for r in current.to_dict("records")]).all(),
            "Changed radial diagnostics")
    require(((current.lower <= current.original_min) & (current.original_min <= current.upper)
             & (current.lower-current.outside <= current.stable_min+1.e-14)
             & (current.stable_min <= current.upper+current.outside+1.e-14)).all(), "Invalid envelopes")
    floors = pd.DataFrame(summarize(group.to_dict("records")) for _, group in frame.groupby(GROUP, sort=False))
    checks = floors.set_index(GROUP).sort_index()
    published = primary["floors"].set_index(GROUP).sort_index()
    require(checks.index.equals(published.index), "Changed global radial coverage")
    np.testing.assert_allclose(checks.original_min, published.free_rms, rtol=1.e-13, atol=1.e-14)
    for suffix in ("index", "power", "scale"):
        require(checks["original_"+suffix].equals(published["free_"+suffix]), "Changed primary floor winner")
    return frame, floors, pd.DataFrame(resolution(floors))


def read_designs(handle):
    """Read 17-digit floats without rounding near ties between unrestricted projections."""
    types = {"mode": str, "shape": str, "passed": {"True": True, "False": False}.__getitem__}
    types.update(dict.fromkeys(("seed", "rings", "active", "columns", "rank", "original_index", "stable_index"), int))
    return pd.DataFrame({k: types.get(k, float)(v) for k, v in row.items()} for row in DictReader(handle))


def audit(folder, inputs, work):
    primary = report(folder, inputs)
    engine = identity(folder)
    if work is None:
        with (folder/"radial.csv").open() as handle:
            frame = read_designs(handle)
    else:
        frame = calculate(folder, work, inputs, engine, primary)
    tables = reconstruct(primary, frame)
    require([len(f) for f in tables] == [576, 72, 36], "Incomplete radial tables")
    files = {}
    for name, data in zip(NAMES, tables, strict=True):
        path = folder/(name+".csv")
        if work is None:
            pd.testing.assert_frame_equal(data, pd.read_csv(path),
                                          rtol=1.e-12, atol=1.e-14, check_dtype=False)
        else:
            data.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        files[path.name] = digest(path)
    receipt = folder/"radial.json"
    key = dict(identity=engine, files=files, passed=int(tables[1].passed.sum()))
    if work is None:
        require(json.loads(receipt.read_text()) == key, "Changed radial receipt")
    else:
        write_json(receipt, key)
    print(key["passed"], "of", len(tables[1]), "global minima passed numerical checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY / "synthetic/inputs.npz")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--work", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.inputs, args.work)
