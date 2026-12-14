"""Reconstruct continuous lower bounds and discrete cell limits from the projection archive."""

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
from .calibration_design import FIELDS, SEEDS, layout
from .calibration_oracle import ORDERS
from .calibration_oracle_cells import PARTITIONS, Cells, density_floor, truth_error
from .calibration_oracle_continuum import identity, label
from .calibration_oracle_dilution import TEMPLATES, model_error
from .calibration_oracle_rank import first_minimum
from .calibration_receipts import require
from .calibration_representation import load
from .calibration_runs import STUDY, digest, write_json

ARCHIVE = "continuum.zip"


def package(work, output, engine):
    output.mkdir(parents=True, exist_ok=True)
    require(not list(work.glob("*.failure.json")), "Unresolved continuum failures")
    with NamedTemporaryFile(dir=output, delete=False) as handle:
        temporary = Path(handle.name)
        with ZipFile(handle, "w") as archive:
            for n, _ in PARTITIONS:
                for seed in SEEDS:
                    key = label(n, seed)
                    record = json.loads((work/(key+".json")).read_text())
                    raw = (work/(key+".npz")).read_bytes()
                    require(record["identity"] == engine and record["sha256"] == sha256(raw).hexdigest(),
                            "Changed source cell projection")
                    archive.writestr(ZipInfo(key+".npz"), raw)
    temporary.replace(output/ARCHIVE)


@lru_cache(maxsize=8)
def densities(shape, cells):
    return density_floor(shape, cells)


def check_arrays(arrays, record, cells, seed, engine):
    require(record["identity"] == engine and record["name"] == label(cells.rings, seed)
            and record["seed"] == seed and record["rings"] == cells.rings
            and record["bearings"] == cells.bearings and record["orientation"] == layout(seed)[0],
            "Changed angular trial identity")
    require(len(record["upwind"]) == 16 and all(0. <= v <= 1. for v in record["upwind"]),
            "Unexpected upwind variances")
    require(set(arrays) == {"squared", "allowance", "condition"}, "Changed continuum arrays")
    for name, a in arrays.items():
        shape = (4, 2) if name == "condition" else (4, 2, TEMPLATES)
        require(a.shape == shape and np.isfinite(a).all() and (a >= 0.).all(), "Invalid projection arrays")
    require((arrays["condition"] >= 1.).all(), "Invalid Fourier condition")
    examples = record["controls"]["manufactured"]
    require([e["order"] for e in examples] == list(ORDERS), "Missing ninth harmonic control")
    for e in examples:
        passed = (abs(e["exact_projection"]-e["discrete"]) <= 1.e-12
                  and e["lower"]-1.e-12 <= e["discrete"] <= e["upper"]+1.e-12)
        require(passed == e["passed"], "Changed ninth harmonic control")
    analytic = record["controls"]["analytic"]
    require(np.shape(analytic["truth"]) == (4,) and np.shape(analytic["mean"]) == (3, 4)
            and np.shape(record["node_ratios"]) == (4,), "Missing formula or density controls")


def decode(index):
    """Choose the first reach in each six-way tie."""
    scale, part = divmod(index, 3*49)
    block, offset = divmod(part, 49)
    return SCALES[scale], block*294+offset


def limits(squared, allowance, weights, truth, model):
    """Apply the model and target allowances together before averaging in RMS."""
    row_mass = weights.sum(axis=1)
    eps = np.sqrt(row_mass @ (truth[:, None]+model[None, :])**2)
    residual = np.sqrt(squared)
    defect = np.sqrt(allowance)
    lower = np.maximum(0., residual-defect-eps)
    upper = residual+eps
    i, j = first_minimum(lower), first_minimum(upper)
    scale, index = decode(i)
    top_scale, top_index = decode(j)
    summary = dict(
        lower=lower[i], lower_scale=scale, lower_index=index,
        residual_at_lower=residual[i], gradient_limit_at_lower=defect[i], midpoint_limit_at_lower=eps[i],
        max_gradient_limit=defect.max(), max_midpoint_limit=eps.max(),
        discrete_upper=upper[j], discrete_upper_scale=top_scale, discrete_upper_index=top_index,
    )
    return summary, lower, upper


def measures(arrays, record, cells):
    context = SimpleNamespace(upwind_variance=record["upwind"])
    model = model_error(cells, context)
    sample = record["controls"]["analytic"]
    mean_error = np.max(sample["mean"])
    for i, shape in enumerate(FIELDS):
        weights = densities(shape, cells)*cells.h*cells.b
        mass = weights.sum()
        target = truth_error(shape, cells)
        check_truth = sample["truth"][i]
        node_ratio = record["node_ratios"][i]
        basic = (0. < mass <= 1. and (weights > 0.).all() and 0. < node_ratio <= 1.+1.e-10
                 and check_truth < 1.e-10 and mean_error < 1.e-8)
        diff = np.sqrt(arrays["squared"][i, 1])-np.sqrt(arrays["squared"][i, 0])
        excess = max(0., float(diff.max()))
        for j, order in enumerate(ORDERS):
            data, lower, upper = limits(arrays["squared"][i, j], arrays["allowance"][i, j],
                                        weights, target, model)
            condition = arrays["condition"][i, j]
            example = record["controls"]["manufactured"][j]
            passed = (basic and excess <= 1.e-9 and max(condition, example["condition"]) < 1.e11
                      and example["passed"] and (shape != "single" or data["lower"] <= 1.e-9))
            summary = dict(mass=mass, node_ratio=node_ratio, truth_error=check_truth,
                           mean_error=mean_error, condition=condition, order_excess=excess,
                           passed=bool(passed), **data)
            yield shape, order, summary, lower, upper


def nested(shape):
    small, large = [densities(shape, Cells(*sizes)) for sizes in PARTITIONS]
    rows, columns = small.shape
    children = large.reshape(rows, 2, columns, 2).min(axis=(1, 3))
    return float(np.max(small/children))


def combine(data):
    """The endpoint called discrete_upper never bounds a continuous approximation."""
    sizes = tuple(n for n, _ in PARTITIONS)
    for (shape, seed, order), records in data.items():
        require(set(records) == set(sizes), "Missing cell resolution")
        (first, low, _), (last, _, high) = [records[n] for n in sizes]
        ratio = nested(shape)
        excess = max(0., float((low-high).max()))
        bound = max(first["lower"], last["lower"])
        passed = first["passed"] and last["passed"] and ratio <= 1.+1.e-10 and excess <= 1.e-9
        yield dict(shape=shape, seed=seed, order=order, coarse_lower=first["lower"], fine_lower=last["lower"],
                   continuum_lower=bound, density_ratio=ratio, nesting_excess=excess, passed=passed,
                   vacuous=bool(bound == 0.))


def reconstruct(folder, engine):
    signatures, data, rows = {}, {}, []
    checks = {}
    with ZipFile(folder/ARCHIVE) as archive:
        for n, m in PARTITIONS:
            cells = Cells(n, m)
            for seed in SEEDS:
                name = label(n, seed)+".npz"
                raw = archive.read(name)
                signatures[name] = sha256(raw).hexdigest()
                arrays, header = load(BytesIO(raw))
                check_arrays(arrays, header, cells, seed, engine)
                common = dict(upwind=header["upwind"], controls=header["controls"])
                require(checks.setdefault(str(seed), common) == common, "Changed continuum support")
                for field, order, summary, lower, upper in measures(arrays, header, cells):
                    data.setdefault((field, seed, order), {})[n] = (summary, lower, upper)
                    rows.append(dict(shape=field, seed=seed, order=order, rings=n, bearings=m, **summary))
        require(sorted(archive.namelist()) == sorted(signatures), "Unexpected cell archive members")
    tables = {"continuum-grids": pd.DataFrame(rows), "continuum": pd.DataFrame(combine(data))}
    require([len(v) for v in tables.values()] == [48, 24], "Missing continuum tables")
    return tables, dict(identity=engine, members=signatures, checks=checks)


def report(output, inputs, work=None):
    engine = identity(inputs)
    if work is not None:
        package(work, output, engine)
    tables, receipt = reconstruct(output, engine)
    files = {ARCHIVE: digest(output/ARCHIVE)}
    for key, frame in tables.items():
        path = output/(key+".csv")
        if work is None:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1.e-11, atol=1.e-13, check_dtype=False)
        else:
            frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        files[path.name] = digest(path)
    receipt.update(source=digest(Path(__file__)), files=files)
    path = output/"continuum.json"
    if work is None:
        require(json.loads(path.read_text()) == receipt, "Changed continuum receipt")
    else:
        write_json(path, receipt)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY/"synthetic/inputs.npz")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    final = report(args.output, args.inputs, args.bundle)["continuum"]
    print(int(final.passed.sum()), "of", len(final), "continuum checks passed,", int(final.vacuous.sum()), "vacuous")
