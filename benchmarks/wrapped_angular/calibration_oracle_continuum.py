"""Evaluate the registered continuum angular bounds without opening fitted surveys."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from .calibration_design import FIELDS, SEEDS, layout
from .calibration_oracle import ORDERS
from .calibration_oracle_cells import PARTITIONS, CellTruth, Cells, cell_truth
from .calibration_oracle_dilution import TEMPLATES, formula_checks, manufactured, model_chunk, projection
from .calibration_oracle_report import constants
from .calibration_receipts import require
from .calibration_representation import geometry, jobs, load, save
from .calibration_runs import STUDY, digest, write_json
from .calibration_snapshots import CANDIDATE, EXPECTED, check_loaded

PLAN = STUDY/"representation/CONTINUUM.md"
PLAN_HASH = "69a5321d65f07b6da8a495f0b7c96d427695d562a505e4d30f05b519dd436ef6"
SOURCES = ("design", "inputs", "oracle_cells", "oracle_dilution", "oracle_continuum", "representation")


def identity(inputs):
    constants()
    require(digest(PLAN) == PLAN_HASH, "Changed continuum protocol")
    files = [Path(__file__).with_name(f"calibration_{key}.py") for key in SOURCES]
    return dict(plan=PLAN_HASH, inputs=digest(inputs), model=CANDIDATE, snapshot=EXPECTED[CANDIDATE],
                sources={p.name: digest(p) for p in files})


def networks(inputs):
    """The annulus uses only the known training coordinates, common across the four shapes."""
    sites = {}
    for _, _, seed, _, data in jobs(inputs):
        original = sites.setdefault(seed, data.xy)
        np.testing.assert_array_equal(data.xy, original)
    require(set(sites) == set(SEEDS), "Changed inspected layouts")
    return {seed: geometry(sites[seed]) for seed in SEEDS}


def truth_record(cells):
    truths = [cell_truth(name, cells) for name in FIELDS]
    raw = {key: np.stack([getattr(t, key) for t in truths]) for key in ("means", "weights", "error")}
    return raw, dict(ratios=[t.node_ratio for t in truths])


def inspect(inputs, work, name, engine, action):
    """Revisit only intact, matching source records after an interruption."""
    path = work/(name+".npz")
    receipt = work/(name+".json")
    if receipt.exists():
        record = json.loads(receipt.read_text())
        require(record["sha256"] == digest(path) and record["identity"] == engine, "Changed cell record")
    else:
        start = process_time()
        arrays, details = action()
        require(all(np.isfinite(a).all() for a in arrays.values()), "Nonfinite cell calculation")
        require(engine == identity(inputs), "Source changed during continuum calculation")
        save(path, arrays, dict(identity=engine, name=name, **details))
        write_json(receipt, dict(identity=engine, sha256=digest(path)))
        print(name, "complete, CPU s", round(process_time()-start, 2), flush=True)
    raw, header = load(path)
    require(header["name"] == name and header["identity"] == engine, "Mismatched archived cell task")
    return raw, header


def evaluate(cells, orientation, context, truths, chunk=3):
    """Accumulate squared residuals and projection allowances across disjoint annuli."""
    shape = (len(truths), len(ORDERS), TEMPLATES)
    squared = np.zeros(shape)
    allowance = np.zeros_like(squared)
    condition = np.zeros(shape[:2])
    for start in range(0, cells.rings, chunk):
        stop = min(start+chunk, cells.rings)
        means = np.ascontiguousarray(model_chunk(cells, orientation, context, start, stop))
        for i, t in enumerate(truths):
            departure = t.means[start:stop, :, None]-means
            for j, order in enumerate(ORDERS):
                r, rho, cond = projection(t.weights[start:stop], departure, order)
                squared[i, j] += r
                allowance[i, j] += rho
                condition[i, j] = max(condition[i, j], cond)
    return dict(squared=squared, allowance=allowance, condition=condition)


def cell_record(cells, seed, contexts, truths, controls):
    orientation = layout(seed)[0]
    result = evaluate(cells, orientation, contexts[0], truths)
    header = dict(seed=seed, rings=cells.rings, bearings=cells.bearings, orientation=orientation,
                  upwind=list(contexts[0].upwind_variance), node_ratios=[t.node_ratio for t in truths],
                  controls=controls)
    return result, header


def label(n, seed):
    return f"cells-{n}-{seed}"


def run(work, inputs):
    check_loaded(CANDIDATE)
    engine = identity(inputs)
    work.mkdir(parents=True, exist_ok=True)
    contexts = networks(inputs)
    example = manufactured()
    controls = {
        seed: dict(analytic=formula_checks(layout(seed)[0], group), manufactured=example)
        for seed, group in contexts.items()
    }
    for n, m in PARTITIONS:
        cells = Cells(n, m)
        raw, info = inspect(inputs, work, f"truth-{n}", engine, lambda: truth_record(cells))
        truths = [CellTruth(raw["means"][i], raw["weights"][i], raw["error"][i], info["ratios"][i])
                  for i, _ in enumerate(FIELDS)]
        for seed in SEEDS:
            name = label(n, seed)
            try:
                inspect(inputs, work, name, engine,
                        lambda: cell_record(cells, seed, contexts[seed], truths, controls[seed]))
            except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
                write_json(work/(name+".failure.json"), dict(identity=engine, reason=str(exc)))
                print(name, type(exc).__name__, str(exc), flush=True)
    check_loaded(CANDIDATE)
    require(not list(work.glob("*.failure.json")), "Unresolved continuum controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--inputs", default=STUDY/"synthetic/inputs.npz", type=Path)
    args = parser.parse_args()
    run(args.work, args.inputs)
