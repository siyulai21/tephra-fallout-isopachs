"""Run the registered coherent-field approximation test without opening any fitted surveys."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import (
    SCALES, SHAPES, Continuation, basis, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import GEOMETRIES
from .calibration_design import EARTH, FIELDS, LATITUDE, MODES, SEEDS
from .calibration_inputs import read
from .calibration_oracle import Basis, ORDERS, SIZES, fourier, grid
from .calibration_receipts import effective_transport, require
from .calibration_runs import STUDY, digest, survey_hash, write_json
from .calibration_snapshots import CANDIDATE, EXPECTED, check_loaded

POWERS = (1., 2.)
PLAN = STUDY / "representation/PLAN.md"
PLAN_HASH = "5c9ac74ac076975e616ae485f4475663fb8bf90254b680430046df69b61a861a"
MODELS = 3*len(SHAPES)
ANCHOR = ("design", "inputs", "oracle", "receipts", "representation")


def identity():
    files = [Path(__file__).with_name(f"calibration_{key}.py") for key in ANCHOR]
    require(digest(PLAN) == PLAN_HASH and MODELS == 882 and len(SCALES) == 4
            and GEOMETRIES == tuple((amp, p) for amp in (1., 2.) for p in POWERS),
            "Changed protocol or geometry")
    return dict(protocol=PLAN_HASH, model=CANDIDATE, snapshot=EXPECTED[CANDIDATE],
                sources={p.name: digest(p) for p in files})


def jobs(inputs):
    trials, _, _ = read(inputs)
    layouts = {(shape, seed): data for _, shape, seed, arm, data in trials if arm == "inspected"}
    require(len(layouts) == 12, "Missing inspected layouts")
    for size in SIZES:
        for shape in FIELDS:
            for seed in SEEDS:
                data = layouts[shape, seed]
                require(len(data.xy) == 96, "Unexpected number of training sites")
                yield f"{shape}-{seed}-{size}", shape, seed, size, data


def geometry(xy):
    contexts = []
    for mode in MODES:
        current = Continuation.from_training(mode, xy, EARTH.axis_scale)
        require(current.mode == effective_transport(mode, xy, LATITUDE), "Unexpected effective continuation")
        prior = np.exp(current.log_shape_prior)
        require(len(prior) == MODELS and np.all(prior > 0.) and abs(prior.sum()-1.) < 1.e-12,
                "Zero or unnormalized transport prior")
        contexts.append(current)
        first = contexts[0]
        require(current.inner_radius_km == first.inner_radius_km and current.support == first.support
                and current.upwind_variance == first.upwind_variance
                and np.array_equal(current.log_shape_prior, first.log_shape_prior), "Different basis geometry")
    return contexts


def full_basis(g, scale, power, contexts):
    def design(amplitude, context):
        return basis(g.points, EARTH.axis_scale, scale, amplitude, power, "wrapped", context)

    x = design(2., contexts[0])
    for other in contexts[1:]:
        require(np.array_equal(x, design(2., other)), "Different latent bases across models")
    small = design(1., contexts[0])
    # Column one is the intercept and the final six, if present, are
    # supplemental harmonics unaffected by the amplitude choice.
    end = -6 if contexts[0].support else None
    small[:, 1:end] *= 2.
    require(np.array_equal(small, x), "Unexpected amplitude scaling")
    return x


def fields(g, scale, contexts, rings):
    means, differences = [], []
    for context in contexts:
        mu = transported_mean(g.points, EARTH.axis_scale, scale, context)
        require(mu.shape == (MODELS, len(g.points)) and np.isfinite(mu).all(), "Invalid log means")
        means.append(mu)
        if len(means) > 1:
            delta = (mu-means[0]).T*g.roots[:, None]
            differences.append(float(np.max(np.abs(rings[1].residual(delta)))))
    return means, differences


def measure(shape, seed, size, xy):
    g = grid(shape, seed, size)
    contexts = geometry(xy)
    rings = {p: fourier(g.angles, g.roots, p) for p in (1, *ORDERS)}
    # Record complete errors for ranking independently of the original argmin.
    trace = dict(radii=g.radii, ring_conditions=np.stack([r.condition for r in rings.values()]),
                 angular=np.empty((len(SCALES), len(ORDERS), MODELS)),
                 mean_checks=np.empty((len(SCALES), len(MODES)-1)))
    shape3 = (len(SCALES), len(POWERS), len(MODES))
    for key in ("free", "lower", "upper"):
        trace[key] = np.empty((*shape3, MODELS))
    details = []
    for i, scale in enumerate(SCALES):
        means, diff = fields(g, scale, contexts, rings)
        trace["mean_checks"][i] = diff
        base = g.residuals(means[0])
        for j, order in enumerate(ORDERS):
            trace["angular"][i, j] = rings[order].errors(base)
        for j, power in enumerate(POWERS):
            x = full_basis(g, scale, power, contexts)
            if not i and not j:
                for key in ("free_beta", "ball_beta"):
                    trace[key] = np.empty((*shape3, x.shape[1]))
            projection = Basis(x*g.roots[:, None])
            for k, (mode, mu) in enumerate(zip(MODES, means, strict=True)):
                result = projection.evaluate(base if not k else g.residuals(mu))
                trace["free"][i, j, k] = result.qr_error
                trace["lower"][i, j, k] = result.ball.lower
                trace["upper"][i, j, k] = result.ball.upper
                trace["free_beta"][i, j, k] = result.qr_beta
                trace["ball_beta"][i, j, k] = result.ball_beta
                free = int(np.argmin(result.qr_error))
                winner = int(np.argmin(result.ball.upper))
                prediction = mu[winner]+x @ result.ball_beta
                model_rms = np.linalg.norm(g.roots*(g.target-prediction))
                details.append(dict(
                    scale=scale, power=power, mode=mode, free_winner=free, ball_winner=winner,
                    multiplier=float(result.ball.multipliers[winner]), model_rms=float(model_rms),
                    **result.quality,
                ))
        del means, mu, base
    # Keep failed numerical screens visible. Do not use them to alter the grid.
    require(all(np.isfinite(a).all() for a in trace.values()), "Nonfinite representation trace")
    return trace, dict(support=contexts[0].support, inner_km=contexts[0].inner_radius_km,
                       grid=g.checks, components=details)


def save(path, trace, record):
    raw = json.dumps(record, sort_keys=True, allow_nan=False).encode()
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        np.savez_compressed(temp, metadata=np.frombuffer(raw, dtype="u1"), **trace)
        src = Path(temp.name)
    src.replace(path)


def load(file):
    with np.load(file, allow_pickle=False) as data:
        record = json.loads(data["metadata"].tobytes())
        arrays = {k: data[k] for k in data.files if k != "metadata"}
    return arrays, record


def task_id(engine, shape, seed, size, data):
    return dict(**engine, shape=shape, seed=seed, rings=size, survey_sha256=survey_hash(data))


def run(output, inputs):
    check_loaded(CANDIDATE)
    engine = identity()
    output.mkdir(parents=True, exist_ok=True)
    failures = []
    for label, shape, seed, size, data in jobs(inputs):
        key = task_id(engine, shape, seed, size, data)
        path = output / f"{label}.npz"
        receipt = output / f"{label}.json"
        if receipt.exists():
            marker = json.loads(receipt.read_text())
            require(marker["identity"] == key and marker["sha256"] == digest(path), f"Changed record {label}")
            continue
        start = process_time()
        try:
            # Only the coordinates from the inspected survey reach this routine.
            trace, info = measure(shape, seed, size, data.xy)
            require(engine == identity(), "Source changed during calculation")
            save(path, trace, dict(**info, identity=key))
            require(load(path)[1]["identity"] == key, "Changed archived task")
            write_json(receipt, dict(identity=key, sha256=digest(path)))
            print(label, "complete, CPU s", round(process_time()-start, 2), flush=True)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            write_json(output / f"{label}.failure.json", dict(identity=key, reason=reason))
            print(label, reason, flush=True)
            failures.append(label)
    check_loaded(CANDIDATE)
    require(not failures, f"Unresolved cases: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY / "synthetic/inputs.npz")
    args = parser.parse_args()
    run(args.output, args.inputs)
