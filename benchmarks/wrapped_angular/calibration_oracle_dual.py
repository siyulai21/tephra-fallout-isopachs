"""Independent numerical witnesses for each selected prior-ball fit, without QR or SVD."""

import argparse
from io import BytesIO
import json
from math import fsum
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import gammainc, gammaincinv, i0
from scipy.stats import gamma

from src.empirical_isopach.models.wrapped_angular.geometry import (
    SCALES, Continuation, basis, transported_mean,
)
from .calibration_design import EARTH, FIELDS, MODES
from .calibration_oracle_report import ARCHIVE, report
from .calibration_receipts import require
from .calibration_representation import POWERS, jobs, load
from .calibration_runs import STUDY, digest, write_json
from .calibration_snapshots import CANDIDATE, check_loaded

PLAN = STUDY / "representation/DUAL.md"
PLAN_HASH = "813f93204ef6ea6421aa2a1c15fca220153411218bf26478ff48bbf6737af183"
RESIDUALS = ("stationarity", "complementarity", "feasibility", "reconstruction")


def target(shape, seed, radii):
    """Use linear densities and the saved radii, independent of the log-field evaluator."""
    n = len(radii)
    bearing = np.random.Generator(np.random.PCG64(seed)).uniform(-np.pi, np.pi)
    relative = np.pi*(np.arange(2*n)+.5)/n
    angle = bearing+relative
    axis = EARTH.axis_scale
    xy = np.column_stack(((axis*np.outer(radii, np.sin(angle))).ravel(),
                          (np.outer(radii, np.cos(angle))/axis).ravel()))
    r = radii[:, None]
    thickness = np.zeros((n, 2*n))
    for pulse in FIELDS[shape]:
        mass = pulse.volume*gamma.pdf(r, a=pulse.shape, scale=pulse.scale)
        mass /= gammainc(pulse.shape, EARTH.rho_max/pulse.scale)
        k = pulse.concentration*r*(1.-(r/EARTH.rho_max)**2)/(r+15.)
        direction = np.deg2rad(pulse.offset+pulse.turn*r/(r+50.))
        density = np.exp(k*np.cos(relative-direction))/(2.*np.pi*i0(k))
        thickness += 1.e5*mass*density/r
    require(np.all(thickness > 0.) and np.isfinite(thickness).all(), "Unresolved independent target")
    weights = thickness/(n*thickness.sum(axis=1, keepdims=True))
    return xy, np.log(thickness).ravel(), weights.ravel()


def witness(x, w, matrix, beta, multiplier, radius, archived_lower, archived_upper):
    """RMS supporting hyperplane and normalized residuals for one signed component."""
    require(radius > 0. and multiplier >= 0. and (w > 0.).all(), "Invalid witness inputs")
    b = np.sqrt(fsum(beta**2))
    r = x-matrix @ beta
    p = np.sqrt(fsum(w*r*r))
    gradient = matrix.T @ (w*r)
    supporting = fsum(w*r*x)-radius*np.sqrt(fsum(gradient**2))
    low = max(0., supporting/p) if p else 0.
    # Permit a boundary optimizer to overshoot by a rounding step. Always
    # check feasibility independently and use a feasible upper witness.
    feasible = beta if b <= radius else beta*(np.nextafter(radius, 0.)/b)
    high = np.sqrt(fsum(w*(x-matrix @ feasible)**2))
    a = np.sqrt(fsum(w*x*x))
    norm = np.sqrt(np.einsum("i,ij,ij->", w, matrix, matrix))
    scale = 1.+norm*(a+norm*b)+multiplier*b
    result = dict(
        support_lower=low, feasible_upper=high, witness_gap=abs(high-low),
        endpoint_distance=max(0., min(low, high)-min(archived_lower, archived_upper),
                              max(archived_lower, archived_upper)-max(low, high)),
        stationarity=np.linalg.norm(gradient-multiplier*beta)/scale,
        complementarity=multiplier*abs(radius**2-b*b)/(1.+multiplier*radius**2),
        feasibility=max(0., b/radius-1.), reconstruction=abs(p-archived_upper)/(1.+p),
    )
    require(np.isfinite(list(result.values())).all(), "Nonfinite witness residual")
    result["passed"] = bool(max(result[k] for k in RESIDUALS) <= 1.e-10
                            and max(result["witness_gap"], result["endpoint_distance"]) <= 1.e-7)
    return result


def audits(folder, inputs):
    indexed = report(folder, inputs)["coupled"].set_index(["shape", "seed", "rings", "scale", "power", "mode"])
    with ZipFile(folder / ARCHIVE) as archive:
        for label, shape, seed, size, data in jobs(inputs):
            traces, _ = load(BytesIO(archive.read(label+".npz")))
            xy, logs, weights = target(shape, seed, traces["radii"])
            for k, mode in enumerate(MODES):
                context = Continuation.from_training(mode, data.xy, EARTH.axis_scale)
                for i, scale in enumerate(SCALES):
                    means = transported_mean(xy, EARTH.axis_scale, scale, context)
                    for j, power in enumerate(POWERS):
                        row = indexed.loc[(shape, seed, size, scale, power, mode), :]
                        # Independent sort, explicitly stable on shape ties.
                        index = int(np.argsort(traces["upper"][i, j, k], kind="stable")[0])
                        require(index == row.ball_winner, "Disagreement on selected component")
                        beta = traces["ball_beta"][i, j, k]
                        matrix = basis(xy, EARTH.axis_scale, scale, 2., power, "wrapped", context)
                        radius = np.sqrt(2.*gammaincinv(.5*matrix.shape[1], .999))
                        low = traces["lower"][i, j, k, index]
                        high = traces["upper"][i, j, k, index]
                        check = witness(logs-means[index], weights, matrix, beta,
                                        row.multiplier, radius, low, high)
                        yield dict(shape=shape, seed=seed, rings=size, mode=mode, scale=scale, power=power,
                                   ball_winner=index, saved_lower=low, saved_upper=high, **check)
            print(label, "witnesses evaluated", flush=True)


def compare(folder, inputs, verify):
    check_loaded(CANDIDATE)
    require(digest(PLAN) == PLAN_HASH, "Changed independent check protocol")
    rows = pd.DataFrame(audits(folder, inputs))
    require(len(rows) == 576, "Missing independent witnesses")
    check_loaded(CANDIDATE)
    path = folder / "witnesses.csv"
    if verify:
        pd.testing.assert_frame_equal(rows, pd.read_csv(path), rtol=1.e-10, atol=1.e-12, check_dtype=False)
    else:
        rows.to_csv(path, index=False, float_format="%.16g", lineterminator="\n")
    meta = dict(plan=PLAN_HASH, source=digest(Path(__file__)), archive=digest(folder/ARCHIVE),
                table=digest(path), winners=len(rows), passed=int(rows.passed.sum()))
    receipt = folder / "witnesses.json"
    if verify:
        require(json.loads(receipt.read_text()) == meta, "Changed witness record")
    else:
        write_json(receipt, meta)
    print(meta["passed"], "of", len(rows), "winners passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY / "synthetic/inputs.npz")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    compare(args.folder, args.inputs, args.verify)
