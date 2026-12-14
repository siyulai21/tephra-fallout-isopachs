"""Resolve ambiguous historical interval decisions with fresh draws and an integrated intercept."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import basis
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from .calibration_design import MODES
from .calibration_pairs import bennett
from .calibration_receipts import replay, require
from .calibration_replay import check_truth, inputs, old_data
from .calibration_runs import FROZEN, STUDY, digest, version_record, write_json
from .enco_draws import REFINED, chernoff_interval, empty_fields, legacy, quadrature

PLAN = STUDY / "monte-carlo/FOLLOWUP.md"
PLAN_SHA256 = "ea739d1eed1b2262506f96272ee88602116c6183426fa2fe5d68ab6f03a3db7a"
SURVEY = "multi_lobe-91"
METHODS = MODES[1:]
SEED = 829171
BUDGETS = (8192, 32768, 131072, 524288)
BLOCK = 32768
LIMIT = np.log(len(METHODS) * len(BUDGETS) * 5 / .05)


def generator(mode, n, pop, block, indicator=False):
    seed = [SEED, MODES.index(mode), n, pop, block]
    if indicator:
        seed.append(1)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def split_covariance(covariance):
    """Separate the remaining conditional intercept from all other Gaussian variation."""
    permuted = np.roll(covariance, (-1, -1), (0, 1))
    factor = np.linalg.cholesky(permuted)
    return np.roll(factor[:, :-1], 1, axis=0), factor[-1, -1]


def sample(regional, factors, mode, n, pop, block):
    """One block retains the original mixture order and restores the coefficient order."""
    start = block * BLOCK
    stop = min(n//2, start+BLOCK)
    rng = generator(mode, n, pop, block)
    u = (np.arange(start, stop) + rng.random(stop-start)) / (n//2)
    cdf = regional.weights.cumsum()
    np.testing.assert_allclose(cdf[-1], 1., atol=1e-12, rtol=0.)
    selected = np.searchsorted(cdf, u).clip(max=len(cdf)-1)
    result = empty_fields(len(u), len(factors[0][0]))
    sd = np.zeros(len(u))
    for group, (factor, last) in zip(regional.groups, factors, strict=True):
        indices = np.flatnonzero(np.isin(selected, group.index))
        if not len(indices):
            continue
        rows = np.searchsorted(group.index, selected[indices])
        z = rng.standard_normal((len(indices), factor.shape[1]))
        result.design[indices] = group.design
        result.shape[indices] = group.shape[rows]
        result.beta[indices] = group.beta[rows] + z @ factor.T
        result.weights[indices] = 1./n
        sd[indices] = 4.*last
    require((sd > 0.).all(), "Incomplete conditional sampler")
    return result, sd


def simulate(regional, domain, edges, mode, n):
    factors = [split_covariance(g.covariance) for g in regional.groups]
    result = {key: np.empty((2, n//2)) for key in ["v0", "sd"] + (["refined"] if n == BUDGETS[0] else [])}
    for pop in range(2):
        for start in range(0, n//2, BLOCK):
            bank, sd = sample(regional, factors, mode, n, pop, start//BLOCK)
            part = slice(start, start+len(sd))
            result["sd"][pop, part] = sd
            result["v0"][pop, part] = quadrature(regional, bank, domain, edges, RULES[-1]).sum(axis=1)
            if "refined" in result:
                result["refined"][pop, part] = quadrature(regional, bank, domain, edges, REFINED).sum(axis=1)
    return result


def dispersion(x):
    return .5*np.mean((x[0].astype(float) - x[1])**2)


def decision(u):
    """Bound the average CDF by both a direct and a variance-based concentration inequality."""
    require(u.ndim == 2 and u.shape[0] == 2 and ((u >= 0.) & (u <= 1.)).all(), "Invalid probabilities")
    n = u.size
    estimate = u.mean()
    direct = chernoff_interval(u.sum(), n, LIMIT)
    d = (u[0]-u[1])**2
    variance = min(.25, .5*chernoff_interval(d.sum(), len(d), LIMIT)[1])
    radius = brentq(lambda x: bennett(n, x, variance)-LIMIT, 0., 1., xtol=1e-15) + 1e-14
    lo, hi = max(direct[0], estimate-radius), min(direct[1], estimate+radius)
    status = "unresolved"
    if lo > hi:
        status = "conflict"
    elif lo >= .025 and hi <= .975:
        status = "inside"
    elif hi < .025:
        status = "below"
    elif lo > .975:
        status = "above"
    return dict(
        cdf=estimate, kl_lower=direct[0], kl_upper=direct[1], variance_upper=variance, bennett_radius=radius,
        lower=lo, upper=hi, status=status,
    )


def summarize(arrays, mode, n, truth):
    v, sd = arrays["v0"], arrays["sd"]
    require(v.shape == sd.shape == (2, n//2) and all((np.isfinite(x) & (x > 0.)).all() for x in arrays.values()),
            "Invalid saved conditional draws")
    limit = (np.log(truth)-np.log(v))/sd
    u = ndtr(limit)
    raw = np.empty_like(u, dtype=bool)
    for pop in range(2):
        for start in range(0, n//2, BLOCK):
            rng = generator(mode, n, pop, start//BLOCK, indicator=True)
            sl = slice(start, start+BLOCK)
            raw[pop, sl] = rng.standard_normal(len(u[pop, sl])) <= limit[pop, sl]
    require(("refined" in arrays) == (n == BUDGETS[0]), "Unexpected grid check")
    check = {}
    if "refined" in arrays:
        higher = arrays["refined"]
        refined_cdf = ndtr((np.log(truth)-np.log(higher))/sd).mean()
        check = dict(refined_cdf=refined_cdf, cdf_shift=refined_cdf-u.mean(),
                     max_grid_change=np.max(abs(v/higher - 1.)))
    return dict(
        method=mode, draws=n, truth_km3=truth, **decision(u), indicator_count=int(raw.sum()),
        indicator_cdf=raw.mean(), estimated_variance=dispersion(u), indicator_variance=dispersion(raw),
        variance_ratio=dispersion(u)/dispersion(raw) if dispersion(raw) else np.nan, **check,
    )


def fit_and_match(data, mode, record, previous, package):
    """First reproduce both original populations. The new simulation uses different streams."""
    with ZipFile(package) as folder:
        engine = folder.read("engine.json")
        require(json.loads(engine) == version_record(mode)
                and sha256(engine).hexdigest() == record["identity"]["engine_sha256"], "Different engine")
    deposit, _, _, diag = fit(data, 0., continuation=mode)
    require(numerical_checks(diag) == record["fit_checks"] and deposit.source is None,
            "Different inference or local term")
    regional = deposit.regional
    for design in set(g.design for g in regional.groups):
        b = basis(data.xy, regional.axis, *design, regional.covariance, regional.continuation)
        require((b[:, 0] == 4.).all(), "The intercept is no longer constant")
    domain = EarthDomain.wgs84(0.)
    edges = np.unique([0., 3., 30., 300., float(domain.rho(data.xy).max()), domain.rho_max])
    bank = legacy(regional, previous.shape[1])
    replayed = quadrature(regional, bank, domain, edges, RULES[-1]).sum(axis=1)
    np.testing.assert_allclose(replayed, previous.ravel(), atol=0., rtol=1.e-7)
    difference = float(np.max(abs(replayed/previous.ravel()-1.)))
    return (regional, domain, edges), difference


def results(output, mode, truth, verify):
    package = STUDY / "historical" / f"{mode}.zip"
    [(record, original)] = [(r, a) for name, r, a in replay(package, inputs(), 0., mode) if name == SURVEY]
    path = output / f"{mode}.json"
    expected = dict(plan_sha256=digest(PLAN), reference_sha256=record["archive_sha256"],
                    engine=record["identity"]["engine_sha256"], mode=mode, seed=SEED)
    if path.exists():
        receipt = json.loads(path.read_text())
        require(receipt["identity"] == expected, "Different stored experiment")
    else:
        require(not verify, "Missing conditional receipt")
        receipt = dict(identity=expected, arrays={})
    model = None
    seen = set()
    for n in BUDGETS:
        key = f"{mode}-{n}.npz"
        file = output / key
        if key not in receipt["arrays"]:
            require(not verify, "Missing draw refinement")
            if model is None:
                model, difference = fit_and_match(old_data(FROZEN/SURVEY), mode, record, original["draws"], package)
                receipt["max_draw_replay_change"] = difference
            np.savez_compressed(file, **simulate(*model, mode, n))
            receipt["arrays"][key] = digest(file)
            write_json(path, receipt)
        require(digest(file) == receipt["arrays"][key] and 0 <= receipt["max_draw_replay_change"] <= 1.e-7,
                "Different draws or unsuccessful model replay")
        with np.load(file, allow_pickle=False) as data:
            row = summarize(dict(data), mode, n, truth)
        print(mode, n, row["status"], flush=True)
        seen.add(key)
        yield row
        if row["status"] != "unresolved":
            break
    require(seen == set(receipt["arrays"]), "Unexpected refinement after decision")


def run(output, verify):
    require(digest(PLAN) == PLAN_SHA256, "Fresh simulation plan changed")
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
    meta, _ = check_truth(FROZEN/SURVEY)
    [truth] = meta["truth_volume_km3"]
    table = pd.DataFrame([row for mode in METHODS for row in results(output, mode, truth, verify)])
    path = output / "decisions.csv"
    if verify:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), rtol=1e-11, atol=1e-13, check_dtype=False)
    else:
        table.to_csv(path, index=False, float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.output, args.verify)
