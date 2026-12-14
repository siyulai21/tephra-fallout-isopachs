"""Check synthetic run receipts and bundle raw draws and forecasts for offline replay."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZipInfo

import numpy as np

from src.empirical_isopach.core.earth import EarthDomain
from .calibration_runs import draw_summary, survey_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def effective_transport(requested, xy, latitude):
    """Independently check the directional fallback in both frozen engines.

    For eigenvalues a,b of the centered 2-D information matrix, positive
    support means a/(a+2) + b/(b+2) > 1, equivalently det > 4. This avoids
    calling either model's SVD. The archived geographic scales are 3 and 12 km.
    """
    if requested != "local-direction":
        return requested
    axis = EarthDomain.wgs84(latitude).axis_scale
    sites = np.unique(np.asarray(xy)*[1./axis, axis], axis=0)
    r2 = np.sum(sites*sites, axis=1)
    inside = r2 < 12.**2
    if inside.sum() < 3:
        return "crosswind-polar"
    z = sites[inside] / np.sqrt(3.**2 + r2[inside, None])
    w = (1. - r2[inside]/12.**2)**2
    z -= (w @ z) / w.sum()
    gram = z.T @ (w[:, None]*z)
    det = gram[0, 0]*gram[1, 1] - gram[0, 1]*gram[1, 0]
    require(abs(det-4.) > 1.e-10, "Ambiguous directional support near the fallback boundary")
    return "local-direction" if det > 4. else "crosswind-polar"


def check_draws(joint, draws):
    """Replay all refinement gates, then recompute the final quantiles from raw draws."""
    levels = [.025, .5, .975]
    require(joint["probabilities"] == levels, "Unexpected probability levels")
    history = joint["refinement"]
    require(2 <= len(history) <= 5, "Missing draw refinements")
    passed = False
    previous = None
    for j, record in enumerate(history):
        require(not passed, "Unexpected refinement after convergence")
        count = 256 * 4**j
        require(record["regional_draws_per_population"] == count, "Draw count mismatch")
        q = np.asarray(record["quantiles_km3"])
        pop = np.asarray(record["population_quantiles_km3"])
        require(q.shape == (3,) and pop.shape == (2, 3), "Unexpected quantile shapes")
        combined = np.vstack((q, pop))
        require(np.isfinite(combined).all() and np.all(combined > 0.) and np.all(np.diff(combined) >= 0.),
                "Invalid reported quantiles")
        split = np.ptp(pop, axis=0) / q
        np.testing.assert_allclose(split, record["split_relative_difference"], rtol=1e-11)
        err = record["maximum_field_quadrature_relative_difference"]
        require(0 <= err < np.inf, "Invalid quadrature difference")
        if j:
            change = abs(q / previous - 1.)
            np.testing.assert_allclose(change, record["sample_refinement"], rtol=1e-11)
            passed = bool(np.all(change < [.12, .06, .12]) and np.all(split < [.15, .08, .15])
                          and err < .01)
        else:
            require(record["sample_refinement"] is None, "Unexpected initial refinement")
        previous = q
    require((passed or len(history) == 5) and passed == joint["passed"], "Wrong draw status")
    require(draws.shape == (2, count), "Wrong number of saved draws")
    np.testing.assert_allclose(q, joint["quantiles_km3"], rtol=1e-11)
    np.testing.assert_allclose(q, np.quantile(draws, levels), rtol=1e-11)
    np.testing.assert_allclose(pop, np.quantile(draws, levels, axis=1).T, rtol=1e-11)


def check_receipt(record, arrays, data, latitude, mode, engine, probes=None):
    actual = record["identity"]
    expected = dict(
        engine_sha256=engine,
        transport=mode,
        survey_sha256=survey_hash(data),
        latitude=latitude,
        probe_sha256=None if probes is None else sha256(np.asarray(probes, dtype="<f8").tobytes()).hexdigest(),
    )
    require(actual == expected, "Wrong data, probe set or numerical model")
    require(record["mode"] == effective_transport(mode, data.xy, latitude), "Unexpected effective transport")
    require(record["sites"] == len(data.xy) and record["minima"] == int(data.reported_minimum.sum())
            and record["upper"] == int((data.censored & ~data.lower_censored).sum()), "Wrong case counts")
    radius = EarthDomain.wgs84(latitude).rho(data.xy).max()
    np.testing.assert_allclose(record["max_radius_km"], radius, rtol=1e-11)
    if probes is not None:
        require(arrays["log_cm"].shape == (3, len(probes)), "Wrong spatial quantile grid")
    fit = record["fit_checks"]
    require(0 <= fit["screen_retained"] <= 1. + 1e-10 and 0 <= fit["min_relative_ess"] <= 1. + 1e-10
            and 0 <= fit["max_ep_residual"] < np.inf and 0 <= fit["log_evidence_scramble_range"] < np.inf,
            "Invalid fit diagnostics")
    good_fit = (fit["screen_retained"] >= .99998 and fit["max_ep_residual"] < 3e-6
                and fit["min_relative_ess"] >= .1 and fit["log_evidence_scramble_range"] < .1)
    require(good_fit == fit["passed"], "Wrong posterior status")
    v = record["volumes_km3"]
    require(len(v) == len(record["map_error"]) == 3, "Missing map quartiles")
    require(0 < v[0] <= v[1] <= v[2] < np.inf and 0 <= record["beyond_survey_km3"] <= v[1],
            "Invalid map integrals")
    require(all(0 <= x < np.inf for x in record["map_error"]), "Invalid map refinement")
    good_map = all(x < .01 for x in record["map_error"])
    require(good_map == record["map_passed"], "Wrong map status")
    check_draws(record["joint_volume"], arrays["draws"])
    for key, value in draw_summary(arrays["draws"]).items():
        np.testing.assert_allclose(record["tail"][key], value, rtol=1e-11)
    passed = good_fit and good_map and record["joint_volume"]["passed"]
    require(record["passed"] == passed, "Wrong combined status")


def bundle(folder, names, path):
    """Wrap the existing compressed arrays without recompressing or changing their bytes."""
    paths = [folder / "engine.json"]
    for name in names:
        paths.extend(folder / f"{name}.{suffix}" for suffix in ("json", "npz"))
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w") as package:
        for p in paths:
            package.writestr(ZipInfo(p.name), p.read_bytes())
    tmp.replace(path)


def replay(path, trials, latitude, mode, probes=None):
    """Yield each sealed summary together with checked raw values."""
    with ZipFile(path) as package:
        engine = package.read("engine.json")
        signature = sha256(engine).hexdigest()
        require(json.loads(engine)["transport"] == mode, "Wrong transport label")
        expected = {"engine.json"}
        for name, data in trials:
            expected.update((f"{name}.json", f"{name}.npz"))
            result = json.loads(package.read(f"{name}.json"))
            raw = package.read(f"{name}.npz")
            require(sha256(raw).hexdigest() == result["archive_sha256"], f"Changed raw draws for {name}")
            with np.load(BytesIO(raw), allow_pickle=False) as f:
                arrays = dict(f)
            check_receipt(result, arrays, data, latitude, mode, signature, probes)
            yield name, result, arrays
        require(sorted(expected) == sorted(package.namelist()), "Unexpected survey set")
