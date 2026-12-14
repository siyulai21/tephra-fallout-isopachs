"""Fit one synthetic survey at a time, without passing its truth to the fitter."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import inspect
import json
import platform

import numpy as np

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import fitting
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION
from src.empirical_isopach.models.wrapped_angular.integrate import integrate, joint_volumes
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/calibration"
FROZEN = STUDY.parent / "known-inputs"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def version_record(transport):
    """Identify the numerical model without invalidating fits for changes to map rendering."""
    model = Path(fitting.__file__).resolve().parent
    core = model.parents[1] / "core"
    sources = [
        model / f"{name}.py" for name in
        ("conditioning", "field", "fitting", "geometry", "integrate", "regional", "source", "source_prior")
    ] + [core / f"{name}.py" for name in ("distributions", "earth", "likelihood", "observations")]
    return dict(
        transport=transport,
        python=platform.python_version(),
        packages={k: version(k) for k in ("numpy", "scipy", "pyproj")},
        model_sha256={p.relative_to(core.parent).as_posix(): digest(p) for p in sources},
        numerical_checks_sha256=sha256(inspect.getsource(numerical_checks).encode()).hexdigest(),
    )


def survey_hash(data):
    """Hash actual numbers used by the estimator and provenance used for paired tests."""
    h = sha256()
    for name in Observations.__dataclass_fields__:
        array = np.ascontiguousarray(getattr(data, name), dtype="<f8")
        h.update(name.encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def setup_run(folder, transport=DEFAULT_CONTINUATION):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "engine.json"
    version_info = version_record(transport)
    if path.exists():
        if version_info != json.loads(path.read_text(encoding="utf-8")):
            raise ValueError(f"Numerical model or runtime changed. Use a fresh directory after {folder}.")
    else:
        write_json(path, version_info)
    return digest(path)


def draw_summary(draws):
    """Descriptive tails. Thresholds flag extreme values, without trimming any draws."""
    x = np.asarray(draws)
    if x.ndim != 2 or x.shape[0] != 2 or np.any(x <= 0) or not np.isfinite(x).all():
        raise ValueError("Expected two populations of finite positive volumes.")
    return dict(
        draws=int(x.size),
        q99_km3=float(np.quantile(x, .99)),
        max_km3=float(x.max()),
        above_10000_km3=int((x > 1e4).sum()),
        above_1000_medians=int((x > 1000 * np.median(x)).sum()),
    )


def estimate(data, latitude, transport, probes):
    """Use the reconstruction's own all-site fit, exact marginal solver and draw refinements."""
    deposit, _, _, diag = fitting.fit(data, latitude, continuation=transport)
    if diag["training_rows"] != data.row_ids.tolist():
        raise ValueError("Training set mismatch")
    checks = numerical_checks(diag)
    maps = integrate(deposit, data.xy, latitude)
    joint = joint_volumes(deposit, data, latitude)
    edges = np.asarray(maps["annulus_edges_km"])
    medians = np.asarray(maps["rules"][-1]["annulus_quartile_volumes_km3"])[:, 1]
    end = maps["farthest_station_radius_km"]
    cloud = np.asarray(joint.pop("final_draws_km3"))
    record = dict(
        mode=diag["continuation"],
        fit_checks=checks,
        sites=len(data.xy),
        upper=int((data.censored & ~data.lower_censored).sum()),
        minima=int(data.reported_minimum.sum()),
        max_radius_km=float(end),
        volumes_km3=maps["volumes_km3"],
        beyond_survey_km3=float(medians[edges[:-1] >= end].sum()),
        map_error=maps["relative_refinement"],
        map_passed=maps["passed"],
        joint_volume=joint,
        tail=draw_summary(cloud),
        passed=checks["passed"] and maps["passed"] and joint["passed"],
    )
    arrays = dict(draws=cloud)
    if probes is not None:
        arrays["log_cm"] = deposit.quantiles(probes, (0.025, 0.5, 0.975))
    return record, arrays


def run_once(folder, name, data, latitude, transport, engine_hash, probes=None):
    """Resume only complete, matching tasks. Never recycle a run across data or model changes."""
    path = folder / f"{name}.json"
    archive = folder / f"{name}.npz"
    expected = dict(
        engine_sha256=engine_hash,
        transport=transport,
        survey_sha256=survey_hash(data),
        latitude=float(latitude),
        probe_sha256=None if probes is None else sha256(np.asarray(probes, dtype="<f8").tobytes()).hexdigest(),
    )
    if path.exists():
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt["identity"] != expected or receipt["archive_sha256"] != digest(archive):
            raise ValueError(f"Changed input or output for {name}")
        return receipt
    record, arrays = estimate(data, latitude, transport, probes)
    np.savez_compressed(archive, **arrays)
    receipt = dict(identity=expected, archive_sha256=digest(archive), **record)
    write_json(path, receipt)
    print(f"{name}: completed, checks passed = {record['passed']}", flush=True)
    return receipt
