"""Exercise immutable inputs, diagnostics, independent draw checks and failure cases without a fit."""

from dataclasses import replace
from hashlib import sha256
import io
import json
import zipfile

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_instrument_replay as check
from src.empirical_isopach.core.observations import Observations

trial = check.trial


def archive(draws, logs, **additional):
    f = io.BytesIO()
    np.savez(f, draws=draws, log_cm=logs, **additional)
    return f.getvalue()


def fixture(name="event"):
    # A finite two-population example, deliberately leaving the true data archive closed.
    xy = check.design.layout(72437)[1]
    row = np.arange(96)
    y = np.log(np.array([0.2, 0.8, 100.0])[row % 3])
    point = Observations(
        xy, y, row % 3 == 0, np.zeros(96), row + 1, reported_minimum=row % 3 == 2
    ).canonical()
    d = point if name == "control" else point.reported_bounds()
    probes = np.array([[0.0, 0.0], [1.0, 2.0], [5.0, 1.0]])
    ident = dict(
        engine_sha256=check.ENGINE,
        transport=trial.MODE,
        latitude=trial.LATITUDE,
        survey_sha256=trial.runs.survey_hash(d),
        probe_sha256=sha256(np.asarray(probes, dtype="<f8").tobytes()).hexdigest(),
        driver_sha256=check.DRIVER,
        name=name,
        inputs=trial.FROZEN,
    )
    draws = np.tile([1.0, 1.0, 1.0, 2.0], (2, 256))
    logs = np.array([[-1.0, -2.0, -0.5], [0.0, 0.0, 0.0], [1.0, 3.0, 0.75]])
    blob = archive(draws, logs)
    probabilities = [0.025, 0.5, 0.975]
    q = np.quantile(draws, probabilities).tolist()

    def step(n):
        return dict(
            regional_draws_per_population=n,
            quantiles_km3=q,
            population_quantiles_km3=[q, q],
            split_relative_difference=[0.0] * 3,
            sample_refinement=None if n == 256 else [0.0] * 3,
            maximum_field_quadrature_relative_difference=0.002,
            maximum_source_refinement_km3=0.0,
        )

    record = dict(
        identity=ident,
        mode=trial.MODE,
        archive_sha256=sha256(blob).hexdigest(),
        sites=96,
        upper=32,
        minima=int(d.reported_minimum.sum()),
        lower=int(d.lower_censored.sum()),
        max_radius_km=float(check.design.EARTH.rho(d.xy).max()),
        retained=200,
        completion=dict(
            count=8192, min_lower_margin=None if name == "control" else 0.0, min_upper_margin=1e-7
        ),
        volumes_km3=[0.5, 1.0, 5.0],
        beyond_survey_km3=0.2,
        map_error=[0.0] * 3,
        map_passed=True,
        joint_volume=dict(
            passed=True, probabilities=probabilities, quantiles_km3=q, refinement=[step(256), step(1024)]
        ),
        fit_checks=dict(
            screen_retained=0.99999,
            min_relative_ess=0.5,
            max_ep_residual=1e-6,
            log_evidence_scramble_range=0.01,
            passed=True,
        ),
        tail=trial.runs.draw_summary(draws),
        passed=True,
    )
    return record, blob, d, probes


def evaluate(r, blob, d, p):
    return check.check_unit(r["identity"]["name"], json.dumps(r).encode(), blob, d, p)


@pytest.mark.parametrize("name", ["event", "control"])
def test_accept_and_keep_a_warning(name):
    r, b, d, p = fixture(name)
    got, z = evaluate(r, b, d, p)
    assert got == r and z["draws"].size == 2048
    r["map_error"][2] = 0.019
    r["map_passed"] = r["passed"] = False
    assert not evaluate(r, b, d, p)[0]["passed"]


@pytest.mark.parametrize(
    ("path", "new"),
    [
        ("passed", False),
        ("passed", 1),
        ("lower", 31),
        ("lower", 32.0),
        ("minima", 3),
        ("upper", 8),
        ("identity.driver_sha256", "0" * 64),
        ("identity.inputs", "b" * 64),
        ("identity.survey_sha256", "c" * 64),
        ("archive_sha256", "0" * 64),
        ("volumes_km3", [1.0, 0.8, 2.0]),
        ("beyond_survey_km3", 3.0),
        ("map_error", [0.1] * 3),
        ("completion.count", 8000),
        ("completion.min_lower_margin", None),
        ("completion.min_lower_margin", -0.1),
        ("completion.min_upper_margin", float("nan")),
        ("joint_volume.quantiles_km3", [1.0, 1.0, 987.0]),
        ("fit_checks.max_ep_residual", 0.02),
        ("tail.above_10000_km3", 2),
        ("retained", 0),
    ],
)
def test_reject_bad_receipt_even_with_intact_arrays(path, new):
    r, b, d, p = fixture()
    obj = r
    *prefix, last = path.split(".")
    for key in prefix:
        obj = obj[key]
    obj[last] = new
    with pytest.raises((ValueError, AssertionError)):
        evaluate(r, b, d, p)


@pytest.mark.parametrize("mutation", ["swap", "nan", "draw", "extra", "shape"])
def test_reject_changed_rehashed_arrays(mutation):
    r, b, d, p = fixture()
    saved = check.load_arrays(b)
    logs, draws = saved["log_cm"], saved["draws"]
    if mutation == "swap":
        logs = logs[::-1]
    if mutation == "nan":
        logs[0, 0] = np.nan
    if mutation == "draw":
        draws[1, :] = 1.0
    if mutation == "shape":
        logs = logs[:2]
    b = archive(draws, logs, **({"extra": logs} if mutation == "extra" else {}))
    r["archive_sha256"] = sha256(b).hexdigest()
    r["tail"] = trial.runs.draw_summary(draws)
    with pytest.raises((ValueError, AssertionError)):
        evaluate(r, b, d, p)


def test_inventory_detects_plausible_changes(tmp_path):
    r, b, d, p = fixture()
    initial = json.dumps(r).encode()
    before = {"event.json": initial, "event.npz": b, "engine.json": b"version"}
    for k, body in before.items():
        (tmp_path / k).write_bytes(body)
    got = check.load_files(tmp_path, ["event"])
    assert got == before
    r["volumes_km3"][1] = 1.1
    assert evaluate(r, b, d, p)[0]["passed"]
    got["event.json"] = json.dumps(r).encode()
    assert check.byte_inventory(before) != check.byte_inventory(got)
    with pytest.raises(ValueError, match="Repeated"):
        check.check_unit("event", b'{"a":0,"a":2}', b, d, p)
    with pytest.raises(ValueError, match="set of unit files"):
        check.load_files(tmp_path, ["event", "missing"])
    z = tmp_path / "replacement.zip"
    with zipfile.ZipFile(z, "w") as archivefile:
        for k, body in got.items():
            archivefile.writestr(k, body)
        with pytest.warns(UserWarning, match="Duplicate"):
            archivefile.writestr("event.json", initial)
    with pytest.raises(ValueError, match="duplicate"):
        check.load_files(z, ["event"])
    assert not (tmp_path / "extra").exists()


def test_exact_high_and_low_masks():
    records = list(check.design.cases())
    cases = {k: d for k, _, _, _, d in records}
    jobs = {"control": cases[trial.CONTROL]}
    for name, shape, seed, arm, d in records:
        if arm == "capped":
            jobs[name] = trial.ceiling(cases[f"{shape}-{seed}-inspected"], d)
    check.mask_check(jobs, records)
    d = jobs[trial.CONTROL]
    jobs[trial.CONTROL] = replace(d, lower_censored=np.zeros(len(d.xy), bool))
    with pytest.raises(ValueError, match="event survey"):
        check.mask_check(jobs, records)


def test_partial_requires_control_and_atomic_pairs(tmp_path):
    names = ["control", "event"]
    (tmp_path / "engine.json").write_bytes(b"metadata")
    assert set(check.load_files(tmp_path, names, partial=True)) == {"engine.json"}
    (tmp_path / "event.json").write_bytes(b"trial")
    with pytest.raises(ValueError, match="control"):
        check.load_files(tmp_path, names, partial=True)
    (tmp_path / "control.json").write_bytes(b"replay")
    (tmp_path / "control.npz").write_bytes(b"array")
    with pytest.raises(ValueError, match="unit files"):
        check.load_files(tmp_path, names, partial=True)
    (tmp_path / "event.npz").write_bytes(b"array")
    assert len(check.load_files(tmp_path, names, partial=True)) == 5
    (tmp_path / "original.tmp").write_bytes(b"busy")
    with pytest.raises(ValueError, match="unit files"):
        check.load_files(tmp_path, names, partial=True)
