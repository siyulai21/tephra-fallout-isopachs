"""Test fixtures for the numerical suite."""

from importlib.util import find_spec
import json
import warnings

import pytest


def pytest_sessionstart(session):
    # Older evidence tests read the signed replay fixtures during collection.
    from scripts import source_fixtures as fixtures

    fixtures.prepare_sources()
    for revision in (fixtures.EDITION, fixtures.COMPARISON_EDITION):
        fixtures._restore_tree(fixtures.ROOT, fixtures.ROOT, False, revision, None)
    fixtures._legacy_terrain(False)


@pytest.fixture(scope="session")
def published_artifacts():
    """Use only the signed controls exercised by the regression suite."""
    from hashlib import sha256
    from urllib.request import urlopen
    from scripts import source_fixtures as fixtures

    for slug in ("fuji-1707", "mazama", "mocho-enco", "pinatubo-1991-layer-c", "tambora"):
        folder = fixtures.ROOT / "eruptions" / slug / "results" / fixtures.WRAPPED
        path = folder / "posterior.npz"
        expected = json.loads((folder / "artifacts.json").read_bytes())["artifacts_sha256"][path.name]
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(path)
        if not path.exists():
            tag = "artifacts-tambora-1815" if slug == "tambora" else "artifacts-latest"
            with urlopen(f"{fixtures.REPOSITORY}/releases/download/{tag}/{slug}-posterior.npz", timeout=120) as response:
                data = response.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(path)
            with path.open("xb") as stream:
                stream.write(data)
        assert sha256(path.read_bytes()).hexdigest() == expected


@pytest.fixture
def mocho_replay(tmp_path, monkeypatch):
    """Reconstruct both original tables for studies signed at the former cone reference."""
    from benchmarks import mocho_airfall

    def survey(slug):
        with monkeypatch.context() as archive:
            archive.setattr(mocho_airfall, "VENT", (-72.027, -39.927))
            tables = mocho_airfall.build(slug)
        for role in ("reported", "fitting"):
            name = f"{slug}-field-sections-{role}.csv"
            (tmp_path / name).write_bytes(tables[mocho_airfall.ROOT / "data/inputs" / name])
        return tmp_path / f"{slug}-field-sections-fitting.csv"

    return survey


@pytest.fixture
def wrapped_root(tmp_path, mocho_replay):
    """Give archived comparisons their original survey pairs without changing the registry."""
    from benchmarks.wrapped_angular import wrapped_records
    from scripts.source_fixtures import ROOT
    from src.empirical_isopach.core.catalog import datasets

    data = tmp_path / "data"
    data.mkdir()
    for name in ("comparisons", "eruptions", "data/datasets.json"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=(ROOT / name).is_dir())

    # Pirehueico already has its earlier edition registered in previous_inputs.
    for record in wrapped_records(datasets()):
        original = record["slug"] in {"mocho-neltume", "mocho-huilo", "mocho-enco"}
        if original:
            mocho_replay(record["slug"])
        for role in ("file", "reported_file"):
            if role in record:
                path = data / record[role]
                path.parent.mkdir(exist_ok=True)
                path.symlink_to(tmp_path / path.name if original else ROOT / "data" / record[role])
    return tmp_path


@pytest.fixture
def di_vito_replay(tmp_path, monkeypatch, mocho_replay):
    """Give the frozen studies their literal survey paths outside the active catalogue."""
    from benchmarks import pollena_study
    from benchmarks.mediterranean_airfall import ROOT, SLUG, STEM
    from benchmarks.wrapped_angular import volume_records, volume_trial

    data = tmp_path / "data"
    inputs = data / "inputs"
    inputs.mkdir(parents=True)
    for name in ("data/replay", "data/audits", "eruptions"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    enco = "mocho-enco-field-sections-fitting.csv"
    (inputs / enco).symlink_to(mocho_replay("mocho-enco"))
    for kind in ("reported", "fitting"):
        source = data / "replay" / f"{SLUG}-pre-irpinia-{kind}.csv"
        (inputs / f"{STEM}-{kind}.csv").symlink_to(source)
    record = {"slug": SLUG, "file": f"inputs/{STEM}-fitting.csv"}
    (data / "datasets.json").write_text(json.dumps({"datasets": [record]}))
    # Retain the studies' own digest checks, original posterior and training rows.
    monkeypatch.setattr(pollena_study, "ROOT", tmp_path)
    monkeypatch.setattr(volume_records, "BASE", tmp_path)
    monkeypatch.setattr(volume_trial, "data_directory", lambda: data)


@pytest.fixture
def calbuco_metadata_engine(monkeypatch):
    """Exercise source and metadata checks without issuing a historical fit receipt.

    The engine hash includes every relief inventory. Keep the numerical runners
    sealed to their original revision. Only these metadata tests construct a
    design for the actual runtime. No fit or stored receipt uses that design.
    """
    from benchmarks.wrapped_angular import calbuco_qualifiers as design
    from src.empirical_isopach.models.wrapped_angular import report

    saved = json.loads((design.STUDY / "withheld/ratio.json").read_bytes())
    assert saved["engine_sha256"] == design.ENGINE
    runtime = report.engine_sha256()
    monkeypatch.setattr(design, "ENGINE", runtime)
    return runtime


@pytest.fixture(scope="session", autouse=True)
def serial_highs():
    # Keep source-only checks usable without the numerical stack.
    if find_spec("scipy") is None:
        return
    from scipy.optimize import OptimizeWarning, linprog

    # The pinned HiGHS backend keeps the first worker pool for the process.
    # A default solve first can make a later explicit threads=1 solve return
    # status 4 ("Not Set"). Exercise a known optimum under the required setting
    # before either the minimax or mixture search can initialize that pool.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        result = linprog([1.0], bounds=(2.0, None), method="highs", options={"threads": 1})
    if not result.success or result.fun != 2.0:
        raise RuntimeError(f"Single-threaded HiGHS initialization failed: {result.message}")
