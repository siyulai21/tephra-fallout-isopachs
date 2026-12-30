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
    """Reconstruct the original cone reference only for the signed volume studies."""
    from benchmarks import mocho_airfall

    def survey(slug):
        name = f"{slug}-field-sections-fitting.csv"
        with monkeypatch.context() as archive:
            archive.setattr(mocho_airfall, "VENT", (-72.027, -39.927))
            content = mocho_airfall.build(slug)[mocho_airfall.ROOT / "data/inputs" / name]
        path = tmp_path / name
        path.write_bytes(content)
        return path

    return survey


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
