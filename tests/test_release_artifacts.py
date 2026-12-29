"""Terrain hydration and package boundaries."""
from glob import glob
from io import BytesIO
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 uses pytest’s TOML dependency.
    import tomli as tomllib

from scripts import release_artifacts as release


def test_distribution_excludes_locally_restored_papers(tmp_path):
    private = [
        "aira-osumi/figures/kobayashi1983.pdf", "shikotsu-1/figures/kakuwa2013.pdf",
        "cordon-caulle-2011/Pistolesi-ESM1.docx", "toya/Machida-Table1.pdf",
        "mazama/buckland2024.pdf", "mazama/buckland2024-s2.docx", "mazama/crawford2025.pdf",
        "mazama/davies2024.pdf", "mazama/jensen2021.pdf", "mazama/rabett2019.pdf",
    ]
    public = ["cordon-caulle-2011/upstream.json", "toya/field-records.csv"]
    for name in private + public:
        path = tmp_path / "data/sources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with (release.ROOT / "pyproject.toml").open("rb") as stream:
        patterns = tomllib.load(stream)["tool"]["setuptools"]["package-data"]["empirical_isopach._data"]
    included = {
        tmp_path / "data" / path for pattern in patterns
        for path in glob(pattern, root_dir=tmp_path / "data", recursive=True)
    }
    assert included == {tmp_path / "data/sources" / name for name in public}


def test_offline_relief_inventory():
    from src.empirical_isopach.visualization import relief

    assert release.ensure_relief(offline=True) == len(relief.REGIONAL_BYTES) > 0


def test_regional_grid_cache_is_verified_on_download_and_reuse(tmp_path, monkeypatch):
    from src.empirical_isopach.visualization import relief

    package = tmp_path / "wheel"
    package.mkdir()
    cache = tmp_path / "cache"
    monkeypatch.setattr(relief, "ASSETS", package)
    monkeypatch.setenv("TEPHRA_RELIEF_CACHE", str(cache))
    monkeypatch.delenv("TEPHRA_OFFLINE", raising=False)
    name = next(iter(relief.REGIONAL_BYTES))
    payload = (release.ROOT / "src/empirical_isopach/assets/relief" / name).read_bytes()
    assert len(payload) == relief.REGIONAL_BYTES[name]
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(relief, "urlopen", fetch)
    with pytest.raises(FileNotFoundError):
        relief.tile_path(name, offline=True)
    with pytest.raises(FileNotFoundError):
        relief.tile_path("global-44.npz")
    with pytest.raises(KeyError):
        relief.tile_path("../outside.npz")
    assert not calls
    path = relief.tile_path(name)
    assert path == cache / name and path.read_bytes() == payload
    assert relief.tile_path(name, offline=True) == path
    path.write_bytes(b"local edits")
    with pytest.raises(ValueError, match="source receipt"):
        relief.tile_path(name)
    assert path.read_bytes() == b"local edits"
    assert calls == [relief.REGIONAL_URL + name]
    path.unlink()
    monkeypatch.setattr(relief, "urlopen", lambda *a, **kw: BytesIO(b"wrong file"))
    with pytest.raises(ValueError, match="source receipt"):
        relief.tile_path(name)
    assert not path.exists() and not list(package.iterdir())


def test_replay_copies_do_not_get_repackaged():
    from src.empirical_isopach.visualization import relief

    with (release.ROOT / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)["tool"]["setuptools"]
    assert set(config["exclude-package-data"]["empirical_isopach"]) == {
        f"assets/relief/{name}" for name in relief.REGIONAL_BYTES
    }
    assert not any(n.startswith("global-") for n in relief.REGIONAL_BYTES)
