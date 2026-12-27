"""The published files may leave Git, but a replay still requires their exact bytes."""
from glob import glob
from hashlib import sha256
from io import BytesIO
import json
import subprocess
from urllib.error import HTTPError, URLError

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 uses pytest’s TOML dependency.
    import tomli as tomllib

from benchmarks.wrapped_angular import wrapped_records
from scripts import release_artifacts as release


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    target = tmp_path / release.ATLAS
    target.parent.mkdir(parents=True)
    return target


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


def test_manifest_and_names():
    records = release.manifest()
    cases = json.loads((release.ROOT / "data/datasets.json").read_text(encoding="utf-8"))["datasets"]
    expected = {}
    for case in wrapped_records(cases):
        folder = f"eruptions/{case['slug']}/results/wrapped-angular-covariance"
        receipt = json.loads((release.ROOT / folder / "artifacts.json").read_text(encoding="utf-8"))
        expected[folder + "/posterior.npz"] = receipt["artifacts_sha256"]["posterior.npz"]
    assert set(records) == set(expected) | {release.ATLAS}
    assert {name: records[name] for name in expected} == expected
    assert len({release.artifact_name(path) for path in records}) == len(records)
    assert release.artifact_name("eruptions/mazama/results/wrapped-angular-covariance/posterior.npz") == "mazama-posterior.npz"
    with pytest.raises(ValueError):
        release.artifact_name("eruptions/../results/wrapped-angular-covariance/posterior.npz")


def test_recover_pinned_git_blob_offline(checkout, monkeypatch):
    data = b"saved atlas"
    (release.ROOT / ".git").mkdir()

    def cat_file(command, **options):
        assert options["cwd"] == release.ROOT
        assert command[-3:] == ["cat-file", "blob", f"{release.SOURCE}:{release.ATLAS}"]
        return subprocess.CompletedProcess(command, 0, data)

    monkeypatch.setattr(release.subprocess, "run", cat_file)
    release._restore(release.ATLAS, sha256(data).hexdigest(), True)
    assert checkout.read_bytes() == data


def test_restore_checks_body_and_preserves_work(checkout, monkeypatch):
    published = b"public"
    digest = sha256(published).hexdigest()
    calls = []

    def remote(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise URLError("retry")
        return BytesIO(b"bad" if len(calls) in (2, 3) else published)

    monkeypatch.setattr(release.time, "sleep", lambda _: None)
    monkeypatch.setattr(release, "urlopen", remote)
    with pytest.raises(FileNotFoundError):
        release._restore(release.ATLAS, digest, True)
    assert not calls
    with pytest.raises(ValueError, match="SHA-256"):
        release._restore(release.ATLAS, digest, False)
    assert not checkout.exists()
    release._restore(release.ATLAS, digest, False)
    assert checkout.read_bytes() == published
    release._restore(release.ATLAS, digest, True)
    checkout.write_bytes(b"local")
    with pytest.raises(ValueError, match="differs"):
        release._restore(release.ATLAS, digest, False)
    assert checkout.read_bytes() == b"local"
    assert calls.count(release.RELEASE + "three-scale-atlas.pdf") == 3
    assert len(calls) == 4


@pytest.mark.parametrize("missing", [True, False])
def test_old_checkout_recovers_only_the_pinned_historical_edition(checkout, monkeypatch, missing):
    data = b"verified map"
    requested = []

    def remote(url, timeout):
        requested.append(url)
        if url.startswith(release.RELEASE):
            if missing:
                raise HTTPError(url, 404, "missing", None, None)
            return BytesIO(b"newer edition")
        return BytesIO(data)

    monkeypatch.setattr(release, "urlopen", remote)
    release._restore(release.ATLAS, sha256(data).hexdigest(), False)
    assert requested == [
        release.RELEASE + "three-scale-atlas.pdf",
        f"https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/{release.SOURCE}/{release.ATLAS}",
    ]
    assert checkout.read_bytes() == data


def test_new_checkout_does_not_accept_stale_git_copy(checkout, monkeypatch):
    data = b"new edition"
    calls = []
    monkeypatch.setattr(release, "_history", lambda name: b"old edition")

    def remote(url, timeout):
        calls.append(url)
        return BytesIO(data)

    monkeypatch.setattr(release, "urlopen", remote)
    digest = sha256(data).hexdigest()
    with pytest.raises(FileNotFoundError, match="No matching local"):
        release._restore(release.ATLAS, digest, True)
    assert not calls and not checkout.exists()
    release._restore(release.ATLAS, digest, False)
    assert checkout.read_bytes() == data
    assert calls == [release.RELEASE + "three-scale-atlas.pdf"]


def test_restore_one_case_without_fetching_other_posteriors_or_atlas(checkout, monkeypatch):
    paths = []
    monkeypatch.setattr(release, "_restore", lambda name, digest, offline: paths.append((name, offline)))
    assert release.ensure_artifacts(case="b-tm", offline=True) == 1
    with pytest.raises(ValueError, match="No published posterior"):
        release.ensure_artifacts(case="../b-tm")
    assert paths == [("eruptions/b-tm/results/wrapped-angular-covariance/posterior.npz", True)]


def test_refuse_redirected_path(checkout):
    checkout.symlink_to(checkout.with_suffix(".private"))
    with pytest.raises(ValueError, match="redirected"):
        release._restore(release.ATLAS, "0"*64, False)


def test_restore_uses_each_reviewed_edition(monkeypatch):
    requests = []
    data = b"reviewed"
    monkeypatch.setattr(release, "_fetch", lambda url, name: requests.append(url) or data)
    for slug in ("tambora", "soufriere-st-vincent-2021", "vesuvius-1631", "vesuvius-pollena-472"):
        path = f"eruptions/{slug}/results/wrapped-angular-covariance/posterior.npz"
        assert release._download(path, sha256(data).hexdigest()) == data
    assert requests == [
        release.DOWNLOADS + "artifacts-tambora-1815/tambora-posterior.npz",
        release.DOWNLOADS + "artifacts-soufriere-st-vincent-2021/soufriere-st-vincent-2021-posterior.npz",
        release.DOWNLOADS + "artifacts-vesuvius-1631/vesuvius-1631-posterior.npz",
        release.DOWNLOADS + "artifacts-latest/vesuvius-pollena-472-posterior.npz",
    ]


def test_release_build_only_accepts_one_registered_case_in_a_new_folder(tmp_path):
    for invalid in ("../b-tm", "unregistered-eruption", "b-tm --output"):
        with pytest.raises(ValueError, match="registered eruption"):
            release.build_case(invalid, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    with pytest.raises(FileExistsError):
        release.build_case("vesuvius-1631", tmp_path)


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
