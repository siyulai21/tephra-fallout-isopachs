"""The published files may leave Git, but a replay still requires their exact bytes."""
from hashlib import sha256
from io import BytesIO
import subprocess
from urllib.error import HTTPError, URLError

import pytest

from scripts import release_artifacts as release


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    target = tmp_path / release.ATLAS
    target.parent.mkdir(parents=True)
    return target


def test_manifest_and_names():
    records = release.manifest()
    assert len(records) == 37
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
        return BytesIO(b"bad" if len(calls) == 2 else published)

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
    assert calls == [release.RELEASE + "three-scale-atlas.pdf"] * 3


def test_missing_asset_uses_only_the_pinned_historical_edition(checkout, monkeypatch):
    data = b"verified map"
    requested = []

    def missing(url, timeout):
        requested.append(url)
        if url.startswith(release.RELEASE):
            raise HTTPError(url, 404, "missing", None, None)
        return BytesIO(data)

    monkeypatch.setattr(release, "urlopen", missing)
    release._restore(release.ATLAS, sha256(data).hexdigest(), False)
    assert requested == [
        release.RELEASE + "three-scale-atlas.pdf",
        f"https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/{release.SOURCE}/{release.ATLAS}",
    ]
    assert checkout.read_bytes() == data


def test_refuse_redirected_path(checkout):
    checkout.symlink_to(checkout.with_suffix(".private"))
    with pytest.raises(ValueError, match="redirected"):
        release._restore(release.ATLAS, "0"*64, False)
