"""Exercise the draft boundary without credentials or network writes."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from scripts import upload_release_assets as release


def payload(folder):
    folder.mkdir()
    (folder / "case-posterior.npz").write_bytes(b"posterior")
    data = sha256(b"posterior").hexdigest() + "  case-posterior.npz\n"
    (folder / "SHA256SUMS").write_bytes(data.encode())
    return sha256(data.encode()).hexdigest()


def test_resume_verification_and_refusals(tmp_path, monkeypatch):
    folder = tmp_path / "release"
    args = (42, "edition", release.TARGET, folder, payload(folder))
    record = dict(id=42, tag_name="edition", draft=True, target_commitish=release.TARGET, assets=[])
    monkeypatch.setattr(release, "api", lambda path: record)
    url = f"https://api.github.com/repos/{release.REPO}/releases/42"
    monkeypatch.setattr(release.subprocess, "check_output", lambda *a, **kw: url)
    calls = []

    def upload(command, check):
        assert check and command[:6] == ["gh", "release", "upload", "edition", "--repo", release.REPO]
        for p in command[6:]:
            calls.append(p.name)
            record["assets"].append(dict(name=p.name, state="uploaded", size=p.stat().st_size,
                                         digest="sha256:" + release.digest(p)))
            if len(calls) == 1:
                raise TimeoutError("stopped mid-upload")

    monkeypatch.setattr(release.subprocess, "run", upload)
    with pytest.raises(TimeoutError):
        release.upload([args])
    release.upload([args])
    release.upload([args])
    assert calls == ["case-posterior.npz", "SHA256SUMS"]
    for key, wrong in (("draft", False), ("target_commitish", "main"), ("id", 43), ("tag_name", "elsewhere")):
        with monkeypatch.context() as patch:
            patch.setitem(record, key, wrong)
            with pytest.raises(ValueError, match="expected draft"):
                release.upload([args])
    for key, wrong in (("size", 0), ("state", "starter"), ("digest", "unknown"), ("name", "extra")):
        with monkeypatch.context() as patch:
            patch.setitem(record["assets"][0], key, wrong)
            with pytest.raises(ValueError, match="Refusing replacement"):
                release.upload([args])
    assert len(calls) == 2


def test_check_every_draft_before_upload(tmp_path, monkeypatch):
    folder = tmp_path / "payload"
    args = (1, "first", release.TARGET, folder, payload(folder))
    monkeypatch.setattr(release, "pending", lambda *a: ("first", [folder / "SHA256SUMS"]))
    monkeypatch.setattr(release.subprocess, "run", lambda *a, **kw: pytest.fail("premature upload"))
    with pytest.raises(ValueError, match="reviewed checksums"):
        release.upload([args, (2, "second", release.TARGET, folder, "0" * 64)])


def test_future_run_checks_provenance_and_flat_files(tmp_path, monkeypatch):
    folder = tmp_path / "release"
    expected = payload(folder)
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for path in folder.iterdir():
            z.write(path, path.name)
    run = dict(repository_id=2, head_repository_id=2, head_sha=release.TARGET)
    artifact = dict(id=3, expired=False, workflow_run=run)
    monkeypatch.setattr(release, "api", lambda path: artifact)
    monkeypatch.setattr(release.subprocess, "run", lambda cmd, stdout, check: stdout.write(buf.getvalue()))

    def stage(name):
        work = tmp_path / name
        work.mkdir()
        artifact["digest"] = "sha256:" + sha256(buf.getvalue()).hexdigest()
        return release.from_run(work, "42", "3", expected)[0]

    draft_id, tag, head, files, checksum = stage("valid")
    assert (draft_id, tag, head) == (42, None, release.TARGET)
    assert release.verify(files, checksum)["SHA256SUMS"] == expected
    with ZipFile(buf, "a") as z:
        z.writestr("../escape", b"untrusted")
    with pytest.raises(ValueError, match="Unexpected artifact"):
        stage("traversal")
    run["head_repository_id"] = 7
    with pytest.raises(ValueError, match="from this repository"):
        stage("fork")
