"""Fill existing GitHub release drafts. Never replace files, create tags or publish."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

REPO = "siyulai21/tephra-fallout-isopachs"
SOURCE = "f9da69d001011a9e3653ea4afd4e78e09833502c"
TARGET = "8f623984bf8c596f35e70b124e285d4f5ca36ef8"
LEGACY = "v0-legacy-archive"
FITS = "artifacts-latest"
DRAFTS = {
    LEGACY: (488794567, "dbc41fd02d458b83bb99730f886331d445b61bd8c03db0c7b21900297e435150"),
    FITS: (488794579, "254df6f12018f75985cb4168d30dfddd997f9e9d9232d0dcfce277c72cadf8b3"),
}
ASSET = re.compile(r"[a-z0-9-]+-posterior\.npz|three-scale-atlas\.pdf|tephra-benchmarks-comparisons\.tar\.gz")


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"]))


def verify(folder, expected):
    """Require the exact approved list, names and bytes, including SHA256SUMS."""
    sums = folder / "SHA256SUMS"
    files = {p.name: p for p in folder.iterdir() if p != sums}
    if not files or any(not ASSET.fullmatch(name) for name in files):
        raise ValueError("Unexpected release files")
    hashes = {name: digest(files[name]) for name in sorted(files)}
    manifest = "".join(f"{value}  {name}\n" for name, value in hashes.items()).encode("ascii")
    if sha256(manifest).hexdigest() != expected or sums.read_bytes() != manifest:
        raise ValueError("Release files differ from reviewed checksums")
    return {**hashes, "SHA256SUMS": expected}


def historical(history, work):
    """Rebuild the two #258 payloads from the pinned public revision."""
    git = ["git", "-C", str(history)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != SOURCE:
        raise ValueError("Unexpected archive revision")
    archive, fits = work / LEGACY, work / FITS
    archive.mkdir()
    fits.mkdir()
    with (archive / "tephra-benchmarks-comparisons.tar.gz").open("xb") as output:
        cmd = [*git, "archive", "--format=tar", SOURCE, "benchmarks", "comparisons"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as tar:
            subprocess.run(["gzip", "-n", "-4"], stdin=tar.stdout, stdout=output, check=True)
            if tar.wait():
                raise ValueError("Git archive failed")
    for fit in history.glob("eruptions/*/results/wrapped-angular-covariance/posterior.npz"):
        shutil.copyfile(fit, fits / (fit.parents[2].name + "-posterior.npz"))
    shutil.copyfile(history / "comparisons/wrapped-angular-covariance/three-scale-atlas.pdf",
                    fits / "three-scale-atlas.pdf")
    for folder in (archive, fits):
        lines = [f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir())]
        (folder / "SHA256SUMS").write_bytes("".join(lines).encode("ascii"))
    return [(release_id, tag, TARGET, work / tag, checksum) for tag, (release_id, checksum) in DRAFTS.items()]


def from_run(work, draft_id, artifact_id, expected):
    """Read a flat artifact as data only, from this repository and the target SHA."""
    if not all(re.fullmatch("[1-9][0-9]*", n) for n in (draft_id, artifact_id)):
        raise ValueError("Expected numeric GitHub IDs")
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("Expected the SHA-256 of the approved SHA256SUMS")
    artifact = api(f"actions/artifacts/{artifact_id}")
    run = artifact["workflow_run"]
    if (artifact["expired"] or artifact["id"] != int(artifact_id)
            or run["head_repository_id"] != run["repository_id"]
            or not re.fullmatch("[0-9a-f]{40}", run["head_sha"])):
        raise ValueError("Expected an unexpired artifact from this repository")
    bundle = work / "source.zip"
    with bundle.open("xb") as output:
        subprocess.run(["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip"],
                       stdout=output, check=True)
    if "sha256:" + digest(bundle) != artifact["digest"]:
        raise ValueError("Unexpected Actions archive digest")
    files = work / "files"
    files.mkdir()
    with ZipFile(bundle) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > 4 * 1024**3:
            raise ValueError("Artifact exceeds the staging limit")
        for entry in archive.infolist():
            if entry.filename != "SHA256SUMS" and not ASSET.fullmatch(entry.filename):
                raise ValueError("Unexpected artifact entry")
            with archive.open(entry) as source, (files / entry.filename).open("xb") as target:
                shutil.copyfileobj(source, target)
    return [(int(draft_id), None, run["head_sha"], files, expected)]


def pending(release_id, tag, target, folder, hashes):
    data = api(f"releases/{release_id}")
    name = data["tag_name"]
    if (data["id"] != release_id or not data["draft"] or data["target_commitish"] != target
            or (tag is not None and name != tag) or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]*", name)):
        raise ValueError("Release is not the expected draft at the reviewed commit")
    # The CLI uploads by tag. Confirm that it resolves to the exact draft ID.
    url = subprocess.check_output(["gh", "release", "view", name, "--repo", REPO,
                                   "--json", "apiUrl", "--jq", ".apiUrl"], text=True).strip()
    if url != f"https://api.github.com/repos/{REPO}/releases/{release_id}":
        raise ValueError("Ambiguous release tag")
    missing = dict(hashes)
    for asset in data["assets"]:
        key = asset["name"]
        if (key not in missing or asset["state"] != "uploaded"
                or asset.get("digest") != "sha256:" + missing[key]
                or asset["size"] != (folder / key).stat().st_size):
            raise ValueError("Unexpected existing asset. Refusing replacement.")
        del missing[key]
    return name, [folder / key for key in missing]


def upload(drafts):
    # Check all drafts before writing to either. Recheck after each upload.
    plans = []
    for release_id, tag, target, folder, expected in drafts:
        hashes = verify(folder, expected)
        name, files = pending(release_id, tag, target, folder, hashes)
        plans.append((release_id, name, target, folder, hashes, files))
    for release_id, name, target, folder, hashes, files in plans:
        if files:
            subprocess.run(["gh", "release", "upload", name, "--repo", REPO, *files], check=True)
        if pending(release_id, name, target, folder, hashes)[1]:
            raise ValueError("Draft upload incomplete")
        print(f"Verified {len(hashes)} files on draft {name}. Uploaded {len(files)}.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        work = Path(directory)
        if os.environ["GITHUB_EVENT_NAME"] == "push":
            upload(historical(Path("history"), work))
        elif os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
            upload(from_run(work, os.environ["DRAFT_ID"], os.environ["ARTIFACT_ID"],
                            os.environ["MANIFEST_SHA256"]))
        else:
            raise ValueError("Unsupported trigger")
