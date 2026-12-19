"""Restore the published fits and atlas without replacing local work."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("release-artifacts.sha256")
SOURCE = "f9da69d001011a9e3653ea4afd4e78e09833502c"
RELEASE = "https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/"
ATLAS = "comparisons/wrapped-angular-covariance/three-scale-atlas.pdf"


def artifact_name(path):
    if path == ATLAS:
        return "three-scale-atlas.pdf"
    match = re.fullmatch(r"eruptions/([a-z0-9-]+)/results/wrapped-angular-covariance/posterior\.npz", path)
    if not match:
        raise ValueError(f"Unexpected release path {path}")
    return match[1] + "-posterior.npz"


def manifest():
    records = {}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        artifact_name(name)
        if not re.fullmatch("[0-9a-f]{64}", digest) or name in records:
            raise ValueError(f"Invalid release entry for {name}")
        records[name] = digest
    if ATLAS not in records or len(records) < 2:
        raise ValueError("Incomplete release manifest")
    return records


def _history(name):
    # A full clone normally has the original blob. Do not fetch other Git history.
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "--no-lazy-fetch", "--no-replace-objects", "cat-file", "blob", f"{SOURCE}:{name}"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None
    return result.stdout if result.returncode == 0 else None


def _fetch(url, name):
    for delay in (0, 1, 3):
        if delay:
            time.sleep(delay)
        try:
            with urlopen(url, timeout=90) as response:
                return response.read(64 * 1024**2)
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code == 404:
                raise
            if delay == 3:
                raise RuntimeError(f"Could not restore {name}") from error


def _download(name, digest):
    try:
        data = _fetch(RELEASE + artifact_name(name), name)
    except HTTPError as error:
        if error.code != 404:
            raise
        reason = "missing"
    else:
        if sha256(data).hexdigest() == digest:
            return data
        reason = "SHA-256 mismatch"
    # The moving release may be newer than the checkout. The archived
    # revision is admissible only for the exact requested bytes.
    print(f"Release asset {reason}. Checking the pinned source for {name}", flush=True)
    base = "https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs"
    data = _fetch(f"{base}/{SOURCE}/{name}", name)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def _restore(name, digest, offline):
    target = ROOT / name
    if target.is_symlink() or target.resolve() != target:
        raise ValueError(f"Refusing redirected release path {name}")
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Local {name} differs from the release. Preserve it before restoring.")
        return
    data = _history(name)
    if data is None or sha256(data).hexdigest() != digest:
        if offline:
            raise FileNotFoundError(f"No matching local artifact {name}. Run python scripts/release_artifacts.py")
        data = _download(name, digest)
    # A concurrent restore or a local fit must never be overwritten.
    with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
        temp.write(data)
        temp.flush()
        try:
            os.link(temp.name, target)
        except FileExistsError:
            if target.is_symlink() or sha256(target.read_bytes()).hexdigest() != digest:
                raise


def ensure_artifacts(*, offline=False, case=None):
    """Restore and verify a single posterior or the complete publication."""
    records = manifest()
    if case is not None:
        name = f"eruptions/{case}/results/wrapped-angular-covariance/posterior.npz"
        if name not in records:
            raise ValueError(f"No published posterior for {case}")
        records = {name: records[name]}
    for name, digest in records.items():
        _restore(name, digest, offline)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only existing files and local Git history")
    parser.add_argument("--case", help="Restore only this eruption's posterior, for example b-tm")
    args = parser.parse_args()
    count = ensure_artifacts(offline=args.offline, case=args.case)
    print(f"Release files verified: {count}")
