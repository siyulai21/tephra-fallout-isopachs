"""Preserve calibration attempts across restarts on a private, local filesystem.

Keep the published estimator, archive format and per-fit identity unchanged.
Only the command drivers use this layer. A fit claims its final array path
before estimating. A receipt is visible only after that array has been checked.
"""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory

from . import calibration_runs as frozen
from .calibration_checkpoint import regular, require_restored
from .calibration_receipts import require


def fingerprint(path):
    require(regular(path), f"Missing file at {path}")
    return frozen.digest(path)


def private_folder(path):
    require(not path.is_symlink(), "Use a separate private directory")
    require_restored(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)


def publish(path, destination):
    """Install complete bytes exclusively. Never fall back to a replacing rename."""
    path.chmod(0o600)
    os.link(path, destination)


def setup_run(folder, transport):
    private_folder(folder.parent)
    private_folder(folder)
    target = folder / "engine.json"
    with TemporaryDirectory(dir=folder) as tmp:
        frozen.setup_run(Path(tmp), transport)
        staged = Path(tmp) / target.name
        try:
            publish(staged, target)
        except FileExistsError:
            pass
        require(regular(target), "Missing engine registration")
        raw = target.read_bytes()
        require(json.loads(raw) == json.loads(staged.read_bytes()), "Different engine or runtime")
        return sha256(raw).hexdigest()


@contextmanager
def fit_files(folder, name, engine_hash):
    """Give the original writer a private directory, including a copy for completed retries."""
    require(
        name and name not in (".", "..", "engine") and Path(name).name == name and "\\" not in name,
        "Invalid survey name",
    )
    require(not folder.is_symlink() and not folder.parent.is_symlink(), "Invalid run folder")
    require_restored(folder.parent)
    engine = folder / "engine.json"
    require(fingerprint(engine) == engine_hash, "Changed engine registration")
    archive, receipt = (folder / f"{name}.{ext}" for ext in ("npz", "json"))
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        staged, record = stage / archive.name, stage / receipt.name
        if regular(receipt):
            before = {path: fingerprint(path) for path in (archive, receipt)}
            for path in before:
                copyfile(path, stage / path.name)
            yield stage
            for path, signature in before.items():
                require(
                    fingerprint(path) == fingerprint(stage / path.name) == signature,
                    "Completed fit changed during verification",
                )
            require(fingerprint(engine) == engine_hash, "Changed engine registration")
            return

        # O_EXCL also rejects a broken symlink. On any failure leave this claim
        # visible to the checkpoint reader as a partial, even when it is empty.
        fd = os.open(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as claim:
            require(not regular(receipt), "Unexpected receipt")
            yield stage
            require(regular(record), "Missing staged receipt")
            meta = json.loads(record.read_bytes())
            require(meta["identity"]["engine_sha256"] == engine_hash, "Different fit engine")
            require(fingerprint(staged) == meta["archive_sha256"], "Different staged arrays")
            with staged.open("rb") as source:
                copyfileobj(source, claim)
            claim.flush()
            owner = os.fstat(claim.fileno())
        require(
            os.path.samestat(archive.lstat(), owner) and fingerprint(archive) == meta["archive_sha256"],
            "Changed array reservation",
        )
        require(fingerprint(engine) == engine_hash, "Changed engine registration")
        publish(record, receipt)


def run_once(folder, name, data, latitude, transport, engine_hash, probes=None):
    with fit_files(folder, name, engine_hash) as stage:
        return frozen.run_once(stage, name, data, latitude, transport, engine_hash, probes)


def reserve_release(root, expected, required, optional):
    """Serialize inspection and marker creation, even if another publisher finishes in between."""
    import fcntl

    private_folder(root)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_restored(root)
        initial = {p.name for p in root.iterdir()}
        require(set(required) <= initial <= set(required) | set(optional), "Unexpected release contents")
        require(initial <= set(expected), "Unexpected release input")
        existing = {name: fingerprint(root / name) for name in initial}
        with (root / ".INCOMPLETE").open("xb") as claim:
            return existing, os.fstat(claim.fileno())
    finally:
        os.close(fd)


@contextmanager
def release_files(root, expected, *, required=(), optional=()):
    """Stage a full release and keep failed installations visibly incomplete.

    The only existing files allowed are declared inputs, copied for validation
    and never replaced. A later footprint pass may build on verified volumes.
    """
    existing, owner = reserve_release(root, expected, required, optional)
    marker = root / ".INCOMPLETE"
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for name in existing:
            copyfile(root / name, stage / name)
        yield stage
        require({p.name for p in stage.iterdir()} == set(expected), "Incomplete release")
        finished = {name: fingerprint(stage / name) for name in expected}
        for name, signature in existing.items():
            require(finished[name] == fingerprint(root / name) == signature, "Changed release input")
        for name in sorted(set(expected) - existing.keys()):
            publish(stage / name, root / name)
    require({p.name for p in root.iterdir()} == set(expected) | {marker.name}, "Unexpected release files")
    for name, signature in finished.items():
        require(fingerprint(root / name) == signature, "Damaged installed release")
    require(os.path.samestat(marker.lstat(), owner), "Changed release marker")
    marker.unlink()
