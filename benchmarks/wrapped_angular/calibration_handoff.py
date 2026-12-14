"""Pack or restore verified, private, unscored prospective checkpoints.

Local files only. No encryption or upload. Use a quiescent joined directory,
a trusted private parent directory and an independently retained archive digest.
Never use a destination left with an .INCOMPLETE marker.
"""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

from . import calibration_handoff_format as fmt
from .calibration_checkpoint import progress
from .calibration_design import MODES
from .calibration_receipts import require


def regular(path):
    meta = path.lstat()
    require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1, "Expected an unlinked regular file")
    return meta


def trusted_parent(path):
    """Fail closed on linked ancestors. Use private real directories on the local machine."""
    require(path.name not in ("", ".", "..") and path.parent.resolve(strict=True) == path.parent.absolute(),
            "Use an existing parent directory with no links or traversal")
    meta = path.parent.lstat()
    require(stat.S_ISDIR(meta.st_mode) and meta.st_uid == os.geteuid() and not meta.st_mode & 0o077,
            "Choose an existing owner-only parent directory")


def sync_dir(directory):
    """Persist child names in addition to each newly written file on local Linux storage."""
    descriptor = os.open(directory, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def source_tree(source):
    trusted_parent(source)
    require(stat.S_ISDIR(source.lstat().st_mode), "Not a checkpoint directory")
    paths = []
    for folder in source.iterdir():
        require(folder.name in MODES and stat.S_ISDIR(folder.lstat().st_mode),
                "Unexpected checkpoint directory")
        for child in folder.iterdir():
            regular(child)
            paths.append(child.relative_to(source).as_posix())
    files = {}
    formats, total = fmt.inventory(paths)
    for key, limit in formats.items():
        path = source/key
        require(0 < regular(path).st_size <= limit, "Unexpected private member length")
        raw = path.read_bytes()
        fmt.validate(key, raw)
        files[key] = fmt.record(raw)
    verify_fits(source, total)
    return files


def verify_fits(root, total):
    """Use the normal score-free gate and never print a failed numerical comparison."""
    try:
        counts = sum(progress(root).values(), Counter())
    except Exception:
        raise ValueError("Failed prospective receipt verification") from None
    require(counts.total() == 252 and counts["passed"]+counts["warning"] == total
            and not counts["partial"], "Incomplete or inconsistent verified tree")


def archive_digest(stream):
    stream.seek(0)
    digest = sha256()
    while block := stream.read(1024*1024):
        digest.update(block)
    stream.seek(0)
    return digest.hexdigest()


def pack(source, destination, parent_sha256=None):
    trusted_parent(destination)
    require(not destination.resolve().is_relative_to(source.resolve()), "Store the package outside the source")
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("Refusing to overwrite an existing package")
    files = source_tree(source)
    header = fmt.manifest(files, parent_sha256)
    expected = fmt.canonical(header)
    with NamedTemporaryFile(dir=destination.parent) as temp:
        with ZipFile(temp, "w", allowZip64=False) as data:
            data.writestr(fmt.member(fmt.HEADER), expected)
            for path, stamp in files.items():
                payload = (source/path).read_bytes()
                require(fmt.record(payload) == stamp, "Checkpoint changed during packaging")
                data.writestr(fmt.member(path), payload)
        temp.flush()
        os.fsync(temp.fileno())
        count = fmt.directory(temp, fmt.MAX_ENTRIES, fmt.MAX_SIZE)
        with ZipFile(temp) as archive:
            require(fmt.check(archive, count) == header, "Package replay failed")
        checksum = archive_digest(temp)
        # An exclusive hard link gives complete publication or none on this local filesystem.
        os.link(temp.name, destination)
    sync_dir(destination.parent)
    return dict(verified=header["verified"], sha256=checksum)


def copy_verified(archive, directory, header):
    """Extract only trusted design paths to brand-new files below the fresh directory."""
    names, _ = fmt.inventory(header["files"])
    for mode in MODES:
        if mode+"/engine.json" in names:
            (directory/mode).mkdir(mode=0o700)
    for key in names:
        target = directory/key
        raw = archive.read(key)
        require(fmt.record(raw) == header["files"][key], "Package changed while restoring")
        with target.open("xb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
    for folder in directory.iterdir():
        sync_dir(folder)
    sync_dir(directory)
    require(source_tree(directory) == header["files"], "Restored bytes failed verification")


def restore(source, expected_sha256, destination):
    trusted_parent(source)
    trusted_parent(destination)
    require(0 < regular(source).st_size <= fmt.MAX_SIZE, "Unexpected private archive size")
    fmt.fingerprint(expected_sha256)
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("Restore requires a fresh directory")
    with source.open("rb") as stream:
        require(archive_digest(stream) == expected_sha256, "Archive SHA-256 differs from trusted digest")
        count = fmt.directory(stream, fmt.MAX_ENTRIES, fmt.MAX_SIZE)
        with ZipFile(stream) as archive:
            header = fmt.check(archive, count)
            destination.mkdir(mode=0o700)
            marker = destination/".INCOMPLETE"
            marker.touch(mode=0o600, exist_ok=False)
            sync_dir(destination)
            sync_dir(destination.parent)
            with TemporaryDirectory(dir=destination, prefix=".receiving-") as path:
                scratch = Path(path)
                copy_verified(archive, scratch, header)
                require(archive_digest(stream) == expected_sha256, "Changed archive during verification")
                for mode in MODES:
                    if (scratch/mode).is_dir():
                        (scratch/mode).rename(destination/mode)
            sync_dir(destination)
            marker.unlink()
            sync_dir(destination)
    return dict(verified=header["verified"], sha256=expected_sha256)


def main():
    from .calibration_private_cli import private_call

    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_subparsers(required=True, dest="action")
    make = operation.add_parser("pack")
    make.add_argument("--run", type=Path, required=True)
    make.add_argument("--archive", type=Path, required=True)
    make.add_argument("--parent-sha256")
    recover = operation.add_parser("restore")
    recover.add_argument("--archive", type=Path, required=True)
    recover.add_argument("--output", type=Path, required=True)
    recover.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "pack":
        result = private_call(parser, pack, args.run, args.archive, args.parent_sha256)
    else:
        result = private_call(parser, restore, args.archive, args.sha256, args.output)
    print("Verified", result["verified"], "of 252 private fits")
    print("SHA-256", result["sha256"])


if __name__ == "__main__":
    main()
