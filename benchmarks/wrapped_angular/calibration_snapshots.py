"""Verify all Python sources in either registered challenge snapshot."""

import argparse
from hashlib import sha256
from pathlib import Path


# SHA-256 over sha256sum-style records, sorted by path relative to the archive
# root. The two hashes include src/empirical_isopach/core/conditioning.py,
# a transitive dependency absent from the original per-fit model signatures.
BASE = "61df518fd05b28c0ea04cea0beaa04af0586c3d4"
CANDIDATE = "8d94fc059fb97d7c1b5330801848731edc29dcab"
EXPECTED = {
    BASE: "4683f2a99362b723cbcc997cfdc0d10aa930123c4ebf77a6bdd54a7994768b08",
    CANDIDATE: "6628d08b1905cc145e80c49f30e629086eeda62dcb6c421ffe0d52bee46d1aef",
}


def signature(root):
    files = sorted(path.relative_to(root).as_posix() for path in (root / "src").rglob("*.py"))
    manifest = sha256()
    for name in files:
        digest = sha256((root / name).read_bytes()).hexdigest()
        manifest.update(f"{digest}  {name}\n".encode())
    return len(files), manifest.hexdigest()


def check(root, revision):
    count, digest = signature(root)
    if digest != EXPECTED[revision]:
        raise ValueError(f"Different source snapshot at {root}. Expected {revision}, got {count} files with {digest}")
    return count, digest


def check_loaded(revision):
    """Resolve the imported modules, independent of the current working directory."""
    from src import Laea
    from src.empirical_isopach.core import conditioning
    from src.empirical_isopach.models.wrapped_angular import fitting

    root = Path(fitting.__file__).resolve().parents[4]
    for module in (Laea, conditioning, fitting):
        expected = root.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise ValueError(f"Mixed source locations at {module.__name__}")
    return check(root, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", choices=("base", "candidate"))
    parser.add_argument("--root", type=Path, help="Check a source tree instead of the imported model")
    args = parser.parse_args()
    revision = BASE if args.edition == "base" else CANDIDATE
    count, digest = check(args.root, revision) if args.root else check_loaded(revision)
    print(f"{revision} verified {count} Python files with manifest {digest}")
