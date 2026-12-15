"""Check an explicitly named, separately authenticated local handover in a trusted POSIX snapshot.

The default check reads just the manifest. --files streams the listed files for
comparison. Neither mode interprets the files or searches for other studies.
"""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import re
import stat

LIMIT = 1024 * 1024  # Bound the inventory in memory. Data files are streamed.
DIGEST = re.compile("[0-9a-f]{64}")


@contextmanager
def regular(root, parts):
    """Open relative to the chosen directory without following member links."""
    with ExitStack() as dirs:
        for part in parts[:-1]:
            root = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
            dirs.callback(os.close, root)
        if not stat.S_ISREG(os.stat(parts[-1], dir_fd=root, follow_symlinks=False).st_mode):
            raise ValueError("Expected a regular file")
        # A pipe in place of a regular file must not hang the next session.
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
        dirs.callback(os.close, fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file")
        os.set_blocking(fd, True)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream


def inventory(raw, expected, count):
    """Accept only a simple LF-terminated subset of sha256sum format."""
    if len(raw) > LIMIT:
        raise ValueError("Manifest exceeds 1 MiB")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Manifest digest differs")
    if not raw.endswith(b"\n") or raw.count(b"\n") != count:
        raise ValueError("Check the expected file count and final newline")
    result = []
    seen = set()
    for n, row in enumerate(raw[:-1].split(b"\n"), 1):
        try:
            checksum, sep, name = row.decode("utf-8").partition("  ")
        except UnicodeError:
            raise ValueError(f"Expected UTF-8 at row {n}") from None
        parts = name.split("/")
        if (
            not sep
            or not DIGEST.fullmatch(checksum)
            or not name.isprintable()
            or "\\" in name
            or ":" in name
            or any(not part or part.startswith(".") or part != part.strip() for part in parts)
            or name.casefold() in seen
        ):
            raise ValueError(f"Check digest, spacing, path and uniqueness at row {n}")
        seen.add(name.casefold())
        result.append((checksum, parts))
    return result


def check(path: Path, expected: str, count: int, *, files=False):
    if not DIGEST.fullmatch(expected) or count <= 0:
        raise ValueError("Supply the trusted lowercase SHA-256 and positive file count")
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Requires POSIX directory descriptors and O_NOFOLLOW")
    if path.name in ("", ".", ".."):
        raise ValueError("Name a manifest file")
    try:
        root = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise ValueError("Cannot use the selected handover directory") from None
    try:
        try:
            with regular(root, [path.name]) as stream:
                raw = stream.read(LIMIT + 1)
        except (OSError, ValueError):
            raise ValueError("Cannot read the selected regular manifest") from None
        items = inventory(raw, expected, count)
        if files:
            for n, (digest, parts) in enumerate(items, 1):
                try:
                    with regular(root, parts) as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                except (OSError, ValueError):
                    raise ValueError(f"Cannot read a regular file at row {n}") from None
                if actual != digest:
                    raise ValueError(f"File digest differs at row {n}")
    finally:
        os.close(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--sha256", required=True, help="Trusted SHA-256 of the complete manifest")
    p.add_argument("--count", required=True, type=int, help="Previously verified number of rows")
    p.add_argument("--files", action="store_true", help="Also read each listed file where authorized")
    args = p.parse_args()
    try:
        check(args.manifest, args.sha256, args.count, files=args.files)
    except ValueError as exc:
        p.error(str(exc))
    print(f"Manifest matches the supplied digest and {args.count} entries.")
    if args.files:
        print("Every listed file matched. Check currency, dependencies and scientific results separately.")
    else:
        print("Manifest only. Listed files remain unchecked.")


if __name__ == "__main__":
    main()
