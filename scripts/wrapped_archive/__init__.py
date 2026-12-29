"""Immutable citation and plate links for field audits. No replay or downloads."""

import posixpath
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/siyulai21/tephra-fallout-isopachs"
EDITION = "c00cc436ec2b43e17f998d075ac5e4f38ca95a0f"
REPLAY_EDITION = "15ddfac177b02ea5a233d791fbbda6ffe7fff860"
PLATES = {
    path: checksum for checksum, path in (
        line.split("  ", 1) for line in (ROOT / "scripts/audit-plates.sha256").read_text().splitlines()
    )
}
WRAPPED = "wrapped-angular-covariance"
CAMPANIAN = frozenset((
    "wrapped-black-sea-201", "wrapped-northern-bounds-200", "wrapped-northern-flank-195",
    "wrapped-two-reach",
))


def plate_link(folder, name):
    """Keep the same audit link in a clean checkout and a restored workspace."""
    relative = Path(folder).relative_to(ROOT).as_posix()
    path = posixpath.normpath(posixpath.join(relative, name))
    if path not in PLATES:
        return name
    return f"https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/{REPLAY_EDITION}/{quote(path)}"


def plate_links(folder, text):
    return re.sub(r"(?<=\]\()[^()\s]+\.png(?=\))", lambda m: plate_link(folder, m[0]), text)


def is_archived(path):
    parts = PurePosixPath(path).parts
    return (len(parts) >= 4 and parts[0] == "eruptions" and parts[2] == "results"
            and (parts[3] == WRAPPED
                 or (parts[1] == "campanian-ignimbrite" and parts[3] in CAMPANIAN)))


def archive_url(path, *, raw=False, fragment=""):
    """Link to the immutable edition outside the live results tree."""
    if not is_archived(path):
        raise ValueError(f"Not a wrapped archive path: {path}")
    if raw:
        base = f"https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/{EDITION}"
    else:
        base = f"{REPOSITORY}/blob/{EDITION}"
    return f"{base}/{quote(str(path), safe='/')}" + (f"#{fragment}" if fragment else "")
