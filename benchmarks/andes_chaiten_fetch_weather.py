"""Retrieve registered public weather inputs into a local, private directory."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from benchmarks.andes_chaiten_weather import sources
from benchmarks.european_airfall import ROOT

GROUPS = {
    "wind": {"NCEP1", "20CRv2", "ERA5", "IGRA", "ISD"},
    "satellite": {"CMR", "GIBS"},
    "notes": {"control", "history", "manual", "reference"},
}


def select(groups):
    if not set(groups).issubset(GROUPS):
        raise ValueError("Unknown weather group")
    collections = set().union(*(GROUPS[key] for key in groups))
    records = [r for r in sources().values() if r["collection"] in collections]
    names = [r["file"] for r in records]
    if (not records or len(set(names)) != len(names)
            or any(urlsplit(r["url"]).scheme != "https" for r in records)):
        raise ValueError("Invalid registered source")
    return records


def fetch(folder, *, groups=("wind", "satellite"), local=False):
    """Existing files never change. A live server can change metadata or the underlying data."""
    folder = folder.expanduser().resolve()
    if folder.is_relative_to(ROOT.resolve()):
        raise ValueError("Keep station observations and source images outside the repository")
    if not local:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    counts = Counter()
    for r in select(groups):
        path = folder/r["file"]
        if not path.exists() and not local:
            request = Request(r["url"], headers={"User-Agent": "tephra-fallout-isopachs/1.0 climate verification"})
            with urlopen(request, context=ssl.create_default_context(), timeout=120) as response:
                body = response.read()
            with TemporaryDirectory(dir=folder) as temp:
                candidate = Path(temp)/"download"
                candidate.write_bytes(body)
                candidate.chmod(0o600)
                path.hardlink_to(candidate)
        if path.exists():
            digest = sha256(path.read_bytes()).hexdigest()
            state = "same" if digest == r["sha256"] else "changed"
        else:
            digest, state = "-", "missing"
        print(state, digest, path.name, flush=True)
        counts[state] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--groups", choices=list(GROUPS), nargs="+", default=["wind", "satellite"])
    parser.add_argument("--local", action="store_true", help="Inspect the cache without network access")
    parser.add_argument("--strict", action="store_true", help="Fail on changed bytes including metadata")
    args = parser.parse_args()
    status = fetch(args.directory, groups=args.groups, local=args.local)
    print(dict(status))
    if status["missing"] or (args.strict and status["changed"]):
        raise SystemExit(1)
