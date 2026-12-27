"""Read-only recovery and identity checks for the two frozen 29-survey transport trials."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

from src.empirical_isopach.models.wrapped_angular.packet import protocol
from src.empirical_isopach.models.wrapped_angular.report import digest, verified_release
from src.empirical_isopach.thickness_area.estimates import verified_estimates

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/transport-normalization"
INDEX = "7e6ffc398141d2a2b25dc40b901c7c8c442e1cf612e60bfb1731bd31f4454344"
ENGINE = "f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29"
MODES = ("normalized-transport", "tapered-advection")
LOCK = ".wrapped-publication.lock"


def subjects(path=STUDY / "inputs.json"):
    content = path.read_bytes()
    if sha256(content).hexdigest() != INDEX:
        raise ValueError("Unexpected catalogue edition")
    records = json.loads(content)
    if len(records) != 29 or len({r["slug"] for r in records}) != 29:
        raise ValueError("The matched study needs all 29 distinct surveys")
    return records


def candidate(record, mode):
    if mode not in MODES:
        raise ValueError("Unknown transport law")
    return {**record["identity"], "continuation": mode, "protocol": protocol(mode), "engine_sha256": ENGINE}


@contextmanager
def read_lease(path):
    """Do not create a file or contend with a running writer. Never infer liveness from age."""
    if os.name != "posix":
        yield "unknown"
        return
    import fcntl

    try:
        lock = path.open("rb")
    except FileNotFoundError:
        # A copied release may be complete and have no lock. It could also be
        # about to start, so no liveness inference is justified.
        yield "absent"
        return
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield "busy"
            return
        try:
            yield "free"
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate(folder, identity, reference=None):
    """Bind output to the expected data, transport setting, solver and archive inventory."""
    receipt = folder / "artifacts.json"
    if reference is not None and digest(receipt) != reference:
        return "wrong reference"
    if not verified_release(folder, identity):
        return "invalid fit"
    if not verified_estimates(folder, folder / "volume-methods", archived=True):
        return "invalid volume laws"
    return "verified"


def inspect(folder, identity, reference=None):
    """The lock takes priority over an old receipt while files are replaced."""
    if not folder.exists():
        return {"lock": "absent", "state": "missing"}
    if not folder.is_dir():
        return {"lock": "unknown", "state": "invalid folder"}
    try:
        with read_lease(folder / LOCK) as lock:
            if lock == "busy":
                return {"lock": lock, "state": "writing"}
            if (folder / "artifacts.json").is_file():
                state = validate(folder, identity, reference)
            elif any(f.name != LOCK for f in folder.iterdir()):
                state = "partial"
            else:
                state = "empty"
            # The worker can only appear in this window if our initial read
            # found no lock. Treat this race as inconclusive.
            if lock == "absent" and (folder / LOCK).exists():
                return {"lock": "changed", "state": "recheck"}
            return {"lock": lock, "state": state}
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        return {"lock": "unknown", "state": "unreadable", "error": type(exc).__name__}


def inventory(base, reference=None):
    for record in subjects():
        slug = record["slug"]
        if reference is not None:
            folder = reference / "eruptions" / slug / "results/wrapped-angular-covariance"
            yield dict(
                slug=slug,
                mode="historical",
                **inspect(folder, record["identity"], record["reference_sha256"]),
            )
        for mode in MODES:
            state = inspect(base / mode / slug, candidate(record, mode))
            yield dict(slug=slug, mode=mode, **state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Parent of both transport folders")
    parser.add_argument("--reference", type=Path, help="Optional fixed historical catalogue root")
    parser.add_argument("--json", action="store_true", help="Include all unstarted slots and observed locks")
    parser.add_argument(
        "--require-complete", action="store_true", help="Fail on anything except full verified releases"
    )
    args = parser.parse_args()
    rows = list(inventory(args.run, args.reference))
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for mode in sorted({r["mode"] for r in rows}):
            counts = Counter(r["state"] for r in rows if r["mode"] == mode)
            print(mode, ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        for r in rows:
            if r["state"] not in ("missing", "verified"):
                print(" ", r["mode"], r["slug"], r["state"], f"(lock {r['lock']})")
    if args.require_complete and any(r["state"] != "verified" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
