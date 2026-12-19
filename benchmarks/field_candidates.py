"""Check proposed field reconstructions against an explicit roster, without fitting.

Read-only by default. Staging creates one isolated input registry. Scientific imports
are deferred until checking a fit or the source package at a prepared location.
"""

import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("file", "reported_file", "audit", "archive_evidence")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def contained(base, name):
    path = Path(name)
    require(path.parts and not path.is_absolute() and ".." not in path.parts, "Unsafe relative path")
    target = base / path
    require(target.resolve().is_relative_to(base.resolve()), "Path leaves the selected directory")
    return target


def evidence_fields(entry):
    if entry.get("shared_csv") is True:
        require("reported_file" not in entry["record"], "Shared CSV has a second reported path")
        return ("file", "audit", "archive_evidence")
    require("reported_file" in entry["record"], "Missing reported file or explicit shared CSV")
    return FIELDS


def roster(path):
    doc = json.loads(path.read_bytes())
    require(doc["schema"] == 1, "Unknown roster format")
    out = {}
    for entry in doc["candidates"]:
        rec = entry["record"]
        slug = rec["slug"]
        require(re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", slug) and slug not in out, "Invalid or duplicate case")
        for field in ("revision", "input_revision"):
            require(re.fullmatch("[0-9a-f]{40}", entry[field]), f"{slug} requires a full {field}")
        require(set(entry["sha256"]) == set(evidence_fields(entry)), f"{slug} incomplete source roster")
        require(
            bool(rec.get("validation_design")) == bool(entry.get("validation_sha256")),
            f"{slug} incomplete validation identity",
        )
        hashes = [entry["engine_sha256"], *entry["sha256"].values()]
        if "validation_sha256" in entry:
            hashes.append(entry["validation_sha256"])
        for digest in hashes:
            require(re.fullmatch("[0-9a-f]{64}", digest), f"{slug} invalid digest")
        require(entry["numerical_backend"] in ("reference", "accelerated"), f"{slug} invalid backend")
        out[slug] = entry
    return out


def inputs(entry, data):
    rec = entry["record"]
    bodies = {}
    for field in evidence_fields(entry):
        path = contained(data, rec[field])
        body = path.read_bytes()
        require(sha256(body).hexdigest() == entry["sha256"][field], f"Wrong edition of {rec[field]}")
        bodies[field] = body

    def keys(field):
        rows = csv.DictReader(io.StringIO(bodies[field].decode("utf-8-sig"), newline=""))
        return [r["EvidenceID"] for r in rows]

    ids = keys("file")
    require(len(ids) == len(set(ids)) == entry["sites"] > 0 and all(ids), "Invalid fitting site roster")
    if "reported_file" in bodies:
        require(ids == keys("reported_file"), "Reported and fitting site rosters disagree")
    return bodies


def registry(entry, data):
    doc = json.loads((data / "datasets.json").read_bytes())
    return {**doc, "datasets": [entry["record"]]}


def stage(entry, output, data):
    """Create a fresh stand-alone data directory. Never add a case to the live registry."""
    bodies = inputs(entry, data)
    catalog = registry(entry, data)
    rec = entry["record"]
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    folder = output / "data"
    for field, body in bodies.items():
        target = contained(folder, rec[field])
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as f:
            f.write(body)
    # An interrupted copy lacks this last file. Require a fresh stage if interrupted.
    with (folder / "datasets.json").open("x", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)
        f.write("\n")


def identity(entry):
    rec = entry["record"]
    match = dict(
        input_sha256=entry["sha256"]["file"],
        inventory_sha256=entry["sha256"]["archive_evidence"],
        name=rec["name"],
        observation_model="all-site",
        protocol=entry["protocol"],
        continuation=entry["continuation"],
        numerical_backend=entry["numerical_backend"],
        engine_sha256=entry["engine_sha256"],
    )
    if "validation_design" in rec:
        match.update(validation_design=rec["validation_design"], validation_sha256=entry["validation_sha256"])
    return match


def preflight(entry, work):
    """Use the registered historical reader and validation design, without doing inference."""
    from src.empirical_isopach.core.catalog import datasets, data_directory
    from src.empirical_isopach.models.wrapped_angular import report

    require(
        Path(report.__file__).resolve().is_relative_to((work / "src").resolve()),
        "Imported a different source package",
    )
    require(data_directory().resolve() == (work / "data").resolve(), "Unexpected data directory")
    inputs(entry, work / "data")
    records = datasets()
    require(len(records) == 1, "Expected one isolated case")
    rec = records[0].copy()
    path = rec.pop("path")
    require(rec == entry["record"], "Unexpected registry")
    require(report.engine_sha256() == entry["engine_sha256"], "Different model source")
    obs, meta = report.audited_data(path)
    require(
        len(obs.xy) == entry["sites"] and meta["input_sha256"] == entry["sha256"]["file"],
        "Wrong observations",
    )
    _, inv = report.load_inventory(path, None)
    require(report.digest(inv) == entry["sha256"]["archive_evidence"], "Different site inventory")
    mode = report.effective_mode(obs.xy, meta["vent_lonlat"][1], report.DEFAULT_CONTINUATION)
    require(
        mode == entry["continuation"] and report.protocol(mode) == entry["protocol"], "Different fit geometry"
    )
    if "validation_design" in rec:
        _, plan = report.buffer_plan(obs, meta, path)
        require(
            plan["design"] == rec["validation_design"]
            and report.validation_digest(plan) == entry["validation_sha256"],
            "Different validation masks",
        )


def readers():
    """A historical model may have less stringent release checks."""
    from src.empirical_isopach.models.wrapped_angular import report
    from src.empirical_isopach.thickness_area import estimates

    for module in (report, estimates):
        expected = ROOT.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected.resolve():
            raise ImportError("Use --results from the current checkout, outside any staged model environment")
    return report, estimates


@contextmanager
def stable_folder(folder):
    """Cooperate with POSIX writers, without creating a lock on an archived copy."""
    lock = folder / ".wrapped-publication.lock"
    require(not lock.is_symlink(), "Linked lock")
    if not lock.exists():
        yield
        require(not lock.exists(), "Lock appeared during inspection")
    elif os.name == "posix":
        import fcntl

        require(lock.is_file(), "Non-file lock")
        with lock.open("rb") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            yield
            require(os.path.samestat(os.fstat(f.fileno()), lock.stat()), "Lock changed during inspection")
    else:
        yield


def packet(entry, folder):
    """Never select a result by name, recency or successful process exit."""
    if folder.is_symlink():
        return "linked case directory"
    if not folder.exists():
        return "absent"
    if not folder.is_dir():
        return "invalid output path"
    receipt = folder / "artifacts.json"
    if not receipt.is_file():
        return "directory without a completed receipt"
    try:
        with stable_folder(folder):
            return verify_packet(entry, folder, receipt)
    except BlockingIOError:
        return "publication in progress"
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return "unreadable, changing or invalid packet"


def verify_packet(entry, folder, receipt):
    require(not receipt.is_symlink(), "Linked receipt")
    original = receipt.read_bytes()
    actual = json.loads(original)["identity"]
    expected = identity(entry)
    if actual != expected:
        fields = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        return "different receipt (" + ", ".join(fields) + ")"
    fit, volume = readers()

    for name in fit.RELEASE_FILES:
        contained(folder, name)
    if not fit.verified_release(folder, expected):
        return "failed fit verification"
    report = json.loads((folder / "report.json").read_bytes())
    if report["observations"]["sites"] != entry["sites"]:
        return "wrong site count"
    laws = contained(folder, "volume-methods")
    for name in (*volume.ESTIMATE_FILES, "volume-methods.json"):
        contained(laws, name)
    if not volume.verified_estimates(folder, laws):
        return "fit verified, volume methods missing or incompatible"
    if receipt.read_bytes() != original:
        return "receipt changed during verification"
    return "verified"


def inspect(entry, roots):
    slug = entry["record"]["slug"]
    found = []
    for root in roots:
        folder = contained(root, slug)
        status = packet(entry, folder)
        if status != "absent":
            found.append((folder, status))
    if not found:
        return "absent in supplied roots", False
    lines = " | ".join(f"{folder} [{state}]" for folder, state in found)
    if len(found) > 1:
        return "reconcile multiple candidates — " + lines, False
    return lines, found[0][1] == "verified"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roster", required=True, type=Path, help="Trusted JSON inventory for the edition being checked")
    ap.add_argument("--case", help="Limit to one named case")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--stage", type=Path, help="Write one case to a new scratch directory")
    action.add_argument(
        "--preflight",
        action="store_true",
        help="Check the isolated source and inputs from inside the prepared directory",
    )
    action.add_argument(
        "--results",
        action="append",
        type=Path,
        help="Check ROOT/<case> under this explicit local root. Repeat for more roots.",
    )
    ap.add_argument(
        "--require-all", action="store_true", help="Fail if any selected packet is incomplete or ambiguous"
    )
    args = ap.parse_args()
    try:
        all_cases = roster(args.roster)
        if (args.stage or args.preflight) and not args.case:
            ap.error("Use --case with --stage or --preflight")
        if args.require_all and not args.results:
            ap.error("--require-all needs at least one --results root")
        if args.case and args.case not in all_cases:
            ap.error("Case is outside this roster")
        targets = [args.case] if args.case else list(all_cases)
        roots = list(dict.fromkeys(p.resolve() for p in args.results or []))
        require(all(p.is_dir() for p in roots), "Every supplied results root must exist")
        ok = 0
        for slug in targets:
            entry = all_cases[slug]
            inputs(entry, ROOT / "data")
            state = "input hashes and site order agree"
            if args.stage:
                stage(entry, args.stage, ROOT / "data")
                state = f"staged inputs at {args.stage}. Required src revision {entry['revision']}"
            elif args.preflight:
                preflight(entry, Path.cwd())
                state = "source and local input preflight passed"
            elif roots:
                state, good = inspect(entry, roots)
                ok += good
            print(f"{slug}  {entry['sites']} sites  {entry['sha256']['file'][:12]}  {state}")
        if roots:
            print(f"Verified fit and volume receipts in the supplied roots for {ok}/{len(targets)} cases.")
            if args.require_all and (not targets or ok != len(targets)):
                raise SystemExit(1)
        else:
            print("No result packets inspected.")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
