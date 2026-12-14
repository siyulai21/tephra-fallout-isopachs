"""Find incomplete publications and field or numerical concerns after a restart."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.verify_sources import ROOT, validate
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_files(folder, hashes, verify):
    if not hashes:
        raise ValueError(f"No files in {folder.name} receipt")
    for name, expected in hashes.items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Path outside {folder.name}: {name}")
        if not path.is_file() or (verify and digest(path) != expected):
            raise ValueError(f"Missing or changed artifact: {name}")


def inspect(record, root, extent, verify):
    """Link source, fit, observation plates, volume laws and the survey assessment."""
    data = root / "data"
    slug = record["slug"]
    home = root / "eruptions" / slug
    atlas = home / "observations"
    folder = home / "results" / FAMILY
    laws = folder / "volume-methods"
    fit_hash = digest(data / record["file"])
    receipt = json.loads((folder / "artifacts.json").read_bytes())
    obs = json.loads((atlas / "manifest.json").read_bytes())
    report = json.loads((folder / "report.json").read_bytes())
    volume = json.loads((laws / "volume-methods.json").read_bytes())
    deposit = json.loads((folder / "deposit.json").read_bytes())
    for label, doc in (("fit", receipt["identity"]), ("observations", obs), ("report", report),
                       ("volume laws", volume), ("map", deposit), ("survey extent", extent)):
        if doc["input_sha256"] != fit_hash:
            raise ValueError(f"{label} refers to another fitting table")
    if record.get("audit") and digest(data / record["audit"]) != obs.get("audit_sha256"):
        raise ValueError("Atlas refers to another source audit")
    if record.get("reported_file") and digest(data / record["reported_file"]) != obs.get("reported_input_sha256"):
        raise ValueError("Atlas refers to another reported table")
    grid = receipt["artifacts_sha256"]["median-grid.npz"]
    if not grid == deposit["median_grid_sha256"] == volume["native_median_grid_sha256"] == extent["grid_sha256"]:
        raise ValueError("Conflicting median grids")
    if digest(folder / "artifacts.json") != volume["native_manifest_sha256"]:
        raise ValueError("Volume laws refer to another fit")
    if not report["observations"]["sites"] == obs["n_rows"] == int(extent["sites"]):
        raise ValueError("Observation counts disagree")
    for path in (home / "README.md", atlas / "README.md", folder.parent / "principal-volumes.csv"):
        if not path.is_file():
            raise ValueError(f"Missing {path.relative_to(home)}")
    for path, hashes in ((atlas, obs["files_sha256"]), (folder, receipt["artifacts_sha256"]),
                         (laws, volume["artifacts_sha256"])):
        check_files(path, hashes, verify)
    warnings = []
    if not record.get("audit"):
        warnings.append("source audit pending")
    if not report["draw_checks_passed"]:
        warnings.append("volume draw check failed")
    if not (deposit["integration_passed"] and deposit["thickness_band"]["passed"]):
        warnings.append("map integration check failed")
    if not report["validation"]["geographic"]["all_folds_passed"]:
        warnings.append("geographic fold check failed")
    return dict(slug=slug, sites=obs["n_rows"], input_sha256=fit_hash, warnings=warnings,
                continuation=report["fit"]["continuation"], engine_sha256=report["engine_sha256"],
                outside_hull=float(extent["outside_hull_fraction"]),
                beyond_farthest=float(extent["beyond_farthest_fraction"]))


def status(records, root=ROOT, *, verify=False):
    errors = {}
    try:
        validate(records)
    except ValueError as exc:
        errors["registry"] = str(exc)
    with (root / "comparisons/survey-extent.csv").open(encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    extent = {r["eruption"]: r for r in rows}
    if len(rows) != len(extent) or set(extent) != {r["slug"] for r in records}:
        errors["extent"] = "Survey table and registry differ"
    summaries = []
    for record in sorted(records, key=lambda r: r["slug"]):
        slug = record["slug"]
        try:
            summaries.append(inspect(record, root, extent[slug], verify))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            errors[slug] = str(exc)
    return dict(verification="file hashes" if verify else "receipts and file presence",
                cases=summaries, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Also hash every listed plate and fit artifact")
    parser.add_argument("--json", action="store_true", help="Include exact input and engine hashes for every case")
    args = parser.parse_args()
    result = status(datasets(), verify=args.verify)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        cases = result["cases"]
        print(f"{len(cases)} consistent packets, {sum(r['sites'] for r in cases):,} sites. "
              f"Checked {result['verification']}.")
        for key, problem in result["errors"].items():
            print(f"REPAIR {key}: {problem}")
        for record in cases:
            for warning in record["warnings"]:
                print(f"REVIEW {record['slug']}: {warning}")
        print("Largest shares of median volume outside the survey hull")
        for r in sorted(cases, key=lambda r: -r["outside_hull"])[:5]:
            print(f"  {r['slug']:<28} {r['outside_hull']:6.1%} outside, {r['beyond_farthest']:6.1%} beyond farthest")
        print("For research priorities and replay instructions see docs/research/README.md.")
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
