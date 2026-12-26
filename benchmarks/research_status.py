"""Check the archived wrapped publications for field and numerical concerns."""

import argparse
import csv
from hashlib import sha256
import json
import math
import re
from pathlib import Path

from benchmarks.verify_sources import ROOT, validate
from benchmarks.wrapped_angular import wrapped_records
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.models.wrapped_angular.report import FIT_FILES, RELEASE_FILES
from src.empirical_isopach.thickness_area.estimates import ESTIMATE_FILES


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def member(root, name):
    """Keep the path that was recorded. Do not follow redirects within the tree."""
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Path outside {root.name}: {name}")
    path = root
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"Symbolic link in recorded path: {name}")
    return path


def check_files(folder, hashes, verify):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"No files in {folder.name} receipt")
    for name, expected in hashes.items():
        path = member(folder, name)
        if not path.is_file() or (verify and digest(path) != expected):
            raise ValueError(f"Missing or changed artifact: {name}")
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid SHA-256 for {name}")


def document(folder, filename):
    row = json.loads(member(folder, filename).read_bytes())
    if not isinstance(row, dict):
        raise ValueError(f"Expected an object in {filename}")
    return row


def atlas_files(obs):
    """Recover required plates from the layout, independently of the hash list."""
    indexes = list(obs.get("catchment_indexes", []))
    if "regional_index" in obs:
        region = obs["regional_index"]
        indexes.append(region)
        if "near_vent" in region:
            indexes.append(region["near_vent"])
    names = ["overview.png", "sites.csv", "README.md"]
    names.extend(plate["file"] for plate in (*obs["details"], *indexes))
    if len(set(names)) != len(names) or set(names) != set(obs["files_sha256"]):
        raise ValueError("Observation plate list and hashes disagree")


def check_rows(atlas, obs, report, volume, extent, *, editions=None):
    """The volume laws use the fit order. Atlas plates regroup those rows by location."""
    ids = report["fit"]["training_rows"]
    if (not ids or not isinstance(ids, list) or not all(type(i) is int and i > 0 for i in ids)
            or len(set(ids)) != len(ids)
            or not report["observations"]["sites"] == int(extent["sites"]) == len(ids)):
        raise ValueError("Invalid training rows or observation counts")
    if ids != volume["training_rows"] or not all(type(i) is int for i in volume["training_rows"]):
        raise ValueError("Volume laws use different training rows")
    plate_rows = sorted(ids)
    evidence = None
    if editions is not None:
        # Each edition has its own row numbers. A new survey may regroup
        # layers, correct positions, drop sites or add new ones.
        archived, evidence = editions
        if plate_rows != sorted(archived):
            raise ValueError("Archived training rows differ from their original survey")
        for stations in editions:
            if not all(stations.values()) or len(stations) != len(set(stations.values())):
                raise ValueError("Missing or duplicate station identity")
        plate_rows = sorted(evidence)
    if obs["n_rows"] != len(plate_rows):
        raise ValueError("Invalid observation atlas count")
    panels = []
    for n, plate in enumerate(obs["details"], 1):
        if plate["file"] != f"detail-{n:02}.png" or not plate["input_rows"]:
            raise ValueError("Missing or empty detail plate")
        panels.extend((n, i) for i in plate["input_rows"])
    if any(type(i) is not int for _, i in panels) or sorted(i for _, i in panels) != plate_rows:
        raise ValueError("Detail plates must cover each atlas row exactly once")
    with member(atlas, "sites.csv").open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h, strict=True)
        names = reader.fieldnames or []
        if len(set(names)) != len(names):
            raise ValueError("Ambiguous site index columns")
        index = []
        for row in reader:
            number = int(row["input_row"])
            if evidence is not None and row.get("evidence_id") != evidence.get(number):
                raise ValueError("Site index differs from the current survey")
            index.append((int(row["panel"]), number))
    if sorted(index) != sorted(panels):
        raise ValueError("Site index and detail plate assignments disagree")


def check_sources(record, data, obs, identity, probe, *, atlas_record=None):
    """Check the living atlas and the archive against their respective sources."""
    atlas_record = atlas_record or record
    for key, field in (("file", "input"), ("reported_file", "reported_input"), ("audit", "audit")):
        if key not in atlas_record:
            if field in obs or field + "_sha256" in obs:
                raise ValueError(f"Atlas contains unregistered {field}")
            continue
        path = member(data, atlas_record[key])
        if obs[field] != path.relative_to(data.parent).as_posix() or digest(path) != obs[field + "_sha256"]:
            raise ValueError(f"Atlas refers to another {field}")
    if "row_sources" in obs or "row_sources_sha256" in obs:
        ledger = Path(obs["row_sources"]).relative_to("data")
        if digest(member(data, ledger)) != obs["row_sources_sha256"]:
            raise ValueError("Atlas row sources changed")
    inventory = None
    if "archive_evidence" in record:
        inventory = digest(member(data, record["archive_evidence"]))
    if not inventory == identity["inventory_sha256"] == probe["inventory_sha256"]:
        raise ValueError("Archive inventory differs between registry, fit and predictions")
    return inventory


def check_extent(row, deposit):
    """Check the published arithmetic. Reintegrating the grid is a separate replay."""
    total = float(row["grid_km3"])
    median = float(deposit["median_map_volume_km3"])
    if not (0 < total < math.inf and 0 < median < math.inf and abs(total / median - 1) <= 1.0e-5):
        raise ValueError("Survey total disagrees with map volume")
    # Allow integration round-off at zero or one as in survey_extent.assess.
    tol = 1.0e-9
    fractions = {}
    for region in ("inside_nearest", "beyond_farthest", "outside_hull", "outside_measured_hull",
                   "thin", "thin_beyond_farthest"):
        f = float(row[region + "_fraction"])
        ratio = float(row[region + "_km3"]) / total
        if not (-tol <= f <= 1 + tol and abs(ratio - f) <= tol):
            raise ValueError(f"Invalid or inconsistent {region} fraction")
        fractions[region] = f
    far = fractions["beyond_farthest"]
    outside = fractions["outside_hull"]
    if (far > outside + tol or outside > fractions["outside_measured_hull"] + tol
            or far + fractions["inside_nearest"] > 1 + tol):
        raise ValueError("Inconsistent survey regions")
    # The three thin contributions share one quadrature. The corresponding
    # total regions and the 1 cm area are subject to integration tolerance.
    parts = (float(row["thin_inside_hull_km3"]) / total, float(row["thin_between_km3"]) / total,
             fractions["thin_beyond_farthest"])
    regions = (1 - outside, outside - far, far)
    area = float(row["area_ge_1cm_km2"])
    if not (abs(sum(parts) - fractions["thin"]) <= tol
            and all(-tol <= t <= v + 1.e-5 for t, v in zip(parts, regions, strict=True))
            and area >= 0 and fractions["thin"] + 1.e-5 * area / total <= 1.00001
            and 0 <= float(row["thin_max_change_fraction"]) <= 1.e-5):
        raise ValueError("Inconsistent thin volume, area or survey partition")
    return outside, far


def check_receipts(record, receipt, report, volume, deposit):
    identity = receipt["identity"]
    if not identity["name"] == report["dataset"] == record["name"]:
        raise ValueError("Fit and registry names disagree")
    for field in ("protocol", "engine_sha256", "observation_model"):
        if identity[field] != report[field]:
            raise ValueError(f"Conflicting fit {field}")
    if (identity.get("numerical_backend") != report.get("numerical_backend")
            or identity.get("continuation", "original") != report["fit"].get("continuation", "original")
            or volume["observation_model"] != identity["observation_model"]):
        raise ValueError("Conflicting fit settings")
    hashes = receipt["artifacts_sha256"]
    if set(hashes) != set(RELEASE_FILES) or set(volume["artifacts_sha256"]) != set(ESTIMATE_FILES):
        raise ValueError("Fit or volume file list disagrees with the publication protocol")
    if report["artifacts_sha256"] != {key: hashes[key] for key in FIT_FILES}:
        raise ValueError("Conflicting fit artifact hashes")
    if (hashes["deposit.png"] != deposit["figure_sha256"]
            or hashes["thickness-area.csv"] != deposit["thickness_area_sha256"]):
        raise ValueError("Conflicting map or area hashes")


def read_table(path):
    """Require one well formed record per case, even when reading a single case."""
    with path.open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h, strict=True)
        names = reader.fieldnames or []
        if "eruption" not in names or len(set(names)) != len(names):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        table = {}
        for row in reader:
            key = row["eruption"]
            if key in table or not key or None in row or None in row.values():
                raise ValueError(f"Repeated or malformed row in {path.name}")
            table[key] = row
    if not table:
        raise ValueError(f"No cases in {path.name}")
    return table


def check_summary(record, folder, catalogue, report, deposit):
    slug = record["slug"]
    local = read_table(member(folder, "wrapped-volumes.csv"))
    if set(local) != {slug}:
        raise ValueError("Case volume summary belongs to a different eruption")
    row = local[slug]
    # A one-case column with all integers may acquire decimal places when pooled.
    if row.keys() != catalogue.keys():
        raise ValueError("Case and catalogue columns disagree")
    for key, value in row.items():
        other = catalogue[key]
        if value != other and (key in ("eruption", "input_sha256", "contour_screen",
                                       "mapped_fallout", "source_audit_pending")
                               or float(value) != float(other)):
            raise ValueError(f"Case and catalogue disagree for {key}")
    if (deposit["presentation"] != record["presentation"]
            or row.get("mapped_fallout") != record["presentation"]["target"]):
        raise ValueError("Volume summary, map and registry must identify the same mapped fallout")
    if row.get("source_audit_pending") != str(not record.get("audit")):
        raise ValueError("Volume summary disagrees with source audit status")
    if (row["input_sha256"] != report["input_sha256"]
            or int(row["observations"]) != report["observations"]["sites"]):
        raise ValueError("Volume summary refers to another input")
    q25, centre, q75 = deposit["thickness_band"]["volumes_km3"]
    lower, upper = report["conditional_interval95_km3"]
    for key, expected in (("q25_map_km3", q25), ("median_map_km3", centre), ("q75_map_km3", q75),
                          ("draw_lower95_km3", lower), ("draw_upper95_km3", upper)):
        if not math.isfinite(expected) or float(row[key]) != expected:
            raise ValueError(f"Volume summary disagrees with {key}")
    for key, expected in (("map_numerics_passed", deposit["integration_passed"] and deposit["thickness_band"]["passed"]),
                          ("draw_numerics_passed", report["draw_checks_passed"]),
                          ("all_geographic_folds_passed", report["validation"]["geographic"]["all_folds_passed"])):
        if type(expected) is not bool or row[key] != str(expected):
            raise ValueError(f"Volume summary disagrees with {key}")


def inspect(record, root, extent, verify, catalogue=None, *, atlas_record=None):
    """Link source, fit, observation plates, volume laws and the survey assessment."""
    data = member(root, "data")
    slug = record["slug"]
    home = member(member(root, "eruptions"), slug)
    atlas = member(home, "observations")
    folder = member(home, f"results/{FAMILY}")
    laws = member(folder, "volume-methods")
    receipt = document(folder, "artifacts.json")
    obs = document(atlas, "manifest.json")
    report = document(folder, "report.json")
    volume = document(laws, "volume-methods.json")
    deposit = document(folder, "deposit.json")
    probe = document(folder, "archive-probes.json")
    inventory = check_sources(record, data, obs, receipt["identity"], probe, atlas_record=atlas_record)
    if obs["presentation"] != (atlas_record or record)["presentation"]:
        raise ValueError("Observation atlas and registry descriptions disagree")
    fit_hash = obs["input_sha256"]
    editions = None
    if atlas_record and atlas_record["file"] != record["file"]:
        from src.empirical_isopach.core.fitting import fitting_bytes

        def station_ids(edition):
            with member(data, edition["file"]).open(encoding="utf-8-sig", newline="") as f:
                return {n: r["EvidenceID"] for n, r in enumerate(csv.DictReader(f, strict=True), 2)
                        if r.get("Pseudo") != "Yes"}

        editions = station_ids(record), station_ids(atlas_record)
        fit_hash = digest(member(data, record["file"]))
        audit = json.loads(member(data, record["audit"]).read_bytes())
        reported = member(data, record["reported_file"])
        if (audit["cases"][record["audit_case"]]["sha256"] != digest(reported)
                or sha256(fitting_bytes(reported)).hexdigest() != fit_hash
                or audit.get("fitting_sha256", fit_hash) != fit_hash):
            raise ValueError("Archived survey differs from its original audit")
    for label, doc in (("fit", receipt["identity"]), ("report", report),
                       ("volume laws", volume), ("map", deposit), ("survey extent", extent)):
        if doc["input_sha256"] != fit_hash:
            raise ValueError(f"{label} refers to another fitting table")
    check_receipts(record, receipt, report, volume, deposit)
    atlas_files(obs)
    grid = receipt["artifacts_sha256"]["median-grid.npz"]
    if not grid == deposit["median_grid_sha256"] == volume["native_median_grid_sha256"] == extent["grid_sha256"]:
        raise ValueError("Conflicting median grids")
    if digest(folder / "artifacts.json") != volume["native_manifest_sha256"]:
        raise ValueError("Volume laws refer to another fit")
    check_rows(atlas, obs, report, volume, extent, editions=editions)
    outside, far = check_extent(extent, deposit)
    if not member(home, "README.md").is_file():
        raise ValueError("Missing case README.md")
    if catalogue is None:
        catalogue = read_table(member(root, "comparisons/wrapped-volumes.csv"))[slug]
    check_summary(record, folder.parent, catalogue, report, deposit)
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
    return dict(slug=slug, sites=report["observations"]["sites"], input_sha256=fit_hash, warnings=warnings,
                continuation=report["fit"].get("continuation", "original"), engine_sha256=report["engine_sha256"],
                inventory_sha256=inventory, outside_hull=outside, beyond_farthest=far)


def status(records, root=ROOT, *, verify=False):
    errors = {}
    current = {r["slug"]: r for r in records}
    try:
        validate(records)
        records = wrapped_records(records)
    except ValueError as exc:
        errors["registry"] = str(exc)
    slugs = {r["slug"] for r in records}
    tables = {}
    for label, filename in (("extent", "survey-extent.csv"), ("volumes", "wrapped-volumes.csv")):
        try:
            found = read_table(member(root, f"comparisons/{filename}"))
            if set(found) != slugs:
                missing = sorted(slugs - found.keys())
                extra = sorted(found.keys() - slugs)
                errors[label] = f"{filename} and registry differ. Missing {missing}, extra {extra}"
            tables[label] = found
        except (OSError, ValueError, csv.Error) as exc:
            errors[label] = str(exc)
            tables[label] = {}
    summaries = []
    for record in sorted(records, key=lambda r: r["slug"]):
        slug = record["slug"]
        if slug not in tables["extent"] or slug not in tables["volumes"]:
            continue
        try:
            summaries.append(inspect(record, root, tables["extent"][slug], verify, tables["volumes"][slug],
                                     atlas_record=current[slug]))
        except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError, csv.Error) as exc:
            errors[slug] = str(exc)
    return dict(verification="file hashes" if verify else "receipts and file presence",
                cases=summaries, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Also hash every listed plate and fit artifact")
    parser.add_argument("--json", action="store_true", help="Include exact input, archive and engine hashes for every case")
    args = parser.parse_args()
    result = status(datasets(), verify=args.verify)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        cases = result["cases"]
        print(f"Wrapped archive · {len(cases)} consistent packets, {sum(r['sites'] for r in cases):,} sites. "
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
