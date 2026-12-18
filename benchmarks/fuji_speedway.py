"""Replay the Fuji Speedway section correction against the original 69-site edition."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

from benchmarks import pacific_hoei_nihon as nihon
from benchmarks.european_airfall import ROOT, accept, json_bytes, read_csv
from benchmarks.fuji_airfall import FOLDER, SLUG, TARGET, VENT, build as original_edition, sector_support
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes


def build():
    """Apply the section measurement once, retaining the original placemark and edition."""
    original = original_edition()
    ledger = ROOT / "data/audits" / SLUG / "localities.csv"
    rows = list(csv.DictReader(io.StringIO(original[ledger].decode("utf-8-sig"))))
    panels = nihon.load()
    _, lon, lat, _ = panels["station_ll"]["28"]
    matched = [r for r in rows if (float(r["longitude"]), float(r["latitude"])) == (lon, lat)]
    if len(matched) != 1 or (matched[0]["id"], matched[0]["site"], matched[0]["kml_label"]) != (
            "HO-A-028", "SPEED", "4kg/m^2"):
        raise ValueError("Reconcile Fuji Speedway with the Unit A placemarks")
    table = nihon.SOURCE / "rows.csv"
    basal = [(r["ordinal"], r["cm"]) for r in read_csv(table) if r["loc_id"] == "28" and r["phase"] == "A"]
    if basal != [("31", "3.5")]:
        raise ValueError("Recheck the basal unit in Nihon Table 2")
    site = matched[0].copy()
    site["reference"] += " / Miyaji et al. (Nihon, 2011), p. 220, section 2, Fig. 1 F, Table 2 p. 232"
    accept(site, "measurement", basal[0][1], "Use the centimetres tabulated for A in the same section. "
           "Keep the rounded KML label for provenance. Exclude the overlying 1 cm of B.")
    revised = [site if r is matched[0] else r for r in rows]
    base = ROOT / "data/inputs" / f"{SLUG}-unit-a-speedway"
    audit = ROOT / "data/audits" / SLUG / "speedway"
    files = publication_files(f"{SLUG}/speedway", VENT, TARGET, revised, Path(f"{base}-reported.csv"),
                              Path(f"{base}-fitting.csv"), source_dir=FOLDER)
    for name in ("archive-sites.json", "coverage.csv"):
        if files.pop(audit / name) != original[audit.parent / name]:
            raise ValueError(f"Speedway correction changed the survey footprint: {name}")
    support = sector_support(revised)
    files[audit / "sector-support.csv"] = csv_bytes(list(support[0]), support)
    receipt = json.loads(files[audit / "provenance.json"])
    receipt["section_sha256"] = {str(p.relative_to(ROOT)): nihon.FILES[p]
                                 for p in (table, nihon.SOURCE / "panels.json")}
    receipt["article_sha256"] = panels["sha256"]
    files[audit / "provenance.json"] = json_bytes(receipt)
    return files


def compare(control, corrected):
    """Compare volume quantiles at common draw counts after the release stopping rules diverged."""
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.models.wrapped_angular.integrate import joint_volumes
    from src.empirical_isopach.models.wrapped_angular.report import engine_sha256
    from src.empirical_isopach.visualization.deposit_field import open_field

    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["speedway_cm", "input_sha256", "draws_per_population", "lower95_km3",
                     "median_km3", "upper95_km3", "upper95_first_km3", "upper95_second_km3"])
    for suffix, folder in (("", control), ("-speedway", corrected)):
        path = ROOT / "data/inputs" / f"{SLUG}-unit-a{suffix}-fitting.csv"
        data, meta = audited_data(path)
        view, _ = open_field(folder, meta)
        report = json.loads((folder / "report.json").read_text())
        if (report["engine_sha256"] != engine_sha256() or report["protocol"] != "wrapped-angular-dilution-v3"
                or report.get("numerical_backend") != "reference"):
            raise ValueError("Refit both editions with the same reference engine")
        site, = [r for r in read_csv(path) if r["EvidenceID"] == "HO-A-028"]
        result = joint_volumes(view.deposit, data, meta["vent_lonlat"][1], counts=(4096, 16384))
        if not result["passed"]:
            raise ValueError("Check integration and both draw populations")
        for step in result["refinement"]:
            output.writerow([site["Thickness"], meta["input_sha256"], step["regional_draws_per_population"],
                             *step["quantiles_km3"], *(q[-1] for q in step["population_quantiles_km3"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("CONTROL", "CORRECTED"),
                      help="Write matched draw diagnostics to stdout for two fitted packets")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        raise SystemExit(0)
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Speedway edition differs: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
