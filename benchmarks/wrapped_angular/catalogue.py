"""Refresh the per-eruption and repository volume tables from the reviewed packets."""

import json
from pathlib import Path

import pandas as pd

from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.thickness_area.estimates import FAMILIES

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "comparisons/principal-volumes.csv"
CASE_INDEX = ROOT / "eruptions/README.md"


def result_home(record):
    return ROOT / "eruptions" / record["slug"] / "results" / FAMILY


def catalogue_row(record):
    folder = result_home(record)
    report = json.loads((folder / "report.json").read_text())
    deposit = json.loads((folder / "deposit.json").read_text())
    volume = pd.read_csv(folder / "volume-methods/volume-methods.csv").query("principal").set_index("method")
    q25, centre, q75 = deposit["thickness_band"]["volumes_km3"]
    lo, hi = report["conditional_interval95_km3"]
    validation = report["validation"]["geographic"]
    return {
        "eruption": record["slug"],
        "observations": report["observations"]["sites"],
        "input_sha256": report["input_sha256"],
        "median_map_km3": centre,
        "q25_map_km3": q25,
        "q75_map_km3": q75,
        "draw_lower95_km3": lo,
        "draw_upper95_km3": hi,
        **{law.lower().replace("-", "_").replace(" ", "_") + "_km3": volume.loc[law, "volume_km3"]
           for law in FAMILIES},
        "contour_screen": volume.loc[FAMILIES[0], "screen"],
        "geographic_negative_log_score": validation["negative_log_score"],
        "geographic_point_coverage95": validation["coverage95_exact"],
        "map_numerics_passed": deposit["integration_passed"] and deposit["thickness_band"]["passed"],
        "draw_numerics_passed": report["draw_checks_passed"],
        "all_geographic_folds_passed": validation["all_folds_passed"],
    }


def catalogue_page(records, rows):
    def volume(value):
        return f"{value:,.0f}" if value >= 1000 else f"{value:,.3g}"

    lines = [
        "# Eruption catalogue", "",
        "Each case links the accepted observations and field audit, wrapped isopachs at three scales, "
        "geographic holdouts and four bulk-volume calculations. "
        "[Download the full volume catalogue](../comparisons/principal-volumes.csv) · "
        "[Accepted input tables](../data/eruptions/README.md) · [Map and volume conventions](../docs/OUTPUTS.md)", "",
        "| Eruption | Age | Observations | Observation maps | Whole-Earth median map (km³) | "
        "Q25–Q75 map integrals (km³) | Geographic score ↓ | 95% predictive coverage |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for record, row in zip(records, rows, strict=True):
        slug = record["slug"]
        info = record["presentation"]
        coverage = row["geographic_point_coverage95"]
        coverage_label = f"{coverage:.1%}" if coverage is not None else "—"
        lines.append(
            f"| [{info['title']}]({slug}/README.md) | {info['age']} | {row['observations']} | "
            f"[Maps]({slug}/observations/README.md) | {volume(row['median_map_km3'])} | "
            f"{volume(row['q25_map_km3'])}–{volume(row['q75_map_km3'])} | "
            f"{row['geographic_negative_log_score']:.3f} | {coverage_label} |"
        )
    lines.extend(["", "Ages in ka are in thousands of years. Calibrated BP ages use 1950 as their reference year. "
                  "Each case links its dating reference."])
    return "\n".join(lines) + "\n"


def write_tables():
    all_rows = []
    records = sorted(datasets(), key=lambda r: r["slug"])
    for record in records:
        row = catalogue_row(record)
        all_rows.append(row)
        pd.DataFrame([row]).to_csv(result_home(record).parent / "principal-volumes.csv", index=False)
    pd.DataFrame(all_rows).to_csv(SUMMARY, index=False)
    CASE_INDEX.write_text(catalogue_page(records, all_rows), encoding="utf-8")


if __name__ == "__main__":
    write_tables()
