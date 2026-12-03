"""Refresh the per-eruption and repository volume tables from the reviewed packets."""

import json
from pathlib import Path

import pandas as pd

from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.thickness_area.estimates import FAMILIES

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "comparisons/principal-volumes.csv"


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


def write_tables():
    all_rows = []
    for record in sorted(datasets(), key=lambda r: r["slug"]):
        row = catalogue_row(record)
        all_rows.append(row)
        pd.DataFrame([row]).to_csv(result_home(record).parent / "principal-volumes.csv", index=False)
    pd.DataFrame(all_rows).to_csv(SUMMARY, index=False)


if __name__ == "__main__":
    write_tables()
