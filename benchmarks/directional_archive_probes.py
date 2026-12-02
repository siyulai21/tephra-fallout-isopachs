"""Score an independent, prediction-only archive inventory against two saved directional controls."""

import argparse
import json
from pathlib import Path

from benchmarks.publication import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.directional.archive_readings import load_inventory, site_predictions
from src.empirical_isopach.models.directional.azimuth.archive import assess
from src.empirical_isopach.models.directional.azimuth.primary import read_field
from src.empirical_isopach.models.directional.bearing_report import load_fields
from src.empirical_isopach.models.directional.study import digest, write_json


def predict(record, folder):
    data, meta = audited_data(record["path"])
    inventory, source = load_inventory(record["path"])
    if not source or not inventory["sites"] or inventory["scenarios"]:
        raise ValueError("These independent predictions require inspected sites without an archive likelihood.")
    vent = meta["vent_lonlat"]
    bearing = folder / "bearing/quantitative"
    azimuth = folder / "azimuth"
    bearing_report = json.loads((bearing / "result.json").read_text())
    azimuth_report = json.loads((azimuth / "report.json").read_text())
    identity = meta["input_sha256"]
    if bearing_report["input_sha256"] != identity or azimuth_report["input"]["input_sha256"] != identity:
        raise ValueError("The measured-fan and uncertain-azimuth controls must use the registered thickness input.")
    measured_fan = load_fields(bearing, data, vent[1])
    uncertain_fan = read_field(azimuth, data, azimuth_report)
    uncertain, _ = assess(uncertain_fan, data, inventory, vent)
    files = ("bearing/quantitative/map-fields.npz", "bearing/quantitative/result.json",
             "azimuth/fields.npz", "azimuth/report.json")
    return {
        "input_sha256": identity,
        "inventory_sha256": digest(source),
        "control_files_sha256": {name: digest(folder / name) for name in files},
        "interpretation": "At inspected sites, evaluate the published quantitative field packets with their original weights.",
        "measured_fan_map": site_predictions(measured_fan, inventory["sites"], vent),
        "uncertain_azimuth": uncertain,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = next(r for r in datasets() if r["slug"] == args.case)
    folder = result_home(record) / "directional"
    result = predict(record, folder)
    path = folder / "bearing/inspected-archive-predictions.json"
    if args.output:
        write_json(args.output, result)
    else:
        from numpy.testing import assert_allclose

        # Printed JSON round-trips the field values. Replaying them on a different
        # PROJ build can change projected coordinates by a few nanometres.
        saved = json.loads(path.read_text())
        def compare(actual, expected):
            if isinstance(expected, dict):
                assert actual.keys() == expected.keys()
                for key, value in expected.items():
                    compare(actual[key], value)
            elif isinstance(expected, list):
                assert len(actual) == len(expected)
                for value, reference in zip(actual, expected, strict=True):
                    compare(value, reference)
            elif isinstance(expected, float):
                assert_allclose(actual, expected, rtol=2e-7, atol=1e-10)
            else:
                assert actual == expected
        compare(result, saved)
        print(record["slug"], len(result["measured_fan_map"]), "inspected archive predictions replayed")
