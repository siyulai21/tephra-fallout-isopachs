"""Paired geographic deletions and three-scale fields for the source-continuation study."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.publication import result_home, study_input as matched_input
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, MapView, read
from src.empirical_isopach.models.wrapped_angular.report import digest, numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.visualization.deposit_field import sample_field

STUDY = Path("comparisons/wrapped-angular-covariance/source-continuation")
NATIVE_CASES = {"pinatubo-1991-layer-c", "sakurajima-bunmei", "sakurajima-anei", "ytt"}
MALAWI = "20608bece707007345b0c498cd64be1ff8b2cfef604643c9e1c8389bd4d11a2c"


EUROPEAN_INPUTS = {
    "campanian-ignimbrite": "81122c4ec260a3ac3f169ac02274244216416293453e079a2cc5700dcd4a488f",
    "laacher-see": "e4cce6c568b83acf1a9ae65287ea97b11ee3dceddfea47ecfd158467d2eaad22",
}


def study_record(record):
    if record["slug"] in EUROPEAN_INPUTS:
        return matched_input(record, EUROPEAN_INPUTS[record["slug"]])
    return record


def study_input(record):
    if record["slug"] == "ytt":
        path = STUDY / "inputs/YTT_second_review_minimum_fit.csv"
        if digest(path) != MALAWI:
            raise ValueError("The signed Lake Malawi edition changed")
        return path
    return study_record(record)["path"]


def calculate(record, output, mode, *, native=None, path=None):
    if path is None:
        record = study_record(record)
        path = study_input(record)
    data, meta = audited_data(path)
    source = source_for(meta, data)
    destination = output / record["slug"] / mode
    destination.mkdir(parents=True, exist_ok=True)
    if native is None and mode == "original" and record["slug"] != "ytt":
        native = result_home(record) / FAMILY
    if native is not None:
        from src.empirical_isopach.models.wrapped_angular.report import verified_release

        manifest = json.loads((native / "artifacts.json").read_text())
        if not verified_release(native, manifest["identity"]):
            raise ValueError("The native wrapped packet does not verify")
        dep = read(native / "posterior.npz", meta)
        if dep.regional.continuation.mode != mode:
            raise ValueError("The native posterior uses a different continuation")
        held = pd.read_csv(native / "heldout.csv.gz")
        detail = json.loads((native / "report.json").read_text())["fit"]
        source_packet = json.loads((native / "partitions.json").read_text())
        folds = {k: {l: v[l] for l in ("train", "test")} for k, v in source_packet.items()}
        checks = {k: numerical_checks(v["fit"]) for k, v in source_packet.items()}
        with np.load(native / "median-grid.npz") as g:
            radii, thickness, axis = g["radii_km"], g["log10_cm"], float(g["axis"])
    else:
        dep, _, _, detail = fit(data, meta["vent_lonlat"][1], source, continuation=mode)
        field = sample_field(
            MapView(dep, meta["vent_lonlat"][1]), data, meta["vent_lonlat"][1], n_radii=113, n_angles=120
        )
        radii, thickness, axis = field.radii, field.log10_cm, field.axis
        held, folds, checks = [], {}, {}
        for design in ("geographic", "quadrants", "distal"):
            for k, train, test in partitions(data, meta, path, design):
                if train is None or not len(test.xy) or not len(train.xy):
                    continue
                _, _, values, diagnostic = fit(
                    train,
                    meta["vent_lonlat"][1],
                    source,
                    target=test,
                    continuation=mode,
                    refined_source=False,
                )
                checks[f"{design}-{k}"] = numerical_checks(diagnostic)
                held.append(pd.DataFrame(values).assign(design=design, fold=k))
                folds[f"{design}-{k}"] = dict(train=train.row_ids.tolist(), test=test.row_ids.tolist())
        held = pd.concat(held, ignore_index=True)
    held.assign(input_sha256=meta["input_sha256"], continuation=mode).to_csv(
        destination / "heldout.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    np.savez_compressed(destination / "grid.npz", radii_km=radii, log10_cm=thickness, axis=axis)
    info = dict(
        case=record["slug"],
        mode=mode,
        input_sha256=meta["input_sha256"],
        source_rows=detail["source_rows"],
        regional_rows=detail["exterior_rows"],
        sampling_radius_km=dep.regional.continuation.inner_radius_km,
        conditional_source=(dep.source or {}).get("local_status"),
        numerics=numerical_checks(detail),
        folds=folds,
        fold_checks=checks,
    )
    (destination / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(record["slug"], mode, len(data.xy), len(held), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("mode", choices=("original", "upwind-continuation", "sampling-gap"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", type=Path, help="Read a verified complete packet for this case and mode")
    args = parser.parse_args()
    record = next(r for r in datasets() if r["slug"] == args.case)
    calculate(record, args.output, args.mode, native=args.native)
