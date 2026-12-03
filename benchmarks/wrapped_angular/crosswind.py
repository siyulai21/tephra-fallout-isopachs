"""Evaluate an all-bearing transport continuation on each current audited survey."""

import argparse
import json
from pathlib import Path

from benchmarks.publication import result_home, study_input as find_input
from benchmarks.wrapped_angular.source_continuation import calculate, study_input
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.models.wrapped_angular.report import digest
from src.empirical_isopach.core.catalog import datasets

STUDY = Path("comparisons/wrapped-angular-covariance/crosswind")
EUROPE = ("campanian-ignimbrite", "laacher-see")


def packet_for(record):
    if record["slug"] in EUROPE:
        return result_home(record) / FAMILY
    return Path("eruptions") / record["slug"] / "results/wrapped-crosswind"


def input_path(record):
    # The current YTT study carries the audited Malawi ceiling on the stacked branch.
    path = study_input(record) if record["slug"] == "ytt" else record["path"]
    config = STUDY / "study.json"
    if config.is_file():
        signed = json.loads(config.read_text()).get("inputs", {}).get(record["slug"])
        if signed and signed != digest(path):
            return find_input(record, signed)["path"]
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("mode")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    record = next(r for r in datasets() if r["slug"] == args.case)
    calculate(record, args.output, args.mode, native=args.native, path=input_path(record))
