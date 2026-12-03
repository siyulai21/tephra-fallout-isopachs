"""Evaluate an all-bearing transport continuation on each current audited survey."""

import argparse
from pathlib import Path

from benchmarks.wrapped_angular.source_continuation import calculate, study_input
from src.empirical_isopach.core.catalog import datasets

STUDY = Path("comparisons/wrapped-angular-covariance/crosswind")


def input_path(record):
    # The current YTT study carries the audited Malawi ceiling on the stacked branch.
    return study_input(record) if record["slug"] == "ytt" else record["path"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("mode")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    record = next(r for r in datasets() if r["slug"] == args.case)
    calculate(record, args.output, args.mode, native=args.native, path=input_path(record))
