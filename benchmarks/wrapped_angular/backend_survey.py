"""Run complete paired numerical checks on a fixed subset of published evidence.

This subset is only a regression fixture. It must never be treated as a second
reconstruction of the eruption or used to judge the geological model.
"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from src.empirical_isopach.core.catalog import data_directory
from src.empirical_isopach.models.wrapped_angular.report import wrapped_dataset

SOURCE = "inputs/campanian-ignimbrite-occurrence-review-reported.csv"
SHA256 = "5fcd4f67ea86ac18a00fed93f5292928ceeea61b5725df0fc10792d32a938f91"


def make_fixture(folder):
    source = data_directory() / SOURCE
    if sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the fixed Campanian evidence edition")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indices = []
    for kind, n in (("measurement", 36), ("lower_limit", 8), ("upper_limit", 1), ("interval", 2)):
        valid = [i for i, r in enumerate(rows) if r["Kind"] == kind]
        # In file order with both endpoints. Use the first upper report.
        indices.extend(valid[i] for i in np.linspace(0, len(valid) - 1, n, dtype=int))
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "numerical-control.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows[i] for i in sorted(indices))
    return target


def run(folder):
    source = make_fixture(folder)
    for mode in ("reference", "accelerated"):
        destination = folder / mode
        start = time.process_time()
        report = wrapped_dataset(source, destination, resume=True, numerics=mode)
        elapsed = time.process_time() - start
        if report["numerical_backend"] != mode:
            raise ValueError(f"Backend mismatch for {mode}")
        before = {p: p.stat().st_mtime_ns for p in destination.rglob("*") if p.is_file()}
        reused = wrapped_dataset(source, destination, resume=True, numerics=mode)
        after = {p: p.stat().st_mtime_ns for p in destination.rglob("*") if p.is_file()}
        if before != after or reused != report:
            raise ValueError(f"Signed release was not reused for {mode}")
        print(mode, report["input_sha256"], report["observations"], elapsed, "CPU s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    run(cli.parse_args().folder)
