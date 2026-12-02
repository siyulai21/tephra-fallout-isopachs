"""Replay training-only numerical diagnostics for the fields used in every paired deletion."""

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmarks.publication import result_home
from benchmarks.wrapped_angular.source_continuation import NATIVE_CASES, STUDY, study_input
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions


def replay(record):
    slug = record["slug"]
    path = study_input(record)
    data, meta = audited_data(path)
    source = source_for(meta, data)
    results = []
    for mode in ("original", "upwind-continuation"):
        packet = None
        if mode == "original" and slug != "ytt":
            packet = result_home(record) / FAMILY
        elif mode == "upwind-continuation" and slug in NATIVE_CASES:
            packet = Path("eruptions") / slug / "results/wrapped-source-continuation"
        saved = json.loads((packet / "partitions.json").read_text()) if packet else {}
        for design in ("geographic", "quadrants", "distal"):
            for k, train, test in partitions(data, meta, path, design):
                if train is None or not len(train.xy) or not len(test.xy):
                    continue
                if packet:
                    row = saved[f"{design}-{k}"]
                    assert row["train"] == train.row_ids.tolist() and row["test"] == test.row_ids.tolist()
                    detail = row["fit"]
                else:
                    # Numerical diagnostics depend on the training posterior. Only one
                    # prediction is needed when rebuilding a fold without a native packet.
                    _, _, _, detail = fit(
                        train,
                        meta["vent_lonlat"][1],
                        source,
                        target=test.subset(slice(0, 1)),
                        continuation=mode,
                        refined_source=False,
                    )
                results.append(
                    dict(
                        case=slug,
                        mode=mode,
                        design=design,
                        fold=k,
                        input_sha256=meta["input_sha256"],
                        **numerical_checks(detail),
                    )
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--output", type=Path, default=STUDY / "fold-numerics.csv")
    args = parser.parse_args()
    rows = [
        x for record in datasets() if not args.case or record["slug"] in args.case for x in replay(record)
    ]
    pd.DataFrame(rows).to_csv(args.output, index=False)
