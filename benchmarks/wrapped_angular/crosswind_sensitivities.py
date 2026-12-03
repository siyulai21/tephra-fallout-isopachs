"""Retain held-out predictions of the finite-only alternative and the northwestern peat deletion."""

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmarks.wrapped_angular.continuation_scores import score_events
from benchmarks.wrapped_angular.crosswind import STUDY, input_path
from benchmarks.wrapped_angular.crosswind_evaluation import CONTROL, store_events
from benchmarks.wrapped_angular.source_continuation import STUDY as PREVIOUS
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets


def collect(work, output, candidate):
    rows, scores, northwest = [], [], []
    old = pd.read_csv(PREVIOUS / "heldout.csv.gz")
    for record in datasets():
        slug = record["slug"]
        path = input_path(record)
        _, meta = audited_data(path)
        for mode in dict.fromkeys(("crosswind-continuation", "crosswind-scales", candidate)):
            folder = work / slug / mode
            info = json.loads((folder / "fit.json").read_text())
            assert info["input_sha256"] == meta["input_sha256"]
            events = pd.read_csv(folder / "heldout.csv.gz").assign(case=slug)
            if mode != candidate:
                rows.append(events)
            for (design, fold), group in events.groupby(["design", "fold"]):
                checks = info["fold_checks"][f"{design}-{fold}"]
                scores.append(
                    dict(
                        case=slug,
                        mode=mode,
                        design=design,
                        fold=fold,
                        passed=checks["passed"],
                        **score_events(group),
                    )
                )
            if slug == "b-tm":
                northwest.append(events[(events.design == "quadrants") & (events.fold == 3)])
        if slug == "b-tm":
            northwest.append(
                old[
                    (old.case == slug)
                    & (old.continuation == CONTROL)
                    & (old.design == "quadrants")
                    & (old.fold == 3)
                ]
            )
            observed = pd.read_csv(path)
    station = pd.concat(northwest, ignore_index=True)
    station["site"] = observed.iloc[station.row_id.to_numpy() - 2].Site.to_numpy()
    lookup = observed.iloc[station.row_id.to_numpy() - 2]
    station["measured_cm"] = lookup["Thickness"].to_numpy()
    station["upper_limit_cm"] = lookup["Limit_cm"].to_numpy()
    station["interval_lower_cm"] = lookup["Lower_cm"].to_numpy()
    station["interval_upper_cm"] = lookup["Upper_cm"].to_numpy()
    station.to_csv(output / "btm-northwest.csv", index=False)
    store_events(pd.concat(rows, ignore_index=True), output / "alternative-heldout.csv.gz")
    pd.DataFrame(scores).to_csv(output / "continuation-sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=STUDY)
    parser.add_argument("--candidate", default="crosswind-scales")
    args = parser.parse_args()
    collect(args.work, args.output, args.candidate)
