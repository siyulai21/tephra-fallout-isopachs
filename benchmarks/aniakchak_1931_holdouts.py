"""Bind Aniakchak T1 paired forecasts to the signed station masks."""

import argparse
import csv
import json
from pathlib import Path

from benchmarks.aniakchak_1931 import AUDIT, REPORTED, ROOT, SLUG
from benchmarks.aniakchak_1931_geodesy import table
from benchmarks.wrapped_angular.field_validation import (
    catalogue, checked_inputs, mean_log_ratio, paired_case,
)


def verify_masks(sites, partitions):
    with (AUDIT / "validation-masks.csv").open(newline="") as stream:
        masks = list(csv.DictReader(stream))
    if set(partitions) != {f"{r['design']}-{r['fold']}" for r in masks}:
        raise ValueError("Changed designs")
    for row in masks:
        name = f"{row['design']}-{row['fold']}"
        part = partitions[name]
        excluded = set(sites).difference(part["train"], part["test"])
        for group in ("train", "test", "excluded"):
            indices = excluded if group == "excluded" else part[group]
            if [sites[i]["EvidenceID"] for i in sorted(indices)] != row[group].split():
                raise ValueError(f"Changed {name} {group}")


def paired_rows():
    record, data, folder = next(item for item in catalogue(ROOT) if item[0]["slug"] == SLUG)
    with REPORTED.open(newline="") as stream:
        sites = dict(enumerate(csv.DictReader(stream), 2))
    verify_masks(sites, json.loads((folder / "partitions.json").read_bytes()))
    pairs = {label: {p["row"]: p for p in rows}
             for label, rows, _, _ in paired_case(record, data, folder, 1)}
    forecasts = {(r["design"], int(r["row_id"])): r
                 for r in checked_inputs(record, data, folder)[2]}
    for i, paired in pairs["distal-geographic"].items():
        station = sites[i]
        row = dict(row_id=i, site=station["EvidenceID"], kind=paired["kind"],
                   lower_cm=station["Thickness"] or station["Lower_cm"] or station["Limit_cm"],
                   upper_cm=station["Thickness"] or station["Upper_cm"])
        for design in ("distal", "geographic", "quadrants"):
            p = forecasts[design, i]
            row[f"{design}_median_cm"] = p["bed_median_cm"]
            row[f"{design}_p_reach_min"] = (1. - float(p["cdf"]) if paired["kind"] == "minimum" else "")
            if design != "distal":
                pair = pairs[f"distal-{design}"][i]
                for side in ("lo", "hi"):
                    row[f"vs_{design}_{side}"] = mean_log_ratio([pair[side]])
                row[f"vs_{design}_loss"] = pair["loss"]
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = table(paired_rows())
    with args.output.open("xb") as output:
        output.write(evidence)
