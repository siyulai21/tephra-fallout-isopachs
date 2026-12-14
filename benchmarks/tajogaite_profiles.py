"""Spatial checks on the signed wrapped posterior for Tajogaite.

Group only by distance or acquisition type. Keep residuals on the scale of
the published bed separate from the inferred primary fallout field. Preserve
the field-zero screen separately because there is no detection model.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.tajogaite_partition import AUDIT, DEFAULT, FITTING, digest, signed
from benchmarks.tajogaite_recording import GEOD
from benchmarks.tajogaite_sources import VENT, csv_bytes


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def by_distance(distance):
    for edge, label in ((1000, "0–1"), (3000, "1–3"), (10000, "3–10")):
        if distance < edge:
            return label
    return "10+"


def profile(predictions, selected, group, band, design):
    sites = [i for i in predictions if i in selected]
    if not sites:
        return None

    def values(column):
        return np.array([float(predictions[i][column]) for i in sites])

    def median(x):
        return f"{np.median(x):.4f}"

    raw = np.array([float(selected[i]) for i in sites])
    primary = values("primary_median_cm")
    bed = values("bed_median_cm")
    cdf = values("cdf")
    if not (np.isfinite([raw, primary, bed, cdf]).all() and np.min([raw, primary, bed]) > 0
            and np.min(cdf) >= 0 and np.max(cdf) <= 1):
        raise ValueError("Unexpected pointwise predictions")
    return [design, group, band, len(sites), median(raw), median(primary), median(bed),
            median(primary/raw), median(bed/raw), int((primary < raw).sum()), int((bed < raw).sum()),
            int(((cdf >= .025) & (cdf <= .975)).sum()), int(((cdf >= .25) & (cdf <= .75)).sum()),
            median(cdf)]


def stations(folder, report, radii):
    inputs = {i: row for i, row in enumerate(read(FITTING), 2)}
    measured = read(folder / "measured-sites.csv.gz")
    heldout = read(folder / "heldout.csv.gz")
    cases = {"all-site": measured, **{
        k: [r for r in heldout if r["design"] == k] for k in report["validation"]}}
    if len(measured) != len(inputs) or len(heldout) + len(measured) != sum(map(len, cases.values())):
        raise ValueError("Missing station or validation design")
    ids = list(inputs)
    distance = {i: by_distance(radii[r["EvidenceID"]]) for i, r in inputs.items()}
    groups = {
        "totals": [i for i in ids if not inputs[i]["Reported_lower_limit_cm"]],
        "Shatto": [i for i in ids if inputs[i]["EvidenceID"].startswith("S")],
        "Bonadonna": [i for i in ids if inputs[i]["EvidenceID"].startswith("LP")],
        "early": [i for i in ids if inputs[i]["Reported_lower_limit_cm"]],
    }
    if groups["totals"] != sorted(groups["Shatto"] + groups["Bonadonna"]):
        raise ValueError("Unexpected campaign")
    cols = ["design", "series", "range_km", "n", "read_median_cm", "primary_median_cm",
            "bed_median_cm", "median_primary_per_read", "median_bed_per_read", "primary_lt_read",
            "bed_lt_read", "bed_covered95", "bed_covered50", "median_bed_cdf"]
    profiles = []
    for design, rows in cases.items():
        predictions = {int(r["row_id"]): r for r in rows}
        if (len(predictions) != len(rows) or not set(predictions) <= set(inputs)
                or (design != "distal" and set(predictions) != set(inputs))
                or any(r["kind"] != "point" for r in rows)):
            raise ValueError("Unexpected row identity, duplicate or bound")
        for label, members in groups.items():
            for band in ("all", "0–1", "1–3", "3–10", "10+"):
                selected = {i: inputs[i]["Thickness"] for i in members if band == "all" or distance[i] == band}
                result = profile(predictions, selected, label, band, design)
                if result:
                    profiles.append(result)
    return csv_bytes(cols, profiles)


def zeros(folder, radii):
    inventory = AUDIT / "archive-sites.json"
    saved = json.loads((folder / "archive-probes.json").read_text())
    ids = {r["id"] for r in json.loads(inventory.read_text())["sites"] if r["reading"] == "inspected_no_bed"}
    found = {r["id"]: r["latent_cm"][1] for r in saved["sites"] if r["reading"] == "inspected_no_bed"}
    if (saved["inventory_sha256"] != digest(inventory) or len(ids) != 151 or ids != set(found)
            or not all(np.isfinite(v) and v > 0 for v in found.values())):
        raise ValueError("Field-zero inventory differs from the published probes")
    cols = ["range_km", "n", "min_cm", "p25_cm", "p50_cm", "p75_cm", "max_cm", "ge_0.5cm", "ge_1cm"]
    rows = []
    for band in ("all", "0–1", "1–3", "3–10", "10+"):
        values = np.array([v for k, v in found.items() if band == "all" or by_distance(radii[k]) == band])
        if not values.size:
            continue
        rows.append([band, len(values), *(f"{q:.4f}" for q in np.percentile(values, [0, 25, 50, 75, 100])),
                     int((values >= .5).sum()), int((values >= 1.).sum())])
    return csv_bytes(cols, rows)


def build(folder):
    signed(folder)
    report = json.loads((folder / "report.json").read_text())
    for name in ("measured-sites.csv.gz", "heldout.csv.gz", "archive-probes.json"):
        if report["artifacts_sha256"][name] != digest(folder / name):
            raise ValueError(f"Artifact mismatch at {name}")
    # Bin before rounding the presentation ledger (S318 is 2999.976 m).
    radii = {r["id"]: GEOD.inv(*VENT, float(r["longitude"]), float(r["latitude"]))[2]
             for r in read(AUDIT / "localities.csv") if r["longitude"] and r["latitude"]}
    return {AUDIT / "wrapped-profiles.csv": stations(folder, report, radii),
            AUDIT / "wrapped-zeros.csv": zeros(folder, radii)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT, help="Published principal edition")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, raw in build(args.folder).items():
        if args.verify:
            if path.read_bytes() != raw:
                raise ValueError(f"Predictive profile differs at {path}")
        else:
            path.write_bytes(raw)
