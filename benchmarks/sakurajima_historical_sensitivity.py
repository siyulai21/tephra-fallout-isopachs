"""Refit the directional model under explicit core, documentary and proximal interpretations."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.sakurajima_historical import AUDIT
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.directional.multiscale.posterior import DirectionalField
from src.empirical_isopach.models.directional.multiscale.validation import run_partition
from src.empirical_isopach.visualization.deposit_integrals import independent_integral


def interpretation(row, scenario):
    sid = row["EvidenceID"]
    core = sid.startswith("K07-")
    documentary = sid.startswith("T11-")
    if scenario == "omit-core" and core or scenario == "omit-documents" and documentary:
        return None
    if scenario == "core-as-ceiling" and core or scenario == "documents-as-ceilings" and documentary:
        return {**row, "Kind": "upper_limit", "Limit_cm": row["Thickness"] or row["Upper_cm"],
                "Thickness": "", "Lower_cm": "", "Upper_cm": ""}
    # The mapped P3 ridge includes mixed PDC/pumice sections. Test all mapped literature
    # stations on the proximal northern ridge, using coordinates alone.
    if scenario == "omit-northern-ridge" and sid.startswith("P3-L") and (
        130.63 <= float(row["Lon"]) <= 130.70 and 31.5925 <= float(row["Lat"]) <= 31.625
    ):
        return None
    return row


def run(case, work):
    rec = next(r for r in datasets() if r["slug"] == "sakurajima-" + case)
    data, meta = audited_data(rec["path"])
    rows = list(csv.DictReader(rec["path"].open()))
    scenarios = ["principal", "omit-core", "core-as-ceiling"]
    scenarios += ["omit-documents", "documents-as-ceilings"] if case == "anei" else ["omit-northern-ridge"]
    result = []
    predictions = []
    for scenario in scenarios:
        folder = work / case / scenario
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "interpretation.csv"
        variant = [out for row in rows if (out := interpretation(row, scenario)) is not None]
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(variant)
        train, _ = read_observations(path)
        run_partition(train, meta["vent_lonlat"][1], folder, "full", resume=True)
        field = DirectionalField.load(folder / "full/field.npz")
        check = json.loads((folder / "full/fit.json").read_text())
        history = independent_integral(field, field.domain)
        result.append(dict(scenario=scenario, source_sha256=meta["input_sha256"],
                           scenario_sha256=sha256(path.read_bytes()).hexdigest(), sites=len(variant),
                           posterior_checks_passed=check["passed"], integral=history))
        median_cm = np.exp(field.distribution(data.xy).quantile(.5))
        for row, cm in zip(rows, median_cm, strict=True):
            predictions.append(dict(scenario=scenario, evidence_id=row["EvidenceID"], median_cm=cm))
        print(case, scenario, len(variant), history[-1], flush=True)
    dest = AUDIT / case
    (dest / "sensitivity.json").write_text(json.dumps(result, indent=2)+"\n")
    with (dest / "sensitivity-sites.csv").open("w") as stream:
        out = csv.DictWriter(stream, fieldnames=list(predictions[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["anei", "bunmei"])
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    run(args.case, args.work)
