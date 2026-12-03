"""Hold out the Black Sea bed and Alpine lake ceiling and the audited conditional ceilings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.crosswind import STUDY
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks


def check(record, mode):
    data, meta = audited_data(record["path"])
    table = pd.read_csv(record["path"])
    identifiers = table.EvidenceID.to_numpy()[data.row_ids - 2]
    groups = (
        {"Black Sea bed": ["BSC_721"]}
        if record["slug"] == "campanian-ignimbrite"
        else {
            "Plansee section": table.loc[
                table.Site.str.contains("Plansee", case=False), "EvidenceID"
            ].tolist()
        }
    )
    groups["conditional ceilings"] = [s["id"] for s in meta["interpreted_upper_limits"]]
    results = []
    source = source_for(meta, data)
    for label, sites in groups.items():
        omitted = np.isin(identifiers, sites)
        if not len(sites) or omitted.sum() != len(sites):
            raise ValueError(f"Unmatched audited evidence in {label}")
        test = data.subset(omitted)
        dep, _, prediction, diag = fit(
            data.subset(~omitted), meta["vent_lonlat"][1], source, target=test, continuation=mode
        )
        volume = integrate(dep, data.xy, meta["vent_lonlat"][1])
        events = pd.DataFrame(prediction)
        for row in events.itertuples():
            original = table.iloc[int(row.row_id) - 2]
            results.append(
                dict(
                    case=record["slug"],
                    mode=mode,
                    group=label,
                    input_sha256=meta["input_sha256"],
                    evidence_id=original.EvidenceID,
                    row_id=int(row.row_id),
                    site=original.Site,
                    kind=row.kind,
                    omitted=len(sites),
                    primary_median_cm=row.primary_median_cm,
                    bed_median_cm=row.bed_median_cm,
                    log_score=row.log_score,
                    cdf=row.cdf,
                    median_map_km3=volume["volumes_km3"][1],
                    integration_passed=volume["passed"],
                    regional_fit_passed=numerical_checks(diag)["passed"],
                )
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("campanian-ignimbrite", "laacher-see"))
    p.add_argument("mode")
    p.add_argument("--output", type=Path, default=STUDY)
    a = p.parse_args()
    r = next(r for r in datasets() if r["slug"] == a.case)
    a.output.mkdir(exist_ok=True, parents=True)
    check(r, a.mode).to_csv(a.output / f"{a.case}-audit-deletions.csv", index=False)
