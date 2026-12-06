"""Refit the Japanese field interpretations under the production wrapped model."""
import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from benchmarks.japanese_caldera_airfall import CASES, ROOT, read_csv
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks


def alternatives(slug, ids, records):
    if slug == "aira-osumi":
        return {
            "without-1983-map-additions": ([k for k in ids if k.startswith("K83-")], {}),
            "use-alternative-outcrop-descriptions": ([], {"G003": 1200, "G014": 300, "G015": 550, "G030": 120}),
            "omit-eroded-and-interbedded-sections": (["G002", "G006", "G013", "G024"], {}),
            "omit-two-40m-minima": (["G016", "G017"], {}),
            "weaker-nearby-1983-minimum": ([], {"G017": 3000}),
            "without-prefectural-field-sections": ([k for k in ids if k.startswith("KPM-")], {}),
            "without-historical-locality-proxies": (["SH65-MIN", "SH65-KIT", "KPM-TAKA"], {}),
            "without-corrected-museum-degrees": (["KPM-V2-06", "KPM-V2-27"], {}),
            "without-Enokizaki-minimum": (["KPM-V2-19"], {}),
            "without-Tarumizu-fall-sums": ([k for k in ids if k.startswith("FK00-")], {}),
            "without-second-review-additions": ([k for k in ids if k.startswith(("FK00-", "KPM-", "SH65-"))], {}),
        }
    return {
        "without-GSJ-numeric-estimates": ([k for k in ids if records[k]["source_value_cm"].endswith("?")], {}),
        "without-Joetsu-core-beds": ([k for k in ids if k.startswith("MD179-")], {}),
        "without-far-Pacific-cores": (["S189", "S190", "S191", "NP02"], {}),
        "without-NP02": (["NP02"], {}),
        "without-Yamagata-map-additions": ([k for k in ids if k.startswith("Y00-")], {}),
        "without-disturbed-marine-ceilings": (["ODP1150A", "HEPCO-3"], {}),
        "weaker-disturbed-marine-ceilings": ([], {"ODP1150A": 14, "HEPCO-3": 4}),
        "without-new-onshore-sections": (["KIM-MINA", "OKA-KHD1", "OKA-NGA2", "OKA-L1"], {}),
        "without-second-review-additions": ([k for k in ids if k.startswith(("Y00-", "OKA-", "KIM-", "HEPCO-", "ODP", "NP02"))], {}),
        "omit-Misawa-and-ambiguous-range-minima": (["150513-1", "S148"], {}),
        "weaker-Misawa-exposure": ([], {"150513-1": 300}),
    }


def run(slug, verify):
    path = resolve_dataset(slug)
    data, meta = audited_data(path)
    ids = pd.read_csv(path).EvidenceID.to_numpy()[data.row_ids - 2]
    audit = ROOT / "data/audits" / slug
    records = {r["id"]: r for r in read_csv(audit / "localities.csv")}
    scenarios = alternatives(slug, ids, records)
    output = audit / "wrapped-sensitivity.csv"
    if verify:
        saved = pd.read_csv(output).set_index("scenario")
        if not saved.index.is_unique or set(saved.index) != set(scenarios):
            raise ValueError(f"Sensitivity cases changed for {slug}")
    results = []
    for label, (omitted, updates) in scenarios.items():
        if not (set(omitted) | set(updates)) <= set(ids):
            raise ValueError(f"Unknown observations in {label}")
        mask = ~np.isin(ids, omitted)
        if verify:
            row = saved.loc[label]
            assert row.observations == int(mask.sum()) and row.input_sha256 == meta["input_sha256"]
            assert row.regional_numerics_passed and row.integration_passed
            volumes = row[["q25_map_km3", "median_map_km3", "q75_map_km3"]].to_numpy(dtype=float)
            assert np.all(np.isfinite(volumes)) and np.all(np.diff(volumes) > 0)
            continue
        values = data.log_value.copy()
        for site, cm in updates.items():
            values[ids == site] = np.log(cm)
        train = replace(data, log_value=values).subset(mask)
        post, _, _, diag = fit(train, meta["vent_lonlat"][1])
        volume = integrate(post, train.xy, meta["vent_lonlat"][1])
        q25, median, q75 = volume["volumes_km3"]
        results.append(dict(scenario=label, input_sha256=meta["input_sha256"], observations=len(train.xy),
                            q25_map_km3=q25, median_map_km3=median, q75_map_km3=q75,
                            regional_numerics_passed=numerical_checks(diag)["passed"],
                            integration_passed=volume["passed"]))
        print(slug, label, len(train.xy), f"{median:.3f} km³", flush=True)
    if not verify:
        pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", choices=CASES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.slug, args.verify)
