"""Refit the Japanese field interpretations under the production wrapped model."""
import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from benchmarks.japanese_caldera_airfall import CASES, ROOT, read_csv
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from benchmarks.wrapped_angular import wrapped_records
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks


def alternatives(slug, ids, records):
    if slug == "aira-osumi":
        return {
            "principal": ([], {}),
            "without-Uwa-basal-bed": (["UWA-UT"], {}),
            "without-Wakasa-lens": (["WAK-WB3"], {}),
            "without-Suigetsu-composite": (["SG06-AOS"], {}),
            "Suigetsu-gross-package-ceiling": ([], {"SG06-AOS": 35.1}),
            "without-provisional-Hikone-bed": (["SER-HOSB"], {}),
            "without-Kawai-pinchout-ceilings": ([k for k in ids if k.startswith("KM99-") and records[k]["kind"] == "upper_limit"], {}),
            "without-Nagaoka-regional-symbols": ([k for k in ids if k.startswith("N88-")], {}),
            "without-Kawahara-near-repeat": (["KM99-03"], {}),
            "without-Sakurajima-exposure-minimum": (["KM99-01"], {}),
            "Nitta-older-35cm-reading": ([], {"KM99-09": 35}),
            "without-Kasanohara-contact-ceilings": ([k for k in ids if k.startswith("K05-") and k != "K05-2001"], {}),
            "without-Kasanohara-boreholes": ([k for k in ids if k.startswith("K05-")], {}),
            "without-Uchinoura-road-proxies": (["UC67-NAG", "UC67-EBI"], {}),
            "without-new-distal-archive-interpretations": (["UWA-UT", "WAK-WB3", "SG06-AOS", "SER-HOSB"], {}),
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
        "principal": ([], {}),
        "without-Kagawa-paleodune-bed": (["S129"], {}),
        "Kagawa-compiled-50cm-measurement": ([], {"S129": 50}),
        "without-Hamaatsuma-near-repeat": (["HAM-3"], {}),
        "Misawa-earlier-4m-minimum": ([], {"150513-1": 400}),
        "Tomikawa-sampled-320cm": ([], {"S057": 320}),
        "without-Shin-Yoshino-proxy": (["CHI-SY"], {}),
        "without-scaled-exposure-ceilings": (["GUIDE-4", "GUIDE-5"], {}),
        "without-Opoppu-reach-minimum": (["OPP-B1"], {}),
        "Opoppu-nearby-260cm-reading": ([], {"OPP-B1": 260}),
        "without-GSJ-numeric-estimates": ([k for k in ids if records[k]["source_value_cm"].endswith("?")], {}),
        "without-Joetsu-core-beds": ([k for k in ids if k.startswith("MD179-")], {}),
        "without-far-Pacific-cores": (["S189", "S190", "S191", "NP02"], {}),
        "without-NP02": (["NP02"], {}),
        "without-Yamagata-map-additions": ([k for k in ids if k.startswith("Y00-")], {}),
        "preceding-Yamagata-readings": (["Y00-068", "Y00-119"], {"Y00-100": 15}),
        "without-Yamagata-119": (["Y00-119"], {}),
        "Yamagata-35cm-in-place-of-S077": ([], {"S077": "Y00-129"}),
        "Yamagata-points-in-place-of-four-nearby-GSJ-sites": (
            [], {"S145": "Y00-024", "S079": "Y00-047", "S092": "Y00-118", "S077": "Y00-129"}),
        "without-disturbed-marine-ceilings": (["ODP1150A", "HEPCO-3"], {}),
        "weaker-disturbed-marine-ceilings": ([], {"ODP1150A": 14, "HEPCO-3": 4}),
        "without-new-onshore-sections": (["KIM-MINA", "OKA-KHD1", "OKA-NGA2", "OKA-L1"], {}),
        "without-second-review-additions": ([k for k in ids if k.startswith(("Y00-", "OKA-", "KIM-", "HEPCO-", "ODP", "NP02"))], {}),
        "omit-Misawa-and-ambiguous-range-minima": (["150513-1", "S148"], {}),
        "weaker-Misawa-exposure": ([], {"150513-1": 300}),
    }


def run(slug, verify):
    path = next(r["path"] for r in wrapped_records(datasets()) if r["slug"] == slug)
    data, meta = audited_data(path)
    ids = pd.read_csv(path).EvidenceID.to_numpy()[data.row_ids - 2]
    audit = ROOT / "data/audits" / slug
    records = {r["id"]: r for r in read_csv(audit / "localities.csv")}
    scenarios = alternatives(slug, ids, records)
    output = audit / "wrapped-sensitivity.csv"
    sentinels = (["UWA-UT", "WAK-WB3", "SG06-AOS", "SER-HOSB", "KM99-11"]
                 if slug == "aira-osumi" else ["S129", "150513-1", "HAM-3", "GUIDE-4", "GUIDE-5", "OPP-B1", "CHI-SY",
                                              "Y00-024", "Y00-047", "Y00-068", "Y00-100", "Y00-118", "Y00-119", "Y00-129"])
    forward, _, _ = make_laea_transform(*meta["vent_lonlat"])

    def location(key):
        row = records[key]
        return forward.transform(float(row["longitude"]), float(row["latitude"]))

    positions = np.array([location(key) for key in sentinels])
    prediction_columns = [key + "_median_cm" for key in sentinels]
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
            predictions = row[prediction_columns].to_numpy(dtype=float)
            assert np.all(np.isfinite(predictions)) and np.all(predictions > 0)
            continue
        values, xy = data.log_value.copy(), data.xy.copy()
        censored, lower = data.censored.copy(), data.lower_censored.copy()
        upper, minima = data.interval_log_upper.copy(), data.reported_minimum.copy()
        for site, cm in updates.items():
            at = ids == site
            if isinstance(cm, str):
                # Replace the native record with the author's measured point at its own map position.
                source = records[cm]
                if cm in ids or source["source_class"] != "labeled field symbol" or source["kind"]:
                    raise ValueError(f"Expected an unfitted field symbol for {cm}")
                xy[at] = location(cm)
                cm = float(source["source_value_cm"])
                censored[at] = lower[at] = minima[at] = False
                upper[at] = np.nan
            values[at] = np.log(cm)
            if slug == "shikotsu-1" and site in ("S129", "OPP-B1"):
                # Both alternatives are original compiled point readings.
                censored[at] = lower[at] = minima[at] = False
                upper[at] = np.nan
        train = replace(data, xy=xy, log_value=values, censored=censored, lower_censored=lower,
                        interval_log_upper=upper, reported_minimum=minima).subset(mask).canonical()
        post, _, _, diag = fit(train, meta["vent_lonlat"][1])
        volume = integrate(post, train.xy, meta["vent_lonlat"][1])
        q25, median, q75 = volume["volumes_km3"]
        predictions = np.exp(post.quantiles(positions, [0.5])[0])
        results.append(dict(scenario=label, input_sha256=meta["input_sha256"], observations=len(train.xy),
                            q25_map_km3=q25, median_map_km3=median, q75_map_km3=q75,
                            regional_numerics_passed=numerical_checks(diag)["passed"],
                            integration_passed=volume["passed"], **dict(zip(prediction_columns, predictions, strict=True))))
        print(slug, label, len(train.xy), f"{median:.3f} km³", flush=True)
    if not verify:
        pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", choices=CASES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.slug, args.verify)
