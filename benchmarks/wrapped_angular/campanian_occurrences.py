"""Test the new CI thickness interpretations on the registered geometry."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.campanian_aegean import AUDIT, limits
from benchmarks.wrapped_angular.flank_maps import profiles
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import MapView, read
from src.empirical_isopach.models.wrapped_angular.report import OBSERVATION_MODEL, numerical_checks
from src.empirical_isopach.visualization.deposit_field import read_grid, sample_field

INPUT = Path("data/eruptions/Campanian_Ignimbrite_occurrence_review_fit.csv")
CASE = Path("eruptions/campanian-ignimbrite/results/wrapped-angular-covariance")
STUDY = Path("comparisons/wrapped-angular-covariance/campanian-occurrences")
MARMARA = ("MD01-2430", "MRS-CS18", "MRS-CS27")
CAPS = ("TYR-CET1", "TYR-CT85-5", "SER-STALAC", "S2-Romania1")
CHECK = ("P06-B5", "ITA-CAVALLO", "AEG-KC13", "ENG-DED-8708")
SCENARIOS = ("principal", "weaker-transfer", "omit-interpretations", "omit-marmara", "omit-borshchevo")


def training(data, keys, scenario):
    plotted = [r for r in limits() if r["action"] != "control"]
    if scenario.startswith("omit-"):
        omitted = {"omit-marmara": MARMARA, "omit-borshchevo": ("P06-B5",),
                   "omit-interpretations": (*CAPS, *CHECK, *(r["id"] for r in plotted))}[scenario]
        return data.subset(~np.isin(keys, omitted))
    if scenario == "principal":
        return data
    if scenario != "weaker-transfer":
        raise ValueError(scenario)
    value = data.log_value.copy()
    censored = data.censored.copy()
    lower = data.lower_censored.copy()
    upper = data.interval_log_upper.copy()
    # Half retention doubles the capacity of a preserved host or cave envelope.
    value[np.isin(keys, CAPS)] += np.log(2)
    upper[keys == "ITA-CAVALLO"] += np.log(2)
    # The excavator's site maximum and the wider figure envelopes are upper-only.
    by_id = {"P06-B5": 25}
    for row in plotted:
        assert row["wider_lower_cm"] == 0
        by_id[row["id"]] = row["wider_upper_cm"]
    for key, bound in by_id.items():
        mask = keys == key
        value[mask], upper[mask], censored[mask], lower[mask] = np.log(bound), np.nan, True, False
    return replace(data, log_value=value, censored=censored, lower_censored=lower, interval_log_upper=upper)


def evaluate(scenario, principal):
    data, meta = audited_data(INPUT)
    keys = pd.read_csv(INPUT).EvidenceID.to_numpy()[data.row_ids - 2]
    train = training(data, keys, scenario)
    lon, lat = meta["vent_lonlat"]
    if scenario == "principal":
        posterior = read(principal / "posterior.npz", meta)
        grid = read_grid(principal / "median-grid.npz")
        integrals = json.loads((principal / "earth-integrals.json").read_text())
        report = json.loads((principal / "report.json").read_text())
        assert report["input_sha256"] == meta["input_sha256"]
        assert report["observation_model"] == OBSERVATION_MODEL
        passed = report["draw_checks_passed"]
    else:
        posterior, _, _, diagnostics = fit(train, lat)
        grid = sample_field(MapView(posterior, lat), train, lat)
        integrals = integrate(posterior, train.xy, lat)
        passed = numerical_checks(diagnostics)["passed"]
    sites = pd.read_csv(AUDIT / "localities.csv").set_index("id").loc[
        [*MARMARA, *CAPS, *CHECK, "RESET-MAR03-2", "DED87-07", "KET80-04"]]
    xy = np.column_stack(make_laea_transform(lon, lat)[0].transform(sites.longitude, sites.latitude))
    medians = np.exp(posterior.quantiles(xy, (.5,)))[0]
    bearings = sites.bearing_deg.to_numpy()
    reaches = EarthDomain.wgs84(lat).arc_km(profiles(grid, bearings).outer_crossings(1))
    return dict(scenario=scenario, observation_model=OBSERVATION_MODEL,
                training_n=len(train.xy), input_sha256=meta["input_sha256"],
                quartile_map_volumes_km3=integrals["volumes_km3"],
                numerical_checks_passed=bool(passed and integrals["passed"]),
                sites={key: dict(bearing_deg=float(b), latent_median_cm=float(m), one_cm_outer_km=float(d))
                       for key,b,m,d in zip(sites.index,bearings,medians,reaches,strict=True)})


def verify():
    data, meta = audited_data(INPUT)
    ids = pd.read_csv(INPUT).EvidenceID.to_numpy()[data.row_ids - 2]
    for scenario in SCENARIOS:
        row = json.loads((STUDY / (scenario + ".json")).read_text())
        assert row["scenario"] == scenario and row["input_sha256"] == meta["input_sha256"]
        assert row["observation_model"] == OBSERVATION_MODEL
        assert row["training_n"] == len(training(data, ids, scenario).xy)
        assert row["numerical_checks_passed"]
        assert np.isfinite([s["latent_median_cm"] for s in row["sites"].values()]).all()
    native = json.loads((CASE / "earth-integrals.json").read_text())
    principal = json.loads((STUDY / "principal.json").read_text())
    np.testing.assert_allclose(native["volumes_km3"], principal["quartile_map_volumes_km3"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=(*SCENARIOS, "verify"))
    parser.add_argument("--principal", type=Path, default=CASE)
    args = parser.parse_args()
    if args.scenario == "verify":
        verify()
    else:
        STUDY.mkdir(parents=True, exist_ok=True)
        result = evaluate(args.scenario, args.principal)
        (STUDY / (args.scenario + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
