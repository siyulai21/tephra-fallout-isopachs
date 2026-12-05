"""Replay the Campanian host-interval sensitivity using one transport law and common field holdouts."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit_historical as fit, source_for
from src.empirical_isopach.models.wrapped_angular.integrate import integrate, joint_volumes
from src.empirical_isopach.models.wrapped_angular.packet import MapView, read
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.visualization.deposit_field import read_grid, sample_field
from .flank import CASE, LANDMARKS, STUDY_INPUT, reference_folder
from .flank_maps import profiles, sector_metrics

AUDIT = Path("data/audits/Campanian-Ignimbrite/northern-flank")
REFERENCE = reference_folder(CASE)
STATION = "PRAD-1653"
PUBLISHED = Path("eruptions", CASE, "results/wrapped-northern-flank-195")
NEW = data_directory() / "eruptions/Campanian_Ignimbrite_northern_flank_fit.csv"
STUDY = Path("comparisons/wrapped-angular-covariance/campanian-northern-evidence")
SCENARIOS = ("omitted", "half-retention", "principal")


def change_bound(data, row, scenario):
    if scenario == "omitted":
        return data.subset(data.row_ids != row)
    if scenario == "half-retention":
        log_value = data.log_value.copy()
        log_value[data.row_ids == row] += np.log(2)
        return replace(data, log_value=log_value)
    return data


def matched_folds(output):
    data, meta = audited_data(NEW)
    ids = pd.read_csv(NEW).EvidenceID.to_numpy()
    row = data.row_ids[ids[data.row_ids - 2] == STATION].item()
    source = source_for(meta, data)
    results = []
    for fold, train, test in partitions(data, meta, NEW, "geographic"):
        if train is None or not len(train.xy) or not len(test.xy):
            continue
        # Compare against the same test event, including when PRAD itself is held out.
        cache = {}
        for scenario in SCENARIOS:
            key = scenario if row in train.row_ids else "common"
            if key not in cache:
                training = change_bound(train, row, scenario)
                _, _, pred, diag = fit(training, meta["vent_lonlat"][1], source,
                                       target=test, refined_source=False)
                cache[key] = pd.DataFrame(pred)[["row_id", "kind", "log_score", "cdf"]].assign(
                    train_n=len(training.xy), numerics_passed=numerical_checks(diag)["passed"])
            results.append(cache[key].assign(fold=fold, scenario=scenario))
    pd.concat(results, ignore_index=True).to_csv(output / "matched-geographic.csv", index=False)


def fields(output, principal):
    data, meta = audited_data(NEW)
    _, prior_meta = audited_data(STUDY_INPUT)
    ids = pd.read_csv(NEW).EvidenceID.to_numpy()
    row = data.row_ids[ids[data.row_ids - 2] == STATION].item()
    sites = pd.read_csv(AUDIT / "field-records.csv").set_index("id")
    places = {key: (r.longitude, r.latitude) for key, r in sites.iterrows()}
    places.update(LANDMARKS)
    transform = make_laea_transform(*meta["vent_lonlat"])[0]
    pt = np.array([transform.transform(*p) for p in places.values()])
    latitude = meta["vent_lonlat"][1]
    volumes, sectors, probes = [], [], []
    for scenario in SCENARIOS:
        if scenario == "half-retention":
            train = change_bound(data, row, scenario)
            dep, _, _, diag = fit(train, latitude, source_for(meta, data))
            integral = integrate(dep, train.xy, latitude)
            draws = joint_volumes(dep, train, latitude)
            low, high = draws["quantiles_km3"][0], draws["quantiles_km3"][-1]
            passed = integral["passed"] and draws["passed"] and numerical_checks(diag)["passed"]
            median_volume = integral["volumes_km3"][1]
            grid = sample_field(MapView(dep, latitude), train, latitude)
        else:
            folder = REFERENCE if scenario == "omitted" else principal
            dep = read(folder / "posterior.npz", prior_meta if scenario == "omitted" else meta)
            grid = read_grid(folder / "median-grid.npz")
            report = json.loads((folder / "report.json").read_text())
            low, high = report["conditional_interval95_km3"]
            passed = report["draw_checks_passed"]
            median_volume = json.loads((folder / "earth-integrals.json").read_text())["volumes_km3"][1]
        volumes.append(dict(scenario=scenario, median_km3=median_volume,
                            draw_lower95_km3=low, draw_upper95_km3=high, numerics_passed=passed))
        for s in sector_metrics(grid, latitude):
            extra = profiles(grid, [22.5]).outer_crossings(s["level_cm"])[0]
            s["outer_022_5_km"] = EarthDomain.wgs84(latitude).arc_km(extra)
            sectors.append(dict(scenario=scenario, **s))
        quantiles = np.exp(dep.quantiles(pt, (.025, .5, .975))).T
        above = 1 - dep.regional.distribution(pt).cdf(np.zeros(len(pt)))
        for (name, (lon, lat)), (lo, centre, hi), prob in zip(places.items(), quantiles, above, strict=True):
            probes.append(dict(scenario=scenario, site=name, lon=lon, lat=lat, lower95_cm=lo,
                               median_cm=centre, upper95_cm=hi, probability_above_1_cm=prob))
    for filename, rows in [("volumes", volumes), ("sector-reaches", sectors), ("sites", probes)]:
        pd.DataFrame(rows).to_csv(output / (filename + ".csv"), index=False)


def verify(output=STUDY, principal=PUBLISHED):
    """Check matched test sites, training exclusions and numerical results against published fits."""
    before = pd.read_csv(STUDY_INPUT, dtype=str)
    after = pd.read_csv(NEW, dtype=str)
    pd.testing.assert_frame_equal(before, after.iloc[:-1])
    assert after.iloc[-1].EvidenceID == STATION
    site_row = int(after.index[-1]) + 2
    splits = json.loads((principal / "partitions.json").read_text())
    native = pd.read_csv(principal / "heldout.csv.gz").query("design == 'geographic'")
    keys = ["fold", "row_id"]
    native = native.set_index(keys).sort_index()
    matched = pd.read_csv(output / "matched-geographic.csv")
    assert set(matched.scenario) == set(SCENARIOS) and matched.numerics_passed.all()
    for scenario, events in matched.groupby("scenario"):
        events = events.set_index(keys).sort_index()
        pd.testing.assert_series_equal(events.kind, native.kind)
        for fold, held in events.groupby(level="fold"):
            train = splits[f"geographic-{fold}"]["train"]
            expected = len(train) - int(scenario == "omitted" and site_row in train)
            assert (held.train_n == expected).all()
            if scenario == "principal" or site_row not in train:
                columns = ["cdf", "log_score"]
                np.testing.assert_allclose(held[columns], native.loc[held.index, columns])

    volumes = pd.read_csv(output / "volumes.csv").set_index("scenario")
    sectors = pd.read_csv(output / "sector-reaches.csv").set_index(["scenario", "level_cm"])
    assert set(volumes.index) == set(SCENARIOS) and volumes.numerics_passed.all()
    latitude = float(after.iloc[0]["Vent Lat"])
    for scenario, folder in [("omitted", REFERENCE), ("principal", principal)]:
        integral = json.loads((folder / "earth-integrals.json").read_text())
        report = json.loads((folder / "report.json").read_text())
        row = volumes.loc[scenario]
        np.testing.assert_allclose([row.median_km3, row.draw_lower95_km3, row.draw_upper95_km3],
                                   [integral["volumes_km3"][1], *report["conditional_interval95_km3"]])
        grid = read_grid(folder / "median-grid.npz")
        for item in sector_metrics(grid, latitude):
            level = item.pop("level_cm")
            np.testing.assert_allclose(sectors.loc[(scenario, level), list(item)], list(item.values()))

    sites = pd.read_csv(output / "sites.csv").query("scenario == 'principal'").set_index("site")
    archive = {entry["id"]: entry for entry in json.loads((principal / "archive-probes.json").read_text())["sites"]}
    for station in pd.read_csv(AUDIT / "field-records.csv").id:
        np.testing.assert_allclose(sites.loc[station, ["lower95_cm", "median_cm", "upper95_cm"]].to_numpy(float),
                                   archive[station]["latent_cm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("fields", "folds", "verify"))
    parser.add_argument("--principal", type=Path, default=PUBLISHED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.analysis == "verify":
        verify(args.output, args.principal)
    elif args.analysis == "folds":
        args.output.mkdir(parents=True, exist_ok=True)
        matched_folds(args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        fields(args.output, args.principal)
