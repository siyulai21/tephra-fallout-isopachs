"""Compare Black Sea field interpretations on a fixed source geometry and geographic folds."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.campanian_black_sea_profiles import AUDIT, calculate
from benchmarks.wrapped_angular.flank_maps import profiles
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit_historical as fit, source_for
from src.empirical_isopach.models.wrapped_angular.integrate import integrate, joint_volumes
from src.empirical_isopach.models.wrapped_angular.packet import MapView, read
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.visualization.deposit_field import read_grid, sample_field

INPUT = Path("data/eruptions/Campanian_Ignimbrite_black_sea_fit.csv")
PRIOR = Path("data/eruptions/Campanian_Ignimbrite_northern_bounds_fit.csv")
CASE = Path("eruptions/campanian-ignimbrite/results")
STUDY = Path("comparisons/wrapped-angular-covariance/campanian-black-sea")
BSC, M24 = "BSC_721", "M72-24-GC3"
SITES = (BSC, M24, "MSM33-53-1", "M72-22-GC4")
SCENARIOS = ("principal", "previous", "half-retention", "omit-black-sea", "bed-dominated", "full-peak-bin")


def training(data, names, scenario):
    keys = names[data.row_ids - 2]
    if scenario == "previous":
        return data.subset(keys != M24)
    if scenario == "omit-black-sea":
        return data.subset(~np.isin(keys, (BSC, M24)))
    if scenario == "half-retention":
        v = data.log_value.copy()
        v[keys == M24] = np.log(2 * calculate()["outer_shell_span_cm"])
        return replace(data, log_value=v)
    if scenario in ("bed-dominated", "full-peak-bin"):
        limit = next(r["outward_cm"] for r in calculate()["alternatives"]
                     if r["interpretation"] == scenario and r["relative_yield"] == 0.5)
        mask = keys == BSC
        upper = data.interval_log_upper.copy()
        upper[mask] = np.log(limit)
        return replace(data, censored=data.censored | mask, lower_censored=data.lower_censored | mask,
                       interval_log_upper=upper)
    return data


def evaluate(scenario, principal):
    data, meta = audited_data(INPUT)
    names = pd.read_csv(INPUT).EvidenceID.to_numpy()
    train = training(data, names, scenario)
    vent = meta["vent_lonlat"]
    lat = vent[1]
    source = source_for(meta, data)
    assert source["diameters_km"] == [13, 13]
    if scenario in ("previous", "principal"):
        folder = CASE / "wrapped-northern-bounds-200" if scenario == "previous" else principal
        csv = PRIOR if scenario == "previous" else INPUT
        _, metadata = audited_data(csv)
        posterior = read(folder / "posterior.npz", metadata)
        field = read_grid(folder / "median-grid.npz")
        integrals = json.loads((folder / "earth-integrals.json").read_text())
        report = json.loads((folder / "report.json").read_text())
        assert report["input_sha256"] == metadata["input_sha256"]
        passed = report["draw_checks_passed"]
    else:
        posterior, _, _, diag = fit(train, lat, source)
        field = sample_field(MapView(posterior, lat), train, lat)
        integrals = integrate(posterior, train.xy, lat)
        integrals["joint_volume"] = joint_volumes(posterior, train, lat)
        passed = numerical_checks(diag)["passed"]
    coords = pd.read_csv(AUDIT / "localities.csv").set_index("id").loc[list(SITES)]
    transform = make_laea_transform(*vent)[0]
    xy = np.column_stack(transform.transform(coords.longitude.to_numpy(), coords.latitude.to_numpy()))
    quantiles = np.exp(posterior.quantiles(xy, (.025, .5, .975))).T
    sites = {k: list(row) for k, row in zip(SITES, quantiles, strict=True)}

    bearings = [78.25, 80.26, 90.0]
    earth = EarthDomain.wgs84(lat)
    section = profiles(field, bearings)
    sector = profiles(field, 67.5 + (np.arange(180) + 0.5) * 45 / 180)
    reaches = {str(level): dict(reach_km=earth.arc_km(section.outer_crossings(level)).tolist(),
                                east_sector_km2=float(sector.area(level) * 45 / 360))
               for level in (0.1, 0.5, 1.0, 2.0)}
    # Compare on the principal target events, even in fits that omit them from training.
    groups = []
    for fold, subset, test in partitions(data, meta, INPUT, "geographic"):
        train_fold = training(subset, names, scenario)
        _, _, pred, diag = fit(train_fold, lat, source, target=test, refined_source=False)
        p = pd.DataFrame(pred)
        p["id"] = names[p.row_id.to_numpy() - 2]
        points = p.loc[p.kind == "point", "cdf"]
        groups.append(dict(fold=int(fold), training_n=len(train_fold.xy), tested_ids=p.id.tolist(),
                           mean_log_score=float(p.log_score.mean()), point_coverage95=float(points.between(.025,.975).mean()),
                           black_sea=p[p.id.isin([BSC,M24])][["id","kind","log_score","cdf","primary_median_cm","bed_median_cm"]].to_dict("records"),
                           passed=bool(numerical_checks(diag)["passed"])))
    return dict(scenario=scenario, n=len(train.xy), input_sha256=meta["input_sha256"],
                bearings_deg=bearings, site_latent_cm=sites, contours=reaches,
                quartile_map_volumes_km3=integrals["volumes_km3"],
                draw_quantiles_km3=integrals["joint_volume"]["quantiles_km3"],
                draw_probabilities=integrals["joint_volume"]["probabilities"],
                fit_and_integration_passed=bool(passed and integrals["passed"] and integrals["joint_volume"]["passed"]),
                heldout=groups)


def verify(principal):
    data, meta = audited_data(INPUT)
    ids = pd.read_csv(INPUT).EvidenceID.to_numpy()
    obs = pd.read_csv(INPUT).set_index("EvidenceID")
    assert obs.loc[BSC, "Thickness"] == 0.1 and obs.loc[M24, "Limit_cm"] == calculate()["outer_shell_span_cm"]
    assert len(set(SITES) & set(ids)) == 2
    native = pd.read_csv(principal / "heldout.csv.gz").query("design == 'geographic'").copy()
    native["id"] = ids[native.row_id.to_numpy() - 2]
    for scenario in SCENARIOS:
        r = json.loads((STUDY / (scenario + ".json")).read_text())
        assert r["scenario"] == scenario and r["n"] == len(training(data, ids, scenario).xy)
        assert r["fit_and_integration_passed"] and r["input_sha256"] == meta["input_sha256"]
        for group, (fold, subset, test) in zip(r["heldout"], partitions(data, meta, INPUT), strict=True):
            assert group["fold"] == fold and group["passed"]
            assert group["training_n"] == len(training(subset, ids, scenario).xy)
            assert set(group["tested_ids"]) == set(ids[test.row_ids - 2])
            if scenario == "principal":
                frame = native[native.fold == fold]
                np.testing.assert_allclose(group["mean_log_score"], frame.log_score.mean())
                for event in group["black_sea"]:
                    n = frame.set_index("id").loc[event["id"]]
                    np.testing.assert_allclose([event["cdf"],event["log_score"]], [n.cdf,n.log_score])
    r = json.loads((STUDY / "principal.json").read_text())
    integrals = json.loads((principal / "earth-integrals.json").read_text())
    np.testing.assert_allclose(integrals["volumes_km3"], r["quartile_map_volumes_km3"])
    for s in json.loads((principal / "archive-probes.json").read_text())["sites"]:
        if s["id"] in SITES:
            np.testing.assert_allclose(s["latent_cm"], r["site_latent_cm"][s["id"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=(*SCENARIOS, "verify"))
    parser.add_argument("--principal", type=Path, default=CASE / "wrapped-black-sea-201")
    args = parser.parse_args()
    if args.scenario == "verify":
        verify(args.principal)
    else:
        STUDY.mkdir(parents=True, exist_ok=True)
        results = evaluate(args.scenario, args.principal)
        (STUDY / (args.scenario + ".json")).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
