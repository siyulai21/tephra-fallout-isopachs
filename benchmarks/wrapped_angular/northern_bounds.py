"""Replay the Campanian northern field interpretations on the same all-bearing model."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import fit_historical as fit, source_for
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import MapView, read
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.visualization.deposit_field import read_grid, sample_field

from benchmarks.campanian_count_bounds import profile_tables
from .flank import LANDMARKS, STUDY_INPUT
from .flank_maps import profiles, sector_metrics
from .northern_evidence import NEW as PREVIOUS_INPUT, PUBLISHED as PREVIOUS, REFERENCE

AUDIT = Path("data/audits/Campanian-Ignimbrite/northern-bounds")
INPUT = Path("data/eruptions/Campanian_Ignimbrite_northern_bounds_fit.csv")
PUBLISHED = Path("eruptions/campanian-ignimbrite/results/wrapped-northern-bounds-200")
STUDY = Path("comparisons/wrapped-angular-covariance/campanian-northern-bounds")
ADRIATIC = ("PRAD-1653", "SA03-03-413")
LOESS = ("ENG-10", "ENG-11", "VER-LUN", "BAK1-Y5")
OMIT = {"omit-adriatic": ADRIATIC, "omit-loess": LOESS, "omit-all": ADRIATIC + LOESS,
        "omit-anonymous-neighbour": ("S2-Romania2",)}
WEAKER = dict(zip(ADRIATIC + LOESS, (40, 74, 150, 120, 20, 8), strict=True))
SCENARIOS = ("principal", "previous", *OMIT, "whole-host", "weaker", "RF-transfer", "RF-half-response",
             "Fucino-visible-control", "Fucino-weaker-control", "weak-profiles", "uncalibrated-profiles", "strong-profiles")
MATCHED = ("principal", "previous", "omit-all", "weaker")


def profile_evidence():
    """One colour, actual bin widths. A censored count supplies only a minimum to the index."""
    prad = pd.read_csv(AUDIT.parent / "northern-flank/prad-profile.csv")
    index = prad.bin_width_cm * prad.clear_shards_per_g
    peak, shoulder = prad.role.eq("peak"), prad.role.eq("outer shoulder")
    total = index[peak | shoulder].sum()
    controls = pd.read_csv(AUDIT / "prad-controls.csv")
    nominal_response = controls.bin_width_cm * controls.clear_shards_per_g / controls.visible_thickness_cm
    cores = pd.read_csv(AUDIT / "adriatic-profiles.csv")
    cores["index"] = (cores.base_cm - cores.top_cm) * cores.clear_shards_per_g
    sa = cores.loc[cores.role.eq("CI window"), "index"].sum()
    rf = cores.loc[cores.core.eq("RF93-77"), "index"].sum()
    response = total / prad.loc[peak | shoulder, "bin_width_cm"].sum()
    return dict(central_width_cm=int(prad.loc[peak, "bin_width_cm"].sum()),
                shoulder_index=int(index[shoulder].sum()), central_index_fraction_min=float(index[peak].sum() / total),
                minimum_one_bin_control_response=float(nominal_response.min()), prior_prad_response_min=float(response),
                sa_ci_index=int(sa), rf_index=int(rf), rf_transfer_cm=int(np.ceil(rf / response)),
                rf_half_response_cm=int(np.ceil(2 * rf / response)))


def training(data, names, scenario):
    ids = names[data.row_ids - 2]
    if scenario == "previous":
        keep = ~np.isin(ids, ("SA03-03-413", *LOESS))
        data, ids = data.subset(keep), ids[keep]
    if scenario in OMIT:
        return data.subset(~np.isin(ids, OMIT[scenario]))
    if scenario in ("weak-profiles", "uncalibrated-profiles", "strong-profiles"):
        # Weaken or strengthen the within-host transfers while retaining the SA visible component.
        profile_limits = {"weak-profiles": (11, 35), "uncalibrated-profiles": (20, 37),
                          "strong-profiles": (7, 25)}
        prad, sa = profile_limits[scenario]
        value, upper = data.log_value.copy(), data.interval_log_upper.copy()
        value[ids == "PRAD-1653"] = np.log(prad)
        upper[ids == "SA03-03-413"] = np.log(sa)
        return replace(data, log_value=value, interval_log_upper=upper)
    ceilings = WEAKER if scenario == "weaker" else {"PRAD-1653": 20} if scenario in ("previous", "whole-host") else {}
    if not ceilings:
        return data
    value, upper, lower = data.log_value.copy(), data.interval_log_upper.copy(), data.lower_censored.copy()
    for key, cm in ceilings.items():
        mask = ids == key
        assert data.censored[mask].all()
        value[mask], upper[mask], lower[mask] = np.log(cm), np.nan, False
    return replace(data, log_value=value, interval_log_upper=upper, lower_censored=lower)


def with_ceiling(frame, station, limit):
    row = {"EvidenceID": station.name, "Site": station.site, "Lat": station.latitude, "Lon": station.longitude,
           "Kind": "upper_limit", "Limit_cm": limit}
    for key in ("Vent Lon", "Vent Lat"):
        row[key] = frame[key].iloc[0]
    with TemporaryDirectory() as temp:
        csv = Path(temp) / "comparison.csv"
        pd.concat([frame, pd.DataFrame([row])], ignore_index=True).to_csv(csv, index=False)
        return read_observations(csv)[0]


def fields(scenario, principal, output):
    data, meta = audited_data(INPUT)
    frame = pd.read_csv(INPUT)
    audit = pd.read_csv(AUDIT / "localities.csv").set_index("id")
    reviewed = pd.read_csv(AUDIT / "field-records.csv").id
    stations = audit.loc[list(reviewed) + ["RESET-RF93-75", "CM92-42-450", "SA03-11", "S2-Romania2"]]
    places = {k: (r.longitude, r.latitude) for k, r in stations.iterrows()}
    places.update(LANDMARKS)
    transform = make_laea_transform(*meta["vent_lonlat"])[0]
    xy = np.array([transform.transform(*p) for p in places.values()])
    lat = meta["vent_lonlat"][1]
    source = source_for(meta, data)
    assert source["diameters_km"] == [13, 13]
    saved = {"principal": (principal, INPUT), "previous": (PREVIOUS, PREVIOUS_INPUT),
             "omit-all": (REFERENCE, STUDY_INPUT)}
    if scenario in saved:
        folder, csv = saved[scenario]
        prior_data, prior_meta = audited_data(csv)
        dep = read(folder / "posterior.npz", prior_meta)
        grid = read_grid(folder / "median-grid.npz")
        integrals = json.loads((folder / "earth-integrals.json").read_text())
        passed = json.loads((folder / "report.json").read_text())["draw_checks_passed"]
        n = len(prior_data.xy)
    else:
        if scenario.startswith("RF-"):
            evidence = profile_evidence()
            key = "rf_transfer_cm" if scenario == "RF-transfer" else "rf_half_response_cm"
            train = with_ceiling(frame, audit.loc["RF93-77-372"], evidence[key])
        elif scenario.startswith("Fucino-"):
            cm = 1 if scenario == "Fucino-visible-control" else 2
            train = with_ceiling(frame, audit.loc["FUC-S6-T9B"], cm)
        else:
            train = training(data, frame.EvidenceID.to_numpy(), scenario)
        n = len(train.xy)
        dep, _, _, diag = fit(train, lat, source)
        grid = sample_field(MapView(dep, lat), train, lat)
        integrals = integrate(dep, train.xy, lat)
        passed = numerical_checks(diag)["passed"]
    rows = []
    for item in sector_metrics(grid, lat):
        extra = profiles(grid, [22.5]).outer_crossings(item["level_cm"])[0]
        rows.append(dict(scenario=scenario, n=n, outer_022_5_km=EarthDomain.wgs84(lat).arc_km(extra), **item))
    q25, median, q75 = integrals["volumes_km3"]
    vol = dict(scenario=scenario, n=n, median_km3=median, q25_km3=q25, q75_km3=q75,
               fit_and_integration_passed=bool(passed and integrals["passed"]))
    q = np.exp(dep.quantiles(xy, (.025, .5, .975))).T
    sites = [dict(scenario=scenario, id=k, longitude=lon, latitude=latitude,
                  lower95_cm=lo, median_cm=mid, upper95_cm=hi)
             for (k, (lon, latitude)), (lo, mid, hi) in zip(places.items(), q, strict=True)]
    for name, table in [("volumes", [vol]), ("reaches", rows), ("sites", sites)]:
        pd.DataFrame(table).to_csv(output / f"{scenario}-{name}.csv", index=False)


def folds(scenario, output):
    data, meta = audited_data(INPUT)
    ids = pd.read_csv(INPUT).EvidenceID.to_numpy()
    source = source_for(meta, data)
    records = []
    for fold, train, test in partitions(data, meta, INPUT, "geographic"):
        subset = training(train, ids, scenario)
        _, _, pred, diag = fit(subset, meta["vent_lonlat"][1], source, target=test, refined_source=False)
        table = pd.DataFrame(pred)[["row_id", "kind", "log_score", "cdf"]].copy()
        table["id"] = ids[table.row_id.to_numpy() - 2]
        records.append(table.assign(fold=fold, scenario=scenario, train_n=len(subset.xy),
                                    passed=numerical_checks(diag)["passed"]))
    pd.concat(records, ignore_index=True).to_csv(output / f"{scenario}-geographic.csv", index=False)


def collect(parts, output):
    output.mkdir(parents=True, exist_ok=True)
    for name in ("volumes", "reaches", "sites", "geographic"):
        cases = MATCHED if name == "geographic" else SCENARIOS
        rows = pd.concat([pd.read_csv(parts / f"{s}-{name}.csv") for s in cases], ignore_index=True)
        rows.to_csv(output / (name + ".csv"), index=False)
    controls, curves = profile_tables(AUDIT)
    controls.to_csv(output / "visible-control-responses.csv", index=False)
    curves.to_csv(output / "profile-bounds.csv", index=False)
    (output / "shard-index.json").write_text(json.dumps(profile_evidence(), indent=2) + "\n")


def verify(output, principal):
    assert json.loads((output / "shard-index.json").read_text()) == profile_evidence()
    assert profile_evidence()["rf_transfer_cm"] == 31
    _, curves = profile_tables(AUDIT)
    current = pd.read_csv(INPUT).set_index("EvidenceID")
    assert current.loc["PRAD-1653", "Limit_cm"] == curves.query("core == 'PRAD1-2' and fraction == .2").outward_cm.item()
    assert current.loc["SA03-03-413", "Upper_cm"] == curves.query("core == 'SA03-03' and fraction == .5").outward_cm.max()
    pd.testing.assert_frame_equal(pd.read_csv(output / "profile-bounds.csv"), curves)

    sites = pd.read_csv(output / "sites.csv").query("scenario == 'principal'").set_index("id")
    archive = json.loads((principal / "archive-probes.json").read_text())
    for row in archive["sites"]:
        if row["id"] in sites.index:
            np.testing.assert_allclose(sites.loc[row["id"], ["lower95_cm", "median_cm", "upper95_cm"]].astype(float),
                                       row["latent_cm"])
    volumes = pd.read_csv(output / "volumes.csv").set_index("scenario")
    assert set(volumes.index) == set(SCENARIOS) and volumes.fit_and_integration_passed.all()
    for scenario, count in {"previous": 195, "principal": 200, "omit-all": 194, "omit-adriatic": 198,
                            "omit-loess": 196, "omit-anonymous-neighbour": 199, "RF-transfer": 201,
                            "Fucino-visible-control": 201}.items():
        assert volumes.loc[scenario, "n"] == count
    reaches = pd.read_csv(output / "reaches.csv").query("scenario == 'principal'").set_index("level_cm")
    grid = read_grid(principal / "median-grid.npz")
    for row in sector_metrics(grid, float(current.iloc[0]["Vent Lat"])):
        level = row.pop("level_cm")
        np.testing.assert_allclose(reaches.loc[level, list(row)].to_numpy(float), list(row.values()))
    native = json.loads((principal / "earth-integrals.json").read_text())
    np.testing.assert_allclose(volumes.loc["principal", ["q25_km3", "median_km3", "q75_km3"]].astype(float),
                               native["volumes_km3"])
    held = pd.read_csv(output / "geographic.csv")
    assert set(held.scenario) == set(MATCHED) and held.passed.all()
    data, meta = audited_data(INPUT)
    names = pd.read_csv(INPUT).EvidenceID.to_numpy()
    for fold, train, test in partitions(data, meta, INPUT, "geographic"):
        for scenario in MATCHED:
            subset = training(train, names, scenario)
            scored = held[(held.fold == fold) & (held.scenario == scenario)]
            assert set(scored.row_id) == set(test.row_ids) and (scored.train_n == len(subset.xy)).all()
    native = pd.read_csv(principal / "heldout.csv.gz").query("design == 'geographic'").sort_values("row_id")
    for scenario, rows in held.groupby("scenario"):
        rows = rows.sort_values("row_id")
        assert rows.row_id.is_unique and list(rows.row_id) == list(native.row_id)
        assert list(rows.kind) == list(native.kind) and list(rows.fold) == list(native.fold)
        if scenario == "principal":
            np.testing.assert_allclose(rows[["log_score", "cdf"]], native[["log_score", "cdf"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("fields", "folds", "collect", "verify"))
    p.add_argument("--scenario", choices=SCENARIOS)
    p.add_argument("--principal", type=Path, default=PUBLISHED)
    p.add_argument("--parts", type=Path, default=Path("results/northern-bounds-checks"))
    p.add_argument("--output", type=Path, default=STUDY)
    a = p.parse_args()
    if a.task in ("fields", "folds"):
        a.parts.mkdir(parents=True, exist_ok=True)
        if a.task == "fields":
            fields(a.scenario, a.principal, a.parts)
        else:
            folds(a.scenario, a.parts)
    elif a.task == "collect":
        collect(a.parts, a.output)
    else:
        verify(a.output, a.principal)
