"""Refit the Aso-4 field interpretations and score the named localities."""
import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.report import OBSERVATION_MODEL, numerical_checks

AUDIT = Path("data/audits/Aso-4/occurrence-review")
CASE = Path("eruptions/aso-4/results/wrapped-angular-covariance")
OUTPUT = Path("comparisons/wrapped-angular-covariance/aso-occurrences")
WATER = ("YASUDA-1", "FUJII-AS09", "FUJII-AS11")
CAPS = ("YASUDA-2", "MIJIRO-MJR5", "KASHIMA-2421", "IODP-U1425B", "ODP-795A")
JAPAN_BASIN = ("GH95-1208", "GH99-1246", "GH99-1259", "GH96-1212", "IODP-U1422D", "IODP-U1423B")
GUIDE_RANGES = ("HOK-PONYANBETSU", "HOK-IZUMIKAWA")
INTERPRETED = (*WATER, *CAPS, *JAPAN_BASIN, *GUIDE_RANGES, "GSJ-MIKATA", "FUJII-AS14", "FUJII-AS16", "FUJII-AS17")
PROBES = ("ODP-797B", "YASUDA-1", "YASUDA-2", "ODP-794A", "ODP-795A", "KASHIMA-2421",
          "IODP-U1425B", "OKINAWA-CSH1", "SHATSKY-39", "MIJIRO-MJR5", *GUIDE_RANGES)
OMISSIONS = {"omit-shatsky": ("SHATSKY-39",), "omit-okinawa": ("OKINAWA-CSH1",),
             "omit-interpretations": INTERPRETED}
SCENARIOS = ("principal", "weaker-transfer", "alternate-core-readings", "include-tonokori", *OMISSIONS)


def training(data, ids, scenario):
    if scenario in OMISSIONS:
        return data.subset(~np.isin(ids, OMISSIONS[scenario]))
    if scenario == "principal":
        return data
    if scenario == "include-tonokori":
        previous = json.loads((AUDIT / "provenance.json").read_text())["preceding_release"]
        historical, _ = audited_data(Path("data") / previous["file"])
        old = historical.subset(historical.row_ids == 20)
        assert len(old.xy) == 1 and np.isclose(np.exp(old.log_value[0]), 35)
        old = replace(old, row_ids=np.array([int(data.row_ids.max()) + 1]))
        return replace(data, **{f.name: np.concatenate((getattr(data, f.name), getattr(old, f.name)))
                                for f in fields(data)})
    log, upper, cap, low = (v.copy() for v in (data.log_value, data.interval_log_upper, data.censored, data.lower_censored))
    if scenario == "weaker-transfer":
        # A deliberately weaker 50% local-retention assumption doubles the gross caps.
        log[np.isin(ids, CAPS)] += np.log(2)
        cap[np.isin(ids, WATER)] = True
        # Double the allowable envelope on both sides of the guide interpretations.
        mask = np.isin(ids, GUIDE_RANGES)
        log[mask] -= np.log(2)
        upper[mask] += np.log(2)
        # Treat the bioturbated Kurosaki bed only as a local gross maximum.
        mask = ids == "ASO-LEGACY-068"
        log[mask] = upper[mask]
        upper[mask] = np.nan
        low[mask] = False
    elif scenario == "alternate-core-readings":
        # One likelihood per station under an alternative recovery or core description.
        for name, bottom, top in [("ODP-794A", 3, 8), ("ODP-797B", 6, None),
                                  ("ASO-LEGACY-029", 3, None), ("ASO-LEGACY-054", 5, None)]:
            mask = ids == name
            log[mask] = np.log(bottom)
            upper[mask] = np.log(top) if top else np.nan
            low[mask] = cap[mask] = top is not None
    else:
        raise ValueError(scenario)
    return replace(data, log_value=log, interval_log_upper=upper, censored=cap, lower_censored=low)


def evaluate(scenario, packet):
    path = resolve_dataset("aso-4")
    data, meta = audited_data(path)
    ids = pd.read_csv(path).EvidenceID.to_numpy()[data.row_ids - 2]
    train = training(data, ids, scenario)
    lon, lat = meta["vent_lonlat"]
    if scenario == "principal":
        post = read(packet / "posterior.npz", meta)
        totals = json.loads((packet / "earth-integrals.json").read_text())
        report = json.loads((packet / "report.json").read_text())
        assert report["input_sha256"] == meta["input_sha256"]
        assert report["observation_model"] == OBSERVATION_MODEL
        checks = report["draw_checks_passed"]
    else:
        post, _, _, diagnostics = fit(train, lat)
        totals = integrate(post, train.xy, lat)
        checks = numerical_checks(diagnostics)["passed"]
    sites = pd.read_csv(AUDIT / "localities.csv").set_index("id").loc[list(PROBES)]
    xy = np.column_stack(make_laea_transform(lon, lat)[0].transform(sites.longitude, sites.latitude))
    predictions = np.exp(post.quantiles(xy, (.5,)))[0]
    return dict(scenario=scenario, observation_model=OBSERVATION_MODEL,
                input_sha256=meta["input_sha256"], observations=len(train.xy),
                map_volumes_km3=totals["volumes_km3"], numerical_checks_passed=bool(checks),
                integration_passed=bool(totals["passed"]),
                median_cm_at_sites=dict(zip(PROBES, predictions.tolist(), strict=True)))


def verify():
    path = resolve_dataset("aso-4")
    data, meta = audited_data(path)
    ids = pd.read_csv(path).EvidenceID.to_numpy()[data.row_ids - 2]
    assert set(INTERPRETED) | set(PROBES) <= set(ids)
    for name in SCENARIOS:
        record = json.loads((OUTPUT / f"{name}.json").read_text())
        assert record["scenario"] == name and record["input_sha256"] == meta["input_sha256"]
        assert record["observation_model"] == OBSERVATION_MODEL
        assert record["observations"] == len(training(data, ids, name).xy)
        assert np.all(np.isfinite(list(record["median_cm_at_sites"].values())))
    principal = json.loads((OUTPUT / "principal.json").read_text())
    actual = json.loads((CASE / "earth-integrals.json").read_text())
    np.testing.assert_allclose(principal["map_volumes_km3"], actual["volumes_km3"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=(*SCENARIOS, "verify"))
    parser.add_argument("--packet", default=CASE, type=Path)
    args = parser.parse_args()
    if args.scenario == "verify":
        verify()
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        result = evaluate(args.scenario, args.packet)
        (OUTPUT / f"{args.scenario}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
