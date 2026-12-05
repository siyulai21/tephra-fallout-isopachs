"""Check how Minoan field and marine interpretations affect the combined fallout surface."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.report import OBSERVATION_MODEL, numerical_checks

OUT = Path("comparisons/wrapped-angular-covariance/minoan-occurrences")
PACKET = Path("eruptions/minoan/results/wrapped-angular-covariance")
CAPS = ("K23-063", "K23-087", "D26-172", "MIL-1")
QUALIFIED = (*CAPS, "K23-059", "K23-085", "K23-089", "PAL-PRES", "SOL-MOCH",
             "D26-098", "W20-KL49", "D26-005", "D26-006", "D26-007", "D26-008",
             "K23-093", "K23-094", "K23-095", "D26-123", "D26-124", "D26-129")
NEIGHBOURS = ("BS76-25", "BS76-32", "BS76-48", "GM-3", "BEV-375", "K23-089")
ALTERNATIVES = {"BS76-05": 28, "K23-051": 1.2, "K23-074": 4, "K23-040": 210,
                "K23-057": 212, "K23-078": 14}
PROBES = ("BS76-05", "W20-PHIRA", "T13-MEG", "AKR-CITY", "K23-057", "K23-059",
          "K23-085", "K23-087", "K23-097", "MIL-1", "K23-101", "D26-172")
SCENARIOS = ("principal", "omit-bond", "omit-qualified", "thin-neighbours",
             "weaker-transfer", "alternate-readings")


def training(data, ids, scenario):
    if scenario == "omit-bond":
        return data.subset(~np.char.startswith(ids.astype(str), "BS76-"))
    if scenario in ("omit-qualified", "thin-neighbours"):
        omit = QUALIFIED if scenario == "omit-qualified" else NEIGHBOURS
        return data.subset(~np.isin(ids, omit))
    if scenario == "principal":
        return data
    value = data.log_value.copy()
    if scenario == "alternate-readings":
        for site, cm in ALTERNATIVES.items():
            value[ids == site] = np.log(cm)
        return replace(data, log_value=value)
    if scenario != "weaker-transfer":
        raise ValueError(scenario)
    value[np.isin(ids, CAPS)] += np.log(2)
    # The cave discussion also gives 5–9 cm. Retain only the gross Acıgöl ceiling.
    value[ids == "K23-101"] = np.log(5)
    acigol = ids == "K23-085"
    upper = data.interval_log_upper.copy()
    value[acigol] = upper[acigol]
    upper[acigol] = np.nan
    lower = data.lower_censored.copy()
    lower[acigol] = False
    return replace(data, log_value=value, interval_log_upper=upper, lower_censored=lower)


def observations():
    path = resolve_dataset("minoan")
    data, meta = audited_data(path)
    ids = pd.read_csv(path).EvidenceID.to_numpy()[data.row_ids - 2]
    required = set(QUALIFIED + NEIGHBOURS + PROBES) | set(ALTERNATIVES)
    assert required <= set(ids)
    return data, meta, ids


def evaluate(scenario, packet):
    data, meta, ids = observations()
    train = training(data, ids, scenario)
    lat = meta["vent_lonlat"][1]
    if scenario == "principal":
        report = json.loads((packet / "report.json").read_text())
        assert report["input_sha256"] == meta["input_sha256"]
        assert report["observation_model"] == OBSERVATION_MODEL
        checks = report["draw_checks_passed"]
        post = read(packet / "posterior.npz", meta)
        totals = json.loads((packet / "earth-integrals.json").read_text())
    else:
        post, _, _, diag = fit(train, lat)
        totals = integrate(post, train.xy, lat)
        checks = numerical_checks(diag)["passed"]
    xy = data.xy[[list(ids).index(site) for site in PROBES]]
    predictions = np.exp(post.quantiles(xy, (.5,)))[0]
    return dict(scenario=scenario, observation_model=OBSERVATION_MODEL,
                input_sha256=meta["input_sha256"], observations=len(train.xy),
                map_volumes_km3=totals["volumes_km3"], numerical_checks_passed=bool(checks),
                integration_passed=bool(totals["passed"]),
                median_cm_at_sites=dict(zip(PROBES, predictions.tolist(), strict=True)))


def verify():
    data, meta, ids = observations()
    for s in SCENARIOS:
        record = json.loads((OUT / f"{s}.json").read_text())
        assert record["scenario"] == s and record["input_sha256"] == meta["input_sha256"]
        assert record["observation_model"] == OBSERVATION_MODEL
        assert record["observations"] == len(training(data, ids, s).xy)
        assert set(record["median_cm_at_sites"]) == set(PROBES)
        assert np.all(np.isfinite(list(record["median_cm_at_sites"].values())))
        assert record["integration_passed"] and record["numerical_checks_passed"]
    principal = json.loads((OUT / "principal.json").read_text())
    actual = json.loads((PACKET / "earth-integrals.json").read_text())
    np.testing.assert_allclose(principal["map_volumes_km3"], actual["volumes_km3"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=(*SCENARIOS, "verify"))
    parser.add_argument("--packet", default=PACKET, type=Path)
    args = parser.parse_args()
    if args.scenario == "verify":
        verify()
    else:
        result = evaluate(args.scenario, args.packet)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{args.scenario}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
