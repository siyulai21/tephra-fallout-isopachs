"""Replay An-ei source interpretations and their effects on the fitted thickness field."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.wrapped_angular.core_reinspection import outer_reach
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks

AUDIT = ROOT / "data/audits/Sakurajima-historical/anei"
OLD = ROOT / "data/inputs/sakurajima-anei-p2-observations.csv"
CASES = {
    "previous": ((), {}),
    "principal": ((), {}),
    "omit-relative-depths": (("SHI-",), {}),
    "omit-Tsuneyoshi-inquiry": (("KAT-",), {}),
    "omit-damaged-Nagae-name": (("KAT-NA",), {}),
    "omit-Tarumizu-transect": (("IJI-",), {}),
    "omit-Kohama": (("IJI-KO",), {}),
    "omit-1964-sections": (("KS64-",), {}),
    "omit-western-pit": (("K68-050",), {}),
    "omit-western-host-ceiling": (("I16-2602",), {}),
    "western-host-twofold-loss": ((), {"I16-2602": {"Limit_cm": "300"}}),
    "omit-nearby-compiled-Fukuyama": (("P2-L06",), {}),
    "omit-new-Fukuyama": (("I16-2701",), {}),
    "Komen-stack-includes-sand": ((), {"KS64-KO": {"Thickness": "373"}}),
    "Ushine-level-ground": ((), {"T11-01-US": {"Kind": "interval", "Thickness": "", "Lower_cm": "180", "Upper_cm": "210"}}),
    "Yokoichi-lens-as-ceiling": ((), {}),
}
PROBES = {"KURP": "kurokami", "K68-050": "western_pit", "IJI-KO": "kohama",
          "SHI-SA": "sagisu", "I16-2602": "northwest_path", "N76-E": "yokoichi"}


def study():
    registered = resolve_dataset("sakurajima-anei")
    _, meta = audited_data(registered)
    current = read_csv(ROOT / meta["reported_source"])
    probes = {r["EvidenceID"]: (float(r["Lon"]), float(r["Lat"]))
              for r in read_csv(AUDIT / "localities.csv") if r["EvidenceID"] in PROBES}
    vent = meta["vent_lonlat"]
    forward = make_laea_transform(*vent)[0]
    xy = np.array([forward.transform(*probes[key]) for key in PROBES])
    results = []
    with TemporaryDirectory() as dest:
        reported, fitting = (Path(dest) / s for s in ["reported.csv", "fitting.csv"])
        for name, (omitted, replaced) in CASES.items():
            rows = [dict(r) for r in (read_csv(OLD) if name == "previous" else current)
                    if not r["EvidenceID"].startswith(omitted)]
            for r in rows:
                r.update(replaced.get(r["EvidenceID"], {}))
            if name == "Yokoichi-lens-as-ceiling":
                local = next(r for r in read_csv(AUDIT / "localities.csv") if r["EvidenceID"] == "N76-E")
                rows.append({k: local[k] for k in rows[0]})
                rows[-1].update(Kind="upper_limit", Limit_cm="5")
            reported.write_bytes(csv_bytes(list(current[0]), rows))
            fitting.write_bytes(fitting_bytes(reported))
            data, raw = audited_data(fitting)
            if name == "principal" and raw["input_sha256"] != meta["input_sha256"]:
                raise ValueError("Principal scenario differs from the registered fit")
            if name == "previous" and fitting.read_bytes() != OLD.read_bytes():
                raise ValueError("Previous scenario differs from the published input")
            train = data.canonical()
            post, _, _, diag = fit(train, vent[1])
            integral = integrate(post, train.xy, vent[1])
            result = dict(scenario=name, observations=len(rows), fitting_sha256=raw["input_sha256"],
                          median_map_km3=integral["volumes_km3"][1], fit_passed=numerical_checks(diag)["passed"],
                          integration_passed=integral["passed"])
            for key, v in zip(PROBES.values(), np.exp(post.quantiles(xy, (.5,))[0])):
                result[key + "_median_cm"] = float(v)
            for bearing, label in [(270, "west"), (67.5, "ene")]:
                result[label + "_4cm_km"] = outer_reach(post, forward, vent, bearing, [4])[4]
            results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    results = study()
    path = AUDIT / "interpretation-refits.csv"
    if args.verify:
        saved = read_csv(path)
        if len(saved) != len(results):
            raise ValueError("Scenario count differs")
        for expected, actual in zip(saved, results):
            for key, value in actual.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(float(expected[key]), value, rtol=2e-4, atol=0.05)
                elif ("" if value is None else str(value)) != expected[key]:
                    raise ValueError(f"Scenario result differs: {key}, {value}")
    else:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
