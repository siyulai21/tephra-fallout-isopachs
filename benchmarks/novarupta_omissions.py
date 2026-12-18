"""Test Novarupta layer constraints after the removal of selected evidence."""
import numpy as np

from benchmarks import novarupta_sensitivity as study
from benchmarks.novarupta_draws import RULES, partition
from benchmarks.wrapped_angular import input_experiment as experiment
from src.empirical_isopach.core.earth import EarthDomain

CASES = ("principal", "no-katalla", "no-history", "land-no-soils", "no-hidden", "no-indexed")


def readings(name):
    if name == "no-hidden":
        return [r for r in study.readings("principal") if r["EvidenceID"] != "S82"]
    return study.readings(name)


def inputs(name):
    return experiment.inputs_from(readings(name), study.INPUT if name == "principal" else None)


def volumes(deposit, sample, vent, sites):
    domain = EarthDomain.wgs84(vent[1])
    edges = np.unique([0., 3., 30., 100., 200., 300., 500., domain.rho(sample.xy).max(), domain.rho_max])
    rows = []
    for rule, seed in zip(RULES[:2], (67957, 81119), strict=True):
        def median(xy):
            return deposit.quantiles(xy, [.5], prior_seed=seed)

        cap, excess = partition(median, domain, edges, (1,), rule)[:, 0]
        rows.append([cap, excess])
    return rows


def evaluate(name, packet):
    return experiment.evaluate_run(name, packet, *inputs(name), expected=study.INPUT, fitting=study.FITTING,
                                   ledger=study.LEDGER, tests=("S82",), cuts=(30., 100., 200., 300., 500.),
                                   labels=tuple(k + "_km3" for k in study.BANDS), levels=(1, 10),
                                   extra_edges=(3.,), diagnostic=volumes)


def tables(records):
    earlier = {r["run"]: r for r in study.read_csv(study.AUDIT / "sensitivity.csv")}
    rows = []
    for name, row in zip(CASES, records, strict=True):
        sample, meta = inputs(name)
        if (row["run"] != name or row["engine"] != study.ENGINE or row["sites"] != len(sample.xy)
                or row["input_sha256"] != meta["input_sha256"]):
            raise ValueError("Check omission identity")
        fine = row["estimates"][-1]
        if name != "no-hidden" and (row["mode"] != earlier[name]["mode"]
                or row["input_sha256"] != earlier[name]["input_sha256"] or any(
                    not np.isclose(v, float(earlier[name][k]), rtol=1.e-6, atol=0) for k, v in fine.items())):
            raise ValueError("Check earlier volume and footprint")
        coarse, refined = np.array(row["diagnostic"])
        if not np.isclose(coarse.sum(), fine["km3"], rtol=1.e-6, atol=0.):
            raise ValueError("Volume mismatch at the common resolution")
        rows.append(dict(run=name, sites=len(sample.xy), mode=row["mode"], regional_pass=row["checks"]["passed"],
                         S82_in_fit=any(r["EvidenceID"] == "S82" for r in readings(name)),
                         S82_median_cm=row["cm"][0][1],
                         total_km3=refined.sum(), cap_km3=refined[0], excess_km3=refined[1],
                         coarse_cap_km3=coarse[0], coarse_excess_km3=coarse[1],
                         max_change_fraction=max(abs(refined - coarse)) / fine["km3"],
                         input_sha256=row["input_sha256"]))
    return {"omissions.csv": study.csv_bytes(list(rows[0]), rows)}


if __name__ == "__main__":
    experiment.run(__doc__, study.PACKET, CASES, evaluate, tables, study.FITTING, study.INPUT)
