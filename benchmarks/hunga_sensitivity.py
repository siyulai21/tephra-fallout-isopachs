"""Reproduce offshore, distal and island challenges to the Hunga reconstruction."""
from benchmarks.hunga import (
    AUDIT, CORES, FITTING, REPORTED, ROOT, SLUG, csv_bytes, observation, read_csv,
)
from benchmarks.wrapped_angular.input_experiment import ENGINE, evaluate_run, inputs_from, run

INPUT = "cd7320dbce411b14ed2eacf1e6effefbe34e2946cbe54d063df22e75931a9c73"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
OMIT = {
    "land": {"TM-6"},
    "land-trace": {"TM-6"},
    "omit-117": {"HT117_tot"},
    "omit-tonumea": {"HT128"},
    "omit-76": {"HT76"},
    "omit-rain": {"HT4", "HT5", "HT7", "HT8"},
    "omit-minima": {"HT99", "HT104", "HT117_tot"},
}
CASES = ("principal", "trace", "caps", "caps-trace", "tm-log", "tm-centre", "thin",
         "ceilings", "weak-117", "airport", "omit-tongatapu", *OMIT,
         "regional-limit", "caps-regional-limit", "omit-nuku")
TESTS = ("TM-6", "Neiafu", "HT117_tot", "HT1", "HT9", "HT128", "HT76",
         "TAN-022-16", "TAN-031-20", "TAN-090-23")


def readings(name):
    if name not in CASES:
        raise ValueError(name)
    rows = read_csv(REPORTED)
    sites = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    omit = OMIT.get(name, set())
    if name == "omit-nuku":
        omit = {"HT104"}
    if name == "omit-tongatapu":
        omit = {r["EvidenceID"] for r in rows if r["Site"].endswith(", Tongatapu")}
        if len(omit) != 41:
            raise ValueError("Check Tongatapu group")
    changes = {"weak-117": ("HT117_tot", ">1.5"), "tm-log": ("TM-6", "1-2"),
               "tm-centre": ("TM-6", "0.5-1.5")}
    if name in changes:
        key, cm = changes[name]
        rows = [observation(sites[key], cm) if r["EvidenceID"] == key else r for r in rows]
    rows = [r for r in rows if r["EvidenceID"] not in omit]
    if len(rows) != 59 - len(omit):
        raise ValueError("Check omitted sites")
    if name in ("caps", "caps-trace", "caps-regional-limit", "thin", "ceilings"):
        for r in read_csv(CORES):
            if r["cap_cm"] == "Absent" or r["core"] == "087/21B":
                continue
            if name == "thin" and r["core"] not in ("022/16", "031/20"):
                continue
            if name == "ceilings" and r["facies_1c"] != "yes":
                continue
            site = sites["TAN-" + r["core"].replace("/", "-")]
            cm = "3.1-5.8" if r["core"] == "087/21A" else r["cap_cm"]
            rows.append(observation(site, ("<" if name == "ceilings" else "") + cm))
    if name.endswith("trace") or name == "airport":
        site = sites["HT1" if name == "airport" else "Neiafu"]
        rows.append(observation(site, site["reported_cm"]))
    if name.endswith("regional-limit"):
        rows.append(observation(sites["Neiafu"], "<0.1"))
    return rows


def inputs(name):
    return inputs_from(readings(name), INPUT if name == "principal" else None)


def evaluate(name, packet):
    return evaluate_run(name, packet, *inputs(name), expected=INPUT, fitting=FITTING,
                        ledger=AUDIT / "localities.csv", tests=TESTS, cuts=(50., 110., 300.),
                        labels=("inside_50_km3", "band_50_110_km3", "band_110_300_km3", "beyond_300_km3"),
                        levels=(1,), extra_edges=(3., 30.))


def tables(records):
    summary, probes = [], []
    for name, row in zip(CASES, records, strict=True):
        _, meta = inputs(name)
        if row["run"] != name or row["input_sha256"] != meta["input_sha256"] or row["engine"] != ENGINE:
            raise ValueError("Wrong sensitivity result")
        coarse, fine = row["estimates"]
        summary.append(dict(run=name, sites=row["sites"], mode=row["mode"], regional_pass=row["checks"]["passed"],
                            **fine, **{"coarse_" + k: v for k, v in coarse.items()},
                            tm6_cm=row["cm"][0][1], neiafu_cm=row["cm"][1][1], input_sha256=row["input_sha256"]))
        present = {r["EvidenceID"] for r in readings(name)}
        for k, (q25, q50, q75) in zip(TESTS, row["cm"], strict=True):
            probes.append(dict(run=name, id=k, included=k in present,
                               q25_cm=q25, median_cm=q50, q75_cm=q75))
    return {"sensitivity.csv": csv_bytes(list(summary[0]), summary),
            "site-checks.csv": csv_bytes(list(probes[0]), probes)}


def main():
    run(__doc__, PACKET, CASES, evaluate, tables, FITTING, INPUT)


if __name__ == "__main__":
    main()
