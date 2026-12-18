"""Challenge the 1912 reconstruction with alternate layer, locality and preservation choices."""
from collections import defaultdict
from math import log

from benchmarks.novarupta import (
    AUDIT, FITTING, REPORTED, ROOT, SLUG, SOURCE, UTM, csv_bytes, observation, polar, read_csv,
)
from benchmarks.wrapped_angular.input_experiment import ENGINE, evaluate_run, inputs_from, run

INPUT = "da4e050fd5b2d7b9bb28ad6369a0e55190239912ad5080d00ca045cafc0c6183"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
LEDGER = AUDIT / "localities.csv"
PROFILES = {"S5", "S6", "S7", "S8"}
EAST = {"BB16", "BB17", "BB18"}
HISTORICAL = {"TON", "KAF", "KOD", "ILI", "SEL", "KAT"}
OMIT = {
    "no-tallest": {"S2"},
    "no-core-end": {"656K2"},
    "no-coastal-three": {"S81", "S82", "S83"},
    "no-rooted": {"P-SHUYAK"},
    "no-close-soils": {"P-IZHUT", "P-SPIRIDON"},
    "no-federman": {"FED"},
    "no-partial-logs": {"S1", "S2", "S3", "S4"},
    "no-history": HISTORICAL,
    "no-katalla": {"KAT"},
    "no-east": EAST,
    "no-far-east": EAST | {"KAT"},
    "no-thick-cores": {"646K1", "647K2", "650K1", "651K1"},
}
CHANGE = {
    "focus": {"BB20": "7"},
    "mixed": {"BB24": "2", "BB25": "2"},
    "flood": {"P-KIZHUYAK": "96"},
    "mixed-cap": {"657K1": "25"},
    "tentative": {"S1": ">273"},
    "combined": {"S6": "615"},
    "river": {"S7": "451"},
    "harbor-table": {"S8": "9.5"},
    "harbor-history": {"S8": "139.7"},
}
FIXED = ("endpoints-polar", "distinct-polar", "withhold-endpoints-polar")
CASES = ("principal", "land", "no-soils", "land-no-soils", "no-shelikof", "no-gulf",
         "no-minima", "no-indexed", "position-nine", "register", "polar", "narrow", "without-H",
         "endpoints", "distinct", "withhold", "withhold-endpoints", "withhold-no-minima", *OMIT, *CHANGE, *FIXED)
TESTS = ("S1", "S2", "S4", "S5", "S6", "S7", "S8", "S9", "S81", "PP45", "P-KIZHUYAK",
         "K192", "P-SHUYAK", "646K1", "656K2", "657K1", "BB5", "BB17", "BB20", "KAT", "SEL")
BANDS = ("inside_30", "band_30_100", "band_100_200", "band_200_300", "band_300_500", "beyond_500")


def move(site, xy):
    return dict(site, longitude=f"{float(xy[0]):.7f}", latitude=f"{float(xy[1]):.7f}")


def readings(name):
    if name not in CASES:
        raise ValueError(name)
    name = name.removesuffix("-polar")
    sites = {r["id"]: r for r in read_csv(LEDGER)}
    rows = {r["EvidenceID"]: r for r in read_csv(REPORTED)}
    omit = set(OMIT.get(name, ()))
    if name.startswith("withhold"):
        omit.update(PROFILES)
    if name in ("no-minima", "withhold-no-minima"):
        omit.update(k for k, r in rows.items() if r["Kind"] == "lower_limit")
    if name in ("land", "land-no-soils", "no-shelikof", "no-gulf"):
        omit.update(k for k in rows if (k.startswith("BB") and name != "no-shelikof")
                    or (k[0].isdigit() and name != "no-gulf"))
    if name in ("no-soils", "land-no-soils"):
        omit.update(k for k in rows if k.startswith("P-") or k == "KAL")
    if name == "no-indexed":
        omit.update("S" + r["section"] for r in read_csv(SOURCE / "stations.csv")
                    if r["group"] == "profile" and r["section"] not in ("8", "9"))
    for key in omit:
        del rows[key]
    if name in ("register", "position-nine"):
        for r in read_csv(SOURCE / "logs.csv"):
            if (r["section"] == "9") == (name == "position-nine"):
                key = "S" + r["section"]
                site = move(sites[key], (r["mp165_lon"], r["mp165_lat"]))
                rows[key] = observation(site, site["adopted_cm"])
    if name == "polar":
        for r in read_csv(SOURCE / "stations.csv"):
            if r["section"] in ("63", "66"):
                key = "S" + r["section"]
                rows[key] = observation(move(sites[key], polar(r)), r["cm"])
    if name == "narrow":
        r, = [s for s in read_csv(SOURCE / "soils.csv") if s["series"] == "NARROW_CAPE"]
        key = "P-NARROW_CAPE"
        site = move(sites[key], UTM.transform(float(r["easting"]), float(r["northing"])))
        rows[key] = observation(site, site["adopted_cm"])
    if name == "without-H":
        for r in read_csv(AUDIT / "episodes.csv"):
            if r["separate_H_cm"]:
                key = "S" + r["section"]
                cm = float(r["sum_cm"]) - float(r["separate_H_cm"])
                val = f">{int(cm)}" if rows[key]["Kind"] == "lower_limit" else str(round(cm))
                rows[key] = observation(sites[key], val)
    if name in ("endpoints", "distinct", "withhold-endpoints"):
        grouped = defaultdict(list)
        for r in read_csv(SOURCE / "stations.csv"):
            if r["group"] != "profile" and r["section"] != "76":
                grouped[r["section"]].append(r)
        for section, units in grouped.items():
            if name == "distinct" and section in ("37", "84"):
                continue
            if len({polar(r) for r in units}) != 1 or len({r["group"] for r in units}) != len(units):
                raise ValueError("Revisit E and H pairing")
            key = "S" + section + "".join(r["group"] for r in units)
            site = dict(sites["S" + section + units[0]["group"]], id=key,
                        reference="Table 3a " + " + ".join(r["sample"] for r in units))
            rows[key] = observation(site, f">{sum(float(r['cm']) for r in units):g}")
    for key, cm in CHANGE.get(name, {}).items():
        rows[key] = observation(sites[key], cm)
    return list(rows.values())


def inputs(name):
    return inputs_from(readings(name), INPUT if name == "principal" else None)


def evaluate(name, packet):
    return evaluate_run(name, packet, *inputs(name), expected=INPUT, fitting=FITTING,
                        ledger=LEDGER, tests=TESTS, cuts=(30., 100., 200., 300., 500.),
                        labels=tuple(k + "_km3" for k in BANDS), levels=(1, 10), extra_edges=(3.,),
                        continuation="crosswind-polar" if name in FIXED else None)


def tables(records):
    summary, probes, predictions = [], [], []
    observed = {r["EvidenceID"]: float(r["Thickness"]) for r in readings("principal")
                if r["EvidenceID"] in PROFILES}
    for name, row in zip(CASES, records, strict=True):
        sample, meta = inputs(name)
        if (row["run"] != name or row["input_sha256"] != meta["input_sha256"]
                or row["engine"] != ENGINE or row["sites"] != len(sample.xy)):
            raise ValueError("Wrong sensitivity result")
        if name in FIXED:
            paired = records[CASES.index(name.removesuffix("-polar"))]
            if (row["input_sha256"] != paired["input_sha256"] or row["mode"] != "crosswind-polar"
                    or paired["mode"] != "local-direction"):
                raise ValueError("Invalid control for local direction")
        coarse, fine = row["estimates"]
        summary.append(dict(run=name, sites=row["sites"], mode=row["mode"], regional_pass=row["checks"]["passed"],
                            **fine, **{"coarse_" + k: v for k, v in coarse.items()},
                            input_sha256=row["input_sha256"]))
        present = {r["EvidenceID"] for r in readings(name)}
        for k, (q25, q50, q75) in zip(TESTS, row["cm"], strict=True):
            probes.append(dict(run=name, id=k, included=k in present, q25_cm=q25, median_cm=q50, q75_cm=q75))
            if name.startswith("withhold") and k in PROFILES:
                if k in present:
                    raise ValueError("Held profile in training set")
                error = abs(log(q50 / observed[k]))
                predictions.append(dict(run=name, id=k, observed_cm=observed[k], predicted_cm=q50,
                                        abs_log_error=error, twofold_miss=error >= log(2)))
    return {key + ".csv": csv_bytes(list(rows[0]), rows) for key, rows in (
        ("sensitivity", summary), ("site-checks", probes), ("withheld", predictions))}


if __name__ == "__main__":
    run(__doc__, PACKET, CASES, evaluate, tables, FITTING, INPUT)
