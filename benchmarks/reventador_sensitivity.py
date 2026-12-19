"""Compare the same El Reventador sites under observed and standardized compaction."""
import numpy as np

from benchmarks.reventador import INPUT, LEDGER, ROOT, SLUG, TABLE, cm, csv_bytes, observation, read_csv
from benchmarks.wrapped_angular.input_experiment import ENGINE, evaluate_run, inputs_from, run
from benchmarks.wrapped_angular.thin_fallout import restricted

EXPECTED = "56e9dbcdcd5e7f9776d864a22c07cc1b522f86519c72792e7f90779775b960dd"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
OMIT = {
    "late": {"SEQU", "S1", "S2", "S3", "S6", "S7", "S8"},
    "no-S2": {"S2"}, "no-distance": {"S36", "S68"}, "no-limits": {"S14", "S15"},
    "no-peak": {"S53"}, "no-last": {f"S{i}" for i in range(48, 70)},
}
STATES = ("raw", "loose", "rain")
CASES = ("principal", *STATES, *(s + "-west" for s in STATES), "printed-loose", "printed-rain",
         *OMIT, "ice")
TESTS = ("S1", "S2", "S3", "S4", "S5", "S8", "S14", "S36", "S53", "S68", "SEQU", "ANT")
BANDS = ("inside20", "km20_50", "km50_100", "km100_120", "beyond120")
LEVELS = (.3, 1, 2, 4)


def readings(name):
    if name not in CASES:
        raise ValueError(name)
    field = name.removeprefix("printed-").removesuffix("-west")
    sites = {r["id"]: r for r in read_csv(LEDGER)}
    if field in STATES:
        rows = []
        for r in read_csv(TABLE):
            k = r["id"]
            if not sites[k]["accepted_id"] or (name.endswith("-west") and k in {"S1", "S2", "S3"}):
                continue
            value = cm(r[field + "_mm"])
            if name.startswith("printed-") and r["fraction_pct"] == "100":
                u = 3.8316 * float(r["raw_mm"])**.6773
                value = cm(f"{u if field == 'loose' else .13905 * u**1.47185:.1f}")
            rows.append(observation(sites[k], value))
        return rows
    rows = [r for r in read_csv(INPUT) if r["EvidenceID"] not in OMIT.get(name, ())]
    if name == "ice":
        rows.append(observation(sites["ANT"], "4"))
    return rows


def inputs(name):
    return inputs_from(readings(name), EXPECTED if name == "principal" else None)


def thin(r, y, outer):
    """Split at 3 mm on the same radial interpolant used for areas, extending end nodes flat."""
    r = np.r_[0., r, outer]
    y = np.vstack((y[:1], y, y[-1:]))
    scale = 2*np.pi*1.e-5 / y.shape[1]
    return dict(below_3mm_km3=scale * restricted(r, y, y, np.log(.3)),
                linear_log_km3=scale * restricted(r, y, y, np.inf))


def evaluate(name, packet):
    return evaluate_run(name, packet, *inputs(name), expected=EXPECTED, fitting=INPUT, ledger=LEDGER,
                        tests=TESTS, cuts=(20., 50., 100., 120.), labels=tuple(k+"_km3" for k in BANDS),
                        levels=LEVELS, extra_edges=(3., 8., 35., 65., 80., 160., 250., 500.), radial=thin)


def tables(records):
    summary, probes = [], []
    for name, row in zip(CASES, records, strict=True):
        sample, meta = inputs(name)
        if (row["run"] != name or row["input_sha256"] != meta["input_sha256"]
                or row["engine"] != ENGINE or row["sites"] != len(sample.xy)):
            raise ValueError("Mismatched El Reventador experiment")
        coarse, fine = row["estimates"]
        summary.append(dict(run=name, sites=row["sites"], mode=row["mode"], regional_pass=row["checks"]["passed"],
                            **fine, **{"coarse_" + k: v for k, v in coarse.items()},
                            input_sha256=row["input_sha256"]))
        present = {r["EvidenceID"] for r in readings(name)}
        for k, (q25, q50, q75) in zip(TESTS, row["cm"], strict=True):
            probes.append(dict(run=name, id=k, included=k in present, q25_cm=q25, median_cm=q50, q75_cm=q75))
    return {key + ".csv": csv_bytes(list(rows[0]), rows) for key, rows in (
        ("sensitivity", summary), ("site-checks", probes))}


if __name__ == "__main__":
    run(__doc__, PACKET, CASES, evaluate, tables, INPUT, EXPECTED)
