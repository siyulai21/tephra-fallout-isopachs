"""Additional Chaitén field interpretations from the β load maps and vegetation plots.

Rebuild these independently of the registered edition. The 330-site alternative
adds two inferred component minima only. Test location and material separately.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from benchmarks import andes_chaiten_forest as forest
from benchmarks import andes_chaiten_loads as loads
from benchmarks import andes_chaiten_sensitivity as sens
from benchmarks.andes_chaiten import AUDIT, FITTING, REPORTED, ROOT, UTM_TO_GEO, VENT, dist, point
from benchmarks.european_airfall import COLUMNS, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

OUT = AUDIT / "supplementary"
DATA = "beta-direct"
# primary, added observation IDs, removed observation IDs
EXPERIMENTS = {
    "principal": ((), ()),
    DATA: (("F23-sheet", "F43-sheet"), ()),
    "beta-F43-load-map": (("F23-sheet", "F43-f6"), ()),
    "beta-F23-paper": (("F23-paper", "F43-sheet"), ()),
    "beta-F43-name-map": (("F23-sheet", "F43-f1"), ()),
    "beta-F23-only": (("F23-sheet",), ()),
    "beta-F43-only": (("F43-sheet",), ()),
    "forest-extra": (("VR1",), ()),
    "forest-instead": (("VR1",), ("S-TF01+02",)),
}
OBSERVATIONS = {
    "F23": ("sheet", "paper"),
    "F43": ("sheet", "f1", "f6"),
}
WHERE = {
    "sheet": "Online Resource 2 Convolution",
    "paper": "Online Resource 1 Table A",
    "f1": "Fig. 1b marker",
    "f6": "Fig. 6d marker",
}
EDITION = "ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b"
OLD = {"F23": "AC-F23", "F43": "AS-F43"}


def candidates(records):
    fixed = {r["station"]: r for r in read_csv(loads.OUT / "positions.csv")}
    reading = {r["station"]: r for r in read_csv(loads.OUT / "inversion.csv") if not r["control_beta_cm"]}
    if set(reading) != set(OBSERVATIONS):
        raise ValueError("Changed supplemental inversion")
    current = {}
    for key, origins in OBSERVATIONS.items():
        r = reading[key]
        pos = fixed[key]
        if r["inferred_beta_cm"] != r["nearest_tenths_cm"]:
            raise ValueError("Conditional β does not survive both rounding rules")
        symbol = {x["panel"]: x["path"] for x in read_csv(loads.OUT / "linked.csv") if x["station"] == key}
        for source in origins:
            label = key+"-"+source
            e, n = pos[source+"_e"], pos[source+"_n"]
            xy = tuple(f"{v:.8f}" for v in UTM_TO_GEO.transform(float(e), float(n)))
            if source == "sheet" and xy != point(records[OLD[key]]):
                raise ValueError("Changed direct position")
            column = pos["column"]
            where = WHERE[source]
            if source == "sheet":
                where += " "+column+"21–22"
            if source.startswith("f"):
                where += " "+symbol["1b" if source == "f1" else "6d"]
            ref = (f"Alfano et al. (2016), {key}, β inferred from Fig. 6b–d and Online Resources 1–2, "
                   f"position from {where}, https://doi.org/10.1007/s00445-016-1040-5")
            current[label] = dict(id="A16-"+label, site=key, longitude=xy[0], latitude=xy[1],
                                  position=where, easting_m=e, northing_m=n, kind="lower_limit",
                                  value_cm=r["inferred_beta_cm"], upper_cm="", comparison=OLD[key], reference=ref)
    first, = [r for r in read_csv(forest.OUT / "plots.csv") if r["id"] == "VR1"]
    current["VR1"] = dict(id="VR1", site=first["name"], longitude=first["longitude"], latitude=first["latitude"],
                          position="Fig. 1, right", easting_m="", northing_m="", kind="interval",
                          value_cm="0.1", upper_cm="1", comparison="S-TF01+02",
                          reference="Moreno-Gonzalez et al. (2025), Fig. 1, §2.2. Few mm interpreted only if mapped "
                                    "old-growth plot is correct, https://doi.org/10.3390/d17010014")
    stations = [r for r in records.values() if r["kind"]]
    for r in current.values():
        nearest = min(stations, key=lambda s: dist(point(s), point(r)))
        r.update(nearest_accepted=nearest["id"], nearest_m=f"{dist(point(nearest), point(r)):.2f}",
                 nearest_kind=nearest["kind"], nearest_cm=nearest["value_cm"], nearest_high_cm=nearest["upper_cm"])
    return current


def alternative(extras, name):
    use, removed = EXPERIMENTS[name]
    chosen = {extras[k]["id"]: extras[k] for k in use}
    changes = {k: (r["kind"], r["value_cm"], r["upper_cm"]) for k, r in chosen.items()}
    rows = sens.scenario_table(read_csv(REPORTED), chosen, removed, changes)
    if len({(r["Lon"], r["Lat"]) for r in rows}) != len(rows) or len(rows) != 328+len(use)-len(removed):
        raise ValueError("Duplicate station or inconsistent alternative length")
    return rows


def inputs(extras, directory):
    for name in EXPERIMENTS:
        reported = directory / "reported.csv"
        fitting = directory / "fitting.csv"
        rows = alternative(extras, name)
        reported.write_bytes(csv_bytes(COLUMNS, rows))
        fitting.write_bytes(sens.fitting_bytes(reported))
        data, meta = sens.audited_data(fitting)
        if name == "principal" and meta["input_sha256"] != EDITION:
            raise ValueError("Comparison baseline changed")
        if len(data.xy) != len(rows) or data.log_sd.any() or np.any(data.lower_censored & ~data.interval):
            raise ValueError("Altered or unconverted observations")
        mode = sens.effective_mode(data.xy, VENT[1], sens.DEFAULT_CONTINUATION)
        info = dict(scenario=name, input_sha256=meta["input_sha256"], observations=len(rows), continuation=mode,
                    protocol=sens.protocol(mode), numerical_backend=sens.BACKEND)
        yield info, data, meta


def build():
    if sha256(FITTING.read_bytes()).hexdigest() != EDITION or sens.fitting_bytes(REPORTED) != FITTING.read_bytes():
        raise ValueError("Signed comparison edition changed")
    loads.run(verify=True)
    forest.run(verify=True)
    records = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    extras = candidates(records)
    output = {"candidates.csv": loads.tab(list(extras.values()))}
    summary = []
    with TemporaryDirectory() as directory:
        for info, data, meta in inputs(extras, Path(directory)):
            name = info["scenario"]
            add, omit = EXPERIMENTS[name]
            reported, fitting = [(Path(directory) / file).read_bytes() for file in ("reported.csv", "fitting.csv")]
            summary.append(dict(**info, add=" ".join(extras[k]["id"] for k in add), omit=" ".join(omit),
                                reported_sha256=sha256(reported).hexdigest(),
                                fitted_minima=int(data.reported_minimum.sum()),
                                fitted_intervals=int(data.interval.sum())))
            if name == DATA:
                output["beta-reported.csv"] = reported
                output["beta-fitting.csv"] = fitting
    output["alternatives.csv"] = loads.tab(summary)
    output["SHA256SUMS"] = "".join(f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(output.items())).encode()
    return records, extras, output


def check(verify=True):
    records, extras, output = build()
    for name, data in output.items():
        if verify:
            if (OUT / name).read_bytes() != data:
                raise ValueError(f"Changed supplementary interpretation {name}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / name).write_bytes(data)
    return records, extras


def probes(records, extras):
    project = sens.make_laea_transform(*VENT)[0]
    sites = {**extras, **{k: records[k] for k in ("AC-F24", "AR-F09", "S-TF01+02", "S-TB02-2012")}}
    points = [project.transform(*map(float, point(r))) for r in sites.values()]
    return list(sites), np.asarray(points)


def measure(data, meta, info, names, xy, folder):
    """Inspect the same candidate localities under every alternative and the signed principal."""
    mode = info["continuation"]
    with sens.using_numerics(sens.BACKEND):
        if info["scenario"] == "principal":
            post, details, earth = sens.principal(folder, meta, info["engine_sha256"])
        else:
            post, _, _, details = sens.fit(data, VENT[1], continuation=mode)
            earth = sens.integrate(post, data.xy, VENT[1])
        if (details["continuation"] != mode or post.regional.continuation.mode != mode
                or post.numerical_backend != sens.BACKEND or details["training_rows"] != data.row_ids.tolist()
                or details["covariance"] != "wrapped"):
            raise ValueError("Changed training rows, regional continuation or backend")
        checks = sens.numerical_checks(details)
        low, centre, high = earth["volumes_km3"]
        loc = np.exp(post.quantiles(xy, (.25, .5, .75))).T
        marks = {f"{name}_{label}_cm": float(value)
                 for name, values in zip(names, loc, strict=True)
                 for label, value in zip(("q25", "median", "q75"), values, strict=True)}
        return dict(**info, q25_map_km3=low, median_map_km3=centre, q75_map_km3=high,
                    regional_numerics_passed=checks["passed"], integration_passed=earth["passed"],
                    proposed=details["proposed"], refined=details["refined"], retained=details["retained"],
                    screen_retained=checks["screen_retained"], max_ep_residual=checks["max_ep_residual"],
                    min_relative_ess=checks["min_relative_ess"],
                    log_evidence_scramble_range=checks["log_evidence_scramble_range"],
                    max_relative_refinement=max(earth["relative_refinement"]), **marks)


def validate(row, info, names):
    if any(str(row[key]) != str(value) for key, value in info.items()):
        raise ValueError("Changed input, engine or scenario identity")

    def f(k):
        return float(row[k])

    regional = (f("screen_retained") >= .99998 and f("max_ep_residual") < 3e-6
                and f("min_relative_ess") >= .1 and f("log_evidence_scramble_range") < .1)
    if (str(row["regional_numerics_passed"]) != str(regional)
            or str(row["integration_passed"]) != str(f("max_relative_refinement") < .01)):
        raise ValueError("Inconsistent numerical status")
    if not 0 < f("q25_map_km3") < f("median_map_km3") < f("q75_map_km3") < np.inf:
        raise ValueError("Invalid Earth quartiles")
    for name in names:
        if not 0 < f(name+"_q25_cm") < f(name+"_median_cm") < f(name+"_q75_cm") < np.inf:
            raise ValueError(f"Invalid local quartiles at {name}")


def run(output, folder, cache, verify=False, budget=None):
    start = time.process_time()
    records, extras = check()
    names, xy = probes(records, extras)
    results = []
    saved = read_csv(output) if verify else []
    if verify and len(saved) != len(EXPERIMENTS):
        raise ValueError("Incomplete supplementary sensitivity")
    engine = saved[0]["engine_sha256"] if verify else sens.engine_sha256()
    scorer = sha256(Path(__file__).read_bytes()+Path(sens.__file__).read_bytes()).hexdigest()
    with TemporaryDirectory() as temp:
        for info, data, meta in inputs(extras, Path(temp)):
            info["engine_sha256"] = engine
            if verify:
                row = saved[len(results)]
            else:
                token = dict(**info, scorer=scorer, probes=names, points_sha256=sha256(xy.tobytes()).hexdigest())
                if info["scenario"] == "principal":
                    token["signed_receipt"] = sha256((folder / "artifacts.json").read_bytes()).hexdigest()
                row = sens.receipt(cache, token, lambda: measure(data, meta, info, names, xy, folder))
            validate(row, info, names)
            results.append(row)
            if not verify:
                output.parent.mkdir(parents=True, exist_ok=True)
                temp_path = output.with_suffix(".partial")
                temp_path.write_bytes(csv_bytes(list(results[0]), results))
                temp_path.replace(output)
                if budget is not None and time.process_time()-start >= budget:
                    break
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fields", action="store_true", help="With inputs in place, run or verify the alternative fields")
    parser.add_argument("--output", type=Path, default=OUT/"wrapped-sensitivity.csv")
    parser.add_argument("--principal", type=Path, default=ROOT/f"eruptions/{sens.SLUG}/results/wrapped-angular-covariance")
    parser.add_argument("--checkpoints", type=Path, default=ROOT/"results/andes/supplementary-checkpoints")
    parser.add_argument("--budget", type=float, help="Stop after the current scenario at this many CPU seconds")
    args = parser.parse_args()
    if args.fields:
        run(args.output, args.principal, args.checkpoints, args.verify, args.budget)
    else:
        check(args.verify)
