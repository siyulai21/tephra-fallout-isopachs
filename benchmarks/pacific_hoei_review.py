"""Reduce and verify the fixed 1707 matched prediction and complete-survey fits."""
import argparse
from collections import defaultdict
from csv import DictReader
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import exp, fsum, isclose, isfinite, log
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import csv_bytes, json_bytes, read_csv
from benchmarks.pacific_fuji_compare import integral_gaps, posterior_gaps
from benchmarks.pacific_hoei_folds import PANELS
from benchmarks.pacific_hoei_study import (
    BINS, ENGINE, KM, LEVELS, OUT, PLAN, REFERENCE, REFERENCE_TASKS, VERSION, WORK, complete,
    digest, identity, plan, probe_layout, require,
)
from benchmarks.wrapped_angular.backend_compare import CDF_TOL, LOG_TOL, VOL_TOL, gap


VALUE = ("q25", "median", "q75")
REACH = {"1cm": LEVELS.index(1.)}


def read(folder, name):
    return json.loads((folder/(name+".json")).read_bytes())


def means(values):
    values = list(values)
    return fsum(values)/len(values)


def quartiles(x):
    a, b, c = x
    require(a <= b <= c and np.isfinite(x).all(), "Invalid pointwise quartiles")
    return dict(zip(VALUE, map(float, x), strict=True))


def packed(rows, *, compress=False):
    data = csv_bytes(list(rows[0]), rows)
    if not compress:
        return data
    target = BytesIO()
    with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as stream:
        stream.write(data)
    return target.getvalue()


def verified_units(work, variants, folds):
    paths, remaining = {}, []
    for backend, tasks in (("accelerated", [*variants, *folds]), (REFERENCE, REFERENCE_TASKS)):
        for case in tasks:
            key = identity(case, backend, variants, folds)
            folder = work/"runs"/backend/case
            if complete(folder, key):
                paths[(backend, case)] = folder
            else:
                remaining.append(f"{backend}/{case}")
    return paths, remaining


def reference(full):
    """The control thresholds are fixed in the protocol."""
    checks = {}
    for name in REFERENCE_TASKS:
        if (REFERENCE, name) not in full or ("accelerated", name) not in full:
            continue
        folders = [full[(k, name)] for k in (REFERENCE, "accelerated")]
        if name.startswith("geographic-"):
            a, b = [read(p, "prediction") for p in folders]
            require(a["protocol"] == b["protocol"] and a["scores"].keys() == b["scores"].keys(),
                    "Forecast identities")
            differences = {}
            for k in ("log_score", "cdf", "bed_median_cm", "primary_median_cm"):
                arrays = [[u["scores"][i][k] for i in sorted(u["scores"])] for u in (a, b)]
                differences[k] = gap(*arrays, log=k.endswith("_cm"))
            passed = all(v <= (CDF_TOL if k == "cdf" else LOG_TOL) for k, v in differences.items())
            checks[name] = dict(passed=passed, predictive_differences=differences)
            continue
        components = posterior_gaps(*folders)
        a, b = [read(p, "probes")["sites_log_cm"] for p in folders]
        require(a.keys() == b.keys(), "Probe sites")
        site_delta = gap([a[i] for i in sorted(a)], [b[i] for i in sorted(a)])
        passed = max(site_delta, *components.values()) <= LOG_TOL
        checks[name] = dict(posterior=components, max_log_quartile_difference=site_delta)
        if name == "core":
            values = integral_gaps(*(read(p, "integral")["integral"] for p in folders))
            passed = passed and max(values[k] for k in ("relative_maps", "relative_bank", "relative_final")) <= VOL_TOL
            checks[name]["integral"] = values
        checks[name]["passed"] = bool(passed)
    return dict(log_tolerance=LOG_TOL, cdf_tolerance=CDF_TOL, relative_volume_tolerance=VOL_TOL,
                passed=len(checks) == len(REFERENCE_TASKS) and all(v["passed"] for v in checks.values()),
                comparisons=checks)


def allocations(case, doc):
    info, integral = doc["support"], doc["integral"]
    require(tuple(info["bins"]) == BINS, "Classification")
    shares = np.asarray(info["shares"])
    volumes = np.asarray(info["volumes_km3"])
    require(shares.shape == volumes.shape == (2, len(BINS), 3), "Allocation array shape")
    require(np.all(shares >= 0) and np.allclose(shares.sum(axis=1), 1., rtol=1.e-10, atol=1.e-10),
            "Allocation fractions")
    changes = abs(shares[-1]-shares[0])
    require(float(changes.max()) == info["max_allocation_change"] and
            bool((changes > .05).any()) is info["unstable"], "Refinement flag")
    rows = []
    for rule, r, v, f in zip(("coarse", "fine"), integral["rules"], volumes, shares, strict=True):
        require(np.allclose(v.sum(axis=0), r["volumes_km3"], rtol=1.e-10, atol=1.e-10) and
                np.allclose(v, f*np.array(r["volumes_km3"]), rtol=1.e-10, atol=1.e-10),
                "Partition volumes differ")
        for name, volume, fraction in zip(BINS, v, f, strict=True):
            values = {k+"_share": float(x) for k, x in zip(VALUE, fraction, strict=True)}
            rows.append(dict(scenario=case, rule=rule, bin=name, **quartiles(volume), **values))
        edges = integral["annulus_edges_km"]
        for a, b, volume in zip(edges[:-1], edges[1:], r["annulus_quartile_volumes_km3"], strict=True):
            values = {k+"_share": float(x) for k, x in zip(VALUE, np.array(volume)/r["volumes_km3"], strict=True)}
            rows.append(dict(scenario=case, rule=rule, bin=f"{a:.8f}..{b:.8f}", **quartiles(volume), **values))
    return rows


def measurements(name, trial, layout):
    stations, rays, _, _ = layout
    require(stations.keys() == trial["sites_log_cm"].keys() and rays.keys() == trial["last_reach_km"].keys(),
            "Missing site or line")
    rows = []
    for k, (lon, lat) in stations.items():
        values = quartiles(np.exp(trial["sites_log_cm"][k]))
        rows.append(dict(scenario=name, quantity="thickness_cm", point=k, longitude=lon, latitude=lat,
                         bearing_deg="", level_cm="", **values))
    for k, ((lon, lat), bearing) in rays.items():
        reach = trial["last_reach_km"][k]
        require(np.all(np.diff(reach, axis=0) <= 0.) and np.isin(reach, np.r_[-1, KM]).all(), "Reach grid")
        for level, row in zip(LEVELS, reach, strict=True):
            rows.append(dict(scenario=name, quantity="last_reach_km", point=k, longitude=lon, latitude=lat,
                             bearing_deg=bearing, level_cm=level, **quartiles(row)))
    return rows


def contrast(case, base, summary, probes, fixed_keys):
    a, b = [summary[k] for k in (case, base)]
    movement = a["median_map_km3"]/b["median_map_km3"]-1.
    first, second = [probes[k] for k in (case, base)]
    logs = {k: first["sites_log_cm"][k][1]-second["sites_log_cm"][k][1] for k in sorted(fixed_keys)}
    chief = max(logs, key=lambda k: abs(logs[k]))
    rays = first["last_reach_km"]
    changes, lost, gained = {}, [], []
    for label in rays:
        x, y = [t["last_reach_km"][label][REACH["1cm"]][1] for t in (first, second)]
        if x < 0 <= y:
            lost.append(label)
        elif y < 0 <= x:
            gained.append(label)
        elif min(x, y) >= 0:
            changes[label] = x-y
    far = max(changes, key=lambda k: abs(changes[k])) if changes else None
    twofold = sorted(k for k, r in logs.items() if abs(r) >= log(2.))
    changed = sorted(k for k, r in changes.items() if abs(r) >= 5.)
    numerical = all(q["regional_numerics_passed"] and q["integration_passed"] for q in (a, b))
    return dict(scenario=case, comparator=base, pair_numerics=numerical, relative_median_change=movement,
                integral_flag=abs(movement) >= .2, most_changed=chief, site_ratio=exp(logs[chief]),
                doubling_or_halving=len(twofold), changed_sites=" ".join(twofold),
                most_changed_ray=far or "", reach_change_km=changes[far] if far else "",
                reach_flag=bool(changed or lost or gained), at_least_five_km=" ".join(changed),
                vanished=" ".join(lost), appeared=" ".join(gained))


def fields(designs, available):
    data = {}
    probes, summary = {}, {}
    nodes, regions = [], []
    layout = probe_layout(designs)
    for name, design in designs.items():
        folder = available.get(("accelerated", name))
        if not folder:
            continue
        doc = read(folder, "integral")
        p = read(folder, "probes")
        require(p["fit_sha256"] == doc["fit_sha256"] == digest(folder/"fit.json"), "Stale field products")
        result = doc["summary"]
        require(result["scenario"] == name and result["input_sha256"] == design["fitting_sha256"] and
                result["observations"] == design["n"] and result["continuation"] == design["mode"], "Survey mismatch")
        refs = doc["support"]
        shares = np.asarray(refs["shares"])[-1, :, 1]
        summary[name] = dict(**result, family=design["family"],
                             **{k+"_share": float(x) for k, x in zip(BINS, shares, strict=True)},
                             maximum_share_shift=refs["max_allocation_change"], unstable=refs["unstable"])
        probes[name] = p
        nodes.extend(measurements(name, p, layout))
        regions.extend(allocations(name, doc))
    if not summary:
        return data
    data["surveys.csv"] = packed(list(summary.values()))
    data["probes.csv.gz"] = packed(nodes, compress=True)
    data["allocations.csv"] = packed(regions)
    effects = []
    for name in summary:
        others = ("candidate", "core", "release") if name in ("candidate", "core") else ("candidate", "core")
        for base in others:
            if base != name and base in summary:
                effects.append(contrast(name, base, summary, probes, layout[-1]))
    if effects:
        data["effects.csv"] = packed(effects)
    return data


def pairs(rows):
    table = {(r["design"], r["panel"], r["target"]): r for r in rows}
    require(len(rows) == len(table), "Repeated forecast")
    paired = []
    for r in rows:
        for against in (("release", "core") if r["panel"] == "candidate" else ("release",)):
            b = table.get((r["design"], against, r["target"]))
            if b is None:
                continue
            require(r["observed_cm"] == b["observed_cm"] and r["group"] == b["group"] and
                    r["direct_split"] == b["direct_split"] and r["broad"] == b["broad"],
                    "Different test observation")
            x, y = r["log_score"], b["log_score"]
            paired.append(dict(**r, comparator=against, pair_passed=r["passed"] and b["passed"],
                               nll=-x, nll_change=y-x, error_change=r["absolute_log_error"]-b["absolute_log_error"]))
    return paired


def indices(record):
    tag = record["design"]
    if tag.startswith("geographic-"):
        yield tag, "site", record["target"]
        yield "geographic", "site", record["target"]
        yield "geographic", "group", record["group"]
        if record["direct_split"] == "True":
            yield "geographic-split", "site", record["target"]
            yield "geographic-split", "group", record["group"]
    elif tag == "gsj":
        yield tag, "site", record["target"]
        yield tag+("-broad" if record["broad"] == "True" else "-clear"), "site", record["target"]
    elif tag == "distal":
        yield tag, "site", record["target"]
    else:
        raise ValueError("Unknown design")


def aggregate(paired):
    by = defaultdict(lambda: defaultdict(list))
    for row in paired:
        for group, weight, unit in indices(row):
            by[(row["panel"], row["comparator"], group, weight)][unit].append(row)
    results = []
    for (panel, comparator, name, weight), members in by.items():
        n = sum(len(u) for u in members.values())
        def average(key):
            return means(means(v[key] for v in u) for u in members.values())
        keys = ("nll", "nll_change", "absolute_log_error", "error_change", "cdf", "inside50", "inside95")
        stats = {k: average(k) for k in keys}
        ok = all(v["pair_passed"] for cluster in members.values() for v in cluster)
        better = sum(means(v["nll_change"] for v in u) < 0. for u in members.values())
        equal = sum(means(v["nll_change"] for v in u) == 0. for u in members.values())
        results.append(dict(panel=panel, comparator=comparator, test=name, weight=weight,
                            passed=ok, targets=n, units=len(members), **stats,
                            lower_loss=better, tied=equal, higher_loss=len(members)-better-equal))
    return results


def forecasts(folds, available):
    rows, details = [], []
    fixed = read_csv(OUT/"targets.csv")
    for name, spec in folds.items():
        path = available.get(("accelerated", name))
        if not path:
            continue
        prediction = read(path, "prediction")
        checks = prediction["checks"]
        results = prediction["scores"]
        require(sorted(results) == spec["test"].split(), "Different target panel")
        for k in fixed:
            if k["design"] == spec["design"] and k["panel"] == spec["panel"]:
                rows.append(dict(**k, passed=checks["passed"], **results[k["target"]]))
        details.append(dict(design=spec["design"], panel=spec["panel"], n_train=spec["n_train"],
                            n_test=spec["n_test"], training_sha256=spec["training_sha256"],
                            test_sha256=spec["test_sha256"], continuation=prediction["continuation"],
                            protocol=prediction["protocol"], **checks))
    if not rows:
        return {}
    data = {"fits.csv": packed(details), "predictions.csv": packed(rows)}
    combinations = pairs(rows)
    if combinations:
        statistics = aggregate(combinations)
        data["paired.csv"] = packed(combinations)
        data["scores.csv"] = packed(statistics)
        if len(folds) == len(details):
            require(len(rows) == 495 and len(combinations) == 568 and
                    sum(r["weight"] == "group" and r["test"] == "geographic" and r["targets"] == 63 and
                        r["units"] == 59 for r in statistics) == len(PANELS)+1, "Incomplete matched panels")
    return data


def products(work, partial=False):
    designs, folds = plan()
    units, missing = verified_units(work, designs, folds)
    require(not missing or partial, f"{len(missing)} incomplete fits. Use --partial for review in scratch.")
    output = fields(designs, units)
    output.update(forecasts(folds, units))
    output["numerics.json"] = json_bytes(reference(units))
    output["receipt.json"] = json_bytes(dict(
        engine_sha256=ENGINE, version=VERSION, plan=PLAN,
        completed=len(units), missing=missing, products={k: sha256(v).hexdigest() for k, v in output.items()}))
    return output


def rows_of(name, payload):
    if name.endswith(".gz"):
        payload = gzip.decompress(payload)
    return list(DictReader(StringIO(payload.decode())))


def compare_numbers(a, b, label):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), "Changed fields in "+label)
        for k in a:
            compare_numbers(a[k], b[k], label+"."+k)
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "Changed observations in "+label)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare_numbers(x, y, label+"."+str(i))
    elif a != b:
        require(not isinstance(a, bool) and not isinstance(b, bool), "Changed flag in "+label)
        try:
            x, y = float(a), float(b)
        except (ValueError, TypeError) as err:
            raise ValueError("Changed record in "+label) from err
        require(isfinite(x) and isfinite(y) and isclose(x, y, rel_tol=1e-8, abs_tol=1e-9),
                f"Changed numeric result in {label} ({a} vs {b})")


def verify(folder, computed):
    expected = read(folder, "receipt")
    generated = json.loads(computed["receipt.json"])
    stored = expected.pop("products")
    require(generated.pop("products").keys() == stored.keys() and expected == generated,
            "Changed run manifest")
    for name, checksum in stored.items():
        reference = (folder/name).read_bytes()
        require(sha256(reference).hexdigest() == checksum, "Changed archived result "+name)
        raw = computed[name]
        decode = json.loads if name.endswith(".json") else lambda p: rows_of(name, p)
        compare_numbers(decode(reference), decode(raw), name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--partial", action="store_true", help="Summarize available units in scratch")
    parser.add_argument("--verify", action="store_true", help="Replay against an existing result directory")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dest = args.out or args.work/"summary"
    if args.partial:
        require(args.out is None, "Use the default scratch folder for interim summaries")
    results = products(args.work, args.partial)
    if args.verify:
        verify(dest, results)
    else:
        dest.mkdir(exist_ok=True, parents=True)
        for name, data in results.items():
            (dest/name).write_bytes(data)
    status = json.loads(results["receipt.json"])
    print(status["completed"], "completed,", len(status["missing"]), "remaining")
    print("Numerical replay passed", json.loads(results["numerics.json"])["passed"])


if __name__ == "__main__":
    main()
