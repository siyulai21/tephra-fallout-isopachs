"""Compare the two Teo readings against omission under the original all-site model.

Replay all three fields, including the observation process needed for the
pre-inclusion comparison. Verify agreement with both production packets.
Only local positions and the prescribed circle are evaluated off-grid.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.special import ndtr

from benchmarks import andes_chaiten_challenge as check
from benchmarks import andes_chaiten_sensitivity as sens
from benchmarks import andes_chaiten_teo as teo
from benchmarks.andes_chaiten import GEOD, ROOT, VENT, dist
from benchmarks.european_airfall import COLUMNS, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

OUT = teo.OUT/"influence"
PLAN = "0f9a6a10bf9a99411cd99c108bf327d607c093360eb4508c35ef48adb69eadba"
LAKE_INPUT = "57e58470b2a8134a6576bfa9af31a7f23b58a560cae454035ecddc686d5d570b"
COAST_POSTERIOR = "bb92df99beedc5c2a6e05dedec0b7a7149a0df4d417e617218183bc260da858f"
CASES = ("omit", "2-cm", "3-cm")
NEARBY = {"A5c-327", "A5c-328", "S-OP4", "J-JC", "J-JD"}
ANGLES = np.arange(0, 360, 5)
LEVELS = (.025, .5, .975)


def inputs(scratch):
    """Verify continuity down to the original likelihood and coordinates for every older row."""
    teo.run()
    if teo.digest(teo.OUT/"PLAN.md") != PLAN or teo.digest(teo.FITTING) != LAKE_INPUT:
        raise ValueError("Teo survey or plan changed")
    source = read_csv(teo.REPORTED)
    if source[:-1] != read_csv(teo.coastal.REPORTED) or source[-1]["EvidenceID"] != teo.KEY:
        raise ValueError("Expected only a final lake addition")
    reported, fitting = scratch/"reported.csv", scratch/"fitting.csv"
    for name in CASES:
        rows = [r.copy() for r in source]
        if name == "omit":
            rows.pop()
        if name == "2-cm":
            rows[-1]["Thickness"] = "2"
        reported.write_bytes(csv_bytes(list(COLUMNS), rows))
        fitting.write_bytes(sens.fitting_bytes(reported))
        data, meta = sens.audited_data(fitting)
        mode = sens.effective_mode(data.xy, VENT[1])
        if mode != check.MODE or len(data.xy) != len(rows):
            raise ValueError("Changed effective mode or observation count")
        if name == "omit":
            if meta["input_sha256"] != teo.PREVIOUS[teo.coastal.FITTING]:
                raise ValueError("Changed no-lake survey")
            base = data
        else:
            if name == "3-cm" and meta["input_sha256"] != LAKE_INPUT:
                raise ValueError("Changed tabulated survey")
            old = data.row_ids != 331
            for key in ("xy", "log_value", "row_ids", "log_sd", "censored", "lower_censored",
                        "interval_log_upper", "reported_minimum"):
                np.testing.assert_array_equal(getattr(data, key)[old], getattr(base, key))
            if data.censored[~old].item() or data.log_sd[~old].item() != 0:
                raise ValueError("Expected one added point reading")
            np.testing.assert_allclose(data.log_value[~old].item(), np.log(float(name[0])), atol=1e-15)
        info = dict(scenario=name, input_sha256=meta["input_sha256"], observations=len(rows),
                    continuation=mode, protocol=sens.protocol(mode), numerical_backend=sens.BACKEND,
                    engine_sha256=check.ENGINE)
        yield info, data, meta


def geometry():
    """Initial bearings of geographic geodesics. Use equal-area coordinates only for prediction."""
    rows = read_csv(teo.REPORTED)
    lake = rows[-1]

    def pair(r):
        return float(r["Lon"]), float(r["Lat"])

    sites = []
    for row in [lake, *rows[:-1]]:
        gap = dist(pair(lake), pair(row))
        if gap > 6_000 and row["EvidenceID"] != teo.coastal.KEY:
            continue
        sites.append(dict(site=row["EvidenceID"], lon=row["Lon"], lat=row["Lat"],
                          gap_km=gap/1_000, kind=row["Kind"], cm=row["Thickness"],
                          limit_cm=row["Limit_cm"], lower_cm=row["Lower_cm"], upper_cm=row["Upper_cm"]))
    if {s["site"] for s in sites} != NEARBY|{teo.KEY, teo.coastal.KEY}:
        raise ValueError("Changed local controls")
    radius = dist(VENT, pair(lake))
    ring = [dict(bearing_deg=int(a), radius_km=radius/1_000, lon=lon, lat=lat)
            for a in ANGLES for lon, lat, _ in [GEOD.fwd(*VENT, float(a), radius)]]
    proj = sens.make_laea_transform(*VENT)[0]
    xy = np.array([proj.transform(float(s["lon"]), float(s["lat"])) for s in [*sites, *ring]])
    return sites, ring, xy


def recipe():
    scripts = [Path(module.__file__) for module in (teo, sens, check)] + [Path(__file__)]
    return dict(plan_sha256=PLAN, scorer_sha256={p.name: teo.digest(p) for p in scripts},
                degrees=ANGLES.tolist(), levels=list(LEVELS), radius_km=6, thresholds_cm=[2, 3])


def train_check(state, data, detail, mode):
    if (state.source is not None or detail["training_rows"] != data.row_ids.tolist()
            or detail["continuation"] != mode or state.regional.continuation.mode != mode
            or state.numerical_backend != sens.BACKEND or detail["covariance"] != "wrapped"):
        raise ValueError("Unexpected wrapped angular model, continuation or training sample")


def law_record(name, law):
    """Compute the CDF directly, then independently via the event log probability."""
    quantiles = np.exp(law.quantiles(LEVELS)[:, 0])
    result = dict(process=name, q025_cm=quantiles[0], median_cm=quantiles[1], q975_cm=quantiles[2])
    for level in (2, 3):
        score = (np.log(level)-law.means[:, 0])/np.sqrt(law.variances[:, 0])
        probability = float(law.weights @ ndtr(score))
        mass = np.exp(law.log_score(np.array([np.log(level)]), True, False))[0]
        np.testing.assert_allclose(mass, probability, rtol=1e-9, atol=1e-15)
        result[f"p_le_{level}cm"] = probability
    return result


def evaluate(info, data, xy, n):
    with sens.using_numerics(sens.BACKEND):
        fitted, posterior, _, detail = sens.fit(data, VENT[1], continuation=info["continuation"])
        train_check(fitted, data, detail, info["continuation"])
        earth = sens.integrate(fitted, data.xy, VENT[1])
        volumes = earth["volumes_km3"]
        checks = sens.numerical_checks(detail)
        stations = np.exp(fitted.quantiles(xy[:n], LEVELS)).T
        arc = np.exp(fitted.quantiles(xy[n:], (.5,))[0])
        tails = []
        if info["scenario"] == "omit":
            tails = [law_record("latent", fitted.regional.distribution(xy[:1])),
                     law_record("bed", posterior.distribution(xy[:1], noise=True))]
            np.testing.assert_allclose(stations[0, 1], tails[0]["median_cm"], rtol=1e-10)
        return dict(**info, q25_map_km3=volumes[0], median_map_km3=volumes[1], q75_map_km3=volumes[2],
                    regional_numerics_passed=checks["passed"], integration_passed=earth["passed"],
                    screen_retained=checks["screen_retained"], max_ep_residual=checks["max_ep_residual"],
                    min_relative_ess=checks["min_relative_ess"],
                    log_evidence_scramble_range=checks["log_evidence_scramble_range"],
                    max_relative_refinement=max(earth["relative_refinement"]),
                    stations_cm=stations.tolist(), arc_cm=arc.tolist(), lake_pre_inclusion=tails)


def signed(folder, meta, data, result, xy):
    """Compare production to a complete historical replay. Include both sampled and nearby places."""
    report = json.loads((folder/"report.json").read_bytes())
    deposits, hashes = sens.open_field(folder, meta)
    stamp = json.loads((folder/"artifacts.json").read_bytes())["identity"]
    inventory = teo.AUDIT/"archive-sites.json" if result["scenario"] == "omit" else teo.OUT/"archive-sites.json"
    if stamp["inventory_sha256"] != teo.digest(inventory):
        raise ValueError("Wrong geographical evidence")
    if result["scenario"] == "omit" and hashes["posterior.npz"] != COAST_POSTERIOR:
        raise ValueError("Wrong pre-inclusion packet")
    train_check(deposits.deposit, data, report["fit"], result["continuation"])
    earth = folder/"earth-integrals.json"
    if (report.get("numerical_backend") != sens.BACKEND or report["observation_model"] != "all-site"
            or report["artifacts_sha256"]["earth-integrals.json"] != teo.digest(earth)):
        raise ValueError("Production field identity mismatch")
    with sens.using_numerics(sens.BACKEND):
        produced = np.exp(deposits.deposit.quantiles(xy, (.5,))[0])
    local = np.r_[np.array(result["stations_cm"])[:, 1], result["arc_cm"]]
    integral = json.loads(earth.read_bytes())["volumes_km3"]
    nums = np.array([result[k+"_map_km3"] for k in ("q25", "median", "q75")])
    shape_error = float(np.max(np.abs(local/produced-1)))
    map_error = float(np.max(np.abs(nums/integral-1)))
    return dict(engine_sha256=report["engine_sha256"], inventory_sha256=teo.digest(inventory),
                input_sha256=meta["input_sha256"], posterior_sha256=hashes["posterior.npz"],
                report_sha256=hashes["report.json"], integral_sha256=teo.digest(earth),
                sites_and_circle_max_relative_error=shape_error, integral_max_relative_error=map_error,
                within_tolerance=max(shape_error, map_error) <= 1e-8)

def compare(v, origin):
    return dict(change_cm=v-origin, fractional_change=v/origin-1)


def compose(results, production, geometry_data):
    sites, ring, _ = geometry_data
    zero = results[0]
    table, places, swept = [], [], []
    for name, r in zip(CASES, results, strict=True):
        if r["scenario"] != name:
            raise ValueError("Unexpected scenario order")
        field = {k: value for k, value in r.items() if k not in ("stations_cm", "arc_cm", "lake_pre_inclusion")}
        field["median_change_km3"] = r["median_map_km3"]-zero["median_map_km3"]
        field["median_ratio"] = r["median_map_km3"]/zero["median_map_km3"]
        field["max_absolute_change_bearing_deg"] = ""
        field["max_fractional_change_bearing_deg"] = ""
        if name != "omit":
            y = np.array(r["arc_cm"])
            base = np.array(zero["arc_cm"])
            field["max_absolute_change_bearing_deg"] = int(ANGLES[np.argmax(np.abs(y-base))])
            field["max_fractional_change_bearing_deg"] = int(ANGLES[np.argmax(np.abs(y/base-1))])
        table.append(field)
        for i, site in enumerate(sites):
            q025, med, q975 = r["stations_cm"][i]
            reading = "" if i or name == "omit" else name[0]
            places.append(dict(scenario=name, **site, lake_fit_cm=reading, q025_cm=q025, median_cm=med, q975_cm=q975,
                               **compare(med, zero["stations_cm"][i][1])))
        for k, b in enumerate(ring):
            med = r["arc_cm"][k]
            swept.append(dict(scenario=name, **b, median_cm=med, **compare(med, zero["arc_cm"][k])))
    files = {k+".csv": check.csv_table(dataset) for k, dataset in (
        ("sites", places), ("angles", swept), ("fields", table), ("before", zero["lake_pre_inclusion"]))}
    receipt = dict(**recipe(), production=production, checksums={k: sha256(b).hexdigest() for k, b in files.items()})
    files["receipt.json"] = json_bytes(receipt)
    return files


def run(coastal, lake, cache, budget):
    if sens.engine_sha256() != check.ENGINE:
        raise ValueError("Use the historical engine at 5570b366")
    geo = geometry()
    xy = geo[2]
    results, production = [], {}
    begin = time.process_time()
    with TemporaryDirectory() as temp:
        cases = list(inputs(Path(temp)))
        for info, data, meta in cases:
            if budget and time.process_time()-begin >= budget:
                raise TimeoutError("CPU limit reached. Resume in the same checkpoint folder.")
            result = sens.receipt(cache, {**info, **recipe()}, lambda: evaluate(info, data, xy, len(geo[0])))
            if any(result[k] != v for k, v in info.items()):
                raise ValueError("Checkpoint mismatch")
            results.append(result)
        for index, folder in ((0, coastal), (2, lake)):
            info, data, meta = cases[index]
            production[info["scenario"]] = signed(folder, meta, data, results[index], xy)
    return compose(results, production, geo)


def verify(folder=OUT):
    """Verify exact inputs and the arithmetic of reported outputs without recomputing posteriors."""
    stamp = json.loads((folder/"receipt.json").read_bytes())
    from benchmarks.andes_chaiten_replay import matches
    expected = recipe()
    if not matches({k: stamp[k] for k in expected}, expected):
        raise ValueError("Plan or scorer revision changed")
    for k in ("sites", "angles", "fields", "before"):
        file = folder/(k+".csv")
        if teo.digest(file) != stamp["checksums"][file.name]:
            raise ValueError(f"Changed comparison {k}")
    cases = read_csv(folder/"fields.csv")
    point_rows = read_csv(folder/"sites.csv")
    circle = read_csv(folder/"angles.csv")
    before = read_csv(folder/"before.csv")
    sites, ring, _ = geometry()
    if (len(cases), len(point_rows), len(circle), len(before)) != (3, 21, 216, 2):
        raise ValueError("Incomplete comparison")
    if [r["process"] for r in before] != ["latent", "bed"]:
        raise ValueError("Check both predictive distributions")
    for r in before:
        if not (0 <= float(r["p_le_2cm"]) <= float(r["p_le_3cm"]) <= 1):
            raise ValueError("Incorrect probability order")
    np.testing.assert_allclose([float(r["median_cm"]) for r in before[:1]], [float(point_rows[0]["median_cm"])])
    with TemporaryDirectory() as temp:
        expected = [info for info, _, _ in inputs(Path(temp))]
    if set(stamp["production"]) != {"omit", "3-cm"}:
        raise ValueError("Missing production comparison")
    for row, state in zip(cases, expected, strict=True):
        if any(row[k] != str(v) for k, v in state.items()):
            raise ValueError("Survey, method or engine mismatch")
        name = row["scenario"]
        good = (float(row["screen_retained"]) >= .99998 and float(row["max_ep_residual"]) < 3e-6
                and float(row["min_relative_ess"]) >= .1 and float(row["log_evidence_scramble_range"]) < .1)
        if (str(good) != row["regional_numerics_passed"]
                or str(float(row["max_relative_refinement"]) < .01) != row["integration_passed"]):
            raise ValueError("Inconsistent numerical checks")
        ref, actual = float(cases[0]["median_map_km3"]), float(row["median_map_km3"])
        np.testing.assert_allclose([float(row["median_change_km3"]), float(row["median_ratio"])],
                                   [actual-ref, actual/ref], atol=2e-13, rtol=1e-11)
        if name != "2-cm":
            link = stamp["production"][name]
            inventory = (teo.AUDIT if name == "omit" else teo.OUT)/"archive-sites.json"
            if link["inventory_sha256"] != teo.digest(inventory) or link["input_sha256"] != state["input_sha256"]:
                raise ValueError("Production receipt and inputs disagree")
            ok = max(link["sites_and_circle_max_relative_error"], link["integral_max_relative_error"]) <= 1e-8
            if ok != link["within_tolerance"]:
                raise ValueError("Inconsistent production status")
            if name == "omit" and link["posterior_sha256"] != COAST_POSTERIOR:
                raise ValueError("Omission packet changed")
        for items, nodes in ((point_rows, sites), (circle, ring)):
            selected = [r for r in items if r["scenario"] == name]
            if len(selected) != len(nodes):
                raise ValueError("Missing sampled comparison")
            for i, (r, loc) in enumerate(zip(selected, nodes, strict=True)):
                for k, value in loc.items():
                    if type(value) is float:
                        np.testing.assert_allclose(float(r[k]), value, rtol=1e-12, atol=1e-12)
                    elif r[k] != str(value):
                        raise ValueError(f"Changed comparison position or reading {k}")
                raw = float(r["median_cm"])
                if raw <= 0 or ("q025_cm" in r and not 0 < float(r["q025_cm"]) < raw < float(r["q975_cm"])):
                    raise ValueError("Invalid median or interval")
                for k, value in compare(raw, float(items[i]["median_cm"])).items():
                    np.testing.assert_allclose(float(r[k]), value, rtol=1e-10, atol=2e-12)
            if items is circle and name != "omit":
                for key, kind in (("change_cm", "absolute"), ("fractional_change", "fractional")):
                    largest = max(selected, key=lambda item: abs(float(item[key])))
                    if row[f"max_{kind}_change_bearing_deg"] != largest["bearing_deg"]:
                        raise ValueError("Revisit bearing of maximum change")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coastal", type=Path, help="Signed omission field")
    parser.add_argument("--lake", type=Path, help="Signed 3 cm field")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=ROOT/"results/andes/lake-checkpoints")
    parser.add_argument("--budget", type=float, help="CPU seconds to start another field")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        if not args.coastal or not args.lake:
            parser.error("Supply both production fields")
        payload = run(args.coastal, args.lake, args.cache, args.budget)
        args.output.mkdir(exist_ok=True, parents=True)
        for name, data in payload.items():
            (args.output/name).write_bytes(data)
    for case in verify(args.output):
        print(case["scenario"], case["median_map_km3"], case["regional_numerics_passed"], case["integration_passed"])
