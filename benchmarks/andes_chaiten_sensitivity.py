"""Fixed alternative readings of Chaitén, with signed, resumable wrapped field integrals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from benchmarks.andes_chaiten import AUDIT, FITTING, GEOD, REPORTED, ROOT, SLUG, VENT, build, express_mm, table
from benchmarks.andes_chaiten_revision import OLD_FITTING, event, previous
from benchmarks.european_airfall import COLUMNS, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.wrapped_angular.toya_caulle_sensitivity import scenario_table
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, DEFAULT_CONTINUATION
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks
from src.empirical_isopach.visualization.deposit_field import open_field

BACKEND = "accelerated"
PROBES = ("S-cap", "P-P2a", "P-P2b", "S-OP1", "J-JC", "J-JD", "AT-RA07", "AT-F12", "A5b-278",
          "A5b-290", "GB-CH1", "GB-CH2", "W-05-06", "W-06-22", "A5a-219", "W-11-02", "M1-02-09", "AC-F29", "AR-RA06")
AXES = {"NE": "AR-F09", "SE": "AT-RA07", "ENE": "W-11-02", "ESE": "W-05-06", "SSE": "P-P2a"}
KM = np.r_[np.arange(51), np.arange(55, 1501, 5)]
LEVELS = (10, 1, .1, .01)


def scenarios(records):
    used = {k: r for k, r in records.items() if r["kind"]}
    trace = [k for k, r in used.items() if r["kind"] == "upper_limit"]
    small = [k for k, r in used.items() if float(r["value_cm"]) < .05]
    minima = [k for k, r in used.items() if r["kind"] == "lower_limit"]
    readings = {r["id"]: r for r in read_csv(AUDIT / "alfano-5-sites.csv")}
    maps = {r["id"]: r for r in read_csv(AUDIT / "figure-sites.csv")}
    columns = {r["accepted_id"]: r for r in read_csv(AUDIT / "proximal.csv") if r["accepted_id"]}
    converted = {records["M2-" + s["sample"]]["accepted_id"]: express_mm(s["remeasured_mm"])
                 for s in table("Martin-S1-S2") if s["remeasured_mm"]}

    def group(*prefix):
        return [k for k in used if k.startswith(prefix)]

    def points(changes):
        return {k: ("measurement", str(v), "") for k, v in changes.items()}

    def lower(changes):
        return {k: ("lower_limit", str(v), "") for k, v in changes.items()}

    def position(mapping, k1="longitude", k2="latitude"):
        return {k: ("position", r[k1], r[k2]) for k, r in mapping.items()}

    def cluster(*indices):
        return [f"A5b-{i}" for i in indices]

    def permute(indices):
        keys = cluster(*indices)
        return points({k: used[q]["value_cm"] for k, q in zip(keys, keys[1:] + keys[:1], strict=True)})

    def layer_set(which):
        return {k: (r[which+"_kind"], r[which+"_cm"], r[which+"_upper_cm"])
                for k, r in columns.items() if r[which+"_kind"]}

    if (len(converted), len(trace), len(minima), len(small), len(columns)) != (10, 10, 36, 90, 67):
        raise ValueError("Field interpretation set changed")
    # The 61 early subtotals have a paired full-section comparison. The 210
    # Argentine observations are identical. Their collection dates differ.
    early = layer_set("early")
    matched = [k for k in used if k not in early and not k.startswith(("W-", "M1-", "M2-"))]
    if len(early) != 61 or len(matched) != 57:
        raise ValueError("Incomplete paired early-layer geography")
    below = layer_set("below_late")
    literal = layer_set("literal")
    old = previous()
    if len(used) != len(old) or any(r["site"] != before["Site"] for r, before in zip(used.values(), old, strict=True)):
        raise ValueError("Pre-thesis observation order changed")
    prior_geo = position({k: t for k, t in zip(used, old, strict=True)}, "Lon", "Lat")
    prior_values = {k: event(t) for k, t in zip(used, old, strict=True)}
    return {
        "principal": ([], {}),
        # Reconstruct the original edition byte for byte in inputs().
        "before-thesis": ([], {}),
        "without-sub-half-mm": (small, {}),
        "matched-half-ceilings": ([], {k: ("upper_limit", "0.05", "") for k in small if k not in trace}),
        "literal-half-steps": ([], points({k: records[k]["source_value_cm"] for k in trace})),
        "without-inferred-traces": (trace, {}),
        "without-later-exposures": (group("S-", "P-", "J-"), {}),
        "principal-polar": ([], {}),  # Same data, force the non-local continuation for comparison.
        "matched-all-layers": (matched, {}),
        "matched-early-layers": (matched, early),
        "without-late-caps": ([k for k in columns if k not in below], below),
        "literal-thesis": ([], literal),
        "without-minima": (minima, {}),
        "without-three-maxima": (["S-OP1", "S-OP4", "P-P2a"], {}),
        "prior-positions": ([], prior_geo),
        "prior-values": ([], prior_values),
        "without-futaleufu-panel": (group("A5b-"), {}),
        "without-unmatched-diamonds": (group("A5a-"), {}),
        "shovel-both-printed": ([], lower({"GB-CH1": 1, "GB-CH2": 1})),
        "resurvey-in-january": ([], points(converted)),
        "without-buried-ash": (group("J-"), {}),
        "unmarked-divide-and-pedestal": ([], lower({"P-P2b": 100, "P-P2c": 9.3})),
        "without-rim-cap": (["S-cap"], {}),
        "without-outermost-east": (["W-11-02"], {}),
        "figure-totals": ([], points({k: r["total_label_cm"] for k, r in columns.items() if r["total_label_cm"]})),
        "terrain-registrations": ([], position({k: readings[k] for k in group("A5b-", "A5c-")
                                               if not readings[k]["linked_station"]}, "terrain_lon", "terrain_lat")),
        "without-crowded-southern-marks": (cluster(277, 278, 279, 280, 285, 286), {}),
        "southern-neighbour-swap": ([], permute([278, 279])),
        "southern-low-label-swap": ([], permute([285, 277])),
        "without-map-only-north": (["A5c-350", "A5c-354"], {}),
        "without-F29": (["AC-F29"], {}),
        "F29-beta-only": ([], lower({"AC-F29": ".1"})),
        "all-scaled-sections": ([], points({k: f"{float(r['log_cm']):.1f}" for k, r in columns.items() if r["log_cm"]})),
        "full-gravel": ([], points({"S-TB01-2010": 22.1})),
        "without-downburst": (["S-TB01-2010"], {}),
        "pair-mean": ([], points({"S-TF01+02": 7.2})),
        "without-close-pairs": (["M1-07-02", "M2-A-09", "W-05-07"], {}),
        "buried-ash-lower-endpoints": ([], lower({"J-JC": 5, "J-JD": 7})),
        "without-martin-additions": (group("M1-", "M2-"), {}),
        "without-rayas-gravel": (["S-OP1"], {}),
        "without-east-fork": (["P-P2a"], {}),
        "without-upper-chaiten": (["S-OP4"], {}),
        "shovel-first-only": ([], lower({"GB-CH1": 1})),
        "shovel-second-only": ([], lower({"GB-CH2": 1})),
        "divide-only": ([], lower({"P-P2b": 100})),
        "western-swanson-map": ([], position({"S-cap": maps["S1-02"], "S-TB02-2012": maps["S1-03"]})),
        "literal-RA06": ([], {"AR-RA06": literal["AR-RA06"]}),
        "without-RA06": (["AR-RA06"], {}),
        "literal-alpha": ([], {k: v for k, v in literal.items() if k.startswith("AR-") and k != "AR-RA06"}),
        "without-southern-minima": ([k for k in minima if records[k]["site"].startswith(("RA", "RM"))], {}),
        "without-map-additions": ([k for k in used if k.startswith(("A5a-", "A5b-", "A5c-"))], {}),
    }


def locations(records):
    project = make_laea_transform(*VENT)[0]

    def xy(identifier):
        r = records[identifier]
        return float(r["longitude"]), float(r["latitude"])

    points = [project.transform(*xy(k)) for k in PROBES]
    angles = {}
    for key, station in AXES.items():
        az = GEOD.inv(*VENT, *xy(station))[0] % 360
        angles[key + "_deg"] = az
        points.extend(project.transform(*GEOD.fwd(*VENT, az, float(km) * 1000)[:2]) for km in KM)
    return np.asarray(points), angles


def diagnostic(post, points, angles):
    log_cm = np.concatenate([post.quantiles(points[i:i+96], [.5])[0] for i in range(0, len(points), 96)])
    if not np.all(np.isfinite(log_cm)):
        raise ValueError("Non-finite station or ray")
    result = {k + "_cm": float(np.exp(x)) for k, x in zip(PROBES, log_cm, strict=False)}
    result.update(angles)
    for k, ray in zip(AXES, log_cm[len(PROBES):].reshape(len(AXES), -1), strict=True):
        for level in LEVELS:
            reached = KM[ray >= np.log(level)]
            result[f"{k}_{level}cm_km"] = int(max(reached)) if len(reached) else -1
    return result


class Capture:
    """Retain the median evaluations used by integrate, without changing the quadrature."""

    def __init__(self, post):
        self.post, self.values = post, []

    def __getattr__(self, name):
        return getattr(self.post, name)

    def quantiles(self, xy, probs, **options):
        if tuple(probs) != (.25, .5, .75):
            raise ValueError("Unexpected map probabilities")
        logs = self.post.quantiles(xy, probs, **options)
        self.values.append((xy.copy(), np.exp(logs[1])))
        return logs


SECTORS = ("NE", "SE", "W", "NE30", "SE30", "W30")


def sector_integrals(records, earth):
    # Partition in vent-centred equal-area axes. These are geographic
    # partitions, and their interpretation never requires a wind direction.
    xy, cm = (np.concatenate(parts) for parts in zip(*records, strict=True))
    domain = EarthDomain.wgs84(VENT[1])
    edges = np.asarray(earth["annulus_edges_km"])
    volumes = []
    offset = 0
    for rule in earth["rules"]:
        full, inner = np.zeros(3), np.zeros(3)
        layers = earth_cells(domain, edges, rule["radial_order"], rule["bearings"], 8.0, rule["phase"])
        for high, (points, area) in zip(edges[1:], layers, strict=True):
            q = slice(offset, offset+len(points))
            if not np.array_equal(points, xy[q]):
                raise ValueError("Earth node sequence changed")
            east, north = points.T >= 0
            mass = cm[q] * area * 1e-5
            partial = np.array([mass[east & north].sum(), mass[east & ~north].sum(), mass[~east].sum()])
            full += partial
            if high <= 30:
                inner += partial
            offset += len(points)
        if not np.isclose(full.sum(), rule["volumes_km3"][1], rtol=1e-11, atol=1e-14):
            raise ValueError("Sector map integrals fail to reproduce the Earth integral")
        volumes.append(np.r_[full, inner])
    if offset != len(xy) or len(volumes) != 2:
        raise ValueError("Incomplete quadrature record")
    fields = {}
    for name, coarse, fine in zip(SECTORS, *volumes, strict=True):
        fields[name+"_km3"] = float(fine)
        fields[name+"_refinement"] = float(abs(coarse/fine-1))
    return fields


def principal(folder, meta, engine):
    view, _ = open_field(folder, meta)
    report = json.loads((folder / "report.json").read_bytes())
    integral = (folder / "earth-integrals.json").read_bytes()
    receipt = json.loads((folder / "artifacts.json").read_bytes())
    if (report["engine_sha256"] != engine or report.get("numerical_backend") != BACKEND
            or report["observation_model"] != "all-site"
            or sha256(integral).hexdigest() != report["artifacts_sha256"]["earth-integrals.json"]
            or receipt["identity"]["inventory_sha256"] != sha256((AUDIT / "archive-sites.json").read_bytes()).hexdigest()):
        raise ValueError("Principal result differs from the designated backend, code or survey")
    return view.deposit, report["fit"], json.loads(integral)


def measurements(meta, data, folder, identity, points, angles):
    mode = identity["continuation"]
    with using_numerics(BACKEND):
        if identity["scenario"] == "principal":
            post, details, signed = principal(folder, meta, identity["engine_sha256"])
        else:
            post, _, _, details = fit(data, VENT[1], continuation=mode)
            signed = None
        capture = Capture(post)
        earth = integrate(capture, data.xy, VENT[1])
        sectors = sector_integrals(capture.values, earth)
        if signed is not None:
            if not np.allclose(signed["volumes_km3"], earth["volumes_km3"], rtol=1e-8, atol=0):
                raise ValueError("Principal replay differs from signed integrals")
            earth = signed
        if (details["continuation"] != mode or post.regional.continuation.mode != mode
                or post.numerical_backend != BACKEND or details["training_rows"] != data.row_ids.tolist()
                or details["covariance"] != "wrapped"):
            raise ValueError("Changed training rows, regional continuation or backend")
        checks = numerical_checks(details)
        low, centre, high = earth["volumes_km3"]
        return dict(**identity, q25_map_km3=low, median_map_km3=centre, q75_map_km3=high,
                    regional_numerics_passed=checks["passed"], integration_passed=earth["passed"],
                    proposed=details["proposed"], refined=details["refined"], retained=details["retained"],
                    screen_retained=checks["screen_retained"], max_ep_residual=checks["max_ep_residual"],
                    min_relative_ess=checks["min_relative_ess"],
                    log_evidence_scramble_range=checks["log_evidence_scramble_range"],
                    max_relative_refinement=max(earth["relative_refinement"]), **sectors, **diagnostic(post, points, angles))


def validate(row, identity, angles):
    if any(str(row[key]) != str(value) for key, value in identity.items()):
        raise ValueError("Alternative input, engine or scenario identity changed")
    def f(k):
        return float(row[k])
    regional_pass = (f("screen_retained") >= .99998 and f("max_ep_residual") < 3e-6
                     and f("min_relative_ess") >= .1 and f("log_evidence_scramble_range") < .1)
    if (str(row["regional_numerics_passed"]) != str(regional_pass)
            or str(row["integration_passed"]) != str(f("max_relative_refinement") < .01)):
        raise ValueError("Inconsistent numerical status")
    if not (0 < f("q25_map_km3") < f("median_map_km3") < f("q75_map_km3") < np.inf
            and all(0 < f(k + "_cm") < np.inf for k in PROBES)
            and all(f(k) == v for k, v in angles.items())):
        raise ValueError("Invalid volumes, sentinels or directions")
    if (not np.isclose(sum(f(k+"_km3") for k in SECTORS[:3]), f("median_map_km3"), rtol=1e-8, atol=0)
            or not all(0 < f(k+"30_km3") < f(k+"_km3") for k in SECTORS[:3])
            or not all(0 <= f(k+"_refinement") < np.inf for k in SECTORS)):
        raise ValueError("Invalid sector partition")
    for k in AXES:
        radii = [f(f"{k}_{level}cm_km") for level in LEVELS]
        if radii != sorted(radii) or not all(x == -1 or x in KM for x in radii):
            raise ValueError("Invalid ray reach")


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def receipt(cache, token, compute):
    """Only consume completed rows with matching inputs, scorer, numerics and body checksum."""
    path = cache / (digest(token) + ".json")
    if path.exists():
        packet = json.loads(path.read_bytes())
        if packet["identity"] != token or packet["sha256"] != digest(packet["result"]):
            raise ValueError(f"Altered sensitivity checkpoint {path.name}")
        return packet["result"]
    start, cpu = time.monotonic(), time.process_time()
    result = compute()
    print(result["scenario"], "wall_s", round(time.monotonic()-start, 2),
          "cpu_s", round(time.process_time()-cpu, 2), result["median_map_km3"],
          result["regional_numerics_passed"], result["integration_passed"], flush=True)
    message = dict(identity=token, result=result, sha256=digest(result))
    cache.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(message, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    return result


def inputs(records, scratch):
    reported, fitting = scratch / "reported.csv", scratch / "fitting.csv"
    for name, (omit, changes) in scenarios(records).items():
        rows = previous() if name == "before-thesis" else scenario_table(read_csv(REPORTED), records, omit, changes)
        reported.write_bytes(csv_bytes(COLUMNS, rows))
        candidate = fitting_bytes(reported)
        if name == "principal" and candidate != FITTING.read_bytes():
            raise ValueError("Reference table is not the registered edition")
        if name == "before-thesis" and sha256(candidate).hexdigest() != OLD_FITTING:
            raise ValueError("Changed legacy fixture")
        fitting.write_bytes(candidate)
        data, meta = audited_data(fitting)
        request = CROSSWIND_POLAR if name == "principal-polar" else DEFAULT_CONTINUATION
        mode = effective_mode(data.xy, VENT[1], request)
        if len(data.xy) != len(rows) or data.log_sd.any() or np.any(data.lower_censored & ~data.interval):
            raise ValueError("Altered or unconverted observations")
        yield dict(scenario=name, input_sha256=meta["input_sha256"], observations=len(rows),
                   continuation=mode, protocol=protocol(mode), numerical_backend=BACKEND), data, meta


def run(output, folder, cache, *, skip_principal=False, verify=False, count=None, budget=None):
    for path, content in build().items():
        if path.read_bytes() != content:
            raise ValueError(f"Rebuild Chaitén before testing field interpretations: {path}")
    records = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    points, angles = locations(records)
    results = []
    saved = read_csv(output) if verify else []
    engine = engine_sha256()
    scorer = sha256(Path(__file__).read_bytes()).hexdigest()
    start = time.process_time()
    with TemporaryDirectory() as temp:
        for identity, data, meta in inputs(records, Path(temp)):
            if skip_principal and identity["scenario"] == "principal":
                continue
            if verify:
                # Historical check. Pin original engine across rows, but allow
                # subsequent releases to replay evidence without fitting.
                identity["engine_sha256"] = saved[0]["engine_sha256"]
                row = saved[len(results)]
            else:
                identity["engine_sha256"] = engine
                token = dict(**identity, scorer=scorer, points_sha256=sha256(points.tobytes()).hexdigest())
                compute = lambda: measurements(meta, data, folder, identity, points, angles)
                if identity["scenario"] == "principal":
                    token["signed_receipt"] = sha256((folder / "artifacts.json").read_bytes()).hexdigest()
                row = receipt(cache, token, compute)
            validate(row, identity, angles)
            results.append(row)
            if not verify:
                output.parent.mkdir(parents=True, exist_ok=True)
                pending = output.with_suffix(".partial")
                pending.write_bytes(csv_bytes(list(results[0]), results))
                pending.replace(output)
            if (count and len(results) >= count) or (budget and time.process_time()-start >= budget):
                break
    if verify and len(saved) != len(results):
        raise ValueError("Unexpected scenario inventory")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT / "wrapped-sensitivity.csv")
    parser.add_argument("--principal", type=Path, default=ROOT / f"eruptions/{SLUG}/results/wrapped-angular-covariance")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "results/andes/chaiten-checkpoints")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--skip-principal", action="store_true")
    parser.add_argument("--count", type=int)
    parser.add_argument("--budget", type=float, help="Stop after the current scenario at this many CPU seconds")
    args = parser.parse_args()
    run(args.output, args.principal, args.checkpoints, verify=args.verify,
        skip_principal=args.skip_principal, count=args.count, budget=args.budget)
