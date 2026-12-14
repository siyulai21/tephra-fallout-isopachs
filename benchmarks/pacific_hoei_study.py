"""Checkpointed full and matched holdout fits of Fuji's opening white pumice fall.

See data/audits/fuji-hoei-revision/opening-study/PROTOCOL.md before running.
The unsigned checkpoints are deliberately kept outside the signed release.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import ConvexHull

from benchmarks.european_airfall import read_csv
from benchmarks.pacific_fuji_sensitivity import (
    KM, checkpoint_field, effective, make_laea_transform, numerical_checks, protocol, summarize,
)
from benchmarks.pacific_hoei_miyaji import require
from benchmarks.pacific_hoei_variants import GEOD, OUT, WORK, digest, evidence, inputs
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.numerics import REFERENCE, current_backend, using_numerics
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import PROBABILITIES, RULES, integrate
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256


ENGINE = "e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916"
VERSION = "hoei-matched-1"
PLAN = {
    "PROTOCOL.md": "25c592de1f24e55063f07e20a215e0568282833ac44b05d8a58fb27eb31ec0ce",
    "alternatives.json": "c8ae5cbe3e8375850960d74614c49fa1aa71e7b43b5a8707fc747c0df80aef0a",
    "support.csv": "d156454b713a557ab606bb3d661b9f811d1f6f116a3cbcf4956e6d39f024821c",
    "folds.csv": "d039788dc10840758e26e87f37857e9f1c469eaf506afe8073072ef2baf1c89d",
    "targets.csv": "6741ddca3149075d4c2410e4461dabf651db874d1f5d7319ad0ef054048f1ee9",
}
BEARINGS = (0, 35, 45, 60, 70, 80, 90, 100, 110, 120, 130, 150, 180, 270)
ICHIHARA = 81.71067889956304
LEVELS = (.2, .5, 1., 4., 16., 32.)
BINS = ("in_hull", "inside_minimum", "beyond_maximum", "largest_gap", "other_exterior")
REFERENCE_TASKS = ("core", "origin-crater-ii", "ceiling-mixed", "geographic-0-core")


def encode(obj):
    return (json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))+"\n").encode()


def atomic_json(path, obj):
    payload = encode(obj)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
    Path(stream.name).replace(path)


def plan():
    for path, expected in PLAN.items():
        require(digest(OUT/path) == expected, f"Changed prefit decision {path}")
    designs = json.loads((OUT/"alternatives.json").read_bytes())
    folds = {r["design"]+"-"+r["panel"]: r for r in read_csv(OUT/"folds.csv")}
    require(len(designs) == 129 and len(folds) == 40 and not set(designs) & set(folds), "Plan cardinality")
    return designs, folds


def inputs_for(work, name, designs, folds):
    if name in designs:
        p = work/"inputs"/(name+".csv")
        data, meta = read_observations(p)
        src = designs[name]
        require(len(data.xy) == src["n"] and effective(data, meta) == src["mode"], "Survey protocol")
        require(meta["input_sha256"] == src["fitting_sha256"], f"Changed input {name}")
        return data, meta, None, None
    require(name in folds, "Undeclared case")
    tr, te = [work/"folds"/f"{name}-{part}.csv" for part in ("train", "test")]
    data, meta = read_observations(tr)
    held, test = read_observations(te)
    src = folds[name]
    require(meta["input_sha256"] == src["training_sha256"] and
            test["input_sha256"] == src["test_sha256"], f"Changed holdout {name}")
    require(not (held.censored.any() or data.censored.any()) and meta["vent_lonlat"] == test["vent_lonlat"],
            "Inconsistent test or vent")
    ids = {i: r["EvidenceID"] for i, r in enumerate(read_csv(te), 2)}
    require(sorted(ids.values()) == src["test"].split(), "Target membership")
    return data, meta, held, ids


def probe_layout(designs):
    ledger, _ = inputs()
    active = {k for k, r in ledger.items() if r["kind"]}
    added = {k for v in designs.values() for k in v["add"]}
    rows = evidence(ledger)
    stations = {k: (float(r["Lon"]), float(r["Lat"])) for k, r in rows.items() if k in active | added}
    require(len(active) == 98 and set(stations) == active | added, "Probe identities")
    rays = {"open-"+str(b): (designs["candidate"]["vent_lonlat"], b) for b in BEARINGS}
    rays["release-ichihara"] = (designs["release"]["vent_lonlat"], ICHIHARA)
    points = list(stations.values())
    for origin, bearing in rays.values():
        x, y, _ = GEOD.fwd(np.full_like(KM, origin[0]), np.full_like(KM, origin[1]),
                           np.full_like(KM, bearing), KM*1000.)
        points.extend(zip(x, y, strict=True))
    return stations, rays, np.array(points), active


def queries(post, vent, layout, include_rays):
    stations, rays, points, _ = layout
    ll = points if include_rays else points[:len(stations)]
    xy = np.column_stack(make_laea_transform(*vent)[0].transform(*ll.T))
    q = np.concatenate([post.quantiles(xy[i:i+96], PROBABILITIES)
                        for i in range(0, len(xy), 96)], axis=1)
    require(q.shape == (3, len(ll)) and np.isfinite(q).all() and np.all(np.diff(q, axis=0) > 0),
            "Unexpected map log quantiles")
    sites = {k: values.tolist() for k, values in zip(stations, q[:, :len(stations)].T, strict=True)}
    results = {}
    if include_rays:
        series = q[:, len(stations):].reshape(3, len(rays), -1).transpose(1, 0, 2)
        for label, scores in zip(rays, series, strict=True):
            results[label] = []
            for level in LEVELS:
                at = scores >= np.log(level)
                results[label].append([float(KM[v][-1]) if np.any(v) else -1. for v in at])
            h = np.asarray(results[label])
            require(np.all(np.diff(h, axis=0) <= 0) and np.all(np.diff(h, axis=1) >= 0), "Reach ordering")
    return dict(sites_log_cm=sites, last_reach_km=results)


class Support:
    """Finite observation hull, radial limits and largest unsampled projected bearing gap."""

    def __init__(self, xy):
        self.hull = ConvexHull(xy).equations
        radius = np.linalg.norm(xy, axis=1)
        self.near, self.far = map(float, (radius.min(), radius.max()))
        az = np.sort(self.azimuth(xy))
        delta = np.diff(az, append=az[0]+360)
        i = int(np.argmax(delta))
        self.start, self.width = float(az[i]), float(delta[i])

    @staticmethod
    def azimuth(xy):
        return np.degrees(np.arctan2(xy[:, 0], xy[:, 1])) % 360

    def index(self, points):
        inside = np.all(points @ self.hull[:, :2].T + self.hull[:, 2] <= 1.e-10, axis=1)
        radius = np.linalg.norm(points, axis=1)
        bearing = (self.azimuth(points)-self.start) % 360
        conditions = [inside, radius < self.near, radius > self.far, (bearing > 0.) & (bearing < self.width)]
        return np.select(conditions, np.arange(4), default=4)

    def describe(self):
        return dict(minimum_km=self.near, maximum_km=self.far,
                    gap_start_deg=self.start, gap_width_deg=self.width)


class Captured:
    """Keep the actual pointwise log quartiles used by the integration call."""

    def __init__(self, deposit):
        self.deposit = deposit
        self.points, self.logs = [], []

    def __getattr__(self, name):
        return getattr(self.deposit, name)

    def quantiles(self, xy, probabilities, **kwargs):
        require(tuple(probabilities) == tuple(PROBABILITIES), "Unexpected Earth probes")
        q = self.deposit.quantiles(xy, probabilities, **kwargs)
        require(np.isfinite(q).all() and np.all(np.diff(q, axis=0) >= 0), "Earth log quartiles")
        self.points.append(xy.copy())
        self.logs.append(q.copy())
        return q

    def partition(self, report, latitude, geometry):
        xy = np.concatenate(self.points, axis=0)
        log = np.concatenate(self.logs, axis=1)
        areas, shares, first = [], [], 0
        domain = EarthDomain.wgs84(latitude)
        for (order, angular, phase), test in zip(RULES, report["rules"], strict=True):
            volume = np.zeros((len(BINS), 3))
            for points, area in earth_cells(domain, report["annulus_edges_km"], order, angular, 8., phase):
                s = slice(first, first+len(points))
                require(np.array_equal(points, xy[s]), "Earth grid mismatch")
                masses = np.exp(log[:, s]) * area * 1.e-5
                indices = geometry.index(points)
                for i in range(len(BINS)):
                    volume[i] += masses[:, indices == i].sum(axis=1)
                first = s.stop
            total = np.asarray(test["volumes_km3"])
            require(np.all(total > 0.) and np.allclose(volume.sum(axis=0), total, rtol=1.e-10, atol=1.e-10),
                    "Support mass balance")
            areas.append(volume)
            shares.append(volume/total)
        require(first == len(xy) == log.shape[1], "Extra Earth probes")
        shift = np.abs(shares[-1]-shares[0])
        return dict(**geometry.describe(), bins=BINS, volumes_km3=np.asarray(areas).tolist(),
                    shares=np.asarray(shares).tolist(), max_allocation_change=float(shift.max()),
                    unstable=bool((shift > .05).any()))


def full_integral(post, data, meta):
    capture = Captured(post)
    latitude = meta["vent_lonlat"][1]
    volume = integrate(capture, data.xy, latitude)
    geometry = Support(data.xy[~data.censored])
    return dict(integral=volume, support=capture.partition(volume, latitude, geometry))


def forecast(data, meta, held, ids):
    mode = effective(data, meta)
    _, _, pred, detail = fit(data, meta["vent_lonlat"][1], target=held)
    require(np.array_equal(pred["row_id"], held.row_ids) and
            detail.get("continuation", "original") == mode, "Fold identity or continuation")
    checks = numerical_checks(detail)
    scores = {}
    for i, row in enumerate(held.row_ids):
        measured, score, cdf = float(held.log_value[i]), float(pred["log_score"][i]), float(pred["cdf"][i])
        bed, sheet = float(pred["bed_median_cm"][i]), float(pred["primary_median_cm"][i])
        require(np.isfinite([score, cdf, bed, sheet]).all() and min(bed, sheet) > 0 and 0 <= cdf <= 1,
                "Invalid held-out predictions")
        scores[ids[int(row)]] = dict(observed_cm=float(np.exp(measured)), log_score=score, cdf=cdf,
                                    bed_median_cm=bed, primary_median_cm=sheet,
                                    absolute_log_error=float(abs(np.log(bed)-measured)),
                                    inside50=.25 <= cdf <= .75, inside95=.025 <= cdf <= .975)
    return dict(continuation=mode, protocol=protocol(mode), fit=detail, checks=checks, scores=scores)


def identity(name, backend, designs, folds):
    if name in designs:
        inputs = dict(training_sha256=designs[name]["fitting_sha256"])
    else:
        inputs = {k: folds[name][k] for k in ("training_sha256", "test_sha256")}
    return dict(case=name, version=VERSION, **inputs, protocol_sha256=PLAN["PROTOCOL.md"],
                backend=backend, engine_sha256=ENGINE)


def complete(folder, key):
    path = folder/"complete.json"
    if not path.is_file():
        return False
    doc = json.loads(path.read_bytes())
    require(doc["identity"] == key, f"Stale checkpoint in {folder}")
    expected = {"prediction.json"} if "test_sha256" in key else {"field.npz", "fit.json", "probes.json"}
    if "test_sha256" not in key and (key["case"] == "core" or key["backend"] != REFERENCE):
        expected.add("integral.json")
    require(set(doc["artifacts"]) == expected and
            all(digest(folder/name) == checksum for name, checksum in doc["artifacts"].items()),
            f"Damaged checkpoint at {folder}")
    return True


def elapsed(t0):
    return dict(cpu_seconds=round(process_time()-t0[0], 3), wall_seconds=round(perf_counter()-t0[1], 3))


def run(work, name, designs, folds, layout):
    t0 = process_time(), perf_counter()
    backend = current_backend().name
    key = identity(name, backend, designs, folds)
    folder = work/"runs"/backend/name
    if complete(folder, key):
        print(name, backend, "verified completed checkpoint", flush=True)
        return
    folder.mkdir(exist_ok=True, parents=True)
    lock = folder/"identity.json"
    if lock.exists():
        require(json.loads(lock.read_bytes()) == key, f"Another engine or source at {folder}")
    else:
        atomic_json(lock, key)
    data, meta, held, ids = inputs_for(work, name, designs, folds)
    print(name, backend, "start", len(data.xy), key["training_sha256"], flush=True)
    if held is not None:
        result = forecast(data, meta, held, ids)
        atomic_json(folder/"prediction.json", result)
        artifacts = ["prediction.json"]
        print(name, "held", len(held.xy), result["checks"]["passed"], elapsed(t0), flush=True)
    else:
        post, detail = checkpoint_field(data, meta, folder, True)
        require(post.source is None, "Unexpected local excess")
        artifacts = ["field.npz", "fit.json"]
        signed = digest(folder/"fit.json")
        print(name, "fit", numerical_checks(detail)["passed"], elapsed(t0), flush=True)
        if backend != REFERENCE or name == "core":
            dest = folder/"integral.json"
            if dest.exists():
                doc = json.loads(dest.read_bytes())
                require(doc["fit_sha256"] == signed, "Mismatched integral")
            else:
                doc = dict(fit_sha256=signed, **full_integral(post, data, meta))
                doc["summary"] = summarize(name, data, meta, detail, doc["integral"], backend)
                atomic_json(dest, doc)
            artifacts.append("integral.json")
            print(name, "integrated", doc["integral"]["passed"], "unstable", doc["support"]["unstable"],
                  doc["integral"]["volumes_km3"], elapsed(t0), flush=True)
        results = queries(post, meta["vent_lonlat"], layout, backend != REFERENCE)
        atomic_json(folder/"probes.json", dict(fit_sha256=signed, **results))
        artifacts.append("probes.json")
    atomic_json(folder/"complete.json", dict(identity=key, artifacts={s: digest(folder/s) for s in artifacts},
                                             **elapsed(t0)))
    require(complete(folder, key), "Uncommitted checkpoint")
    print(name, "done", elapsed(t0), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="Specific case IDs. Completed cases are verified and skipped.")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--backend", choices=("accelerated", REFERENCE), default="accelerated")
    parser.add_argument("--remaining", action="store_true", help="Print unresolved IDs without fitting")
    args = parser.parse_args()
    designs, folds = plan()
    choices = list(REFERENCE_TASKS) if args.backend == REFERENCE else [*designs, *folds]
    require(set(args.tasks) <= set(choices) and len(set(args.tasks)) == len(args.tasks), "Invalid tasks")
    if args.remaining:
        for name in args.tasks or choices:
            if not complete(args.work/"runs"/args.backend/name, identity(name, args.backend, designs, folds)):
                print(name)
        return
    require(bool(args.tasks), "Specify individual case IDs or --remaining")
    require(engine_sha256() == ENGINE, "Use the pinned engine from the registered protocol")
    layout = probe_layout(designs)
    with using_numerics(args.backend):
        for name in args.tasks:
            run(args.work, name, designs, folds, layout)


if __name__ == "__main__":
    main()
