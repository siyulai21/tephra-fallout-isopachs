"""Can archived E and H measurements help reconstruct cumulative Novarupta airfall?"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from math import exp, log

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from benchmarks import novarupta as survey
from benchmarks.phase_triplet import moments
from benchmarks.sakurajima_satsuma import csv_bytes

OUT = survey.ROOT / "comparisons/phase-fields/novarupta"
SETTINGS = ("main", "L3", "L20", "buffer5", "distinct", "no-minima", "redraw", "C230", "C920")
COUPLINGS = (0., .5, .9, -.5)
METHODS = ("totals", "paired", "layers", "endpoints")
GAP = ("S5", "S6", "S7", "S8")
ALIASES = ({"S4", "S37"}, {"PP45", "S84"})
COUNTS = dict(measured=12, minimum=7, E=4, H=10, gap=4)
FILES = {
    survey.REPORTED: "a8be5e597512a4a9ea3b30680a6f03b797547bba35ab6c7d3e96d0acc8809176",
    # Only change from PLAN.md is the identity correction for the unused S76H.
    survey.AUDIT / "localities.csv": "6b7fd2280e6ac9def1503fc8599e05ec00374e19233cfa76c6c35d892ebbdee3",
    survey.SOURCE / "contacts.csv": "25324e6855e899b06dd7bd3778c17bc1052dce85b1a2da6b53dd74f7552f1c66",
    survey.SOURCE / "stations.csv": "06ce66f91f12c0581f78c09fbd8d2673435b8ed8723bf88c41ee102c4f2ced7f",
    survey.SOURCE / "field.csv": "b61c07a09fcd89ba42eb904b34815fac7aa58ccb3c61200dad194cb9b16d5340",
}


@dataclass(frozen=True)
class Site:
    name: str
    km: float
    az: float
    total: float | None = None
    minimum: bool = False
    e: float | None = None
    h: float | None = None


def sites():
    for path, digest in FILES.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reconcile this edition with PLAN.md before using {path}")
    ledger = {r["id"]: r for r in survey.read_csv(survey.AUDIT / "localities.csv")}
    rows = {}
    for r in survey.read_csv(survey.REPORTED):
        name = r["EvidenceID"]
        entry = ledger[name]
        km = float(entry["distance_km"])
        if km <= 60 and name != "S65":
            rows[name] = Site(name, km, float(entry["bearing_deg"]),
                              float(r["Thickness"] or r["Limit_cm"]), r["Kind"] == "lower_limit")
    for r in survey.read_csv(survey.SOURCE / "contacts.csv"):
        if r["bed"] in ("E", "H"):
            name = "S" + r["section"]
            cm = survey.SCALE * (float(r["base_pt"]) - float(r["top_pt"]))
            rows[name] = replace(rows[name], **{r["bed"].lower(): cm})
    rows["PP25"] = replace(rows["PP25"], e=4.)
    rows["PP45"] = replace(rows["PP45"], e=9., h=4.)
    for r in survey.read_csv(survey.SOURCE / "stations.csv"):
        layer = r["group"]
        if layer in ("E", "H") and r["section"] != "76":
            name = "S" + r["section"]
            site = rows.setdefault(name, Site(name, float(r["km"]), float(r["degrees"])))
            if (site.km, site.az) != (float(r["km"]), float(r["degrees"])) or site.total:
                raise ValueError(f"Check isolated horizons at {name}")
            rows[name] = replace(site, **{layer.lower(): float(r["cm"])})
    if len(rows) != 32 or sum((s.e is not None) + (s.h is not None) for s in rows.values()) != 28:
        raise ValueError("Check 19 profiles and 13 isolated stations with 28 layer readings")
    # Fixed coordinate in every run. Has no data outside the scale challenge.
    return (*rows.values(), Site("99-P-2", 3.5, 240., minimum=True))


def geometry(stations):
    radius = np.array([s.km for s in stations])
    angle = np.radians([s.az for s in stations])
    direction = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    return radius, direction, radius[:, None] * direction


def components(stations, rho, length):
    r, direction, xy = geometry(stations)
    k = (.15 + .25 * (direction @ direction.T) + .20 * np.eye(len(r))
         + .40 * np.exp(-.5 * (cdist(xy, xy) / length)**2))
    mu = np.column_stack((np.log(100.) - 1.5 * np.log((1 + r) / 11), np.tile(np.log([6., 8.]), (len(r), 1))))
    sd = np.array([1.5, .65, .65])
    c = np.outer(sd, sd) * np.array([[1., rho, rho], [rho, 1., rho**2], [rho, rho**2, 1.]])
    return mu, c, k


def prior(stations, rho, length, order, degree):
    return moments(*components(stations, rho, length), order, degree)


def folds(stations, buffer):
    """Locations alone define each exclusion, including both members of possible ties."""
    _, _, xy = geometry(stations)
    names = [s.name for s in stations]
    for targets in [(s,) for s in names if s != "99-P-2"] + [GAP]:
        ix = [names.index(name) for name in targets]
        near = cdist(xy, xy[ix]).min(axis=1) <= buffer + 1e-9
        omit = {name for name, close in zip(names, near) if close}
        for pair in ALIASES:
            if pair & omit:
                omit.update(pair)
        yield targets, omit


def training(stations, omitted, setting, method):
    readings = {}
    for i, s in enumerate(stations):
        if s.name in omitted or (setting == "no-minima" and s.minimum):
            continue
        if s.name == "99-P-2":
            if setting in ("C230", "C920"):
                readings[4*i] = float(setting[1:])
            continue
        e, h = s.e, s.h
        if s.total is not None:
            readings[4*i] = s.total
            if method == "totals" or (setting == "redraw" and s.name in ("S1", "S2")):
                continue
            if setting == "redraw" and s.name == "S3":
                h = 4.5
        elif method in ("totals", "paired") or (setting == "distinct" and s.name in ("S37", "S84")):
            continue
        elif method == "endpoints":
            readings[4*i] = sum(v for v in (e, h) if v is not None)
            continue
        if e is not None:
            readings[4*i+2] = e
        if h is not None:
            readings[4*i+3] = h
    return readings


def targets(stations, held):
    for i, s in enumerate(stations):
        if s.name not in held:
            continue
        if s.total is not None:
            group = "minimum" if s.minimum else "measured"
            yield 4*i, ("gap" if held == GAP else group), s.total
        else:
            if s.e is not None:
                yield 4*i+2, "E", s.e
            if s.h is not None:
                yield 4*i+3, "H", s.h


def support(stations, xy, obs, idx):
    # Convex hull of genuine cumulative training positions, including minima.
    # The false totals in the endpoint control cannot expand this footprint.
    ix = [i for i, s in enumerate(stations) if 4*i in obs and (s.total or s.minimum)]
    edges = ConvexHull(xy[ix]).equations
    return np.where((xy[idx] @ edges[:, :2].T + edges[:, 2] <= 1e-8).all(axis=1), "inside", "outside")


def run(stations, order, degree):
    """Report all forecasts. Any failure prevents publication of a partial comparison."""
    _, _, xy = geometry(stations)
    results = []
    splits = []

    @lru_cache(maxsize=None)
    def process(rho, length):
        return prior(stations, rho, length, order, degree)

    for setting in SETTINGS:
        length = {"L3": 3., "L20": 20.}.get(setting, 8.)
        for held, omitted in folds(stations, 5. if setting == "buffer5" else 2.):
            test = list(targets(stations, held))
            indices = np.array([k for k, _, _ in test])
            for method in METHODS:
                obs = training(stations, omitted, setting, method)
                hull = support(stations, xy, obs, indices // 4)
                fold = "gap" if held == GAP else held[0]
                splits.append(dict(setting=setting, fold=fold, method=method, excluded=" ".join(sorted(omitted)),
                                   training=" ".join(stations[k//4].name + "." + "TWEH"[k % 4] for k in obs)))
                for rho in COUPLINGS:
                    forecast, sd = process(rho, length).project(obs, indices)
                    for (k, group, actual), location, log_y, rms in zip(test, hull, forecast, sd, strict=True):
                        error = log_y - log(actual)
                        loss = max(-error, 0.) if group == "minimum" else abs(error)
                        results.append(dict(setting=setting, rho=rho, method=method, group=group,
                                            site=stations[k//4].name, hull=location, observed_cm=actual,
                                            predicted_cm=exp(log_y), log_rms=rms, signed=error, loss=loss))
    expected = {(s, r, m, g): n for s in SETTINGS for r in COUPLINGS for m in METHODS for g, n in COUNTS.items()}
    counts = Counter((p["setting"], p["rho"], p["method"], p["group"]) for p in results)
    if counts != expected or len(splits) != len(SETTINGS) * 33 * len(METHODS):
        raise ValueError("Incomplete comparison")
    return results, splits


def scores(rows):
    """Keep targets aligned across methods, even for one-sided loss."""
    groups = defaultdict(dict)
    for row in rows:
        key = row["setting"], row["rho"], row["group"], row["method"]
        groups[key][row["site"]] = row
    summaries = []
    for (setting, rho, group, method), points in groups.items():
        paired = groups[setting, rho, group, "paired"]
        if len(points) != COUNTS[group] or points.keys() != paired.keys():
            raise ValueError("Mismatched targets")
        loss = np.array([p["loss"] for p in points.values()])
        delta = loss - [paired[k]["loss"] for k in points]
        jack = (delta.sum() - delta) / (len(points) - 1)
        # For minima, signed distances to the minimum are not errors against truth.
        bias = "" if group == "minimum" else np.mean([p["signed"] for p in points.values()])
        summaries.append(dict(setting=setting, rho=rho, group=group, method=method, n=len(points),
                              signed=bias, mean_loss=loss.mean(), misses=sum(loss > log(2)),
                              delta_paired=delta.mean(), improved=sum(delta < -1e-10),
                              omit_one_min=jack.min(), omit_one_max=jack.max()))
    return summaries


def table(rows):
    def format_value(x):
        return f"{x:.8f}" if isinstance(x, float) else x

    return csv_bytes(list(rows[0]), [{k: format_value(v) for k, v in r.items()} for r in rows])


def build():
    stations = sites()
    coarse, splits = run(stations, 40, 20)
    results, replay = run(stations, 80, 40)
    if splits != replay:
        raise ValueError("Selection changed with quadrature order")
    diff = max(abs(log(x["predicted_cm"] / y["predicted_cm"])) for x, y in zip(coarse, results, strict=True))
    if diff > .001:
        raise ArithmeticError(f"Refine quadrature, max log difference {diff}")
    print(f"{len(results)} forecasts, maximum absolute log change {diff:.3g}")
    return {"forecasts.csv": table(results), "scores.csv": table(scores(results)), "folds.csv": table(splits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing tables")
    args = parser.parse_args()
    for name, payload in build().items():
        path = OUT / name
        if args.write and not path.exists():
            path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError(f"Check {name}")


if __name__ == "__main__":
    main()
