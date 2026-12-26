"""Sampling support of the five fine basal ash stations, Aniakchak 1931.

Descriptive follow-up to the frozen T1 study. No fitted thickness, volume,
posterior or detection limit enters the calculation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, islice
from math import comb
from pathlib import Path

import numpy as np

from benchmarks.aniakchak_1931_geodesy import AUDIT, SOURCE, distance, table
from benchmarks.aniakchak_1931_study import verify_prefit
from benchmarks.european_airfall import ROOT, read_csv
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.geometry import BANDS, directional_support

DEST = AUDIT / "ash"
PREFIT = "f23e466339a5e1bda1bc8ee58cb2fa39ee093bdbe12def20872dcfd0c6a96d0c"
PLAN = "0994a909356d36a379191d3b7f0bb9232659cb0383d66d4acc83caf3fce18d7d"
FITTING = ROOT / "data/replay/aniakchak-1931-t1-nicholson-2003-fitting.csv"
ASH = ("66", "AC-02", "AC-03", "AC-04", "AC-05")
REPAIRS = ("47", "52", "66")
GAP_EPS = 1e-8
SUPPORT_EPS = 1e-10
GROUPS = ("all", "classes", "classes+recorder", "classes+recorder+repair")


def require(test, message):
    if not test:
        raise ValueError(message)


def index(path, key="site"):
    rows = read_csv(path)
    lookup = {r[key]: r for r in rows}
    require(len(lookup) == len(rows), f"Repeated {key} in {path}")
    return lookup


def identity():
    require(verify_prefit() == PREFIT, "Unrecognized signed survey")
    require(sha256((DEST/"PLAN.md").read_bytes()).hexdigest() == PLAN,
            "Follow-up plan changed")
    require(tuple(BANDS[:2]) == (3., 12.), "Review taper bands")


def ll(position, source="adopted"):
    return tuple(float(position[source+"_"+k]) for k in ("lon", "lat"))


def polar(points):
    return np.hypot(*points.T), np.degrees(np.arctan2(*points.T)) % 360


@dataclass(frozen=True)
class Survey:
    ids: tuple[str, ...]
    points: np.ndarray
    intervals: np.ndarray
    minima: np.ndarray
    gardner: np.ndarray
    repaired: np.ndarray

    def mask(self, group):
        return np.array([name in group for name in self.ids])

    def names(self, flags):
        return tuple(s for s, yes in zip(self.ids, flags, strict=True) if yes)

    def exclusion(self, omitted, duplicate=False):
        points = self.points.copy()
        if duplicate:
            require("66" not in omitted, "Duplicate requires 66")
            points[self.ids.index("66")] = points[self.ids.index("63")]
        require(set(omitted).issubset(self.ids), "Unknown omission")
        return points[~self.mask(omitted)]


def survey():
    identity()
    data, meta = read_observations(FITTING)
    s = EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
    # The model reader sorts observations into canonical order. Restore raw
    # line order before pairing positions and classes with field identifiers.
    order = np.argsort(data.row_ids)
    xy = data.xy[order] * [1/s, s]
    positions = index(AUDIT/"positions.csv")
    plan = index(AUDIT/"sensitivity.csv", "scenario")
    rows = read_csv(FITTING)
    ids = tuple(r["EvidenceID"].removeprefix("N03-") for r in rows)
    require(len(set(ids)) == len(xy) == len(np.unique(xy, axis=0)) == 37, "Principal positions")
    require(np.array_equal(data.row_ids[order], np.arange(2, 39)), "Fitting row alignment")
    require(all(ll(positions[k]) == (float(r["Lon"]), float(r["Lat"]))
                for k, r in zip(ids, rows, strict=True)), "Position mismatch")
    require(ll(positions["66"], "raw") == ll(positions["63"]), "66 no longer duplicates 63")
    require(tuple(plan["omit-ash"]["changed"].split()) == ASH, "Changed ash group")
    require(tuple(plan["omit-repairs"]["changed"].split()) == REPAIRS, "Changed repairs")
    observers = [positions[k]["recorder"] for k in ids]
    require(set(observers) == {"Gardner", "Nicholson"}, "Inspect other observer")
    group = Survey(ids, xy, data.interval[order], data.reported_minimum[order],
                   np.array(observers) == "Gardner", np.isin(ids, REPAIRS))
    require(group.names(group.minima) == tuple(plan["complete"]["changed"].split()),
            "Minimum discrepancy")
    require(not np.any(group.intervals & group.minima), "Overlapping evidence classes")
    return group


def moments(points):
    radius, _ = polar(points)
    weight = np.maximum(0., 1-(radius/12)**2)**2
    x, y = points.T/np.hypot(3., radius)
    return np.array([weight, weight*x, weight*y, weight*x*x, weight*x*y, weight*y*y]).T


def support(raw):
    """Equivalent 2×2 formula for the centred, weighted ridge design."""
    w, x, y, xx, xy, yy = np.moveaxis(raw, -1, 0)
    require(np.all(w > 0), "No positive taper weight")
    a, b, c = xx - x*x/w, xy - x*y/w, yy - y*y/w
    determinant = a*c-b*b
    return np.maximum(0., (determinant - 4)/(determinant + 2*(a+c) + 4))


def occupancy(theta, shift):
    return len(np.unique(np.floor(((theta-shift) % 360)/45)))


def geometry(points):
    distinct = np.unique(points, axis=0)
    radius, theta = polar(distinct)
    ordered = np.sort(theta)
    gaps = np.diff(np.r_[ordered, ordered[0]+360])
    j = int(np.argmax(gaps))
    weight = support(moments(distinct).sum(axis=0))
    require(abs(weight-directional_support(points)) <= SUPPORT_EPS, "Support discrepancy")
    annulus = theta[(radius >= 1.5) & (radius < 10)]
    return dict(n=len(points), positions=len(distinct), inner_km=radius.min(), outer_km=radius.max(),
                below_12_km=int((radius < 12).sum()), annulus_n=len(annulus),
                gap_from_deg=ordered[j], gap_to_deg=ordered[(j+1) % len(theta)],
                gap_deg=gaps[j], support=weight, all_n0=occupancy(theta, 0),
                all_n22=occupancy(theta, 22.5), annulus_n0=occupancy(annulus, 0),
                annulus_n22=occupancy(annulus, 22.5))


def display(row):
    return {k: (f"{v:.9f}" if k == "support" else f"{v:.6f}")
            if isinstance(v, (float, np.floating)) else v for k, v in row.items()}


def scenarios(data):
    for count in range(6):
        for subset in combinations(ASH, count):
            name = {(): "principal", ASH: "omit-ash"}.get(subset, "omit-" + "+".join(subset))
            yield name, subset, False
    yield "66-at-63", (), True
    yield "66-at-63-no-west-ash", ASH[1:], True
    yield "omit-Gardner", data.names(data.gardner), False
    yield "complete", data.names(data.minima), False
    yield "omit-repairs", REPAIRS, False


def variants(data):
    plans = index(AUDIT/"plan.csv", "run")
    for name, removed, duplicate in scenarios(data):
        stats = geometry(data.exclusion(removed, duplicate))
        if name in plans:
            record = plans[name]
            for x, y, digits in [("inner_km", "inner_km", 6), ("outer_km", "outer_km", 6),
                                 ("gap_deg", "bearing_gap_deg", 4), ("support", "available_support", 9)]:
                require(f"{stats[x]:.{digits}f}" == record[y], f"Endpoint mismatch {name} {x}")
        position = "dropped" if "66" in removed else ("literal" if duplicate else "repaired")
        yield dict(case=name, omitted=" ".join(removed), site_66=position, **display(stats))


def stations(data):
    pos = index(AUDIT/"positions.csv")
    t1 = index(AUDIT/"T1.csv")
    radius, theta = polar(data.points)
    for i in theta.argsort():
        k = data.ids[i]
        yield dict(site=k, observer=pos[k]["recorder"], class_name=t1[k]["fitted_kind"],
                   ash=int(k in ASH), repair=int(data.repaired[i]), r_km=f"{radius[i]:.6f}",
                   bearing_deg=f"{theta[i]:.6f}", sector_n0=int(theta[i]//45),
                   sector_n22=int(((theta[i]-22.5) % 360)//45),
                   annulus=int(1.5 <= radius[i] < 10), below_12_km=int(radius[i] < 12))


def singles(data):
    for name in data.ids:
        yield dict(site=name, **display(geometry(data.exclusion((name,)))))


def matched(data):
    """All four-Gardner controls with the same evidence mix as omit-ash."""
    ref = geometry(data.exclusion(ASH))
    require(not np.any(data.gardner & data.minima), "Unexpected Gardner minimum")
    for subset in combinations(data.names(data.gardner), 4):
        if int(data.intervals[data.mask(subset)].sum()) != 1:
            continue
        for fifth in data.names(data.minima):
            omitted = (fifth, *subset)
            stats = geometry(data.exclusion(omitted))
            yield dict(omitted=" ".join(omitted), repaired=int(fifth in REPAIRS),
                       ash_overlap=len(set(ASH).intersection(omitted)),
                       gap_at_least=int(stats["gap_deg"] >= ref["gap_deg"] - GAP_EPS),
                       support_at_most=int(stats["support"] <= ref["support"] + SUPPORT_EPS),
                       **display(stats))


def widest(data):
    """With k deletions the widest gap spans k+1 consecutive azimuth steps."""
    theta = polar(data.points)[1]
    order = theta.argsort()
    n = len(theta)
    require(n == len(np.unique(theta)), "Revisit coincident bearings")
    angle = np.r_[theta[order], theta[order]+360]
    for count in range(6):
        gaps = angle[count+1:n+count+1]-angle[:n]
        for i in np.flatnonzero(gaps >= gaps.max() - GAP_EPS):
            ids = [data.ids[order[j % n]] for j in range(i, i+count+2)]
            removed = ids[1:-1]
            stats = geometry(data.exclusion(removed))
            require(abs(gaps[i]-stats["gap_deg"]) <= GAP_EPS, "Gap calculation")
            yield dict(deletions=count, omitted=" ".join(removed), start=ids[0], end=ids[-1],
                       **display({k: v for k, v in stats.items() if k.startswith("gap_")}))


def adjacent(data):
    pos = index(AUDIT/"positions.csv")
    t1 = index(AUDIT/"T1.csv")
    others = set(data.ids)-set(ASH)
    negative = {s for s, r in t1.items() if r["reading"] == "inspected_no_bed"}
    for k in ASH:
        for label, pool in [("outside_positive", others), ("inspected_no_bed", negative)]:
            options = [(distance(ll(pos[k]), ll(pos[s])), s)
                       for s in sorted(pool) if s in pos and pos[s]["adopted_lon"]]
            nearest, site = min(options)
            yield dict(site=k, comparison=label, searched=len(pool), located=len(options),
                       neighbor=site, geodesic_m=f"{nearest:.1f}", neighbor_page=t1[site]["page"],
                       map_status=t1[site]["map_symbol"], reading=t1[site]["reading"])


def masks(data):
    def select(names):
        return " ".join(s for s in names if s in ASH)

    for row in read_csv(AUDIT/"validation-masks.csv"):
        parts = {name: [s.removeprefix("N03-") for s in row[name].split()]
                 for name in ("train", "test", "excluded")}
        joined = sum(parts.values(), [])
        require(len(joined) == len(data.ids) and set(joined) == set(data.ids), "Fold mismatch")
        out = {k: row[k] for k in ("design", "fold", "buffer_km")}
        for label, names in parts.items():
            subset = data.mask(names)
            out[label+"_rows"] = len(names)
            out[label+"_Gardner"] = int((data.gardner & subset).sum())
            out[label+"_Nicholson"] = int((~data.gardner & subset).sum())
            out[label+"_ash"] = select(names)
        yield out


def omission_metrics(data, batches=8192):
    """Batched exact deletion enumeration. No thickness data required."""
    n = len(data.ids)
    raw = moments(data.points)
    theta = polar(data.points)[1]
    order = theta.argsort()
    sorted_theta = theta[order]
    it = combinations(range(n), 5)
    while rows := list(islice(it, batches)):
        removed = np.array(rows, dtype=int)
        kept = np.ones((len(rows), n), dtype=bool)
        kept[np.arange(len(rows))[:, None], removed] = False
        angle = np.broadcast_to(sorted_theta, kept.shape)[kept[:, order]].reshape(len(rows), n-5)
        within = np.diff(angle, axis=1).max(axis=1)
        gaps = np.maximum(within, angle[:, 0]+360-angle[:, -1])
        weights = support(raw.sum(axis=0)-raw[removed].sum(axis=1))
        yield removed, gaps, weights


def census(data):
    ref = geometry(data.exclusion(ASH))
    selected = data.mask(ASH)
    groups = (data.intervals, data.minima, data.gardner, data.repaired)
    wanted = [int(g[selected].sum()) for g in groups]
    require(wanted == [1, 1, 4, 1], "Unanticipated evidence mix")
    counters = {}
    for removed, gap, weight in omission_metrics(data):
        large = gap >= ref["gap_deg"] - GAP_EPS
        weak = weight <= ref["support"] + SUPPORT_EPS
        match = [g[removed].sum(axis=1) == target for g, target in zip(groups, wanted, strict=True)]
        mask = np.ones(len(gap), dtype=bool)
        disjoint = ~selected[removed].any(axis=1)
        for j, name in enumerate(GROUPS):
            if j:
                mask &= match[j]
                if j == 1:
                    mask &= match[0]
            for x, group in zip(("all", "disjoint"), (mask, mask & disjoint), strict=True):
                c = counters.setdefault((name, x), [0, 0, 0, 0, 360., 0., 1., 0.])
                if not np.any(group):
                    continue
                c[0] += int(group.sum())
                c[1] += int((group & large).sum())
                c[2] += int((group & weak).sum())
                c[3] += int((group & large & weak).sum())
                c[4] = min(c[4], gap[group].min())
                c[5] = max(c[5], gap[group].max())
                c[6] = min(c[6], weight[group].min())
                c[7] = max(c[7], weight[group].max())
    # Independent class combinatorics. Gardner logged four single depths
    # and one interval. All six minima are Nicholson's, three with repairs.
    expected = [comb(37, 5), comb(24, 3)*7*6, comb(4, 3)*6, comb(4, 3)*3]
    for k, num in zip(GROUPS, expected, strict=True):
        require(counters[k, "all"][0] == num, f"Class count discrepancy {k}")
    for (group, overlap), (n, gap, weight, both, lo, hi, low, high) in counters.items():
        yield dict(group=group, membership=overlap, deletions=n, gap_at_least=gap,
                   support_at_most=weight, both=both,
                   gap_min_deg=f"{lo:.6f}" if n else "", gap_max_deg=f"{hi:.6f}" if n else "",
                   support_min=f"{low:.9f}" if n else "", support_max=f"{high:.9f}" if n else "")


def products():
    data = survey()
    return {key+".csv": table(routine(data)) for key, routine in [
        ("sites", stations), ("neighbors", adjacent), ("masks", masks), ("geometry", variants),
        ("single", singles), ("matched", matched), ("widest", widest), ("deletions", census)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory instead of checking released bytes")
    args = parser.parse_args(argv)
    files = products()
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
    for filename, content in files.items():
        if args.output is not None:
            (args.output/filename).write_bytes(content)
        else:
            require((DEST/filename).read_bytes() == content, f"Changed result {filename}")


if __name__ == "__main__":
    main()
