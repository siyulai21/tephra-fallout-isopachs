"""Position-only selection checks for the Calbuco reports, without a model fit."""
from __future__ import annotations

from itertools import combinations
from math import log

from pyproj import Proj
from shapely.geometry import MultiPoint, Point

from .calibration_calbuco_ledger import GEOD, LIMITS, xy
from .calibration_calbuco_readings import reading
from .calibration_calbuco_sources import Legacy, Row, index, require

VENT = (-72.618, -41.33)
CHART = Proj("+proj=laea +lat_0=-41.33 +lon_0=-72.618 +ellps=WGS84 +units=m")
Position = tuple[float, float]


def meters(a: Position, b: Position) -> float:
    return GEOD.inv(*a, *b)[2]


def radial(q: Position) -> tuple[float, float]:
    angle, _, distance = GEOD.inv(*VENT, *q)
    return angle % 360, distance / 1000


def gap(group: dict[str, Position]):
    angles = sorted((radial(q)[0], k) for k, q in group.items())
    intervals = [(b - a, k, j, a, b % 360) for (a, k), (b, j) in
                 zip(angles, angles[1:] + [(angles[0][0] + 360, angles[0][1])])]
    length, before, after, start, end = max(intervals)
    return dict(start=before, end=after, start_deg=f"{start:.5f}", end_deg=f"{end:.5f}",
                size_deg=f"{length:.5f}")


def groups(old: Legacy, decisions: list[Row]) -> dict[str, dict[str, Position]]:
    active = {r["EvidenceID"]: xy(r, "Lon", "Lat") for r in old.accepted}
    require({xy(r, "Vent Lon", "Vent Lat") for r in old.accepted} == {VENT}, "Changed vent")
    added = {"V-" + x["label"]: xy(x) for x in old.feed if x["label"] in ("Cz.18", "CAL002")}
    extra = active | added
    omit = {x["evidence_id"] for x in decisions if x["candidate_kind"] == "omit"}
    keep = {k: v for k, v in extra.items() if k not in omit}
    require([len(set(x.values())) for x in (active, extra, keep)] == [205, 207, 183],
            "Selection rosters")
    return {"prior": active, "extra": extra, "sensitivity": keep}


def support(targets: dict[str, Position], group: dict[str, Position], name: str) -> list[Row]:
    """Drop a target's own evidence ID. Hull distance is planar, all others geodesic."""
    result = []
    polar = {k: radial(v) for k, v in group.items()}
    planar = {k: CHART(*v) for k, v in group.items()}
    for key, point in targets.items():
        az, radius = radial(point)
        ids = [k for k in group if k != key]
        hull = MultiPoint([planar[k] for k in ids]).convex_hull
        p = Point(*CHART(*point))
        edge = hull.boundary.distance(p)
        status = "edge" if edge < 0.01 else ("inside" if hull.contains(p) else "outside")
        d, close = min((meters(point, group[k]), k) for k in ids)
        require(d > 0 and hull.area > 0, "Coincidence or degenerate hull")
        annulus = sorted((abs((polar[k][0] - az + 180) % 360 - 180), k)
                         for k in ids if radius / 2 <= polar[k][1] <= 2 * radius)
        result.append(dict(
            group=name, target_id=key, member=int(key in group), others=len(ids),
            bearing_deg=f"{az:.5f}", radius_km=f"{radius:.5f}",
            outer_km=f"{max(polar[k][1] for k in ids):.5f}", nearest_id=close,
            distance_km=f"{d / 1000:.5f}", hull=status, hull_edge_km=f"{edge / 1000:.5f}",
            annular_n=len(annulus), annular_nearest_id=annulus[0][1] if annulus else "",
            annular_angle_deg=f"{annulus[0][0]:.5f}" if annulus else "",
            annular_in_sector=sum(angle <= 22.5 for angle, _ in annulus)))
    return result


def close_pairs(old: Legacy, original: dict[str, Position], other: dict[str, Position]):
    """Replay the 150 m audit with feed, workbook and unmatched map coordinates."""
    points = {r["id"]: xy(r) for r in old.localities if r["longitude"] and r["latitude"]}
    updated = points | original | other
    require(len(points) == 262 and len(updated) == 293, "Survey sites with coordinates")
    prior = {(r["first_id"], r["second_id"]): r for r in old.close}
    reproduced = {}
    out = []
    for a, b in combinations(updated, 2):
        pair = a, b
        before = meters(points[a], points[b]) if a in points and b in points else None
        after = meters(updated[a], updated[b])
        if before is not None and before <= 150:
            reproduced[pair] = f"{before:.1f}"
        if pair in prior or after <= 150:
            out.append(dict(
                first_id=a, second_id=b, old_m=f"{before:.5f}" if before is not None else "",
                workbook_m=f"{after:.5f}", prior_row=prior.get(pair, {}).get("row", ""),
                within_150m=int(after <= 150), map_only=int(a in other or b in other)))
    require(reproduced == {k: r["distance_m"] for k, r in prior.items()}, "Prior close pairs")
    return out


def opposites(stations: list[Row], raw: dict[str, Position]) -> list[Row]:
    """All 24 upper vs lower pairs. A conditional diagnostic, not a fit."""
    out = []
    for u in stations:
        if u["s3_kind"] != "upper":
            continue
        for l in stations:
            if l["s3_kind"] != "lower":
                continue
            a, b = u["evidence_id"], l["evidence_id"]
            d = meters(raw[a], raw[b]) / 1000
            delta = reading(l["s3_cm"]).first / reading(u["s3_cm"]).first
            out.append(dict(
                upper_id=a, lower_id=b, upper_cm=u["s3_first_cm"], lower_cm=l["s3_first_cm"],
                upper_date=u["measurement_date"], lower_date=l["measurement_date"],
                distance_km=f"{d:.6f}", ratio_floor=str(delta.normalize().to_eng_string()),
                log_per_km=f"{log(float(delta)) / d:.8f}"))
    require(len(out) == 24 and {x[k] for x in out for k in ("upper_id", "lower_id")} ==
            {"V-" + k for k in LIMITS}, "Signed pair coverage")
    return out


def geometry(tables: dict[str, list[Row]], maps: list[Row], old: Legacy):
    stations = tables["stations.csv"]
    unseen = [r for r in tables["companion.csv"] if r["link"] == "unmatched"]
    raw = {r["evidence_id"]: xy(r, "s3_lon", "s3_lat") for r in stations}
    feed = {r["evidence_id"]: xy(r, "feed_lon", "feed_lat") for r in stations}
    other = {"Map-" + r["map_id"]: xy(r, "map_lon", "map_lat") for r in unseen}
    pools = groups(old, tables["decisions.csv"])
    full = feed | other
    records = [x for name, pool in pools.items() for x in support(full, pool, name)]
    extras = []
    locations = index(maps, "A")
    for r in unseen:
        name = r["map_id"]
        loc = locations[name]
        require(not loc["G"] and not loc["H"] and bool(loc["I"]) == bool(loc["J"]),
                "Check unmatched particle sizes")
        if loc["I"]:
            role = "particle_size"
        elif name in ("CAL115", "CAL116"):
            role = "other_material"
        elif loc["F"] == "?":
            role = "unknown"
        else:
            role = "location_only"
        extras.append(dict(
            target_id="Map-" + name, map_row=r["map_row"], grain_row=r["grain_row"],
            map_lat=r["map_lat"], map_lon=r["map_lon"], wording=r["f_wording"],
            d50_mm=loc["I"], d90_mm=loc["J"], remarks=loc["M"], evidence=role))
    data = {
        "map-only.csv": extras, "support.csv": records,
        "close.csv": close_pairs(old, raw, other),
        "opposites.csv": opposites(stations, raw),
    }
    selection = {name: dict(count=len(p), largest_gap=gap(p)) for name, p in pools.items()}
    return data, selection
