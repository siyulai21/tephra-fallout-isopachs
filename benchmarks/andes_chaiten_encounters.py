"""Count proximity to Chumildén and matched controls for all retained wind tracks."""
import argparse
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from benchmarks import andes_chaiten_path_domain as domain
from benchmarks import andes_chaiten_path_winds as wind
from benchmarks import andes_chaiten_paths as adv
from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten_challenge import csv_table
from benchmarks.european_airfall import json_bytes

OUT = wind.OUT
TARGET = "GN-3884914"
CIRCLES = (1000, 2000, 5000)


def projected_tracks(tracks):
    valid = np.arange(tracks.lon.shape[1]) <= tracks.steps[:, None]
    x, y = np.full_like(tracks.lon, np.nan), np.full_like(tracks.lat, np.nan)
    x[valid], y[valid] = domain.PROJECT.transform(tracks.lon[valid], tracks.lat[valid])
    if not np.isfinite(x[valid]).all() or not np.isfinite(y[valid]).all():
        raise ValueError("Failed to project a path")
    return x, y


def closest(x, y, tracks, step, centre):
    """Minimum distance over a polyline. Return time at the earliest nearest point."""
    dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
    a, b = centre[0]-x[:, :-1], centre[1]-y[:, :-1]
    d2 = dx*dx+dy*dy
    fraction = np.zeros_like(dx)
    np.divide(a*dx+b*dy, d2, out=fraction, where=d2 > 0)
    np.clip(fraction, 0., 1., out=fraction)
    gap = np.hypot(a-fraction*dx, b-fraction*dy)
    # Zero-duration attempts have one point at launch. Record the distance
    # there and keep their explicit unsupported status throughout.
    empty = tracks.steps == 0
    gap[empty, 0] = np.hypot(centre[0]-x[empty, 0], centre[1]-y[empty, 0])
    i, k = np.arange(len(x)), np.nanargmin(gap, axis=1)
    start = k*step
    elapsed = start+fraction[i, k]*np.minimum(tracks.seconds-start, step)
    if np.any(elapsed > tracks.seconds+1.e-8):
        raise ValueError("Closest point lies beyond the end of the track")
    return gap[i, k], elapsed


def census_intersections(x, y, tracks, centre, gap):
    result = {}
    n = len(tracks.steps)
    # GEOS supplies independent checks on the point-to-segment calculation
    # at the village. Empty tracks cannot reach either area.
    paths = []
    rows = np.flatnonzero(tracks.steps > 0)
    for j in rows:
        npts = tracks.steps[j]+1
        paths.append(np.column_stack((x[j, :npts], y[j, :npts])))
    if len(rows):
        curve = shapely.linestrings(np.vstack(paths), indices=np.repeat(np.arange(len(rows)), tracks.steps[rows]+1))
        actual = shapely.distance(curve, shapely.Point(*centre))
        np.testing.assert_allclose(actual, gap[rows], rtol=1.e-10, atol=1.e-7)
    for key, geometry in west.census().items():
        if key == "label":
            continue
        polygon = shapely.transform(geometry, domain.PROJECT.transform, interleaved=False)
        if not polygon.is_valid or polygon.intersects(shapely.Point(0., 0.)):
            raise ValueError("Changed census layer")
        hit = np.zeros(n, bool)
        if len(rows):
            hit[rows] = shapely.intersects(curve, polygon)
        result[key] = hit
    return result


def attempts(method, stations, tracks):
    step = adv.SCHEDULE[method][-1]
    launch, height, rate = adv.declare()
    x, y = projected_tracks(tracks)
    stamp = [wind.START+timedelta(hours=int(h)) for h in launch]
    elapsed = tracks.seconds
    table = pd.DataFrame(dict(method=method, attempt=np.arange(len(elapsed)),
                              utc=[s.isoformat(timespec="minutes")+"Z" for s in stamp],
                              local_day=[wind.weather.chile_day(s).isoformat() for s in stamp],
                              launch_m=height.astype(int), descent_mps=rate,
                              vertical=np.where(rate > 0, "descending", "constant"),
                              seconds=elapsed, last_altitude_m=height-rate*elapsed,
                              stop=np.array(adv.REASONS)[tracks.stop],
                              truncated=~np.isin(tracks.stop, [adv.HOUR_STOP, adv.LOW_STOP]),
                              max_range_m=np.nanmax(np.hypot(x, y), axis=1)))
    distances = {}
    for place in stations:
        centre = domain.PROJECT.transform(place["lon"], place["lat"])
        gap, seconds = closest(x, y, tracks, step, centre)
        distances[place["id"]] = gap
        if place["id"] == TARGET:
            table = table.assign(closest_m=gap, closest_elapsed_s=seconds,
                                 closest_altitude_m=height-seconds*rate,
                                 **census_intersections(x, y, tracks, centre, gap),
                                 **{f"within_{d}m": gap <= d for d in CIRCLES})
    return table, pd.DataFrame(distances)


def groups(data):
    yield "all", np.arange(len(data))
    for label, column in (("day", "local_day"), ("vertical", "vertical")):
        for name, rows in data.groupby(column, sort=False).indices.items():
            yield f"{label}-{name}", rows
    for (height, rate), rows in data.groupby(["launch_m", "descent_mps"]).indices.items():
        yield f"{height}m-{rate:.2f}mps", rows


def summaries(method, table, distances, places):
    counts, outcomes = [], []
    for group, rows in groups(table):
        frame = table.iloc[rows]
        tag = dict(method=method, group=group, attempts=len(rows), launch_hours=frame.utc.nunique())
        counts.append(dict(**tag, **{name: int((frame.stop == name).sum()) for name in adv.REASONS[1:]},
                           entity=int(frame.entity.sum()), locality=int(frame.locality.sum()),
                           entity_hours=frame[frame.entity].utc.nunique(), locality_hours=frame[frame.locality].utc.nunique()))
        horizon = frame.max_range_m.to_numpy()
        times = frame.utc.to_numpy()
        cut = frame.truncated.to_numpy()
        for p in places:
            r = np.hypot(*domain.PROJECT.transform(p["lon"], p["lat"]))
            offset = distances[p["id"]].to_numpy()[rows]
            hit = offset <= 2000
            if np.any(hit & (horizon < r-2000-1.e-7)):
                raise ValueError("Circle reached before the nearest possible radius")
            outcomes.append(dict(**tag, place=p["id"], use=p["use"],
                                 reached_radius=int((horizon >= r).sum()),
                                 reached_near_radius=int((horizon >= r-2000).sum()),
                                 min_distance_m=offset.min(), closest_attempt=int(rows[np.argmin(offset)]),
                                 **{f"within_{d}m": int((offset <= d).sum()) for d in CIRCLES},
                                 within_2000m_hours=len(np.unique(times[hit])),
                                 truncated_without_encounter=int((cut & ~hit).sum())))
    return counts, outcomes


def contrast(primary, other, mode, first, second):
    anchor = ["attempt", "utc", "launch_m", "descent_mps"]
    if not primary[anchor].equals(other[anchor]):
        raise ValueError("Changed path identities")
    shared = primary.within_2000m & other.within_2000m
    add = ~primary.within_2000m & other.within_2000m
    lose = primary.within_2000m & ~other.within_2000m
    diff = abs(primary.closest_m-other.closest_m)
    change = dict(method=mode, changed_stop=int((primary.stop != other.stop).sum()),
                  changed_duration=int((primary.seconds != other.seconds).sum()),
                  median_distance_change_m=float(diff.median()), max_distance_change_m=float(diff.max()),
                  worst_attempt=int(diff.idxmax()), in_both=int(shared.sum()), only_primary=int(lose.sum()),
                  only_other=int(add.sum()), changed_entity=int((primary.entity != other.entity).sum()),
                  changed_locality=int((primary.locality != other.locality).sum()))
    for d in CIRCLES:
        change[f"changed_target_{d}m"] = int(((primary.closest_m <= d) != (other.closest_m <= d)).sum())
        change[f"changed_all_{d}m"] = int(np.count_nonzero((first.to_numpy() <= d) != (second.to_numpy() <= d)))
    return change


def build(folder):
    hashes = adv.run(folder, verify=True)
    _, named = domain.read()
    sites = list(domain.centres(named))
    if len(sites) != 19:
        raise ValueError("Expected 12 settlements and seven rotations")
    raw, offsets, totals, matched, comparisons = [], [], [], [], []
    for name, (_, _, step) in adv.SCHEDULE.items():
        tracks = adv.unpack(folder / f"{name}.npz", step)
        frame, gaps = attempts(name, sites, tracks)
        status, encounters = summaries(name, frame, gaps, sites)
        if name == "hourly":
            primary, distances = frame, gaps
        else:
            comparisons.append(contrast(primary, frame, name, distances, gaps))
        raw.append(frame)
        offsets.append(pd.concat([frame[["method", "attempt"]], gaps], axis=1))
        totals.extend(status)
        matched.extend(encounters)
    files = {"stations.csv": csv_table(sites),
             "attempts.csv.gz": csv_table(pd.concat(raw, ignore_index=True), compress=True),
             "closest.csv.gz": csv_table(pd.concat(offsets, ignore_index=True), compress=True),
             "termination.csv": csv_table(totals), "matches.csv": csv_table(matched),
             "sensitivity.csv": csv_table(comparisons)}
    estimates = pd.DataFrame(matched)
    reference = estimates[estimates.group.eq("all") & estimates.place.eq(TARGET)]
    if not np.array_equal(reference.within_2000m.to_numpy(), [d.within_2000m.sum() for d in raw]):
        raise ValueError("Inconsistent target summaries")
    census = {k: west.digest(west.SOURCE / f"INE-{k}.geojson") for k in ("entities", "locality")}
    receipt = dict(plan_sha256=wind.PLAN, track_sha256=hashes, census_sha256=census,
                   attempts_per_method=864, circles_m=list(CIRCLES), script_sha256=wind.digest(Path(__file__)),
                   sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    return {**files, "encounters.json": json_bytes(receipt)}


def run(folder, output=OUT, verify=True):
    for key, body in build(folder).items():
        p = output / key
        if verify:
            if p.read_bytes() != body:
                raise ValueError(f"Changed encounter results in {key}")
        else:
            output.mkdir(exist_ok=True, parents=True)
            p.write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=OUT / "tracks")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.tracks, args.output, args.verify)
