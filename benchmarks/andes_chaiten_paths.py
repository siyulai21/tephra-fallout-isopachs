"""Kinematic controls for the Chumildén direction, restricted to the observed wind grid.

No amount enters these calculations. A retained track ends at the last complete
supported step. A proximity event is a horizontal coincidence aloft.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from benchmarks import andes_chaiten_path_domain as domain
from benchmarks import andes_chaiten_path_winds as wind
from benchmarks.andes_chaiten import GEOD, VENT
from benchmarks.european_airfall import json_bytes

CLEARANCE = 50.
FLOOR = 1500.
HORIZON = 21600
PRESSURE = wind.LEVELS.astype(float)*100
G = wind.angles.G
FIRST = 4
LAST = FIRST+72
INITIAL = ((1600., 0.), (2500., 0.), (3500., 0.), (4000., 0.),
           *((height, rate) for height in (3500., 4000.) for rate in (.1, .25, .5, 1.)))
SCHEDULE = {"hourly": (False, 1, 60), "nearest": (True, 1, 60),
            "six-hourly": (False, 6, 60), "six-nearest": (True, 6, 60), "half-step": (False, 1, 30)}
ACTIVE, HORIZONTAL, HEIGHT, PRESSURE_MASK, TERRAIN, HOUR_STOP, LOW_STOP = range(7)
REASONS = ("active", "out-of-domain", "height-unsupported", "pressure-mask", "terrain", "six-hours", "1500-m")


def declare():
    """All 72 start hours and 12 vertical schedules, including unsupported attempts."""
    hours = np.repeat(np.arange(FIRST, LAST), len(INITIAL))
    height, rate = np.tile(INITIAL, (LAST-FIRST, 1)).T
    return hours, height, rate


def final_second(height, rate):
    remaining = np.full(len(rate), np.inf)
    np.divide(height-FLOOR, rate, out=remaining, where=rate > 0)
    result = np.minimum(HORIZON, remaining)
    if not np.allclose(result, np.rint(result), atol=1e-9, rtol=0):
        raise ValueError("Unexpected fractional lifetime")
    return np.rint(result).astype(int)


def component(values, index):
    return np.take_along_axis(values, index[..., None], axis=-1)[..., 0]


def supports(x, nearest):
    """Two neighboring grid coordinates and weights, or the single nearest coordinate."""
    if nearest:
        return np.floor(x+.5).astype(int)[:, None], np.ones((len(x), 1))
    i = np.floor(x).astype(int)
    delta = x-i
    return np.column_stack((i, np.minimum(i+1, 6))), np.column_stack((1.-delta, delta))


class Profile:
    def __init__(self, fields):
        # Contiguous arrays ordered by UTC, latitude, longitude and pressure level.
        self.u, self.v, z = [np.ascontiguousarray(fields[k].transpose(0, 2, 3, 1), dtype=float)
                             for k in ("u", "v", "z")]
        self.height = z/G
        self.surface = fields["sp"].astype(float)
        if (self.u.shape != (85, 7, 7, 8) or self.u.shape != self.v.shape
                or self.height.shape != self.u.shape or self.surface.shape != self.u.shape[:3]
                or not np.all(np.diff(self.height, axis=-1) > 0)
                or not all(np.isfinite(x).all() for x in (self.u, self.v, self.height, self.surface))):
            raise ValueError("Invalid wind grid")

    def at(self, lon, lat, z, hour, nearest=False, stride=1):
        """Interpolate pressure columns on height first. Any unsupported contributor stops the step."""
        xc, yc = (lon-domain.WEST)*4, (domain.NORTH-lat)*4
        if not np.isfinite([xc, yc, z, hour]).all() or stride not in (1, 6):
            raise ValueError("Non-finite point or invalid time spacing")
        reason = np.zeros(len(xc), np.uint8)
        reason[(xc < 0) | (xc > 6) | (yc < 0) | (yc > 6) | (hour < 0) | (hour > 84)] = HORIZONTAL
        xx, wx = supports(np.clip(xc, 0, 6), nearest)
        yy, wy = supports(np.clip(yc, 0, 6), nearest)
        # Clamp indices solely to make a safe array gather. Invalid points remain rejected.
        time_cell = np.clip(hour, 0, 84)/stride
        first = np.floor(time_cell).astype(int)
        tt = np.column_stack((first, np.minimum(first+1, 84//stride)))*stride
        wt = np.column_stack((1-(time_cell-first), time_cell-first))
        index = (tt[:, :, None, None], yy[:, None, :, None], xx[:, None, None, :])
        weights = wt[:, :, None, None]*wy[:, None, :, None]*wx[:, None, None, :]
        levels = self.height[index]
        target = z[:, None, None, None]
        lo = np.maximum(0, (levels <= target[..., None]).sum(axis=-1)-1)
        hi = np.minimum(len(PRESSURE)-1, (levels < target[..., None]).sum(axis=-1))
        z0, z1 = component(levels, lo), component(levels, hi)
        outside = (weights > 0) & ((target < z0) | (target > z1))
        masked = (weights > 0) & (PRESSURE[lo] >= self.surface[index])
        reason[(reason == ACTIVE) & outside.any(axis=(1, 2, 3))] = HEIGHT
        reason[(reason == ACTIVE) & masked.any(axis=(1, 2, 3))] = PRESSURE_MASK
        fraction = np.zeros_like(z0)
        np.divide(target-z0, z1-z0, out=fraction, where=z1 > z0)

        def value(field):
            values = field[index]
            a, b = component(values, lo), component(values, hi)
            vector = ((a+(b-a)*fraction)*weights).sum(axis=(1, 2, 3))
            # Unsupported points cannot move past the evaluation.
            vector[reason != ACTIVE] = 0.
            return vector
        return value(self.u), value(self.v), reason


def edge_times(start, end):
    """Slab intersections of a directed segment with all candidate grid indices on one axis."""
    # Include both neighboring cells at a boundary, even when the segment is
    # tangent. A nearly exact edge is tested conservatively with a tiny tolerance.
    n = domain.SIZE
    x0 = np.maximum(0, np.floor(np.minimum(start, end)-1.e-9).astype(int))
    x1 = np.minimum(n-1, np.floor(np.maximum(start, end)+1.e-9).astype(int))
    offset = np.arange(int(np.max(x1-x0))+1)
    candidate = x0[:, None]+offset
    delta = (end-start)[:, None]
    near = np.full(candidate.shape, -np.inf)
    far = np.full(candidate.shape, np.inf)
    nonzero = abs(delta) > 1.e-12
    with np.errstate(divide="ignore"):
        np.divide(candidate-start[:, None], delta, out=near, where=nonzero)
        np.divide(candidate+1-start[:, None], delta, out=far, where=nonzero)
    entry, leave = np.minimum(near, far), np.maximum(near, far)
    entry[candidate > x1[:, None]] = np.inf
    return np.minimum(candidate, n-1), np.maximum(entry, 0.), np.minimum(leave, 1.)


def terrain_max(terrain, lon0, lat0, lon1, lat1):
    """Check all .005° cells touched by each short straight lon/lat segment."""
    x0, x1 = ((x-domain.WEST)/domain.STEP for x in (lon0, lon1))
    y0, y1 = ((domain.NORTH-y)/domain.STEP for y in (lat0, lat1))
    if (not np.isfinite([x0, x1, y0, y1]).all()
            or min(np.min(x0), np.min(x1), np.min(y0), np.min(y1)) < 0
            or max(np.max(x0), np.max(x1), np.max(y0), np.max(y1)) > domain.SIZE):
        raise ValueError("Terrain requested outside the field")
    x, a, b = edge_times(x0, x1)
    y, c, d = edge_times(y0, y1)
    touched = np.maximum(a[:, :, None], c[:, None, :]) <= np.minimum(b[:, :, None], d[:, None, :])+1.e-10
    heights = terrain[y[:, None, :], x[:, :, None]]
    result = np.where(touched, heights, -np.inf).max(axis=(1, 2))
    if not np.isfinite(result).all():
        raise ValueError("Missing terrain maximum")
    return result


def motion(lon, lat, u, v, dt):
    return GEOD.fwd(lon, lat, np.degrees(np.arctan2(u, v)), np.hypot(u, v)*dt)[:2]


def guard(reason, terrain, lon0, lat0, lon1, lat1, lowest):
    ok = np.flatnonzero(reason == ACTIVE)
    if not len(ok):
        return
    upper = terrain_max(terrain, lon0[ok], lat0[ok], lon1[ok], lat1[ok])
    reason[ok[lowest[ok] <= upper+CLEARANCE]] = TERRAIN


@dataclass(frozen=True)
class Tracks:
    lon: np.ndarray
    lat: np.ndarray
    steps: np.ndarray
    stop: np.ndarray
    seconds: np.ndarray


def trace(profile, terrain, nearest, stride, step, *, launches=None):
    hours, height, rate = declare() if launches is None else launches
    last = final_second(height, rate)
    n = len(last)
    reason = np.zeros(n, np.uint8)
    seconds = np.zeros(n, int)
    steps = np.zeros(n, int)
    width = 1+int(np.ceil(last.max()/step))
    lon = np.full((n, width), np.nan)
    lat = lon.copy()
    lon[:, 0], lat[:, 0] = VENT
    # No motion is possible from an invalid launch, even with favorable wind aloft.
    guard(reason, terrain, lon[:, 0], lat[:, 0], lon[:, 0], lat[:, 0], height)
    for i in range(width-1):
        rows = np.flatnonzero(reason == ACTIVE)
        if not len(rows):
            break
        x, y = lon[rows, i], lat[rows, i]
        dt = np.minimum(step, last[rows]-seconds[rows])
        t = hours[rows]+seconds[rows]/3600
        h = height[rows]-rate[rows]*seconds[rows]
        dz = rate[rows]*dt
        u, v, initial = profile.at(x, y, h, t, nearest, stride)
        xm, ym = motion(x, y, u, v, dt/2)
        um, vm, mid = profile.at(xm, ym, h-dz/2, t+dt/7200, nearest, stride)
        guard(mid, terrain, x, y, xm, ym, h-dz/2)
        xf, yf = motion(x, y, um, vm, dt)
        _, _, end = profile.at(xf, yf, h-dz, t+dt/3600, nearest, stride)
        guard(end, terrain, x, y, xf, yf, h-dz)
        reject = np.where(initial != ACTIVE, initial, np.where(mid != ACTIVE, mid, end))
        reason[rows] = reject
        complete = rows[reject == ACTIVE]
        lon[complete, i+1] = xf[reject == ACTIVE]
        lat[complete, i+1] = yf[reject == ACTIVE]
        seconds[complete] += dt[reject == ACTIVE]
        steps[complete] += 1
        done = complete[seconds[complete] == last[complete]]
        reason[done] = np.where(last[done] == HORIZON, HOUR_STOP, LOW_STOP)
    if (reason == ACTIVE).any() or np.any(seconds != np.minimum(last, steps*step)):
        raise ValueError("Failed to assign a valid stop")
    return Tracks(lon, lat, steps, reason, seconds)


SCALE = 1_000_000_000


def packed(tracks):
    """Second differences at a nanodegree. Maximum coordinate rounding is 0.06 mm."""
    arrays = dict(steps=tracks.steps.astype("<u2"), stop=tracks.stop.astype("u1"),
                  seconds=tracks.seconds.astype("<u2"))
    for name, points, origin in (("lon", tracks.lon, VENT[0]), ("lat", tracks.lat, VENT[1])):
        delta = np.rint((np.nan_to_num(points, nan=origin)-origin)*SCALE).astype(np.int64)
        valid = np.arange(1, points.shape[1]) <= tracks.steps[:, None]
        differences = np.where(valid, np.diff(delta, axis=1), 0)
        second = np.diff(differences, axis=1, prepend=0)
        if abs(second).max() >= 2**31:
            raise ValueError("Path increments exceed archive range")
        arrays[name] = second.astype("<i4")
    return wind.pack(**arrays)


def unpack(raw, step, *, launches=None):
    hours, height, rate = declare() if launches is None else launches
    last = final_second(height, rate)
    n = len(last)
    with np.load(raw, allow_pickle=False) as bundle:
        steps, seconds, stop = (bundle[k].astype(int) for k in ("steps", "seconds", "stop"))
        if any(q.shape != (n,) for q in (steps, seconds, stop)):
            raise ValueError("Changed encounter count")
        coords = []
        for name, origin in zip(("lon", "lat"), VENT, strict=True):
            increments = bundle[name]
            width = int(np.ceil(last.max()/step))
            if increments.shape != (n, width):
                raise ValueError("Invalid tracking interval")
            dist = increments.cumsum(axis=1, dtype=np.int64).cumsum(axis=1)
            out = np.full((n, width+1), origin)
            out[:, 1:] += dist/SCALE
            out[np.arange(width+1) > steps[:, None]] = np.nan
            coords.append(out)
    if (np.any((steps < 0) | (steps > (last+step-1)//step))
            or not np.all((stop > ACTIVE) & (stop <= LOW_STOP))
            or np.any(seconds != np.minimum(last, steps*step))
            or np.any((seconds == last) != np.isin(stop, [HOUR_STOP, LOW_STOP]))
            or np.any((stop == HOUR_STOP) != (seconds == HORIZON))):
        raise ValueError("Inconsistent termination")
    return Tracks(*coords, steps, stop, seconds)


def track_identity():
    modules = [Path(p) for p in (__file__, domain.__file__, wind.__file__)]
    return dict(plan_sha256=wind.PLAN, scripts={m.name: wind.digest(m) for m in modules},
                wind_sha256=wind.digest(wind.SOURCE / "wind.json"),
                geography_sha256=wind.digest(wind.SOURCE / "domain.json"),
                reasons=list(REASONS), coords_per_degree=SCALE,
                initial_height_rate=[list(t) for t in INITIAL],
                methods={k: list(v) for k, v in SCHEDULE.items()})


def run(folder, *, verify=True, replay=False):
    from io import BytesIO
    upper, _ = domain.read()
    profile = Profile(wind.read())
    recipe = track_identity()
    receipt = folder / "tracks.json"
    existing = json.loads(receipt.read_bytes()) if receipt.exists() else None
    if existing is not None and existing["recipe"] != recipe:
        raise ValueError("Stored tracks refer to a different source or algorithm")
    hashes = {} if existing is None else existing["sha256"]
    if verify and set(hashes) != set(SCHEDULE):
        raise ValueError("Incomplete path archive")
    folder.mkdir(parents=True, exist_ok=True)
    for name, options in SCHEDULE.items():
        target = folder / f"{name}.npz"
        if replay or name not in hashes:
            wall, cpu = time.monotonic(), time.process_time()
            tracks = trace(profile, upper, *options)
            body = packed(tracks)
            decoded = unpack(BytesIO(body), options[-1])
            for before, after in ((tracks.lon, decoded.lon), (tracks.lat, decoded.lat)):
                np.testing.assert_allclose(before, after, atol=5.1e-10, rtol=0., equal_nan=True)
            print(name, "wall", round(time.monotonic()-wall, 2), "cpu", round(time.process_time()-cpu, 2),
                  "bytes", len(body), flush=True)
            if not verify:
                digest = sha256(body).hexdigest()
                if name in hashes and hashes[name] != digest:
                    raise ValueError("Replay differs")
                target.write_bytes(body)
                hashes[name] = digest
                temp = receipt.with_suffix(".partial")
                temp.write_bytes(json_bytes(dict(recipe=recipe, sha256=hashes)))
                temp.replace(receipt)
            elif target.read_bytes() != body:
                raise ValueError(f"Path replay changed for {name}")
        if wind.digest(target) != hashes[name]:
            raise ValueError(f"Bad archived track for {name}")
        unpack(target, options[-1])
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=wind.OUT / "tracks")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(run(args.output, verify=args.verify, replay=args.replay))
