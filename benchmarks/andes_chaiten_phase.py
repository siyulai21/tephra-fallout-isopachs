"""Time-shift and independent angular-step checks for Chumildén. No inference of ash loading."""
import argparse
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from benchmarks import andes_chaiten_encounters as encounter
from benchmarks import andes_chaiten_modis as mod
from benchmarks import andes_chaiten_path_domain as domain
from benchmarks import andes_chaiten_paths as adv
from benchmarks import andes_chaiten_path_winds as wind
from benchmarks import andes_chaiten_weather as weather
from benchmarks.andes_chaiten_challenge import csv_table
from benchmarks.european_airfall import json_bytes, read_csv

PLAN = "f1d5fe58707c5322814d9c21ed3ba16af98bfc20a84acd638ccd6817696d12d9"
OUT = wind.OUT / "phase"
TESTS = {
    "phase-00": (0, 60, "hourly"), "phase-15": (15, 60, None),
    "phase-30": (30, 60, None), "phase-45": (45, 60, None),
    "geodesic-30": (0, 30, "half-step"),
    "angular-60": (0, 60, None), "angular-30": (0, 30, None),
}


def angular_rate(latitude_deg, u, v):
    """Earth-fixed longitude and latitude speeds in degrees per second, WGS84."""
    phi = np.deg2rad(latitude_deg)
    ecc2 = adv.GEOD.f*(2.-adv.GEOD.f)
    w2 = 1.-ecc2*np.sin(phi)**2
    n = adv.GEOD.a/np.sqrt(w2)
    m = n*(1.-ecc2)/w2
    return np.rad2deg(u/(n*np.cos(phi))), np.rad2deg(v/m)


def angular(profile, terrain, step, launches):
    """Independent horizontal integrator. Reuse masks, wind interpolation and stopping rules."""
    hours, height, rate = launches
    last = adv.final_second(height, rate)
    n = len(hours)
    status = np.zeros(n, np.uint8)
    accepted, seconds = np.zeros(n, int), np.zeros(n, int)
    shape = (n, 1+(last.max()+step-1)//step)
    lon, lat = np.full(shape, np.nan), np.full(shape, np.nan)
    lon[:, 0], lat[:, 0] = adv.VENT
    adv.guard(status, terrain, lon[:, 0], lat[:, 0], lon[:, 0], lat[:, 0], height)
    for j in range(shape[1]-1):
        take = np.flatnonzero(status == adv.ACTIVE)
        if not len(take):
            break
        now = j*step
        duration = np.minimum(last[take]-now, step)
        a, b = lon[take, j], lat[take, j]

        def test(x, y, offset):
            altitude = height[take]-(now+offset)*rate[take]
            time_h = hours[take]+(now+offset)/3600.
            u, v, code = profile.at(x, y, altitude, time_h)
            adv.guard(code, terrain, a, b, x, y, altitude)
            code[status[take] != adv.ACTIVE] = status[take][status[take] != adv.ACTIVE]
            status[take] = code
            return angular_rate(y, u, v)

        dx, dy = test(a, b, 0.)
        dt = duration/2.
        mx, my = test(a+dt*dx, b+dt*dy, dt)
        final_x, final_y = a+duration*mx, b+duration*my
        test(final_x, final_y, duration)
        good = status[take] == adv.ACTIVE
        rows = take[good]
        lon[rows, j+1], lat[rows, j+1] = final_x[good], final_y[good]
        accepted[rows] = j+1
        seconds[rows] = now+duration[good]
        done = rows[seconds[rows] == last[rows]]
        status[done] = np.where(last[done] == adv.HORIZON, adv.HOUR_STOP, adv.LOW_STOP)
    if (status == adv.ACTIVE).any() or not np.array_equal(seconds, np.minimum(accepted*step, last)):
        raise ValueError("Angular integration incomplete")
    return adv.Tracks(lon, lat, accepted, status, seconds)


def shifted(minutes):
    hour, height, rate = adv.declare()
    return hour+minutes/60., height, rate


def clipped(x, y, tracks, launches, start, stop, step, centre):
    """Intersect in time first, then minimize distance over each accepted projected segment."""
    initial = launches[0]*3600
    # Account for every row, including a zero-duration launch or a stopped path.
    eligible = (tracks.steps > 0) & (initial <= stop) & (initial+tracks.seconds >= start)
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return rows, np.empty(0), np.empty(0)
    X, Y = x[rows]-centre[0], y[rows]-centre[1]
    diff_x, diff_y = np.diff(X, axis=1), np.diff(Y, axis=1)
    xx, yy = X[:, :-1], Y[:, :-1]
    elapsed = np.arange(xx.shape[1])*step
    t0 = initial[rows, None]+elapsed
    dt = np.minimum(step, tracks.seconds[rows, None]-elapsed)
    valid = (dt > 0) & (t0 <= stop) & (t0+dt >= start)
    left = np.maximum((start-t0)/np.maximum(dt, 1.), 0.)
    right = np.minimum((stop-t0)/np.maximum(dt, 1.), 1.)
    square = diff_x**2+diff_y**2
    t = np.divide(-xx*diff_x-yy*diff_y, square, out=np.zeros_like(square), where=square > 0)
    t = np.clip(t, left, right)
    distance = np.where(valid, np.hypot(xx+t*diff_x, yy+t*diff_y), np.inf)
    i, j = np.arange(len(rows)), np.argmin(distance, axis=1)
    delay = elapsed[j]+t[i, j]*dt[i, j]
    absolute = initial[rows]+delay
    if (not np.isfinite(distance[i, j]).all() or np.any(absolute < start-1.e-6)
            or np.any(absolute > stop+1.e-6)):
        raise ValueError("Time-clipped minimum invalid")
    return rows, distance[i, j], delay


def windows():
    for record in read_csv(mod.SOURCE/"granules.csv"):
        if "2008-05-27" <= record["start_utc"][:10] <= "2008-05-30":
            def offset(field):
                t = datetime.fromisoformat(record[field].removesuffix("Z"))
                return (t-wind.START).total_seconds()
            yield record["image_id"], record["start_utc"], offset("start_utc"), offset("end_utc")


def during(label, trajectory, launches, step):
    x, y = encounter.projected_tracks(trajectory)
    centre = domain.PROJECT.transform(*weather.VILLAGE)
    summaries, approaches = [], []
    for image, stamp, t0, t1 in windows():
        selected, gap, delay = clipped(x, y, trajectory, launches, t0, t1, step, centre)
        tag = dict(method=label, image_id=image, start_utc=stamp)
        minimum = gap.min() if len(gap) else ""
        descending = launches[2][selected] > 0
        hits = gap <= 2000.
        summaries.append(dict(**tag, active=len(selected), min_distance_m=minimum,
                              **{f"within_{d}m": int((gap <= d).sum()) for d in encounter.CIRCLES},
                              constant=int((hits & ~descending).sum()), descending=int((hits & descending).sum())))
        for i, d, elapsed in zip(selected, gap, delay, strict=True):
            approaches.append(dict(**tag, attempt=int(i), closest_m=d, closest_elapsed_s=elapsed,
                                  closest_altitude_m=launches[1][i]-elapsed*launches[2][i]))
    return summaries, approaches

def baseline():
    receipt = json.loads((wind.OUT/"encounters.json").read_bytes())
    if (wind.digest(wind.OUT/"PHASE.md") != PLAN
            or receipt["script_sha256"] != wind.digest(Path(encounter.__file__))
            or receipt["track_sha256"] != adv.run(wind.OUT/"tracks", verify=True)):
        raise ValueError("Changed phase design or initial tracking")
    for key, digest in receipt["sha256"].items():
        if digest != wind.digest(wind.OUT/key):
            raise ValueError(f"Changed baseline file {key}")
    mod.run(verify=True)
    return pd.read_csv(wind.OUT/"attempts.csv.gz")


def build():
    started = time.process_time()
    old = baseline()
    terrain, named = domain.read()
    profile = adv.Profile(wind.read())
    places = list(domain.centres(named))
    marks, outcomes, windows_all, clipped_all = [], [], [], []
    attempts, distances, tracks, comparisons = {}, {}, {}, []
    for label, (minutes, step, saved) in TESTS.items():
        launches = shifted(minutes)
        code = "hourly" if step == 60 else "half-step"
        if saved:
            body = (wind.OUT/"tracks"/(saved+".npz")).read_bytes()
        elif label.startswith("angular"):
            body = adv.packed(angular(profile, terrain, step, launches))
        else:
            body = adv.packed(adv.trace(profile, terrain, False, 1, step, launches=launches))
        tracks[label] = sha256(body).hexdigest()
        trajectory = adv.unpack(BytesIO(body), step, launches=launches)
        frame, gaps = encounter.attempts(code, places, trajectory)
        if saved:
            pd.testing.assert_frame_equal(frame, old[old.method == saved].reset_index(drop=True),
                                          rtol=1.e-11, atol=1.e-8, check_dtype=False)
        frame["method"] = label
        if minutes:
            # All shifts are within the original UTC (and local) clock hour.
            frame["utc"] = frame.utc.str.replace(":00Z", f":{minutes:02d}Z", regex=False)
            if not frame.utc.str.endswith(f":{minutes:02d}Z").all():
                raise ValueError("Unexpected launch clock")
        attempts[label], distances[label] = frame, gaps
        status, matches = encounter.summaries(label, frame, gaps, places)
        marks.extend(status)
        outcomes.extend(matches)
        if label.startswith("phase"):
            summary, detail = during(label, trajectory, launches, step)
            windows_all.extend(summary)
            clipped_all.extend(detail)
        print(label, "cpu", round(time.process_time()-started, 3), flush=True)
    for original, alternative in (("phase-00", "angular-60"), ("geodesic-30", "angular-30"),
                                  ("angular-60", "angular-30")):
        row = encounter.contrast(attempts[original], attempts[alternative], alternative,
                                 distances[original], distances[alternative])
        comparisons.append(dict(reference=original, **row))
    frames = [attempts[name] for name, (_, _, saved) in TESTS.items() if not saved]
    files = {"attempts.csv.gz": csv_table(pd.concat(frames, ignore_index=True), compress=True),
             "matches.csv.gz": csv_table(outcomes, compress=True),
             "termination.csv": csv_table(marks), "windows.csv": csv_table(windows_all),
             "during.csv.gz": csv_table(clipped_all, compress=True),
             "angular.csv": csv_table(comparisons)}
    receipt = dict(plan_sha256=PLAN, script_sha256=wind.digest(Path(__file__)),
                   principal_sha256=wind.digest(wind.OUT/"encounters.json"),
                   granules_sha256=mod.GRANULES, track_sha256=tracks,
                   sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    return {**files, "phase.json": json_bytes(receipt)}


def verify(folder=OUT):
    packet = json.loads((folder/"phase.json").read_text())
    if (packet["script_sha256"] != wind.digest(Path(__file__)) or packet["granules_sha256"] != mod.GRANULES
            or packet["plan_sha256"] != PLAN or wind.digest(wind.OUT/"PHASE.md") != PLAN
            or packet["principal_sha256"] != wind.digest(wind.OUT/"encounters.json")
            or set(packet["track_sha256"]) != set(TESTS)):
        raise ValueError("Changed phase manifest")
    for name, digest in packet["sha256"].items():
        if wind.digest(folder/name) != digest:
            raise ValueError(f"Changed phase result {name}")
    return packet


def run(folder=OUT, *, check=True, replay=False):
    if not check or replay:
        for name, body in build().items():
            if check:
                if (folder/name).read_bytes() != body:
                    raise ValueError(f"Phase replay differs for {name}")
            else:
                folder.mkdir(exist_ok=True, parents=True)
                (folder/name).write_bytes(body)
    verify(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.output, check=args.verify, replay=args.replay)
