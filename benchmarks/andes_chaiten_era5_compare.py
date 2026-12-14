"""Geographically aligned ERA5 screens for the missing Chumildén direction."""
import argparse
from datetime import timedelta
from hashlib import sha256

import numpy as np
import pandas as pd

from benchmarks import andes_chaiten_era5 as arc
from benchmarks import andes_chaiten_transport as coarse
from benchmarks import andes_chaiten_weather as weather
from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import GEOD, VENT
from benchmarks.european_airfall import json_bytes

OUT = arc.OUT
G = 9.80665
X = .25*arc.LON-360.
Y = 90.-.25*arc.LAT
AXIS = np.c_[np.tile(X, len(Y)), np.repeat(Y, len(X))]
POSITIONS = dict(vent=VENT, midpoint=GEOD.npts(*VENT, *weather.VILLAGE, 1)[0], village=weather.VILLAGE)
BANDS = {"850-700-600": (850, 700, 600), "850-700-650": (850, 700, 650)}
TESTS = ("narrow", "broad", "within10", "entity", "locality")
COLUMNS = ("above", "directed", "ge2", *TESTS, *(s+"_ge2" for s in TESTS))


def extracts():
    """Require the full prescribed rectangular array, including the time-limited geopotential."""
    arc.verify()
    schedule = [(arc.EPOCH+timedelta(hours=n)).isoformat(timespec="minutes")+"Z" for n in arc.schedule()]
    frame = pd.read_csv(arc.SOURCE / "era5.csv.gz")
    index = pd.MultiIndex.from_product([schedule, arc.LEVELS, Y, X], names=["utc", "hpa", "lat", "lon"])
    if not frame.set_index(index.names).index.equals(index):
        raise ValueError("Missing ERA5 times, levels or grid cells")
    shape = (len(schedule), len(arc.LEVELS), len(AXIS))
    data = {name: frame[name].to_numpy().reshape(shape) for name in ("u", "v", "z", "surface_pa")}
    pressure = data["surface_pa"]
    if (not np.isfinite([data[k] for k in ("u", "v", "surface_pa")]).all()
            or not np.all(pressure == pressure[:, 0:1])
            or not np.all((pressure > 40000) & (pressure < 110000))):
        raise ValueError("Missing or implausible pressure support")
    z = np.asarray(["z" in v for v in arc.schedule().values()])
    if not np.isfinite(data["z"][z]).all() or not np.isnan(data["z"][~z]).all():
        raise ValueError("Unexpected geopotential coverage")
    return schedule, data


def weights(position, method):
    """Interpolate u and v by the same weights. Do not interpolate wind angles."""
    x, y = position
    if not X.min() <= x <= X.max() or not Y.min() <= y <= Y.max():
        raise ValueError("Location outside ERA5 extract")
    distance = np.abs(AXIS-position)/.25
    if method == "nearest":
        weight = np.zeros(len(AXIS))
        weight[np.argmin((distance**2).sum(axis=1))] = 1.
    elif method == "bilinear":
        weight = np.maximum(1-distance, 0.).prod(axis=1)
    else:
        raise ValueError("Unknown sampler")
    if not np.isclose(weight.sum(), 1., atol=1.e-12, rtol=0.):
        raise ValueError("Incomplete interpolation")
    return weight


def sample(schedule, data):
    grid = pd.MultiIndex.from_product([schedule, arc.LEVELS, range(len(AXIS))],
                                      names=["utc", "hpa", "cell"]).to_frame(index=False)
    for k, values in data.items():
        grid[k] = values.ravel()
    grid["method"] = "grid"
    grid["position"] = grid.cell.astype(str)
    fields = [grid.drop(columns="cell")]
    locations = []
    for method in ("nearest", "bilinear"):
        for name, coords in POSITIONS.items():
            w = weights(coords, method)
            table = pd.MultiIndex.from_product([schedule, arc.LEVELS],
                                               names=["utc", "hpa"]).to_frame(index=False)
            for k in ("u", "v", "z"):
                table[k] = (data[k] @ w).ravel()
            # Suppress a direction if *any* contributing cell would be underground.
            table["surface_pa"] = data["surface_pa"][:, :, w > 0].min(axis=2).ravel()
            fields.append(table.assign(method=method, position=name))
            for i in np.flatnonzero(w):
                lon, lat = AXIS[i]
                locations.append(dict(method=method, position=name, lon=coords[0], lat=coords[1],
                                      cell=i, node_lon=lon, node_lat=lat, weight=w[i],
                                      distance_km=GEOD.inv(*coords, lon, lat)[2]/1000))
    return pd.concat(fields, ignore_index=True), pd.DataFrame(locations)


def classify(frame, spans):
    active = frame.surface_pa > frame.hpa*100
    speed = np.hypot(frame.u, frame.v)
    flow = np.degrees(np.arctan2(frame.u, frame.v)) % 360
    result = coarse.classify(speed, flow, active)
    angle = flow.where(result["directed"])
    delta = coarse.delta(angle)
    result["within10"] = abs(delta) <= 10.
    for name in ("entity", "locality"):
        result[name] = delta.between(*spans[name])
    for name in TESTS:
        result[name+"_ge2"] = result[name] & result["ge2"]
    return frame.assign(above=active, height_m=frame.z/G, speed=speed.where(active), towards=angle,
                        angular_error=delta, **result).drop(columns="z")


def dates(frame):
    day = frame.utc.map(coarse.day_index(frame.utc))
    return frame.assign(local_day=day, period=coarse.period(day),
                        schedule=np.where(frame.utc.str.endswith("T12:00Z"), "daily-12", "extra"))


def agreement(points, background, band, layers):
    """At one column require all three layers. Count columns satisfying the criterion."""
    view = points[points.hpa.isin(layers)]
    if len(view) != 67*55*3:
        raise ValueError("Missing candidate vectors")
    keys = ["utc", "method", "position"]
    match = view.groupby(keys, sort=False)[list(COLUMNS)].all().reset_index()
    if layers == BANDS["850-700-600"]:
        # This extra row requires simultaneous agreement of the two nearest coarse
        # cells plus all three ERA5 positions. Every method has one such test per time.
        both = background[background.hpa.isin(layers)].groupby("utc")[list(COLUMNS)].all()
        by_time = match[match.method != "grid"].groupby(["utc", "method"])[list(COLUMNS)].all()
        test = by_time & both.reindex(by_time.index, level="utc")
        extra = test.reset_index()
        extra["method"] += "+coarse"
        match = pd.concat([match, extra.assign(position="joint")], ignore_index=True)
    result = coarse.sums(match, ["utc", "method"], COLUMNS)
    return dates(result.assign(band=band))

def background():
    weather.run()
    if west.digest(weather.OUT / "weather.sha256") != coarse.INVENTORY:
        raise ValueError("Changed coarse-wind source")
    levels = list(coarse.CORE)
    rows = coarse.pressure()
    both = rows[(rows.cell == "nearest") & rows.level.isin(levels)].copy()
    if len(both) != 136*2*3 or not both.above.all():
        raise ValueError("Incomplete comparison columns")
    both["hpa"] = both.level.astype(int)
    return both[["utc", "hpa", "surface_pa", "u", "v"]].assign(z=np.nan)


def totals(frame):
    keys = ["period", "schedule", "method", "band"]
    result = frame.copy()
    for field in COLUMNS:
        result[field] = result[field] == result.records
    return coarse.sums(result, keys, COLUMNS)


def build():
    schedule, data = extracts()
    points, locations = sample(schedule, data)
    spans = coarse.area_offsets()
    points = classify(points, spans)
    sites = dates(points[points.method != "grid"])
    grid = dates(coarse.sums(points[points.method == "grid"], ["utc", "hpa"], COLUMNS))
    observed = classify(background(), spans)
    slots = pd.concat([agreement(points, observed, band, levels) for band, levels in BANDS.items()],
                      ignore_index=True)
    # Preserve site-specific successes and failures. Nearest and interpolated
    # positions are coupled and may refer to the same model cell.
    summaries = {"weights": locations, "sites": sites, "grid": grid, "columns": slots, "totals": totals(slots)}
    files = {(OUT / f"{name}.csv"): value.to_csv(index=False, float_format="%.8g", lineterminator="\n").encode()
             for name, value in summaries.items()}
    receipt = dict(plan_sha256=arc.PLAN, archive_sha256=west.digest(arc.SOURCE / "archive.json"),
                   coarse_weather_sha256=coarse.INVENTORY, flow_to_degrees=weather.BEARING, positions=POSITIONS,
                   modern_census_vertex_offsets_deg=spans, utc_offset_hours=-4, bands_hpa=BANDS,
                   sha256={p.name: sha256(v).hexdigest() for p, v in files.items()})
    return {**files, OUT / "comparison.json": json_bytes(receipt)}


def run(verify=True):
    for target, payload in build().items():
        if verify:
            if target.read_bytes() != payload:
                raise ValueError(f"Changed ERA5 screen at {target.name}")
        else:
            target.write_bytes(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
