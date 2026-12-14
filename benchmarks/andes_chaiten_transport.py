"""Check the dated wind evidence against the Chumildén bearing, without fitting fallout."""
import argparse
from datetime import date, datetime, timedelta
from hashlib import sha256

import numpy as np
import pandas as pd
from shapely import get_coordinates

from benchmarks import andes_chaiten_weather as weather
from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import GEOD, VENT
from benchmarks.european_airfall import json_bytes

OUT = weather.OUT
START = date(2008, 5, 2)
VISIT = date(2008, 6, 2)
END = date(2008, 6, 4)
CORE = ("850", "700", "600")
DIRECTIONS = ("narrow", "broad", "narrow_ge2", "broad_ge2")
INVENTORY = "9222f2e5d75e809ed3828bb0d840cc90e36d8ba992de0b217c3e3fb9a9446d0f"
PLAN = OUT.parent / "PLAN.md"


def area_offsets():
    """Exploratory. Angular span of modern census vertices as seen from the vent."""
    limits = {}
    for key, polygon in west.census().items():
        if key == "label":
            continue
        x, y = get_coordinates(polygon).T
        az = GEOD.inv(np.full_like(x, VENT[0]), np.full_like(y, VENT[1]), x, y)[0]
        offset = (az-weather.BEARING+180) % 360-180
        limits[key] = [round(float(v), 6) for v in (offset.min(), offset.max())]
    return limits


def day_index(utc):
    return {s: weather.chile_day(datetime.fromisoformat(s.removesuffix("Z"))) for s in pd.unique(utc)}


def period(days):
    return np.where(days <= VISIT, "through-visit", "after-visit")


def delta(angle):
    return (angle-weather.BEARING+180) % 360-180


def vector_box(u, v, su, sv, halfwidth=22.5):
    """Stress 20CR means using ± one component spread. No Gaussian assumption.

    A rectangle lies within a convex wedge iff all corners do. Test its minimum
    norm separately, as the region outside the minimum-speed circle is nonconvex.
    """
    corners = [abs(delta(np.degrees(np.arctan2(u+i*su, v+j*sv)))) <= halfwidth
               for i in (-1, 1) for j in (-1, 1)]
    lows = np.hypot(np.maximum(abs(u)-su, 0), np.maximum(abs(v)-sv, 0))
    return np.all(corners, axis=0) & (lows >= 2.-1e-12)


def classify(speed, angle, above):
    usable = (speed > 0) & above
    fast = (speed >= 2.-1e-12) & usable
    off = delta(angle)
    narrow, broad = usable & (abs(off) <= 22.5), usable & (abs(off) <= 45)
    return dict(calm=above & (speed == 0), directed=usable, ge2=fast, narrow=narrow, broad=broad,
                narrow_ge2=narrow & fast, broad_ge2=broad & fast)


def pressure():
    frame = pd.read_csv(weather.FILES[0])
    if len(frame) != len(weather.TIME)*len(weather.CELLS)*(17+24+2):
        raise ValueError("Different pressure data")
    height = pd.to_numeric(frame.level.where(frame.level != "sig995"))
    above = height.isna() | (height*100 < frame.surface_pa)
    speed = np.hypot(frame.u, frame.v)
    flow = np.degrees(np.arctan2(frame.u, frame.v)) % 360
    day = frame.utc.map(day_index(frame.utc))
    info = classify(speed, flow, above)
    frame = frame.assign(speed=speed, towards=flow.where(info["directed"]), above=above,
                         local_day=day, period=period(day), **info)
    frame["angular_error"] = delta(frame.towards)
    frame["within10_ge2"] = frame.ge2 & (abs(frame.angular_error) <= 10)
    frame["box_ge2"] = frame.above & vector_box(frame.u, frame.v, frame.su, frame.sv)
    for key, endpoints in area_offsets().items():
        frame[key+"_ge2"] = frame.ge2 & frame.angular_error.between(*endpoints)
    return frame[day.between(START, END)].copy()


def sums(frame, keys, fields):
    group = frame.groupby(keys, sort=False, dropna=False)
    result = group[list(fields)].sum().astype(int)
    result.insert(0, "records", group.size())
    return result.reset_index()


def pressure_tables(frame):
    centre = frame[frame.cell == "nearest"]
    levels = ("sig995", "925", "900", *CORE, "500")
    variables = ["above", "calm", "directed", "ge2", *DIRECTIONS, "within10_ge2", "entity_ge2",
                 "locality_ge2", "box_ge2"]
    selected = centre[centre.level.isin(levels)]
    daily = sums(selected, ["local_day", "product", "level"], variables)
    grouped = sums(frame, ["period", "product", "cell", "lon", "lat", "level"], variables)
    for df in (daily, grouped):
        df["box_ge2"] = df["box_ge2"].astype("Int64")
        df.loc[(df["product"] != "20CRv2") | (df.level == "sig995"), "box_ge2"] = pd.NA
    fields = ["height_m", "speed", "towards", "angular_error", "narrow_ge2", "broad_ge2",
              "within10_ge2", "entity_ge2", "locality_ge2"]
    key = ["utc", "local_day", "level"]
    common = centre[centre.level.isin(CORE)]
    if (not common.above.all() or common.duplicated(["product", *key]).any()
            or common["level"].nunique() != len(CORE)):
        raise ValueError("Missing pressure support for the three-layer comparison")
    a, b = [common[common["product"] == p].set_index(key) for p in weather.PARAMETERS]
    keep = ["su", "sv", "box_ge2"]
    linked = a[fields].add_prefix("ncep_").join(b[fields].add_prefix("c2_")).join(b[keep])
    if len(linked) != 34*4*len(CORE):
        raise ValueError("Incomplete alignment")
    if linked[["ncep_speed", "c2_speed", "su", "sv"]].isna().any().any():
        raise ValueError("Missing paired reanalysis vectors")
    for condition in ("narrow_ge2", "broad_ge2", "within10_ge2", "entity_ge2", "locality_ge2"):
        linked["both_"+condition] = linked["ncep_"+condition] & linked["c2_"+condition]
    linked["both_with_box"] = linked.both_narrow_ge2 & linked.box_ge2
    dates = linked.reset_index()
    pairs = sums(dates, ["utc", "local_day"], [k for k in linked if k.startswith("both_")])
    return {"pressure-days": daily, "pressure-total": grouped, "paired-layers": dates, "paired-slots": pairs}


def era_tables():
    d = pd.read_csv(weather.FILES[1])
    if (len(d) != 4*len(weather.HOURS) or d.duplicated(["position", "utc"]).any()
            or sorted(d.position.unique()) != sorted(weather.METEO.values())):
        raise ValueError("Missing or duplicated hourly data")
    day = d.utc.map(day_index(d.utc))
    series = []
    for z in (10, 100):
        speeds = d[f"wind_speed_{z}m"]
        flow = (d[f"wind_direction_{z}m"] + 180) % 360
        flags = classify(speeds, flow, np.ones(len(d), bool))
        series.append(d[["utc", "position", "lon", "lat"]].assign(
            height_m=z, local_day=day, speed=speeds, towards=flow.where(flags["directed"]), **flags))
    wind = pd.concat(series, ignore_index=True)
    wind = wind[wind.local_day.between(START, END)]
    fields = ["calm", "directed", "ge2", *DIRECTIONS]
    daily = sums(wind, ["position", "height_m", "local_day"], fields)
    # Open-Meteo describes ERA5 wind_gusts_10m as instant. Its preceding-hour
    # gust note applies to CERRA. Retain both conventions as a boundary check.
    direct = d.assign(local_day=day)
    direct = direct[direct.local_day.between(START, END)]
    keys = ["position", "local_day"]
    gust = direct.groupby(keys).agg(
        samples=("wind_gusts_10m", "size"), peak_gust_10m_mps=("wind_gusts_10m", "max")).reset_index()
    # Rain and precipitation sums refer to the preceding hour. Midnight local
    # therefore supplies the final hour of the day that just ended.
    prior = {t: weather.chile_day(datetime.fromisoformat(t.removesuffix("Z"))-timedelta(seconds=1))
             for t in d.utc.unique()}
    wet = d.assign(local_day=d.utc.map(prior))
    wet = wet[wet.local_day.between(START, END)]
    rain = wet.groupby(keys).agg(
        hours=("precipitation", "size"), precipitation_mm=("precipitation", "sum"),
        rain_mm=("rain", "sum"), peak_gust_10m_prior_hour_mps=("wind_gusts_10m", "max")).reset_index()
    rain = rain.merge(gust, how="outer", on=keys, validate="one_to_one")
    if not daily.records.eq(24).all() or not rain.hours.eq(24).all() or not rain.samples.eq(24).all():
        raise ValueError("Incomplete civil-day sample")
    return {"surface-wind": daily, "rain-gust": rain}


def stations():
    observations = pd.read_csv(weather.FILES[2])
    soundings = pd.read_csv(weather.FILES[3])
    if len(observations) != len(weather.DAYS)*len(weather.STATIONS) or len(soundings) != 7*len(weather.DAYS):
        raise ValueError("Different station support")
    if not observations.reports.eq(observations[["calm", "directed", "variable", "missing"]].sum(axis=1)).all():
        raise ValueError("Surface records missing a wind status")
    if ((observations.va_observation+observations.va_tail_only > observations.reports).any()
            or (observations.narrow_ge2 > observations.narrow).any()
            or (observations.narrow > observations.broad).any()):
        raise ValueError("Surface record subcounts exceed totals")
    daily = soundings.assign(local_day=soundings.utc.map(day_index(soundings.utc)))
    daily = daily[daily.local_day.between(START, END)]
    bins = daily.assign(period=period(daily.local_day), directed=daily.status == "directed",
                        absent=daily.status == "absent", missing=daily.status == "missing",
                        calm=daily.status == "calm", narrow_ge2=(daily.narrow*daily.ge2).eq(1),
                        broad_ge2=(daily.broad*daily.ge2).eq(1))
    return sums(bins, ["period", "hpa"], ["directed", "calm", "absent", "missing", "ge2", *DIRECTIONS])


def build():
    weather.run()
    if west.digest(OUT / "weather.sha256") != INVENTORY:
        raise ValueError("Changed wind extracts")
    aloft = pressure()
    data = dict(**pressure_tables(aloft), **era_tables(), soundings=stations())
    calculated = {(OUT / f"{key}.csv"): frame.to_csv(index=False, float_format="%.7g", lineterminator="\n").encode()
                  for key, frame in data.items()}
    anchors = {}
    for _, row in aloft.loc[aloft.cell == "nearest"].drop_duplicates("product").iterrows():
        k = row["product"]
        anchors[k] = {"longitude": row.lon, "latitude": row.lat}
        for name, start in (("vent", VENT), ("village", weather.VILLAGE)):
            anchors[k][name+"_km"] = round(GEOD.inv(*start, row.lon, row.lat)[-1]/1000, 3)
    evidence = dict(plan_sha256=west.digest(PLAN), weather_sha256=INVENTORY,
                    village_bearing_deg=weather.BEARING, modern_census_vertex_offsets_deg=area_offsets(),
                    core_hpa=[int(x) for x in CORE], first_local_day=str(START), through_visit=str(VISIT),
                    final_local_day=str(END), utc_offset_hours=-4, grid_anchors=anchors,
                    sha256={p.name: sha256(v).hexdigest() for p, v in calculated.items()})
    calculated[OUT / "transport.json"] = json_bytes(evidence)
    return calculated


def run(verify=True):
    for path, body in build().items():
        if verify:
            if path.read_bytes() != body:
                raise ValueError(f"Transport table changed at {path.name}")
        else:
            path.write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
