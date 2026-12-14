"""Reproduce the small weather extracts and station diagnostics used for Chumildén.

No international station records are written. Their original observations remain
with NCEI. Run with locally obtained originals for a complete observational replay.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
from scipy.io import netcdf_file

from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import FOLDER, GEOD, VENT, point
from benchmarks.european_airfall import read_csv

SOURCE = FOLDER / "weather"
OUT = west.OUT / "transport/wind"
INVENTORY = "2f55cbd957e5d1e5e9d4e9146a3587a8cced8dd58cfcf371e7c7a5aeb0d47725"
VILLAGE = (-72.81169, -42.5216)
BEARING = GEOD.inv(*VENT, *VILLAGE)[0] % 360
START, STOP = datetime(2008, 5, 1), datetime(2008, 6, 6)
DAYS = tuple(START.date()+timedelta(days=i) for i in range((STOP-START).days))
HOURS = tuple(START+timedelta(hours=i) for i in range(24*len(DAYS)))
TIME = tuple(t for t in HOURS if t.hour % 6 == 0 and t <= datetime(2008, 6, 5, 6))
CELLS = dict(nearest=(0, 0), north=(-1, 0), east=(0, 1), south=(1, 0), west=(0, -1))
PARAMETERS = {"NCEP1": dict(u="ncep", v="vwnd", z="hgt", us="uwndsig", vs="vwndsig", p="nsp"),
              "20CRv2": dict(u="c2uwnd", v="c2vwnd", z="c2hgt", us="c2usig", vs="c2vsig",
                             p="c2sp", su="c2uwnd-s", sv="c2vwnd-s")}
FIELDS = dict(u="uwnd", v="vwnd", z="hgt", us="uwnd", vs="vwnd", p="pres", su="uwnd", sv="vwnd")
METEO = {"era": "vent", "era-vil": "village", "era-mid": "mid", "era-ap": "airfield"}
UNITS = dict(time="iso8601", wind_speed_10m="m/s", wind_direction_10m="°",
             wind_speed_100m="m/s", wind_direction_100m="°", wind_gusts_10m="m/s",
             precipitation="mm", rain="mm", snowfall="cm", temperature_2m="°C", surface_pressure="hPa")
STATIONS = ("857990", "858300", "858320", "858360", "858340")
SOUNDING = "CIM00085799"


@lru_cache(maxsize=1)
def sources():
    path = SOURCE / "originals.csv"
    if west.digest(path) != INVENTORY:
        raise ValueError("Changed retrieval register")
    rows = read_csv(path)
    if len({r["id"] for r in rows}) != len(rows) or any(Path(r["file"]).name != r["file"] for r in rows):
        raise ValueError("Invalid source filenames or identifiers")
    return {r["id"]: r for r in rows}


def data_path(root, key, *, strict=False):
    r = sources()[key]
    p = root / r["file"]
    if strict and west.digest(p) != r["sha256"]:
        raise ValueError(f"Changed archived file {p.name}")
    return p


def csv_data(rows, compressed=False):
    first, *rest = rows
    text = StringIO(newline="")
    out = csv.DictWriter(text, fieldnames=list(first), lineterminator="\n")
    out.writeheader()
    out.writerow(first)
    out.writerows(rest)
    data = text.getvalue().encode()
    if not compressed:
        return data
    buffer = BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as handle:
        handle.write(data)
    return buffer.getvalue()


def chile_day(utc):
    """Input is a timezone-naive UTC datetime. Never consult the host's timezone."""
    t = utc.replace(tzinfo=timezone.utc).astimezone(ZoneInfo("America/Santiago"))
    if t.utcoffset() != timedelta(hours=-4):
        raise ValueError("Review historical civil-time offset for the new period")
    return t.date()


def towards(direction_from):
    if not 0 <= direction_from <= 360:
        raise ValueError("Invalid wind direction")
    return (direction_from+180) % 360


def aligned(direction_to, width=22.5):
    return abs((direction_to-BEARING+180) % 360-180) <= width


def gridded(root, collection):
    """Read NCEP and 20CR grids independently. Never assume common axes or levels."""
    arrays, coord = {}, {}
    for field, key in PARAMETERS[collection].items():
        with netcdf_file(data_path(root, key), "r", mmap=False) as src:
            variables = src.variables
            clock = variables["time"]
            epoch = datetime(1800, 1, 1)
            if clock.units not in (b"hours since 1800-01-01 00:00:0.0", b"hours since 1800-1-1 00:00:0.0"):
                raise ValueError("Unexpected time axis")
            if tuple(epoch+timedelta(hours=float(h)) for h in clock[:]) != TIME:
                raise ValueError("Different reanalysis time subset")
            data = variables[FIELDS[field]]
            dims = ("time", "lat", "lon") if field in ("us", "vs", "p") else ("time", "level", "lat", "lon")
            units = {"z": (b"m",), "p": (b"Pa", b"Pascals")}.get(field, (b"m/s",))
            if data.dimensions != dims or data.units not in units or hasattr(data, "scale_factor"):
                raise ValueError("Unexpected units or packing")
            for dim in dims[1:]:
                x = variables[dim]
                expected = {"lat": b"degrees_north", "lon": b"degrees_east", "level": b"millibar"}
                if x.units != expected[dim]:
                    raise ValueError("Unexpected geographic axes")
                np.testing.assert_array_equal(coord.setdefault(dim, x[:].copy()), x[:])
            # Recover the archives' reported steps after conversion to float32.
            raw = data[:].astype(float)
            decimals = {"p": 0, "z": 0, "su": 2, "sv": 2}.get(field, 1)
            values = raw.round(decimals)
            if not np.isfinite(values).all() or np.max(abs(raw-values)) > .00004:
                raise ValueError(f"New source precision in {key}")
            arrays[field] = values
    lat, lon, levels = coord["lat"], coord["lon"]-360., coord["level"]
    if not ((np.diff(lat) < 0).all() and (np.diff(lon) > 0).all() and (np.diff(levels) < 0).all()):
        raise ValueError("Reanalysis indexing changed")
    row = np.argmin(abs(lat-VENT[1]))
    col = np.argmin(abs(lon-VENT[0]))
    for cell, (di, dj) in CELLS.items():
        i, j = row+di, col+dj
        if i not in range(len(lat)) or j not in range(len(lon)):
            raise ValueError("Missing neighboring grid cell")
        for index, utc in enumerate(TIME):
            vector = {k: x[index, ..., i, j] for k, x in arrays.items()}
            base = dict(product=collection, cell=cell, lon=float(lon[j]), lat=float(lat[i]),
                        utc=utc.isoformat(timespec="minutes")+"Z", surface_pa=int(vector["p"]))
            yield dict(**base, level="sig995", height_m="", u=float(vector["us"]), v=float(vector["vs"]), su="", sv="")
            for k, hpa in enumerate(levels):
                yield dict(**base, level=int(hpa), height_m=int(vector["z"][k]), u=vector["u"][k], v=vector["v"][k],
                           su=vector["su"][k] if "su" in vector else "",
                           sv=vector["sv"][k] if "sv" in vector else "")


def era5(root):
    """Keep the requested positions, returned grid coordinates and elevation distinct."""
    for key, cell in METEO.items():
        row = sources()[key]
        args = parse_qs(urlsplit(row["url"]).query)
        obj = json.loads(data_path(root, key).read_bytes())
        if (args["models"] != ["era5"] or obj["utc_offset_seconds"] or obj["hourly_units"] != UNITS
                or set(obj["hourly"]) != set(UNITS)):
            raise ValueError("Unexpected Open-Meteo model, fields or dates")
        data = obj["hourly"]
        features = [key for key in UNITS if key != "time"]
        groups = zip(HOURS, data["time"], *[data[k] for k in features], strict=True)
        for utc, timestamp, *values in groups:
            if utc != datetime.fromisoformat(timestamp) or not all(math.isfinite(v) for v in values):
                raise ValueError("Missing ERA5 hour or value")
            yield dict(position=cell, request_lon=args["longitude"][0], request_lat=args["latitude"][0],
                       lon=obj["longitude"], lat=obj["latitude"], elevation_m=obj["elevation"],
                       utc=timestamp+"Z", **dict(zip(features, values, strict=True)))


def isd_wind(line):
    """ISD manual pp. 8–9, positions 61–70. Retain only full quality codes 1 and 5."""
    speed = int(line[65:69])
    direction = int(line[60:63])
    if line[69] not in "15" or speed == 9999:
        return "missing", None, None
    if line[64] == "C" or not speed:
        return "calm", None, 0.
    if line[64] == "V":
        return "variable", None, speed/10
    if line[63] not in "15" or not 1 <= direction <= 360:
        return "missing", None, speed/10
    return "directed", towards(direction), speed/10


def ash_code(line):
    """Separate an explicit VA token in the observation from post-pressure text."""
    if not re.search(r"\bVA\b", line):
        return None
    parts = re.split(r"\bQ\d{4}\b", line, maxsplit=1)
    if len(parts) != 2 or line[41:46] not in {"FM-15", "SY-MT"}:
        raise ValueError("Inspect volcanic-ash text manually")
    return "va_observation" if re.search(r"\bVA\b", parts[0]) else "va_tail_only"


def count_wind(c, status, bearing, speed):
    c["reports"] += 1
    c[status] += 1
    if status == "directed":
        c["speed_ge2"] += speed >= 2
        for width in (22.5, 45):
            tag = "narrow" if width == 22.5 else "broad"
            if aligned(bearing, width):
                c[tag] += 1
                c[tag+"_ge2"] += speed >= 2


def isd_days(root):
    """Publish daily summary counts only. Never reissue international ISD records."""
    columns = ("reports", "directed", "calm", "variable", "missing", "speed_ge2", "narrow", "narrow_ge2",
               "broad", "broad_ge2", "va_observation", "va_tail_only", "va_observation_and_narrow_ge2")
    for station in STATIONS:
        bins = {day: Counter() for day in DAYS}
        hours = set()
        with gzip.open(data_path(root, "isd-"+station), "rt", encoding="ascii") as stream:
            for line in stream:
                if not "20080501" <= line[15:23] <= "20080605":
                    continue
                utc = datetime.strptime(line[15:27], "%Y%m%d%H%M")
                if utc in hours or line[4:10] != station:
                    raise ValueError("ISD report identity changed")
                hours.add(utc)
                c = bins[utc.date()]
                status, bearing, speed = isd_wind(line)
                count_wind(c, status, bearing, speed)
                ash = ash_code(line)
                if ash:
                    c[ash] += 1
                    if ash == "va_observation" and status == "directed" and aligned(bearing) and speed >= 2:
                        c["va_observation_and_narrow_ge2"] += 1
        for day, counts in bins.items():
            yield dict(station=station, utc_date=day, **{k: counts[k] for k in columns})


def soundings(root):
    """Read just the relevant 36 days from the updating IGRA period-of-record archive."""
    with ZipFile(data_path(root, "igmon")) as pack:
        name, = pack.namelist()
        if name != SOUNDING+"-data.txt":
            raise ValueError("Different radiosonde station or file format")
        block = pack.read(name)
    marker = ("#"+SOUNDING+" ").encode()
    start = block.index(marker+b"2008 05 01")
    stop = block.index(marker+b"2008 06 06", start)
    return block[start:stop]


def igra_wind(text):
    """Parse fixed-width sounding levels. Missing and QA-removed wind fields stay missing."""
    direction, speed = int(text[40:45]), int(text[46:51])
    if speed in (-9999, -8888):
        return "missing", None, None
    if speed == 0:
        return "calm", None, 0.
    if direction in (-9999, -8888):
        return "missing", None, speed/10
    if speed < 0:
        raise ValueError("Unexpected IGRA speed code")
    return "directed", towards(direction), speed/10


def igra_days(block):
    """Report directional screening by nominal sounding level. No interpolation."""
    lines = iter(block.decode("ascii").splitlines())
    for day in DAYS:
        row = next(lines)
        utc = datetime.strptime(row[13:26], "%Y %m %d %H")
        if (row[:12] != "#"+SOUNDING or utc.date() != day or utc.hour != 12):
            raise ValueError("Check new or missing soundings")
        levels = [next(lines) for _ in range(int(row[32:36]))]
        for hpa in (925, 850, 700, 600, 500, 400, 300):
            found = [t for t in levels if int(t[9:15]) == hpa*100]
            if len(found) > 1:
                raise ValueError("Ambiguous radiosonde level")
            status, angle, speed = igra_wind(found[0]) if found else ("absent", None, None)
            record = dict(utc=utc.isoformat(timespec="minutes")+"Z", release_known=int(row[27:31] != "9999"),
                          hpa=hpa, status=status)
            if status == "directed":
                yield dict(**record, ge2=int(speed >= 2), narrow=int(aligned(angle)), broad=int(aligned(angle, 45)))
            else:
                yield dict(**record, ge2="", narrow="", broad="")
    if next(lines, None) is not None:
        raise ValueError("Additional sounding in the analysis interval")


FILES = (SOURCE / "wind-grids.csv.gz", SOURCE / "surface.csv.gz",
         OUT / "isd-days.csv", OUT / "igra-screen.csv", OUT / "igra-period.sha256")


def extract(root, *, strict=False):
    if strict:
        for key, item in sources().items():
            if item["collection"] in (*PARAMETERS, "ERA5", "ISD", "IGRA"):
                data_path(root, key, strict=True)
    radiosonde = soundings(root)
    return {
        FILES[0]: csv_data((r for name in PARAMETERS for r in gridded(root, name)), compressed=True),
        FILES[1]: csv_data(era5(root), compressed=True),
        FILES[2]: csv_data(isd_days(root)),
        FILES[3]: csv_data(igra_days(radiosonde)),
        FILES[4]: (sha256(radiosonde).hexdigest()+"\n").encode(),
    }


def manifest(data):
    return "".join(f"{sha256(data[file]).hexdigest()}  {file.name}\n" for file in FILES).encode()


def run(root=None, strict=False, verify=True):
    sources()
    if point(west.index("places")["village"]) != tuple(map(str, VILLAGE)):
        raise ValueError("Chumildén reference changed")
    if root is None and (not verify or strict):
        raise ValueError("Supply local originals for full extraction")
    files = extract(root, strict=strict) if root else {path: path.read_bytes() for path in FILES}
    files[OUT / "weather.sha256"] = manifest(files)
    for path, data in files.items():
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Changed weather extraction {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    print("Verified weather inventory" if verify else "Extracted weather series", len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--strict", action="store_true", help="Require exact upstream bytes, including live metadata")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.originals, strict=args.strict, verify=args.verify)
