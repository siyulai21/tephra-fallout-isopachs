"""Inventory rain gauges near Chumildén without distributing the observations.

The private cache holds two Zenodo archives. Publish factual station
metadata and coverage checks only, with site and day alignment preserved.
"""
import argparse
import csv
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from hashlib import file_digest, sha256
from io import StringIO
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

from benchmarks import andes_chaiten_rain as rain
from benchmarks.andes_chaiten_rain import DATES, GEOD, weather
from benchmarks.european_airfall import json_bytes

OUT = rain.OUT / "stations"
SOURCE = rain.SOURCE / "stations"
LIMIT = 80_000
PLANS = {
    "STATIONS.md": "d8a53b4d642ac85cf07656eb4e6d50e81adc1bd45d1f326efcc88841468a6a3a",
    "DMC.md": "10011cbd80482ecdb2080eedb53f611d8ae21bf1215ea8c82ead2876c7c787bb",
}
DAILY = "cr2_prDaily_2023.txt"
META = "METADATA_valid_20250718_pp.csv"
STORMS = "obs_stns_series_vf.zip"
EDITION = {
    DAILY: ("16989768", "a5887d0165e9807f7468fc9b3955818bc72f38951ea27816366d8aa89521ddc7"),
    META: ("14888350", "466ee301d6e57df80cb45532dcd884f5600d0deeb944bb8934b109c1c10f7a93"),
    STORMS: ("14888350", "c9b785e1a65b4c34583973a8920e974bac188c4848bf86dea4755cb0850eca73"),
}
# Matched by agency, name, altitude and coordinates rounded to the nearest minute.
# Check all four against the printed table. Only the first two qualify for the
# registered radius-limited extension to the gridded product comparisons.
LINKS = {"10901002": "Castro", "10610001": "Hornopirén",
         "11023001": "Río Frio", "11043001": "Marín Balmaceda"}
METADATA = ("codigo_estacion", "institucion", "fuente", "nombre", "altura",
            "latitud", "longitud", "codigo_cuenca", "nombre_cuenca",
            "codigo_sub_cuenca", "nombre_sub_cuenca", "inicio_observaciones",
            "fin_observaciones", "cantidad_observaciones", "inicio_automatica")


def source_files(root):
    for name, (_, expected) in EDITION.items():
        with (root/name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Different daily gauge archive {name}")


def distance(lon, lat):
    az, _, metres = GEOD.inv(*rain.POINTS["village"], float(lon), float(lat))
    if not 0 <= metres < 20_100_000:
        raise ValueError("Invalid station coordinates")
    return metres, round(az % 360, 4)


def station_rows(path):
    """Retain literal header metadata and the complete study interval by station code."""
    with path.open("r", encoding="utf8", newline="") as f:
        records = csv.reader(f)
        head = list(islice(records, len(METADATA)))
        if tuple(r[0] for r in head) != METADATA or any(len(r) != 887 for r in head):
            raise ValueError("Changed CR2 observation record")
        mapping = {}
        for i, values in enumerate(zip(*head, strict=True)):
            if i == 0:
                continue
            r = dict(zip(METADATA, values, strict=True))
            key = r["codigo_estacion"]
            metres, bearing = distance(r["longitud"], r["latitud"])
            if metres <= LIMIT or key in LINKS:
                if key in mapping:
                    raise ValueError("Repeated observation series")
                mapping[key] = (i, dict(column_1based=i+1, **r, distance_m=round(metres, 3),
                                         bearing_deg=bearing, in_radius=metres <= LIMIT,
                                         printed_gauge=LINKS.get(key, "")))
        if len(mapping) != 11 or LINKS.keys()-mapping.keys():
            raise ValueError("Unexpected station screen")
        # By orientation and the literal 1900-01-01 epoch. Verify every requested
        # label and row width before interpreting values. Full archive digest pinned.
        f.seek(0)
        first = (DATES[0]-date(1900, 1, 1)).days+len(METADATA)
        period = list(csv.reader(islice(f, first, first+len(DATES))))
        if (any(len(r) != 887 for r in period)
                or [date.fromisoformat(r[0]) for r in period] != list(DATES)):
            raise ValueError("Unexpected date sequence")
    survey = []
    observations = {}
    for key, (i, record) in mapping.items():
        values = [None if r[i] == "-9999" else D(r[i]) for r in period]
        if any(not 0 <= z <= 1000 for z in values if z is not None):
            raise ValueError("Inspect units, special values or extremes")
        valid = [day for day, z in zip(DATES, values, strict=True) if z is not None]
        survey.append(dict(**record, present_may=sum(day.month == 5 for day in valid),
                           present_june_to_5=sum(day.month == 6 for day in valid),
                           first_study_day=min(valid, default=""), last_study_day=max(valid, default="")))
        observations[key] = values
    return sorted(survey, key=lambda r: r["distance_m"]), observations


def extremes(root):
    """Every series at each nearby station, including short series and absent durations."""
    with (root/META).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1255:
        raise ValueError("Changed storm archive station catalogue")
    events = []
    with ZipFile(root/STORMS) as z:
        names = set(z.namelist())
        for r in rows:
            metres, az = distance(r["lon"], r["lat"])
            if metres > LIMIT:
                continue
            for h in (12, 24, 48, 72):
                member = f"obs_stns_series_v2/{h}/{r['codigo']}.csv"
                dates = []
                if member in names:
                    records = csv.reader(StringIO(z.read(member).decode("utf8")))
                    if next(records) != ["Inicio_bloque", *map(str, range(h))]:
                        raise ValueError("Changed storm duration")
                    for row in records:
                        if len(row) != h+1:
                            raise ValueError("Incomplete storm row")
                        dates.append(datetime.fromisoformat(row[0]))
                end = [d+timedelta(hours=h) for d in dates]
                # An extra day on either side protects against uncertain time labels.
                overlaps = sum(d.date() <= DATES[-1]+timedelta(days=1)
                               and e.date() >= DATES[0]-timedelta(days=1)
                               for d, e in zip(dates, end, strict=True))
                if overlaps:
                    raise ValueError("Review candidate storms before excluding the archive")
                events.append(dict(**r, distance_m=round(metres, 3), bearing_deg=az, duration_h=h,
                                   series_present=member in names, storms=len(dates),
                                   first_start=min(dates, default=""), last_start=max(dates, default=""),
                                   near_period=overlaps))
    if len(events) != 13*4:
        raise ValueError("Unexpected number of storm series")
    return sorted(events, key=lambda r: (r["distance_m"], r["duration_h"]))


def eligible(survey):
    return {r["codigo_estacion"]: (float(r["longitud"]), float(r["latitud"]))
            for r in survey if r["in_radius"] and (r["present_may"] or r["present_june_to_5"])}


def save(files, folder, verify):
    for name, content in files.items():
        path = folder/name
        if verify:
            if content != path.read_bytes():
                raise ValueError(f"Changed station archive result {name}")
        else:
            folder.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)


def run(*, root=None, verify=True):
    for name, digest in PLANS.items():
        if sha256((rain.OUT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed gauge protocol")
    if root:
        source_files(root)
        survey, _ = station_rows(root/DAILY)
        files = {"inventory.csv": weather.csv_data(survey),
                 "storm-coverage.csv": weather.csv_data(extremes(root))}
    elif verify:
        files = {k: (SOURCE/k).read_bytes() for k in ("inventory.csv", "storm-coverage.csv")}
        daily = list(csv.DictReader(StringIO(files["inventory.csv"].decode("utf-8"))))
        storms = list(csv.DictReader(StringIO(files["storm-coverage.csv"].decode("utf-8"))))
        if len(daily) != 11 or len(storms) != 52:
            raise ValueError("Incomplete screening table")
        for row in daily+storms:
            lon, lat = (("longitud", "latitud") if row in daily else ("lon", "lat"))
            metres, bearing = distance(row[lon], row[lat])
            if round(metres, 3) != float(row["distance_m"]) or bearing != float(row["bearing_deg"]):
                raise ValueError("Station distance mismatch")
    else:
        raise ValueError("Supply both station archives")
    files["availability.json"] = json_bytes({
        "radius_m": LIMIT, "centre_geonames": "3884914", "plans": PLANS,
        "originals": {name: {"sha256": digest, "zenodo": number,
                             "url": f"https://zenodo.org/api/records/{number}/files/{name}/content"}
                      for name, (number, digest) in EDITION.items()},
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "outputs": {name: sha256(b).hexdigest() for name, b in files.items()}})
    save(files, SOURCE, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(root=args.originals, verify=args.verify)
