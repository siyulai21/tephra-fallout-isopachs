"""Recover the DMC study-area climate inventory and coverage contradictions.

The DMC portal is dynamic. The optional raw cache consists of ordinary public
HTML reports saved by the researcher. No login state or verification token is
stored here. Fingerprints cover normalized public table contents.
"""
import argparse
from hashlib import sha256
from html import unescape
from pathlib import Path
import re

from benchmarks import andes_chaiten_rain as rain
from benchmarks.andes_chaiten_stations import LIMIT, PLANS, distance, save
from benchmarks.european_airfall import json_bytes, read_csv

OUT = rain.SOURCE/"dmc"
BASE = "https://climatologia.meteochile.gob.cl/application/"
INVENTORY = (
    ("420004", 60, 125, "RRR24", "420004-125"),
    ("420010", 60, 125, "RRR24", "420010-125"),
    ("420010", 60, 126, "Traza", "420010-126"),
    ("420004", 57, 119, "RRR6", "420004-57-119"),
    ("420004", 57, 120, "Traza", "420004-57-120"),
    ("420004", 28, 60, "dd", "420004-28-60"),
    ("420004", 28, 61, "ff", "420004-28-61"),
    ("420004", 28, 62, "VRB", "420004-28-62"),
)
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def plain(value):
    return " ".join(unescape(re.sub("<[^>]*>", " ", value)).split())


def rows(root, code):
    page = (root/f"rain-dmc-{code}").read_text(encoding="utf8")
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", page, re.S | re.I):
        yield [plain(v) for v in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.S | re.I)]


def integer(value):
    return int(value.replace(",", ""))


def element(r, station):
    code, name, _, start, end, records = r
    return dict(code=station, element=code, label=name, first_year=integer(start),
                last_year=integer(end), observations=integer(records))


def national(root):
    catalogue = [r for r in rows(root, "7001") if len(r) == 9 and r[0].isdigit()]
    if len(catalogue) != 1553 or len(set(r[0] for r in catalogue)) != 1553:
        raise ValueError("Changed DMC climate catalogue")
    online = sum(r[-1] != "Sin información en línea" for r in catalogue)
    nearby = []
    fields = []
    for code, name, owner, lat, lon, alt, wmo, icao, count in catalogue:
        metres, az = distance(lon, lat)
        if metres > LIMIT:
            continue
        lines = list(rows(root, code))
        station = {r[0]: r[1] for r in lines[:10] if len(r) == 2}
        if station["Código Nacional"] != code:
            raise ValueError("Unexpected DMC station file")
        gap = rain.GEOD.inv(float(lon), float(lat), float(station["Longitud"]),
                            float(station["Latitud"]))[2]
        has = []
        for record in lines:
            if len(record) == 6 and record[0] in ("28", "57", "60"):
                e = element(record, code)
                fields.append(e)
                if e["element"] == "60":
                    has.append(e)
        if len(has) > 1:
            raise ValueError("Ambiguous daily series")
        nearby.append(dict(code=code, name=name, owner=owner, latitude=lat, longitude=lon,
                           metres_asl=alt, catalogue_wmo=wmo, catalogue_icao=icao,
                           data_available=count != "Sin información en línea",
                           obs_all="" if count == "Sin información en línea" else integer(count),
                           distance_m=round(metres, 3), bearing_deg=az,
                           station_name=station["Nombre de la Estación"], wmo=station["Código OMM"],
                           icao=station["Código OACI"], station_latitude=station["Latitud"],
                           station_longitude=station["Longitud"], location_difference_m=round(gap, 3),
                           creation_date=station["Fecha de Creación"], lists_daily_rain=bool(has),
                           may_2008_in_year_span=bool(has and has[0]["first_year"] <= 2008 <= has[0]["last_year"])))
    if len(nearby) != 16:
        raise ValueError("Changed DMC inventory geography")
    scope = dict(total=len(catalogue), online=online, radius_m=LIMIT, retained=len(nearby),
                 headerless_sorted_table_sha256=sha256(json_bytes(sorted(catalogue))).hexdigest())
    return sorted(nearby, key=lambda r: r["distance_m"]), sorted(fields, key=lambda r: (r["code"], r["element"])), scope


def coverage(root):
    for code, e, component, symbol, cache_key in INVENTORY:
        series = [r for r in rows(root, cache_key) if r and r[0] == "2008"]
        record, = series
        counts = dict(zip(MONTHS, record[1:-1], strict=True))
        total = integer(record[-1])
        if sum(integer(n) for n in counts.values() if n != ".") != total:
            raise ValueError("Changed DMC monthly counts")
        yield dict(code=code, element=e, component=component, symbol=symbol,
                   cache_key=cache_key, **counts, total=total)


def confirm(root):
    log = [r for r in rows(root, "420004") if len(r) == 2]
    if ["22-05-2012 20:16", "Estación desactivada en Mayo 2008"] not in log:
        raise ValueError("Verify deactivation history")
    if (["16-05-2011 14:55", "Estación ha sido reactivada"] not in log or
            ["24-03-2014 14:59", "Se modifica Latitud y Longitud."] not in log):
        raise ValueError("Verify status changes and historical location")
    for month in ("may", "jun"):
        if "Producto para Usuarios Registrados" not in plain((root/f"rain-dmc-420010-{month}").read_text()):
            raise ValueError("Review current access to Achao")
    reports = [r for r in rows(root, "regional-2008-05-30") if len(r) == 6 and r[0].isdigit()]
    if len(reports) != 36 or not all(r[-1] == "." for r in reports):
        raise ValueError("Unexpected 30 May RE5015 inventory")
    return {"deactivation_note": "420004 May 2008, entered 22 May 2012",
            "status_note": "420004 reactivation entered 16 May 2011",
            "position_note": "420004 latitude and longitude modified 24 March 2014",
            "achao_daily_gate": ["2008-05", "2008-06"],
            "re5015_los_lagos_2008_05_30": {"reported_stations": len(reports), "dots": len(reports)}}


def run(*, root=None, verify=True):
    plan = PLANS["DMC.md"]
    if sha256((rain.OUT/"DMC.md").read_bytes()).hexdigest() != plan:
        raise ValueError("Changed DMC protocol")
    if root:
        inventory, elements, summary = national(root)
        summary.update(confirm(root))
        files = {"inventory.csv": rain.weather.csv_data(inventory),
                 "elements.csv": rain.weather.csv_data(elements),
                 "availability.csv": rain.weather.csv_data(coverage(root)),
                 "coverage.json": json_bytes(summary)}
    elif verify:
        files = {k: (OUT/k).read_bytes() for k in
                 ("inventory.csv", "elements.csv", "availability.csv", "coverage.json")}
        for record in read_csv(OUT/"inventory.csv"):
            metres, az = distance(record["longitude"], record["latitude"])
            if (metres > LIMIT or round(metres, 3) != float(record["distance_m"])
                    or az != float(record["bearing_deg"])):
                raise ValueError("Station distance mismatch")
    else:
        raise ValueError("Pass the external inventory cache")
    receipt = dict(plan_sha256=plan, base=BASE, catalogue="requerimiento/producto/RE7001",
                   site="informacion/fichaDeEstacion/{code}",
                   availability="informacion/inventarioComponentesPorEstacion/{code}/{element}/{component}",
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    files["inputs.json"] = json_bytes(receipt)
    save(files, OUT, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(root=args.originals, verify=args.verify)
