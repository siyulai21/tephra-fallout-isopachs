"""Check the two 1980 Davis traces without modifying the survey or fitting a field.

Run from the repository root. Optional URI PDF and Washington GNIS replays
require the exact originals pinned in the reinspection source register.
"""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import re
import statistics
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parents[1] / "data"
EVENT = "mount-st-helens-1980"
SOURCE = ROOT / "sources" / EVENT
AUDIT = ROOT / "audits" / EVENT / "reinspection" / "davis"
DURANT = "933cbd6ecc30f8a81a5f26cb17cd6fb553b4800d93b8193503daf1c9eb50751a"
WASHINGTON = "106138d20f657e31dd28806903dd7d4524bd066edade801c3a7659703f3bb6e7"
STATIONS = "81acc2e032413d66bc38c8e90bf4b766cf91598646feb010f13dd36a946a5256"
CUTLER = "54e848d5316156552419310b719cbaf370269815b18cc0eb92652995abbc3c03"
PICKS = "7565b8b3dcc55e62be8a9805b7526fb5991160760bbec7a4a36c7b42957fd1eb"
VECTORS = "a2fd0609aea0592acef2be57ebe0683e03b39e5eb187de8a0a1b9dedce5153a4"
PLACES = "42195516fc8744414036e83da6cc1feb385de69824253cef06a443da75c304f2"
LABELS = "6442528619cbfb62a97f376e6bac6fd9b53f88a1ed307d5cd216f622617250f6"
PLATES = "3c4624ef0626536dc75d262ea53c5899435e17f5cc16c8c38c3a5f70c74a05b5"
RADIUS_KM = 6371.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(file, expected):
    raw = Path(file).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Source changed at {file}")
    return raw


def table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def read(file, expected):
    return list(csv.DictReader(checked(file, expected).decode().splitlines()))


def vector_table(pdf):
    """Read printed paths in the signed page-4 object, in points from page top left."""
    raw = checked(pdf, DURANT)
    match = re.search(rb"\b18 0 obj[^>]*>>\s*stream[\r\n]+", raw)
    require(match, "Missing page 4 object")
    page = zlib.decompress(raw[match.end():]).decode("latin1")
    require(re.findall(r"^.* cm$", page, re.M) == ["1 0 0 1 10 -7.5 cm"], "Page transform")
    xy = r"([\d.]+) ([\d.]+)"
    lines = re.findall(r"(?m)^0.967 w\n"+xy+" m\n"+xy+" l", page)
    out = []
    for i, (a, b, c, d) in enumerate(lines, 1):
        axis = "longitude" if a == c else "latitude"
        require((a == c) != (b == d), "Unexpected tick orientation")
        degree = -123+i if a == c else 35+i
        out.append(dict(feature=axis, ordinal=i, degree=degree,
                        x_pt=f"{10+float(a):.4f}", y_pt=f"{799.5-float(b):.4f}"))
    ordinal = 0
    for symbol in re.findall(r"(?m)^[\d.]+ [\d.]+ m\n(?:[\d. ]+ c\n){4}f$", page):
        numbers = list(map(float, re.findall(r"[\d.]+", symbol)))
        xs, ys = numbers[::2], numbers[1::2]
        x, y = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        if 3.2 < max(xs)-min(xs) < 3.6 and 440 < y < 740:
            ordinal += 1
            out.append(dict(feature="sample", ordinal=ordinal, degree="",
                            x_pt=f"{10+x:.4f}", y_pt=f"{799.5-y:.4f}"))
    require(len(lines) == 14 and ordinal == 33, "Incorrect tick or sample count")
    return table(out)


def place_table(archive):
    with ZipFile(io.BytesIO(checked(archive, WASHINGTON))) as z:
        series = z.read("Text/DomesticNames_WA.txt").decode("utf-8-sig").splitlines()
    keep = ("1506341", "1509099", "1511378", "1511425", "1516950")
    sites = [r for r in csv.DictReader(series, delimiter="|") if r["feature_id"] in keep]
    require(len(sites) == len(keep), "GNIS extract")
    return table([{k: r[k] for k in ("feature_id", "feature_name", "feature_class", "map_name",
                                     "prim_lat_dec", "prim_long_dec", "source_lat_dec",
                                     "source_long_dec")} for r in sites])


def stations():
    raw = checked(SOURCE / "MSH80_location-thickness.txt", STATIONS)
    rows = list(csv.reader(raw.decode().splitlines(), delimiter="\t"))
    require(rows[3][4:9] == ["LAT", "LONG", "MM", "G/CM3", "KG/M2"], "Column order")
    sites = {}
    for line, row in enumerate(rows[5:], 6):
        if not any(row):
            continue
        station = row[0] if row[0] != "RBW" else f"RBW-line{line}"
        require(station not in sites, "Repeated ID")
        values = (row + [""]*3)[6:10]
        sites[station] = dict(line=line, lat=float(row[4]), lon=float(row[5]), zone=row[1],
                              east=row[2], north=row[3], mm=values[0], rho=values[1],
                              variable=values[2], fixed=values[3])
    require(len(sites) == 235, "Station count")
    return sites


def distance(lat, lon, site):
    p, q, u, v = map(math.radians, (lat, lon, site["lat"], site["lon"]))
    h = math.hypot(math.sin((p-u)/2), math.sqrt(math.cos(p)*math.cos(u))*math.sin((q-v)/2))
    return 2 * RADIUS_KM * math.asin(h)


def nearby(lat, lon, sites):
    return sorted((distance(lat, lon, site), key) for key, site in sites.items())


def tick_map(vectors, dimension, axis):
    ticks = [(float(r[axis]), int(r["degree"])) for r in vectors if r["feature"] == dimension]
    slope, base = statistics.linear_regression(*zip(*ticks))
    return slope, base


def sample_links(sites):
    vectors = read(AUDIT / "vectors.csv", VECTORS)
    lon_slope, lon_base = tick_map(vectors, "longitude", "x_pt")
    lat_slope, lat_base = tick_map(vectors, "latitude", "y_pt")
    symbols = [r for r in vectors if r["feature"] == "sample"]
    rows = []
    for label, mark in zip(read(AUDIT / "labels.csv", LABELS), symbols, strict=True):
        require(label["ordinal"] == mark["ordinal"], "Incorrect label order")
        lat = lat_base + lat_slope*float(mark["y_pt"])
        lon = lon_base + lon_slope*float(mark["x_pt"])
        (gap, first), (other, second) = nearby(lat, lon, sites)[:2]
        key = label["nominal_station"]
        site = sites[key]
        davis = key.startswith("JD")
        if davis:
            for i in (2, 3, 4):
                estimate = 2**-float(label[f"phi_{i}"])
                require(abs(estimate - float(label[f"mm_{i}"])) < .0006, "Check modes")
        rows.append(dict(paper=label["paper"], ordinal=mark["ordinal"], nominal_station=key,
                         station_line=site["line"], mm=site["mm"], lat=f"{lat:.6f}", lon=f"{lon:.6f}",
                         assigned_km=f"{distance(lat, lon, site):.3f}",
                         nearest=first, nearest_km=f"{gap:.3f}", second=second, second_km=f"{other:.3f}",
                         mode2_to_depth_ratio=(f"{float(label['mm_2'])/float(site['mm']):.4f}"
                                               if davis else "")))
    return rows


def place_links(sites):
    jd = {k: v for k, v in sites.items() if k.startswith("JD")}
    rows = []
    for row in read(AUDIT / "places.csv", PLACES):
        lat, lon = float(row["prim_lat_dec"]), float(row["prim_long_dec"])
        (gap, first), (other, second) = nearby(lat, lon, jd)[:2]
        rows.append(dict(feature_id=row["feature_id"], feature_name=row["feature_name"],
                         nearest=first, nearest_km=f"{gap:.3f}", second=second,
                         second_km=f"{other:.3f}", jd1_km=f"{distance(lat, lon, jd['JD1']):.3f}",
                         jd21_km=f"{distance(lat, lon, jd['JD21']):.3f}"))
    return rows


def borrowed(sites):
    """Compare all 1980 workbook rows by name and position against the raw file."""
    with ZipFile(io.BytesIO(checked(SOURCE / "Cutler-thickness.xlsx", CUTLER))) as z:
        strings = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    aliases = {"DZ20_U02": "DZ20_UNKNOWN2", "JD_U02": "JD_UNKNOWN2"}
    rows = {}
    for row in sheet.findall(".//{*}row"):
        number = int(row.attrib["r"])
        data = {}
        for cell in row:
            value = cell.findtext("{*}v")
            field = cell.attrib["r"][0]
            data[field] = strings[int(value)] if cell.get("t") == "s" else value
        if number == 1:
            require(tuple(data.values()) == ("Site", "Collector", "Year", "N", "E", "T (mm)", "SE"),
                    "Cutler sheet headers")
        if data["C"] == "1980":
            key = aliases.get(data["A"], data["A"])
            gap = distance(float(data["D"]), float(data["E"]), sites[key])
            require(data["F"] == "0" and key not in rows and gap < .0001, "Cutler row mismatch")
            rows[key] = dict(sheet_row=number, alias=data["A"], mm=data["F"], gap_m=f"{gap*1000:.3f}")
    require(len(rows) == 55, "Count of borrowed rows")
    return rows


def zero_check(sites):
    copies = borrowed(sites)
    rows = []
    for key, site in sites.items():
        var = site["variable"]
        fixed = site["fixed"]
        if not site["mm"]:
            continue
        mm = float(site["mm"])
        if key in copies or mm <= .1 or (var and float(var) == 0) or (fixed and float(fixed) == 0):
            other = copies.get(key, {})
            rows.append(dict(station=key, station_line=site["line"], mm=site["mm"],
                             below_0p05=mm < .05, variable_kg_m2=var, fixed_kg_m2=fixed,
                             cutler_row=other.get("sheet_row", ""), alias=other.get("alias", ""),
                             cutler_mm=other.get("mm", ""), gap_m=other.get("gap_m", "")))
    return rows


def register(pixels, targets, controls):
    """Least-squares similarity from (column, -row) to zone 11 table coordinates in km."""
    centroid = sum(pixels[k] for k in controls)/len(controls)
    origin = sum(targets[k] for k in controls)/len(controls)
    num = sum((targets[k]-origin)*(pixels[k]-centroid).conjugate() for k in controls)
    den = sum(abs(pixels[k]-centroid)**2 for k in controls)
    scale = num/den
    return scale, origin-scale*centroid


def plate_links(sites):
    from PIL import Image
    import numpy as np
    from benchmarks.helens_wood import reread

    folder = SOURCE / "reinspection" / "wood"
    targets = {k: complex(int(v["east"]), int(v["north"]))/1000
               for k, v in sites.items() if v["zone"] == "11"}
    rows = []
    readings = read(AUDIT / "readings.csv", PICKS)
    for panel in read(folder / "plates.csv", PLATES):
        fig = panel["figure"]
        image = checked(folder / panel["file"], panel["image_sha256"])
        with Image.open(io.BytesIO(image)) as source:
            scan = np.array(source.convert("L")) < 128
        picks = [r for r in readings if r["figure"] == fig]
        points = {r["nominal_station"]: complex(int(r["x_px"]), -int(r["y_px"])) for r in picks}
        refs = [r["nominal_station"] for r in picks if r["role"] == "control"]
        require(len(points) == 20 and len(refs) == 16, "Davis corridor count")
        scale, shift = register(points, targets, refs)
        for r in picks:
            key = r["nominal_station"]
            local = scale*points[key]+shift
            (gap, first), (other, second) = sorted((abs(local-z), k) for k, z in targets.items())[:2]
            errors = []
            winners = []
            for omit in refs:
                if key in refs and omit != key:
                    continue
                factor, bias = register(points, targets, [k for k in refs if k != omit])
                held = factor*points[key]+bias
                errors.append(abs(held-targets[key]))
                winners.append(min(targets, key=lambda k: abs(targets[k]-held)))
            ink = reread(scan, r)
            rows.append(dict(figure=fig, nominal_station=key, role=r["role"], mark=r["mark"],
                             ink_x=ink["ink_x"], ink_y=ink["ink_y"], peak_contrast=ink["peak_contrast"],
                             km_per_px=f"{abs(scale):.6f}", nominal_gap_km=f"{abs(local-targets[key]):.3f}",
                             nearest=first, nearest_km=f"{gap:.3f}", second=second, second_km=f"{other:.3f}",
                             held_n=len(errors), held_max_km=f"{max(errors):.3f}",
                             held_nearest_n=winners.count(key)))
    return rows


def outputs(*, plates=True):
    sites = stations()
    files = {
        "sample-links.csv": table(sample_links(sites)),
        "place-links.csv": table(place_links(sites)),
        "zero-check.csv": table(zero_check(sites)),
    }
    if plates:
        files["plate-links.csv"] = table(plate_links(sites))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--durant", type=Path, help="Check page 4 paths against the archived article")
    parser.add_argument("--washington", type=Path, help="Check the GNIS rows against the state ZIP")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--output", type=Path, help="Write all diagnostic tables to a new folder")
    scope.add_argument(
        "--tables-only", action="store_true",
        help="Check the sample, place and zero tables with standard Python. Skip the plate images.",
    )
    args = parser.parse_args()
    if args.durant:
        require(vector_table(args.durant) == checked(AUDIT / "vectors.csv", VECTORS),
                "Check circle or tick coordinates")
    if args.washington:
        require(place_table(args.washington) == checked(AUDIT / "places.csv", PLACES),
                "Check named places")
    files = outputs(plates=not args.tables_only)
    if args.output:
        args.output.mkdir(parents=True)
    for name, raw in files.items():
        if args.output:
            (args.output / name).write_bytes(raw)
        else:
            require((AUDIT / name).read_bytes() == raw, f"Mismatch in {name}")
    if args.tables_only:
        print("Verified three Davis tables. Plate marks and registration were not checked.")


if __name__ == "__main__":
    main()
