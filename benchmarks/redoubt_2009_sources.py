"""Optional Redoubt archive extraction. Never copy home addresses or field notes.

Obtain the originals separately by URL in sources.csv, stored under its short local
filenames. Standard tests and the offline audit do not require them or GDAL.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from html import unescape
from itertools import combinations
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess
from zipfile import ZipFile

from pyproj import Geod, Transformer

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.spurr_1992_archive_sources import records, table_rows

ROOT = Path(__file__).resolve().parents[1] / "data/audits/redoubt-2009"
GEOD = Geod(ellps="GRS80")

# Only these positions are needed in the offline checks. The public shapefile
# also contains community contributions and site descriptions of private homes.
KEEP_POSITION = {
    3, *range(4, 46), 64, 69, 70, *range(79, 140), *range(176, 188), 210,
    *range(242, 260), 304, 305, *range(369, 405),
}
GNIS_IDS = {1398242, 1401958, 1412516, 1412930, 1413141, 1413142, 1413259, 1413853,
            1413937, 1413990, 1414025, 1414063, 1416651, 1421192, 1422161, 1866975}
# A reproducible text screen subordinate to manual reading of every row.
TEMPLATE = re.compile(r"\b\d+(?:\.\d+)?\s*x\s*\d+(?:\.\d+)?\s*(?:cm)?", re.I)
DIMENSION = re.compile(r"(?:mm|cm)\b|\bthick|\binch|\bdepth", re.I)


def original(folder, key):
    record, = (r for r in read_csv(ROOT / "sources.csv") if r["id"] == key)
    path = folder / record["file"]
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Review new edition of {key}")
    return path


def dbf(content):
    """Decode the fixed-width dBASE records in the pinned point archive."""
    size, start, width = unpack_from("<IHH", content, 4)
    fields = []
    for pos in range(32, start - 1, 32):
        key = content[pos:pos+11].rstrip(b"\x00").decode("ascii")
        fields.append((key, content[pos+16]))
    if start != len(fields)*32 + 33 or sum(length for _, length in fields) + 1 != width:
        raise ValueError("Review dBASE layout")
    for i in range(size):
        pos = start + i*width
        if content[pos] != 32:
            raise ValueError("Unexpected deleted record")
        pos += 1
        record = {}
        for name, length in fields:
            record[name] = content[pos:pos+length].decode("cp1252").strip()
            pos += length
        yield record


def coordinates(content):
    """Read native point geometry separately from printed attribute values."""
    if unpack_from(">I", content)[0] != 9994 or unpack_from("<I", content, 32)[0] != 1:
        raise ValueError("Expected point data")
    if unpack_from(">I", content, 24)[0]*2 != len(content):
        raise ValueError("File length differs from header")
    for sequence, pos in enumerate(range(100, len(content), 28), 1):
        header = unpack_from(">II", content, pos)
        kind, x, y = unpack_from("<Idd", content, pos+8)
        if header != (sequence, 10) or kind != 1:
            raise ValueError("Point sequence mismatch")
        yield x, y


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def position(row):
    return float(row["longitude"]), float(row["latitude"])


def short_date(raw):
    return datetime.strptime(raw, "%Y%m%d").date().isoformat()


def mp143(path, origin):
    with ZipFile(path) as data:
        stem = "shapefiles/mp143-rd-mpua-samples."
        if b"North_American_1983" not in data.read(stem+"prj"):
            raise ValueError("Review datum")
        attributes = dbf(data.read(stem+"dbf"))
        points = coordinates(data.read(stem+"shp"))
    samples, sites, errors = [], [], []
    first, station_points = {}, {}
    for i, (row, xy) in enumerate(zip(attributes, points, strict=True), 1):
        point = float(row["long_nad83"]), float(row["lat_nad83_"])
        errors.append(distance(point, xy))
        group = first.setdefault(point, i)
        station, sample = row["StationID"], row["SampleID"]
        if i in (1, 2, 405):
            station = sample = f"community-{i}"
        elif not (station.startswith("09") and sample.startswith("09")):
            raise ValueError("Review public station labels")
        if station_points.setdefault(station, point) != point:
            raise ValueError("Multiple positions for a station")
        if i in KEEP_POSITION and group == i:
            sites.append(dict(location=group, first_station=station, longitude=row["long_nad83"],
                              latitude=row["lat_nad83_"]))
        d = distance(point, origin)
        band = "A" if d <= 30000 else "B" if d < 200000 else "C" if d <= 300000 else "D"
        text = row["TextDescri"]
        if row["SampleType"] != "Tephra Fall" or DIMENSION.search(row["LocationDe"]):
            raise ValueError(f"Review secondary fields in row {i}")
        samples.append(dict(
            dbf=i, station=station, sample=sample, at_num=row["at_num"], location=group,
            km_band=band, visit=short_date(row["DateVisite"]), collection=short_date(row["DateSample"]),
            type=row["SampleTy_1"], final_unit=row["FinalUnit"], package=row["event_pack"],
            mass_g_m2=row["mpua_gm2"], length_hit=int(bool(DIMENSION.search(TEMPLATE.sub("", text)))),
            text_at_limit=int(len(text) == 254),
        ))
    if len(samples) != 405 or len(first) != 154 or len(station_points) != 157 or max(errors) > .07:
        raise ValueError("Unexpected sample or spatial inventory")
    links = [dict(station_a=a, station_b=b, metres=round(distance(p, q), 1))
             for (a, p), (b, q) in combinations(station_points.items(), 2) if distance(p, q) <= 100]
    info = dict(checked_points=len(samples), max_shp_attribute_gap_m=round(max(errors), 4),
                max_gap_row=errors.index(max(errors))+1,
                seldovia_m_161_to_164=round(distance(station_points["09RDKLW063"],
                                                    station_points["09RDKLW064"])))
    return {"samples.csv": records(samples), "positions.csv": records(sites),
            "proximity.csv": records(links), "geometry.json": json_bytes(info)}


def controls(folder):
    with ZipFile(original(folder, "GNIS")) as data:
        text = data.read("Text/DomesticNames_AK.txt").decode("utf-8-sig")
    selected = [
        dict(feature=r["feature_id"], name=r["feature_name"], kind=r["feature_class"],
             longitude=r["prim_long_dec"], latitude=r["prim_lat_dec"])
        for r in csv.DictReader(text.splitlines(), delimiter="|")
        if int(r["feature_id"]) in GNIS_IDS
    ]
    if len(selected) != len(GNIS_IDS):
        raise ValueError("Missing control")
    summit, = (position(r) for r in selected if r["feature"] == "1413853")
    return summit, {"geographic-controls.csv": records(selected)}


def mp164(path):
    samples = table_rows(path, "table_geodiva_samples_12072017", "-where",
                         "tephraname = 'Redoubt 2009'")
    points = {r["stationid"]: r for r in table_rows(path, "geodiva_stations_12072017")}
    references = table_rows(path, "relationship_samples_have_references")
    results = []
    for sample in sorted(samples, key=lambda s: s["sampleid"]):
        station = points[sample["stationid"]]
        ref, = (r["citationid"] for r in references if r["sampleid"] == sample["sampleid"])
        results.append(dict(sample=sample["sampleid"], station=sample["stationid"],
                            at_num=sample["at_num"], citation=ref, longitude=station["long_nad83"],
                            latitude=station["lat_nad83"]))
    contours = table_rows(path, "alaska_tephra_contours", "-where", "tephraname = 'Redoubt 2009'")
    counts = Counter((r["sub_unit"].strip(), r["citationid"]) for r in contours)
    summary = [dict(unit=unit, citation=citation, features=count)
               for (unit, citation), count in sorted(counts.items())]
    return {"geodiva.csv": records(results), "mp164-contours.csv": records(summary)}


def features(path, condition):
    content = subprocess.check_output(
        ["ogr2ogr", "-f", "GeoJSON", "/vsistdout/", f"/vsizip/{path.resolve()}", "-where", condition]
    )
    return json.loads(content)["features"]


def road_check(folder, station):
    """Independent locality challenge, no correction applied to field longitudes."""
    from shapely import Point, transform, union_all
    from shapely.geometry import shape
    from shapely.ops import nearest_points

    water = features(original(folder, "Water"), "MTFCC = 'H2051'")
    road = features(original(folder, "Road"), "FULLNAME = 'Sterling Hwy'")
    matches = [r for r in water if shape(r["geometry"]).contains(Point(*station))]
    inside, = matches
    line = union_all([shape(r["geometry"]) for r in road])
    to_grid = Transformer.from_crs(4269, 3338, always_xy=True)
    from_grid = Transformer.from_crs(3338, 4269, always_xy=True)
    line = transform(line, to_grid.transform, interleaved=False)
    here = Point(*to_grid.transform(*station))
    closest = nearest_points(line, here)[0]
    x, y = from_grid.transform(closest.x, closest.y)
    props = inside["properties"]
    return {"road-check.json": json_bytes(dict(
        dbf=69, water_id=props["HYDROID"], water=props["FULLNAME"],
        road=road[0]["properties"]["FULLNAME"], nearest_longitude=round(x, 7),
        nearest_latitude=round(y, 7), road_m=round(distance(station, (x, y))),
    ))}


def verify_captions(path):
    """Identify specific field captions independently in the archived gallery."""
    matches = re.findall(r"'caption': `(.*?)`,\s*'link': '[^']*/file/(\d+)", path.read_text(), re.S)
    gallery = {key: " ".join(unescape(text).split()) for text, key in matches}
    for row in read_csv(ROOT / "photographs.csv"):
        if sha256(gallery[row["image"]].encode()).hexdigest() != row["caption_sha256"]:
            raise ValueError(f"Review caption {row['image']}")


def verify_receipts(folder):
    """Strict edition check, also checking three locality-control transcriptions."""
    paths = {r["id"]: original(folder, r["id"]) for r in read_csv(ROOT / "sources.csv")}
    anchors = {r["id"]: r for r in read_csv(ROOT / "anchors.csv")}
    data = json.loads(paths["SSCL-map"].read_text())
    marker, = (obj["geometry"] for group in data["operationalLayers"] if group["title"] == "SSCL"
               for layer in group["featureCollection"]["layers"]
               for obj in layer["featureSet"]["features"]
               if obj["attributes"]["TITLE"] == "Silver Salmon Creek Lodge")
    silver = anchors["Silver"]
    if (marker["spatialReference"]["wkid"] != 102100 or silver["reference"] != "WKID 102100"
            or any(marker[k] != float(silver[k]) for k in ("x", "y"))):
        raise ValueError("Review lodge marker")
    ranger = anchors["Ranger"]
    text = paths["NPS"].read_text().replace("°", "")
    if (ranger["reference"] != "W N degrees minutes"
            or f"{ranger['y']}' N {ranger['x']}W" not in text):
        raise ValueError("Review ranger station position")
    with paths["Airstrips"].open(newline="", encoding="utf-8-sig") as source:
        airports = {row["ident"]: row for row in csv.DictReader(source)}
    for key in ("US-3521", "US-12522"):
        spot, field = anchors[key], airports[key]
        if (spot["x"], spot["y"]) != (field["longitude_deg"], field["latitude_deg"]):
            raise ValueError(f"Review airstrip {key}")


def station_checks(folder):
    """Check the units and locations of the control stations, independent of ash thickness."""
    import numpy as np
    from PIL import Image

    channels = csv.reader(original(folder, "AV-channel").read_text().splitlines(), delimiter="|")
    filtered = [r for r in channels if r[0] == "AV" and not r[2] and r[3] in ("BHZ", "EHZ")]
    with Image.open(original(folder, "3DEP")) as image:
        if image.mode != "F" or image.size != (3612, 3612):
            raise ValueError("Check n61w153 tile")
        np.testing.assert_allclose(image.tag_v2[33922][3:5], [-153-6/3600, 61+6/3600],
                                   atol=1e-9, rtol=0)
        np.testing.assert_allclose(image.tag_v2[33550][:2], [1/3600]*2, atol=1e-12, rtol=0)
        elevations = np.asarray(image)
    result = []
    for station in read_csv(ROOT / "seismic-table.csv"):
        if station["epoch"] != "active":
            continue
        key = station["station"]
        channel, = (r for r in filtered if r[1] == key)
        x, y = position(station)
        # DEM cells whose centres lie within 250 m of the published NAD83 point.
        u, v = (x+153)*3600 + 5.5, (61-y)*3600 + 5.5
        cols = np.arange(round(u)-20, round(u)+21)
        rows = np.arange(round(v)-10, round(v)+11)
        xx, yy = np.meshgrid((cols-5.5)/3600-153, 61-(rows-5.5)/3600)
        d = GEOD.inv(np.full_like(xx, x), np.full_like(yy, y), xx, yy)[2]
        nearby = elevations[np.ix_(rows, cols)][d <= 250]
        if not np.isfinite(nearby).all() or nearby.min() < -100:
            raise ValueError(f"Missing terrain control at {key}")
        result.append(dict(station=key, channel=channel[3], latitude=channel[4], longitude=channel[5],
                           elevation_m=channel[6], start=channel[15], end=channel[16],
                           dem_centre_m=round(float(elevations[round(v), round(u)])),
                           min_250m=round(float(nearby.min())), max_250m=round(float(nearby.max()))))
    return {"station-controls.csv": records(result)}


def hut_profiles(file):
    """Read graphical controls from April 21 image 18280 without exporting a photograph."""
    import numpy as np
    from PIL import Image

    record, = (r for r in read_csv(ROOT / "photographs.csv") if r["image"] == "18280")
    if sha256(file.read_bytes()).hexdigest() != record["original_sha256"]:
        raise ValueError("Expected original AVO image 18280")
    with Image.open(file) as image:
        if image.size != (3872, 2592) or image.getexif().get(274, 1) != 1:
            raise ValueError("Review orientation and resolution before reading the scale")
        values = np.asarray(image.convert("L"))
    # Native JPEG pixel centres are at integer coordinates. Black centimetre
    # intervals in the alternating scale, read above the millimetre tick marks.
    signal = values[310, 1270:2510].astype(int)
    changes = np.flatnonzero(np.diff(signal < 160))
    if len(changes) != 8:
        raise ValueError("Check seven visible intervals")
    ruler = [dict(cm=i, x=float(x+1270.5)) for i, x in enumerate(changes)]
    # Block sums of luminance, 64 x 8 pixels each. No pixel or colour images.
    strips = []
    for x in (1400, 1800, 2200):
        for y in range(1360, 2256, 8):
            strips.append(dict(x=x, y=y, sum_luma=int(values[y-4:y+4, x-32:x+32].sum())))
    return {"hut-scale.csv": records(ruler), "hut-strips.csv": records(strips)}


def verify_clocks(folder):
    """Compare capture clocks with no assumption of clock offset."""
    from PIL import Image

    for row in read_csv(ROOT / "photographs.csv"):
        if not row["original_sha256"]:
            continue
        path = folder / ("red_full_" + row["image"] + ".jpg")
        if sha256(path.read_bytes()).hexdigest() != row["original_sha256"]:
            raise ValueError(f"Review original {path.name}")
        with Image.open(path) as image:
            reading = image.getexif().get_ifd(34665)[36867]
            if row["image"] in ("17927", "17930") and image.getexif()[272].strip() != "u850SW,S850SW":
                raise ValueError("Review camera model of Seldovia pair")
        if datetime.strptime(reading, "%Y:%m:%d %H:%M:%S").isoformat() != row["camera_clock"]:
            raise ValueError(f"Camera clock for {path.name}")


def generate(folder):
    origin, output = controls(folder)
    output.update(mp143(original(folder, "MP143"), origin))
    positions = csv.DictReader(output["positions.csv"].decode().splitlines())
    point, = (position(r) for r in positions if r["location"] == "69")
    output.update(road_check(folder, point))
    output.update(mp164(original(folder, "MP164")))
    output.update(station_checks(folder))
    output.update(hut_profiles(folder / "red_full_18280.jpg"))
    return output


def compare_or_write(output, verify):
    for name, data in output.items():
        path = ROOT / name
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Different result in {name}")
        else:
            path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--gallery", action="store_true", help="Also check a local AVO gallery snapshot")
    parser.add_argument("--clocks", action="store_true", help="Also check the selected original JPEG clocks")
    parser.add_argument("--receipts", action="store_true", help="Check all source hashes and map anchors")
    args = parser.parse_args()
    if args.receipts:
        verify_receipts(args.folder)
    compare_or_write(generate(args.folder), args.verify)
    if args.gallery:
        verify_captions(args.folder / "red_gallery.html")
    if args.clocks:
        verify_clocks(args.folder)


if __name__ == "__main__":
    main()
