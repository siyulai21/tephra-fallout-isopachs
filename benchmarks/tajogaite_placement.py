"""Screen published survey locations against Spanish building footprints and orthophotos.

The cadastral packages remain in a local cache. Only anonymous aggregate
geometry diagnostics are retained. No loading or depth is inferred here.
"""
import argparse
from collections import Counter
from hashlib import sha256
import io
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import shapely
from shapely.geometry import Polygon

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.tajogaite_airfall import AUDIT
from benchmarks.tajogaite_outcrops import PROJECT


# INSPIRE BU ATOM feed for Santa Cruz de Tenerife, 21 August 2026.
BUILDING_DIGEST = "95c1d5523f84f28853a331db1e6e64011101ea3a4a0277bff870b63b6c5d3b69"
FEED = "https://www.catastro.hacienda.gob.es/INSPIRE/buildings/38/ES.SDGC.BU.atom_38.xml"
ATTRIBUTION = "D. G. of the Cadastre (Ministry of Finance), author and owner of the information."
ROOT = "https://www.catastro.hacienda.gob.es/INSPIRE/Buildings/38/"
PACKAGES = {
    "38007-BARLOVENTO": "412c0ade0adc4269634396306dc94d5f794caeb6dabcacb3ce83c4038042f118",
    "38008-BRE%C3%91A%20ALTA": "4c888fd39816a5b5905a96c83b15dd9d0cc31f35037b48ab15c53768de372a0a",
    "38009-BRE%C3%91A%20BAJA": "9140f835e885d0833daace62eb0cb8da87aa0a755549a78191ba052602872d0b",
    "38014-FUENCALIENTE%20DE%20LA%20PALMA": "d81ae9a9f87490f8c43ce83b5f84e6bae5602319883ad4e62f0d93e73d8b299e",
    "38016-GARAFIA": "a802dde78b4238d6233dae520db87679363904e52ac7e1017e4b212a1e1f9fcb",
    "38024-LOS%20LLANOS%20DE%20ARIDANE": "e5e0733aaa7397f56b22ad7555c3c6480e1c0b3fd5d6a2a3f860dd48ba0a4ac0",
    "38027-EL%20PASO": "43bda35f088feb49f66c4693b79090d3017c992b2f14e4eb151aa8e0b0f7b607",
    "38029-PUNTAGORDA": "9f3bf472a4beb5d20ee558291d5c60a7bc3906bf83fc3bece5bb856449544214",
    "38030-PUNTALLANA": "c12ddec49ba271825563278bb63be574f1656e4ac7f5d9f80d2ad31e195cf662",
    "38033-SAN%20ANDRES%20Y%20SAUCES": "48e159187afd34bf365a36fa2aec1040165521c17cdd0d8bac7f50e911726832",
    "38037-SANTA%20CRUZ%20DE%20LA%20PALMA": "731852da2a836074adc30fb8a6c78469d786b570571d59e54129cfb29216a71a",
    "38045-TAZACORTE": "d73f1b5d4788437b7ce57bc164a15a475d1ce6bc78151efd9d77bbd9e9baee04",
    "38047-TIJARAFE": "438891f629cd855007c739dd79a146502623588ee0fdaab1fe84d42eefbee365",
    "38053-VILLA%20DE%20MAZO": "5cdd00e0b08ba331216a6af608e3c86f53fe42a00ffd1d40eaa887cb3117a377",
}
ORTHO = "https://www.ign.es/wms/pnoa-historico?"
BOX = re.compile(rb'<gml:lowerCorner>\s*([0-9.]+)\s+([0-9.]+)\s*</gml:lowerCorner>\s*'
                 rb'<gml:upperCorner>\s*([0-9.]+)\s+([0-9.]+)\s*</gml:upperCorner>')
RING = re.compile(rb'<gml:posList srsDimension="2" count="(\d+)">([^<]+)</gml:posList>')


def raw(path, url, digest, download):
    if download and not path.exists():
        with urlopen(url, timeout=90) as source:
            payload = source.read()
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f"Live service changed for {path.name}")
        path.write_bytes(payload)
    else:
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected source digest at {path.name}")
    return payload


def patches(blob):
    # Read only footprint geometry. Discard non-geometric attributes.
    for part in blob.split(b"<gml:PolygonPatch>")[1:]:
        part = part.split(b"</gml:PolygonPatch>", 1)[0]
        rings = []
        for count, text in RING.findall(part):
            xy = np.fromstring(text.decode("ascii").strip(), sep=" ").reshape(int(count), 2)
            if not np.array_equal(xy[0], xy[-1]):
                raise ValueError("Open cadastral ring")
            rings.append(xy)
        if not rings or len(rings) != 1 + part.count(b"<gml:interior>"):
            raise ValueError("Inspect multipart cadastral geometry")
        yield Polygon(rings[0], rings[1:])


def near_buildings(positions, folder, download):
    # Bounds in full precision UTM, with a generous *search* radius.
    # The table is truncated at 50 m, not an estimate of GPS error.
    bounds = shapely.STRtree(shapely.box(positions[:, 0] - 51, positions[:, 1] - 51,
                                       positions[:, 0] + 51, positions[:, 1] + 51))
    points = shapely.points(positions)
    nearest = np.full(len(points), np.inf)
    counts = Counter()
    for municipality, digest in PACKAGES.items():
        code = municipality[:5]
        url = ROOT + municipality + f"/A.ES.SDGC.BU.{code}.zip"
        cache = folder / f"catbu-{code[-2:]}.zip"
        payload = raw(cache, url, digest, download)
        with ZipFile(io.BytesIO(payload)) as z:
            gml = z.read(f"A.ES.SDGC.BU.{code}.building.gml")
        crs = set(re.findall(rb'srsName="([^"]+)"', gml))
        if crs != {b"urn:ogc:def:crs:EPSG::32628"}:
            raise ValueError(f"Unexpected building CRS in {code}")
        boxes = np.array(BOX.findall(gml), dtype=float)
        if len(boxes) != gml.count(b"<gml:featureMember>"):
            raise ValueError(f"Bounding rectangles unresolved in {code}")
        counts["footprints"] += len(boxes)
        a, b = bounds.query(shapely.box(*boxes.T))
        if not len(a):
            continue
        sections = gml.split(b"<gml:featureMember>")[1:]
        for j in np.unique(a):
            area = sections[j]
            if b"footPrint" not in area:
                raise ValueError(f"Check building reference in {code}")
            shapes = list(patches(area))
            if not shapes:
                raise ValueError(f"Missing building geometry in {code}")
            counts["within_candidate_boxes"] += 1
            counts["invalid_patches_repaired"] += sum(not s.is_valid for s in shapes)
            geom = shapely.union_all(shapely.make_valid(shapes))
            ix = b[a == j]
            dist = shapely.distance(geom, points[ix])
            inside = shapely.covers(geom, points[ix])
            dist[inside] = -shapely.distance(geom.boundary, points[ix[inside]])
            nearest[ix] = np.minimum(nearest[ix], dist)
    return nearest, counts


def screen(folder, download=False):
    rows = [r for r in read_csv(AUDIT / "localities.csv") if r["longitude"]]
    positions = np.array([PROJECT.transform(float(r["longitude"]), float(r["latitude"])) for r in rows])
    distance, stats = near_buildings(positions, folder, download)
    result = []
    for r, d in zip(rows, distance, strict=True):
        result.append(dict(id=r["id"], nearest_footprint_m=">50" if d > 50 else f"{d:.2f}",
                           inside_footprint=int(d <= 0)))
    if [r["id"] for r in result if r["inside_footprint"]] != list(IMAGES):
        raise ValueError("Revisit footprint intersections")
    return result, stats


# PNOA 2021 CC BY 4.0 scne.es
IMAGES = {
    "S003": "e3b4bcb6188218aa8706ceeb3a682f97a0e53098b6c7dc0d5aa61abff629636b",
    "S025": "36bec562e65d8ee268cbd6562687d09878f2ee14ff2ee002478a5b5f1d93db48",
    "S074": "fd73390b3c5785f6c64b3ceeb0790859951257c1cd25092e05f97eba323e14a7",
    "S083": "b3ce78cd3100f5672ba03787962445de89e4d1314b458cb2c616ca817999dce4",
    "LP1": "cc00937148795117d01014d06582f16905180f25be8328b5d27532e102167a53",
    "LP4": "a2f003d056b11475cdad416e606fb1a09a219320efc63ff985c060f182fdbe25",
}


def aerial(checks, folder, download):
    """Locate each intersection in the 2021 mosaic without assigning a surface to the actual pit."""
    from PIL import Image

    sites = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    stats = {}
    files = {}
    for key, digest in IMAGES.items():
        record = sites[key]
        east, north = PROJECT.transform(float(record["longitude"]), float(record["latitude"]))
        x, y = round(east), round(north)
        bounds = [x - 60, y - 60, x + 60, y + 60]
        # Never use the mutable "most recent" WMS layer.
        url = (ORTHO + "service=WMS&request=GetMap&version=1.3.0&crs=EPSG:32628&layers=PNOA2021"
               "&styles=&bbox=" + ",".join(str(c) for c in bounds) + "&format=image/jpeg&width=800&height=800")
        path = AUDIT / "figures" / (key + "-pnoa2021.jpg")
        cache = folder / f"pnoa{key}-2021.jpg" if folder else path
        data = raw(cache, url, digest, download)
        with Image.open(io.BytesIO(data)) as image:
            if image.size != (800, 800) or image.format != "JPEG":
                raise ValueError("Unexpected orthophoto layout")
        files[path] = data
        stats[key] = dict(url=url, sha256=digest, bbox_utm28n=bounds,
                          column_0=round((east - bounds[0]) / .15 - .5, 1),
                          row_0=round((bounds[3] - north) / .15 - .5, 1))
    if [r["id"] for r in checks if int(r["inside_footprint"])] != list(stats):
        raise ValueError("Incomplete orthophoto review")
    return files, stats


def build(folder=None, download=False):
    """Use the pinned footprint-distance table offline or rebuild from all municipalities."""
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        rows, stats = screen(folder, download)
    else:
        rows = read_csv(AUDIT / "buildings.csv")
        stats = dict(footprints=35048, within_candidate_boxes=622, invalid_patches_repaired=0)
    if [r["id"] for r in rows] != [r["id"] for r in read_csv(AUDIT / "placement.csv")]:
        raise ValueError("Incomplete building checks")
    summary = csv_bytes(list(rows[0]), rows)
    if sha256(summary).hexdigest() != BUILDING_DIGEST:
        raise ValueError("Unexpected building-distance diagnostics")
    files, geo = aerial(rows, folder, download)
    files[AUDIT / "buildings.csv"] = summary
    metadata = dict(feed=FEED, edition="2026-08-21", credit=ATTRIBUTION, package_sha256=PACKAGES,
                    screening=dict(stats), geometry="WGS 84 / UTM 28N, EPSG:32628",
                    table_sha256=BUILDING_DIGEST, imagery="PNOA 2021 CC BY 4.0 scne.es",
                    image_coordinates="0, 0 is the centre of the top-left pixel", sites=geo)
    files[AUDIT / "building-screen.json"] = json_bytes(metadata)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Check all 14 original cadastral packages and orthophotos")
    parser.add_argument("--download", action="store_true", help="Request missing public sources into the cache")
    parser.add_argument("--verify", action="store_true", help="Compare outputs without writing")
    args = parser.parse_args()
    if args.download and not args.cache:
        parser.error("--download requires --cache")
    files = build(args.cache, args.download)
    for path, payload in files.items():
        if args.verify:
            if path.read_bytes() != payload:
                raise ValueError(f"Placement evidence differs at {path}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(payload)
    print(f"{len(files)} building and orthophoto checks {'verified' if args.verify else 'written'}")
