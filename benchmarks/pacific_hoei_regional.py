"""Check the separate regional Hōei map against coastline and district evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import shapely

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, literal, records
from benchmarks.pacific_hoei_miyaji import REVIEW, SOURCE, as_csv, graticule, kml_ll, locate, require
from benchmarks.pacific_hoei_registration import MAPS, SOURCES_REVIEWED, TO_GRID, distance, rounded
from src.empirical_isopach.visualization.shorelines import geometry, index

OUTPUT = REVIEW/"regional-registration"
WATER = SOURCE/"regional-water.csv"
PLACES = SOURCE/"regional-geocodes.csv"
HASHES = {
    WATER: "723be19bf07c75bd68646adbd61e1b32e658dbdf8d1d7a41657ba1b56129aa28",
    PLACES: "886aa999138f13827735252e33cd07951fecae80e3b7c0fb3785c488879b0d02",
    MAPS/"marks.csv": SOURCES_REVIEWED[MAPS/"marks.csv"],
}
MUNICIPAL = "36fcbf9234d4a2c80004ea7a58a1dd4e5f551b2f2cf3543fb4bba6308a090b7b"
PACKS = {
    "shore-23.zip": "20d6dc7efc413fc4b4b6e5a95df8f996669960b0c593b96d28a036386185f727",
    "shore-27.zip": "fcc26405232460bdd0cc9c26e998f79ab8495a98660f02f9e53a67189f1ada8f",
}
MUNI_URL = "https://maps.gsi.go.jp/js/muni.js"
GEOCODE = "https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress?lat={lat}&lon={lon}"


def as_line(segments):
    xy = np.asarray(segments).reshape((-1, 2))
    projected = np.stack(TO_GRID.transform(*xy.T)).T
    return shapely.multilinestrings(projected.reshape((-1, 2, 2)))


def coastlines():
    """Compare mainland edges only. Drop artificial seams along the 140° meridian."""
    idx = index()
    require(all(idx["packs_sha256"][key] == digest for key, digest in PACKS.items()), "Check shoreline source")
    segments = []
    for x in (31, 32):
        for polygon in shapely.get_parts(geometry(f"f/{x}/12/1")):
            if polygon.area < .05:
                continue
            c = shapely.get_coordinates(polygon.exterior)
            a, b = c[:-1], c[1:]
            mask = ((a[:, 0] > 138.65) & (a[:, 0] < 140.83) & (a[:, 1] > 34.8)
                    & (a[:, 1] < 36.35) & ((a[:, 0] != 140) | (b[:, 0] != 140)))
            segments.extend(np.stack([a[mask], b[mask]], axis=1))
    lakes = shapely.get_parts(geometry("f/32/12/2"))
    candidates = [p for p in lakes if 140.22 < p.bounds[0] < 140.23 and 36.14 < p.bounds[3] < 36.15]
    (lake,) = candidates
    boundary = shapely.get_coordinates(lake.exterior)
    return as_line(segments), as_line(np.stack([boundary[:-1], boundary[1:]], axis=1))


def shoreline_checks():
    frame = graticule()[0]["R"]
    sea, lake = coastlines()
    results, summary = [], []
    marks = read_csv(WATER)
    for tokyo in (True, False):
        datum = "Tokyo" if tokyo else "WGS84"
        for sector in dict.fromkeys(row["sector"] for row in marks):
            points = [r for r in marks if r["sector"] == sector]
            coords = [locate(frame, (float(r["x"]), float(r["y"])), tokyo=tokyo) for r in points]
            grid = shapely.points([TO_GRID.transform(*pos) for pos in coords])
            lines = shapely.shortest_line(grid, lake if sector == "Kasumigaura" else sea)
            errors = shapely.length(lines)
            for p, pos, error in zip(points, coords, errors, strict=True):
                results.append(dict(datum=datum, **p, longitude=rounded(pos[0], 7), latitude=rounded(pos[1], 7),
                                    shoreline_m=rounded(error)))
            summary.append(dict(datum=datum, sector=sector, points=len(points), median_m=rounded(np.median(errors)),
                                mean_m=rounded(np.mean(errors)), max_m=rounded(np.max(errors))))
    return results, summary


def geocodes(region, survey, folder):
    rows = read_csv(PLACES)
    require([r["id"] for r in rows] == list(region)+[f"K{i}" for i in range(70, 83)], "Regional inventory changed")
    if folder:
        meta = (folder/"cities.js").read_bytes()
        require(sha256(meta).hexdigest() == MUNICIPAL, "Check municipality edition")
        cities = {parts[2].zfill(5): parts for s in re.findall("'(.+?)';", meta.decode()) if len(parts := s.split(",")) == 4}
    for row in rows:
        key = row["id"]
        ref = region[key] if key[0] == "R" else survey[int(key[1:])]
        lon, lat = ref["longitude"], ref["latitude"]
        if folder:
            raw = (folder/(key+".json")).read_bytes()
            require(sha256(raw).hexdigest() == row["response_sha256"], "Check geocoder response")
            code = json.loads(raw)["results"]
            _, pref, _, city = cities[code["muniCd"]]
            require([code["muniCd"], pref, city, code["lv01Nm"]] ==
                    [row[k] for k in ("municipal_code", "prefecture", "municipality", "area")],
                    f"District mismatch at {key}")
        yield dict(id=key, longitude=lon, latitude=lat, url=GEOCODE.format(lat=lat, lon=lon))


def comparisons(region, survey):
    for mark, r in region.items():
        rank = sorted((distance(kml_ll(r), kml_ll(site)), key) for key, site in survey.items())
        for i, (gap, key) in enumerate(rank, 1):
            if i > 4 and gap > 6000:
                break
            s = survey[key]
            yield dict(mark=mark, reading=r["printed"], maximum_mm=r["mp_mm"], rank=i,
                       key=key, locality=s["site"], a_kml=literal(s, "A"), separation_m=rounded(gap))


def build(folder=None):
    for path, checksum in HASHES.items():
        require(sha256(path.read_bytes()).hexdigest() == checksum, f"Review {path.name}")
    regional = {r["mark"]: r for r in read_csv(MAPS/"marks.csv") if r["mark"].startswith("R")}
    survey = records()
    offsets, summary = shoreline_checks()
    data = {
        "coastlines.csv": offsets, "sectors.csv": summary, "districts.csv": list(geocodes(regional, survey, folder)),
        "comparisons.csv": list(comparisons(regional, survey)),
    }
    files = {OUTPUT/name: as_csv(rows) for name, rows in data.items()}
    info = dict(
        source_sha256={p.name: h for p, h in HASHES.items()} | {KMZ: SOURCES[KMZ]},
        geocoder=dict(source=GEOCODE, city_key=MUNI_URL, city_list_sha256=MUNICIPAL),
        shoreline=dict(version=index()["version"], archive_sha256=index()["source_sha256"],
                       members=["f/31/12/1", "f/32/12/1", "f/32/12/2"], packs=PACKS,
                       usage="Diagnostic comparison of map outlines only", coordinates="EPSG:32654"),
        tables_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"provenance.json"] = json_bytes(info)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--geocoder", type=Path, help="Optional local GSI replies and municipality list.")
    args = parser.parse_args()
    for path, data in build(args.geocoder).items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path.name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
