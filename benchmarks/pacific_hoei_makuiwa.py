"""Map the Makuiwa forest exposures and reconcile the local Hōei readings."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_sources import centre, crater_rims
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, records
from benchmarks.pacific_hoei_miyaji import (
    BASE, OUTPUT as MIYAJI, REVIEW, as_csv, kml_ll, require,
)

SOURCE = BASE/"makuiwa"
OUTPUT = REVIEW/"makuiwa"
FILES = {
    "papers.json": "9837854f4b9f863329f79d0cf0fa76ea72592b1cad82b2afe6aa12299d3510b0",
    "readings.json": "dd605d32fb2b28f4e8b7ce14171c880413dfd20bdea1928ec944d6d8a49cac38",
    "terrain.json": "bc45f4d8ba28169aaafb20a2673554b7a710c1584985ba3a2212e1e0f24c0c23",
}
LEGACY = MIYAJI/"marks.csv"
LEGACY_SHA256 = "ba0b854b0648918afb04980e70945df51f78a07a34c83e06cd427a8aac9368a5"


def load(key):
    data = (SOURCE/key).read_bytes()
    require(sha256(data).hexdigest() == FILES[key], f"Makuiwa source changed at {key}")
    return json.loads(data)


def tile_cell(lon, lat, *, column=14507):
    n = 2**22
    x = int(n*(lon+180)/360)
    y = int(n*(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2)
    require((x//256, y//256) == (column, 6471), "Unexpected GSI tile")
    return f"{y%256},{x%256}"


def verify_grid(path, source):
    if path is not None:
        require(sha256(path.read_bytes()).hexdigest() == source["sha256"], "Updated GSI relief tile")
        grid = [s.split(",") for s in path.read_text().splitlines()]
        require(len(grid) == 256 and all(len(row) == 256 for row in grid), "Unexpected terrain shape")
        for key, height in (source["cells_m"] | source.get("map_checks_m", {})).items():
            row, col = map(int, key.split(","))
            require(float(grid[row][col]) == height, f"Wrong elevation at {key}")


def shift(point, east, north):
    return GEOD.fwd(*point, math.degrees(math.atan2(east, north)), math.hypot(east, north))[:2]


def dist(point, other):
    return GEOD.inv(*point, *other)[2]


def vector(start, end):
    az, _, d = GEOD.inv(*start, *end)
    return d*math.sin(math.radians(az)), d*math.cos(math.radians(az))


def offset(panel, place):
    """Express offsets in the orthogonal frame defined by the horizontal bar."""
    (x0, y0), (x1, y1) = panel["scale_bar"]
    a, b = x1-x0, y1-y0
    scale = panel["scale_m"]/(a*a+b*b)
    dx, dy = (p-q for p, q in zip(panel[place], panel["MK2"], strict=True))
    return scale*(a*dx+b*dy), scale*(b*dx-a*dy)


def registration(panel, sites, heights):
    """The sole registration tie is the later MK2 coordinate. All else is a check."""
    anchor = sites[60]
    positions = {key: shift(anchor, *offset(panel, key)) for key in
                 ("MK2", "MK5", "MK4_northwest", "MK4_southeast", "point_1804", "summit")}
    summit = centre(crater_rims(include_hoei=True)[56])
    rows = []
    for key, target, elevation in [
            ("MK2", sites[60], "1680 or 1690"), ("MK5", None, "1630"),
            ("MK4_northwest", sites[40], "1745–1785"), ("MK4_southeast", sites[40], "1745–1785"),
            ("point_1804", None, "1804"), ("summit", summit, ""),
            (40, None, ""), (60, None, ""), (61, None, ""), (62, None, "")]:
        lonlat = sites[key] if isinstance(key, int) else positions[key]
        cell = "" if key == "summit" else tile_cell(*lonlat)
        px = panel.get(key, ("", ""))
        rows.append(dict(place=key, x_px=px[0], y_px=px[1], longitude=round(lonlat[0], 7),
                         latitude=round(lonlat[1], 7), elevation_source_m=elevation,
                         gsi_cell=cell, dem_m=heights.get(cell, ""), anchor=key == "MK2",
                         check_m="" if target is None else round(dist(lonlat, target), 2)))
    require({r["gsi_cell"] for r in rows if r["gsi_cell"]} == set(heights), "Unused terrain sample")
    return positions, rows


def placements(centres, stations, older):
    """Competing location hypotheses, including the unadjusted 1984 graticule."""
    options = [
        ("1985 MK5", centres["MK5"]),
        ("1984 B065", older["B065"]),
        ("B065 relative to B060 at loc-id 40", shift(stations[40], *vector(older["B060"], older["B065"]))),
        ("B065 relative to B067 at loc-id 60", shift(stations[60], *vector(older["B067"], older["B065"]))),
    ]
    result = []
    for label, point in options:
        row = dict(registration=label, longitude=round(point[0], 7), latitude=round(point[1], 7),
                   to_MK5_m=round(dist(point, centres["MK5"]), 2))
        for i in (40, 60, 61, 62):
            row[f"to_{i}_m"] = round(dist(point, stations[i]), 2)
        result.append(row)
    return result


def relief_checks(terrain, older, alternatives):
    """Check the elevation implied by a hypothetical MK5 identity, including both anchor sites."""
    cases = [("1984 B060", older["B060"], "MK4", 1745, 1785),
             ("1984 B067", older["B067"], "MK2", 1680, 1690)]
    cases.extend((r["registration"], kml_ll(r), "MK5", 1630, 1630) for r in alternatives)
    records = []
    for name, point, key, lower, upper in cases:
        east = name == "1984 B065"
        column = 14508 if east else 14507
        tile = terrain["east"] if east else terrain
        cell = tile_cell(*point, column=column)
        height = (tile["cells_m"] | tile.get("map_checks_m", {}))[cell]
        records.append(dict(registration=name, longitude=point[0], latitude=point[1],
                            gsi_tile_x=column, gsi_tile_y=6471, gsi_cell=cell, dem_m=height,
                            test_site=key, height_low_m=lower, height_high_m=upper,
                            nearest_difference_m=round(height-max(lower, min(height, upper)), 2)))
    return records


def sections(panel):
    """Outer bracket from shifting each contact and ruler tick by half a thick stroke."""
    span = panel["scale_ticks"][-1][-1] - panel["scale_ticks"][0][-1]
    factor = 100*panel["scale_m"]
    result = []
    for site in ("MK4", "MK2", "MK5"):
        picks = panel[site]
        for boundary in ("top", "upper"):
            if boundary not in picks:
                continue
            top, base = picks[boundary][-1], picks["base"][-1]
            thickness = base-top
            result.append(dict(place=site, horizon="Ho-Ia" if boundary == "top" else "preserved Ho-Ia and Ho-Ib",
                               y_top=top, y_base=base, scale_px_per_m=round(span/panel["scale_m"], 4),
                               read_cm=round(factor*thickness/span, 3),
                               low_cm=math.floor(factor*(thickness-8)/(span+8)),
                               high_cm=math.ceil(factor*(thickness+8)/(span-8))))
    return result


def build(tile=None, east=None):
    source, readings = load("papers.json"), load("readings.json")
    require(sha256(LEGACY.read_bytes()).hexdigest() == LEGACY_SHA256, "Rebuild the 1984 exposure review")
    marks = {r["mark"]: r for r in read_csv(LEGACY)}
    previous = {k: kml_ll(v) for k, v in marks.items()}
    kml = records()
    stations = {i: kml_ll(kml[i]) for i in (40, 60, 61, 62)}
    terrain = load("terrain.json")
    verify_grid(tile, terrain)
    verify_grid(east, terrain["east"])
    centres, checks = registration(readings["p246_Fig1"], stations, terrain["cells_m"])
    alternatives = placements(centres, stations, previous)
    chart = sections(readings["p247_Fig2"])
    values = [float(kml[40][u].removesuffix("kg/m^2")) for u in "ABCD"]
    require(values[0] == readings["p248_Fig3"]["MK4_AB_cm"] == float(marks["B060"]["basal_cm"]),
            "The three 60 cm readings diverged")
    require(kml[60]["A"] == marks["B067"]["basal_cm"]+"kg/m^2", "Review the MK2 identity")
    output = {OUTPUT/n: as_csv(rows) for n, rows in (
        ("registration.csv", checks), ("placements.csv", alternatives), ("profiles.csv", chart),
        ("relief.csv", relief_checks(terrain, previous, alternatives)))}
    receipt = dict(papers=source, sources_sha256=FILES, kml_sha256=SOURCES[KMZ],
                   miyaji_1984_marks_sha256=LEGACY_SHA256, anchor_loc_id=60,
                   kml_40_A_to_D_cm=values, kml_40_sum_A_to_D_cm=sum(values),
                   paired_whole_1984=marks["B060"]["preserved_cm"],
                   alternate_basal_spot_cm=readings["p248_Fig3"]["MK4_C_cm"],
                   basal_range_general_cm=readings["p248_section_III"]["lower_layer_range_cm"],
                   mk4_strip_length_m=round(dist(centres["MK4_northwest"], centres["MK4_southeast"]), 1),
                   tables_sha256={path.name: sha256(data).hexdigest() for path, data in output.items()})
    output[OUTPUT/"provenance.json"] = json_bytes(receipt)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dem", type=Path, help="Optional local copy of the cited z14 elevation tile.")
    parser.add_argument("--dem-east", type=Path, help="Optional local copy of the adjoining GSI tile.")
    args = parser.parse_args()
    for path, content in build(args.dem, args.dem_east).items():
        if args.verify:
            require(path.read_bytes() == content, f"Makuiwa check changed at {path}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
        print(path.name, sha256(content).hexdigest())


if __name__ == "__main__":
    main()
