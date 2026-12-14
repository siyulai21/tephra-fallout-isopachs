"""Late vegetation study as a geographic check on the northwestern fall reports.

VR is CC BY 4.0. Preserve both original image strips. Georeference from the
printed ticks, then test elevation, source range and proximity to other studies.
"""
import argparse
from hashlib import sha256
import json
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Geod
from scipy.ndimage import map_coordinates

from benchmarks.andes_chaiten_loads import AUDIT, SOURCES, read, tab
from benchmarks.andes_chaiten_visual import pixels, ring


OUT = AUDIT / "forest"
IMAGE_A = OUT / "vr-000.jpg"
IMAGE_B = OUT / "vr-001.jpg"
GEOD = Geod(ellps="WGS84")
GVP = (-72.6514, -42.8349)
# Nominal centres, plus printed locality attributes from section 2.2.
MARKS = [
    ("VR1", "Old-growth", 961, 274, 5, 600, "few millimetres"),
    ("VR2", "Standing-dead", 1109, 190, 3.5, 160, "more deposition"),
    ("VR3", "Blow-down", 1202, 344, 2.3, 300, "high deposition"),
    ("VR4", "Total-destruction", 1341, 597, 1.5, 750, "heavy burial"),
    ("Dome", "Chaitén symbol", 1601, 933, 0, "", "source cross-check only"),
]
TICKS_X = [(937., 40.500), (1335.5, 39.600), (1734., 38.700)]
TICKS_Y = [(477., 49.200), (1008.5, 50.400)]
CREDIT = "Moreno-Gonzalez et al. · DOI 10.3390/d17010014 · © 2024 authors · CC BY 4.0 · Fig. 1 with annotations"


def position(x, y):
    # The comma on the figure is a decimal minute separator.
    sx = (TICKS_X[-1][1]-TICKS_X[0][1])/(TICKS_X[-1][0]-TICKS_X[0][0])
    sy = (TICKS_Y[-1][1]-TICKS_Y[0][1])/(TICKS_Y[-1][0]-TICKS_Y[0][0])
    west = TICKS_X[0][1]+sx*(x-TICKS_X[0][0])
    south = TICKS_Y[0][1]+sy*(y-TICKS_Y[0][0])
    return -72-west/60, -42-south/60


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def readings():
    with Image.open(IMAGE_A) as img:
        if img.size != (2087, 1146):
            raise ValueError("Unexpected VR upper image")
        colors = np.asarray(img)
    with Image.open(IMAGE_B) as img:
        if img.size != (2087, 380):
            raise ValueError("Unexpected VR lower image")
    result = []
    points = []
    for key, name, x, y, km, z, info in MARKS:
        p = colors[y-25:y+25, x-25:x+25].astype(int)
        red, green, blue = p.transpose(2, 0, 1)
        mask = ((red > 95) & (red > green+50) & (red > blue+40) if key == "Dome" else
                (red > 190) & (green > 130) & (blue < 100))
        yy, xx = np.where(mask)
        u = float(xx.mean()+x-24.5)
        v = float(yy.mean()+y-24.5)
        if not 500 <= len(xx) <= 550 or hypot(u-x, v-y) > 1.1:
            raise ValueError("Check Figure 1 marker")
        lon, lat = position(u, v)
        points.append((lon, lat))
        result.append(dict(id=key, name=name, text_km=km, text_m_asl=z, description=info,
                           first_x=x, first_y=y, color_pixels=len(xx), x=f"{u:.4f}", y=f"{v:.4f}",
                           pixel_width=np.ptp(xx)+1,
                           pixel_height=np.ptp(yy)+1,
                           longitude=f"{lon:.8f}", latitude=f"{lat:.8f}",
                           from_gvp_km=f"{distance(GVP,(lon,lat))/1000:.4f}"))
    comparisons = []
    for site in read(AUDIT / "figure-sites.csv"):
        if site["id"].startswith("S2-"):
            loc = float(site["longitude"]), float(site["latitude"])
            comparisons.append((site["id"], site["link"], loc, float(site["width_m"])))
    for row, point in zip(result, points, strict=True):
        d, id2, site2, width = min((distance(q, point), code, printed, w) for code, printed, q, w in comparisons)
        row.update(from_source_symbol_km=f"{distance(points[-1],point)/1000:.4f}",
                   closest_S2=id2, swanson_plot=site2, separation_m=f"{d:.2f}", S2_marker_width_m=width)
    return result


def elevations(results, source):
    record, = [r for r in read(SOURCES / "originals.csv") if r["id"] == "DEM"]
    if sha256(source.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Unexpected GLO-30")
    with Image.open(source) as tile:
        heights = np.asarray(tile)
    rows = []
    for r in results:
        lon, lat = float(r["longitude"]), float(r["latitude"])
        y, x = (-42-lat)*3600, (lon+73)*3600
        z = map_coordinates(heights, [[y], [x]], order=1)[0]
        ys, xs = np.mgrid[int(y)-6:int(y)+7, int(x)-6:int(x)+7]
        dst = GEOD.inv(np.full(xs.shape, lon), np.full(xs.shape, lat),
                       -73+xs/3600, -42-ys/3600)[2]
        local = heights[ys[dst <= 100], xs[dst <= 100]]
        rows.append(dict(id=r["id"], x=f"{x:.4f}", y=f"{y:.4f}", z_m=f"{z:.1f}", cells_100m=len(local),
                         minimum_m=f"{local.min():.1f}", maximum_m=f"{local.max():.1f}"))
    return rows


def visual(rows):
    """Full native image with anchors and four detail boxes."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="2100" height="2110" viewBox="0 0 2100 2110">',
        '<title>Chaitén vegetation plots from Moreno-Gonzalez et al. · Figure 1</title>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#123955">',
        '<text x="32" y="40" font-size="27" font-weight="bold">September 2009  ·  northern vegetation plots</text>',
        f'<text x="32" y="72" font-size="19">{CREDIT}</text>',
        '<g transform="translate(5,94)">',
        pixels(IMAGE_A, 0, 0, 2087, 1146), pixels(IMAGE_B, 0, 1146, 2087, 380),
    ]
    for r in rows:
        x, y = float(r["x"]), float(r["y"])
        parts += [ring(x, y, 20 if r["id"] != "Dome" else 25),
                  f'<text x="{x+17:.1f}" y="{y-22:.1f}" stroke="white" stroke-width="5" paint-order="stroke" '
                  f'font-size="24" font-weight="bold">{r["id"]}</text>']
    parts.append("</g>")
    for j, r in enumerate(rows[:4]):
        x, y = int(r["first_x"]), int(r["first_y"])
        frame = (x-120, y-90, x+120, y+90)
        parts += [f'<g transform="translate({21+520*j},1660)">',
                  f'<text x="1" y="0" font-size="22" font-weight="bold">{r["id"]}  ·  {r["name"]}</text>',
                  pixels(IMAGE_A, 0, 20, 488, 366, crop=frame),
                  ring((float(r["x"])-frame[0])*488/240, 20+(float(r["y"])-frame[1])*366/180, 36),
                  f'<text x="1" y="418" font-size="20">{r["latitude"]}  ·  {r["longitude"]}</text>', '</g>']
    parts += ["</g></svg>"]
    return ("\n".join(parts)+"\n").encode()


def run(verify=False, source=None):
    sites = readings()
    terrain = {"elevations.csv": tab(elevations(sites, source))} if source else {}
    tick_info = dict(source="VR", panel="1, right", x_pixel_W_minutes=TICKS_X, y_pixel_S_minutes=TICKS_Y,
                     horizontal_km_bar_pixels=[1619, 1945],
                     horizontal_km_bar_metres=round(distance(position(1619, 1430), position(1945, 1430)), 2),
                     vertical_same_pixel_count_metres=round(distance(position(1619, 1104), position(1619, 1430)), 2))
    outputs = {"plots.csv": tab(sites), "numbered.svg": visual(sites), **terrain,
               "ticks.json": (json.dumps(tick_info, indent=2)+"\n").encode()}
    frozen = {p.name: p.read_bytes() for p in (IMAGE_A, IMAGE_B)}
    if not source:
        frozen["elevations.csv"] = (OUT/"elevations.csv").read_bytes()
    hashes = [f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted({**outputs, **frozen}.items())]
    outputs["SHA256SUMS"] = "".join(hashes).encode()
    for k, content in outputs.items():
        if verify:
            if (OUT/k).read_bytes() != content:
                raise ValueError(f"Changed forest check {k}")
        else:
            (OUT/k).write_bytes(content)
    return sites


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.dem)
