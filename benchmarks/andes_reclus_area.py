"""Audit the square-root areas of Reclús R1 in Stern et al. (2011), p. 92.

Two independent graph readings and two sets of source coordinates are
preserved. The second reader knew the first three map results before tracing.
No eruptive thickness samples or new volumes are estimated from these curves.
"""
import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Geod
from shapely import Polygon

from benchmarks.sakurajima_satsuma import csv_bytes

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"data/sources/reclus-r1"
OUT = ROOT/"data/audits/reclus-r1/area"
PAPER = "6682d1d08a3e1e1b83534d583e1b40d61533ac761c80a73bf6269db29910c70b"
GEOD = Geod(ellps="WGS84")
CHART_X = (106.5, 580.5)
CHART_Y = (482, 30.5)
SCALES = {"a": 139.2-16.8, "b": 123}
SHIFTS = (-2, 2)
LEVELS = (40, 15, 5)
GRAPH = (*LEVELS, 3)


def read(name):
    with (SOURCE/f"S11-{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def traces(reader="a"):
    if reader not in SCALES:
        raise ValueError(reader)
    records = read("F7" if reader == "a" else "F7-b")
    groups = {}
    for r in records:
        level = int(r["label_cm"])
        shape = groups.setdefault(level, [])
        if int(r["vertex"]) != len(shape)+1:
            raise ValueError("Missing or unordered vertex")
        if reader == "a":
            shape.append((float(r["x_px"]), float(r["y_px"])))
        else:
            # ImageMagick crop 242x191+80+43, then direct 400% enlargement.
            shape.append(tuple(start+(float(r[f"crop4_{k}"])+.5)/4-.5 for k, start in zip("xy", [80, 43])))
    if tuple(groups) != LEVELS:
        raise ValueError("Keep exactly the three complete curves")
    for level, pts in groups.items():
        shape = Polygon(pts)
        if not shape.is_valid or not shape.area or shape.bounds[2] >= 420:
            raise ValueError("Invalid or clipped contour")
        yield level, shape


def axes(x, ends):
    return (x-ends[0])/(ends[1]-ends[0])


def extremes(x, ends):
    # Both end marks and the plotted point can move within ±2 pixels.
    positions = [axes(x+i, (ends[0]+j, ends[1]+k)) for i, j, k in product(SHIFTS, repeat=3)]
    return min(positions), max(positions)


def graph():
    points = read("F8")
    if tuple(int(v["label_cm"]) for v in points) != GRAPH:
        raise ValueError("Graph R1 controls inconsistent")
    for reader in SCALES:
        prefix = "" if reader == "a" else "second_"
        for row in points:
            x, y = (float(row[f"{prefix}{k}_px"]) for k in "xy")
            xlo, xhi = extremes(x, CHART_X)
            ylo, yhi = extremes(y, CHART_Y)
            level = int(row["label_cm"])
            yield dict(reader=reader, label_cm=level, x_px=x, y_px=y,
                       graph_km=500*axes(x, CHART_X), graph_lo_km=500*xlo, graph_hi_km=500*xhi,
                       height_cm=100**axes(y, CHART_Y), height_lo_cm=100**ylo, height_hi_cm=100**yhi,
                       label_in_height_range=100**ylo <= level <= 100**yhi)


def geography(marker=False):
    anchors = read("F7-controls")
    if marker:
        # Second check on the triangle body, distinct from the contour apex.
        next(r for r in anchors if r["mark"] == "Reclús")["x_px"] = "109.5"
    pairs, planar, named = [], [], {}
    for a, b in combinations(anchors, 2):
        key = a["mark"], b["mark"]
        az, _, metres = GEOD.inv(*[float(r[k]) for r in (a, b) for k in ("lon", "lat")])
        dx, dy = (float(b[k+"_px"])-float(a[k+"_px"]) for k in "xy")
        gap = math.hypot(dx, dy)
        pairs.append(dict(start=key[0], end=key[1], geodesic_km=metres/1000, image_px=gap,
                          bar_km=gap*200/SCALES["a"], km_per_px=metres/(1000*gap),
                          geodesic_azimuth_deg=az % 360, image_azimuth_deg=math.degrees(math.atan2(dx, -dy)) % 360))
    origin = next(r for r in anchors if r["mark"] == "Reclús")
    for r in anchors:
        az, _, metres = GEOD.inv(*[float(t[k]) for t in (origin, r) for k in ("lon", "lat")])
        a = math.radians(az)
        planar.append([float(r["x_px"]), float(r["y_px"]), 1., metres*math.sin(a)/1000,
                       metres*math.cos(a)/1000])
    plane = np.array(planar)
    for i in [None, *range(len(anchors)), "towns"]:
        if i == "towns":
            use = [j for j, row in enumerate(anchors) if row["authority"] == "GeoNames"]
        else:
            use = [j for j in range(len(anchors)) if j != i]
        fit, _, rank, _ = np.linalg.lstsq(plane[use, :3], plane[use, 3:], rcond=None)
        if rank < 3 or np.linalg.det(fit[:2]) >= 0:
            raise ValueError("Degenerate or reversed geometry")
        scales = np.linalg.svd(fit[:2], compute_uv=False)
        err = np.linalg.norm(plane[:, :3]@fit-plane[:, 3:], axis=1)
        key = "towns_only" if i == "towns" else "all" if i is None else "without_"+anchors[i]["mark"]
        named[key] = dict(east_km=fit[:, 0].tolist(), north_km=fit[:, 1].tolist(),
                          axial_km_px=scales.tolist(), area_root_km_px=math.sqrt(-np.linalg.det(fit[:2])),
                          all_residuals_km=err.tolist())
    return pairs, named


def roots(p):
    """Square-root areas in image pixels. Semiaxes come from the enclosing rectangle."""
    xy = np.asarray(p.minimum_rotated_rectangle.exterior.coords)
    distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    a, b = max(distances), min(distances)
    return dict(polygon=math.sqrt(p.area), ellipse=math.sqrt(math.pi*a*b)/2,
                ellipse_without_pi=math.sqrt(a*b)/2, half_polygon=math.sqrt(p.area)/2)


def comparisons(pairs, solutions):
    chart = {(item["reader"], item["label_cm"]): item for item in graph()}
    for reader, span in SCALES.items():
        for level, polygon in traces(reader):
            point = chart[reader, level]
            if not point["label_in_height_range"]:
                raise ValueError("Do not equate graph point and closed contour with inconsistent level")
            gap = point["graph_km"]
            small, large = [roots(polygon.buffer(shift, quad_segs=32)) for shift in SHIFTS]
            for name, value in roots(polygon).items():
                root = value*200/span
                lo, hi = small[name]*200/(span+4), large[name]*200/(span-4)
                yield dict(reader=reader, label_cm=level, formula=name, graph_km=gap,
                           root_km=root, root_lo_km=lo, root_hi_km=hi, root_minus_graph_km=root-gap,
                           area_over_graph=(root/gap)**2,
                           uncertainty_overlap=lo <= point["graph_hi_km"] and hi >= point["graph_lo_km"],
                           effective_scale_km_px=gap/value,
                           required_factor=gap/root, factor_lo=point["graph_lo_km"]/hi,
                           factor_hi=point["graph_hi_km"]/lo,
                           shortest_pair_root_km=value*min(p["km_per_px"] for p in pairs),
                           longest_pair_root_km=value*max(p["km_per_px"] for p in pairs),
                           all_affine_root_km=value*solutions["all"]["area_root_km_px"])


def outline(paper, overlay=None):
    """Bind the native figures to the paper and optionally annotate them for local verification."""
    from PIL import Image, ImageDraw
    if sha256(paper.read_bytes()).hexdigest() != PAPER:
        raise ValueError("Use the 2011 journal PDF")
    with TemporaryDirectory() as temp:
        subprocess.run(["pdfimages", "-f", "11", "-l", "11", "-png", str(paper), f"{temp}/p"], check=True)
        panels = []
        for i, size in enumerate(((421, 357), (609, 591))):
            src = Image.open(Path(temp)/f"p-{i:03d}.png")
            if src.size != size:
                raise ValueError("Source pixel frame mismatch")
            panels.append(src.convert("RGB"))
    if overlay is None:
        return
    overlay.mkdir(parents=True, exist_ok=True)
    for i, panel in enumerate(panels):
        scale = 3 if not i else 2
        canvas = panel.resize((scale*panel.width, scale*panel.height), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(canvas, "RGBA")

        def px(point):
            x, y = point
            return (round((x+.5)*scale-.5), round((y+.5)*scale-.5))

        if not i:
            for r in read("F7-controls"):
                x, y = px([float(r[f"{k}_px"]) for k in "xy"])
                draw.ellipse((x-9, y-9, x+9, y+9), outline="#17825d", width=3)
            draw.line([px((x, 345)) for x in (16.8, 139.2)], fill="#17825d", width=3)
        for r, color in (("a", (224, 43, 12, 180)), ("b", (18, 92, 195, 180))):
            if not i:
                for _, polygon in traces(r):
                    draw.line([px(v) for v in polygon.exterior.coords], fill=color, width=2)
            else:
                for dot in graph():
                    if dot["reader"] == r:
                        x, y = px([dot[k+"_px"] for k in "xy"])
                        draw.line([(x-12, y), (x+12, y)], fill=color, width=2)
                        draw.line([(x, y-12), (x, y+12)], fill=color, width=2)
        canvas.save(overlay/f"figure-{7+i}.png")


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 7) if isinstance(x, (float, np.floating)) else x


def figure(rows):
    """Draw the three independent comparisons without reusing a map background."""
    evidence = {row["label_cm"]: row for row in graph() if row["reader"] == "a"}
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="363" viewBox="0 0 930 363">',
            '<title>Reclús R1. Area discrepancy between map and thickness plot</title>',
            '<desc>The printed map gives larger areas. No single length multiplier spans the three checks.</desc>',
            '<rect width="930" height="363" fill="#fff"/>',
            '<g font-family="DejaVu Sans, sans-serif" fill="#213549" font-size="13">']

    def label(x, y, text, attrs=""):
        body.append(f'<text x="{x}" y="{y}" {attrs}>{text}</text>')

    def bar(base, y, scale, low, mid, high, color):
        lo, c, hi = [base+v*scale for v in (low, mid, high)]
        body.append(f'<path d="M{lo:.2f} {y}H{hi:.2f}" stroke="{color}" stroke-width="4"/>')
        body.append(f'<circle cx="{c:.2f}" cy="{y}" r="5" fill="{color}" stroke="#fff"/>')

    title = 'font-size="16" font-weight="bold"'
    label(28, 29, "Reclús R1", 'font-size="19" font-weight="bold"')
    label(162, 29, "Areal evidence in Stern et al. (2011), p. 92", 'font-size="15"')
    label(99, 70, "Square root of area (km)", title)
    label(593, 70, "Plot / map length factor", title)
    for origin, extent, ticks in ((100, 420, list(range(0, 251, 50))), (594, 294, [0, .2, .4, .6, .8, 1])):
        for tick in ticks:
            x = round(origin+extent*tick/ticks[-1], 2)
            body.append(f'<path d="M{x} 86V260" stroke="#dae1e8" stroke-width="1"/>')
            label(x, 280, tick, 'text-anchor="middle"')
    blue, ochre = "#12638b", "#af5419"
    for i, r in enumerate(x for x in rows if x["reader"] == "a" and x["formula"] == "polygon"):
        y = 116+57*i
        level = r["label_cm"]
        point = evidence[level]
        label(80, y+4, f"{level} cm", 'text-anchor="end" font-weight="bold"')
        bar(100, y-8, 420/250, r["root_lo_km"], r["root_km"], r["root_hi_km"], blue)
        bar(100, y+8, 420/250, point["graph_lo_km"], point["graph_km"], point["graph_hi_km"], ochre)
        bar(594, y, 294, r["factor_lo"], r["required_factor"], r["factor_hi"], "#273d57")
    for x, color, text in ((100, blue, "Map trace"), (249, ochre, "Graph marker"), (594, "#273d57", "Required rescaling")):
        body.append(f'<circle cx="{x}" cy="307" r="5" fill="{color}"/>')
        label(x+12, 311, text)
    label(28, 343, "Reader A. Bars show ±2 pixel perturbations of traces and marks. The clipped 3 cm curve is excluded.")
    return ("\n".join(body+["</g>", "</svg>"])+"\n").encode()


def audit(verify=True, paper=None, overlay=None):
    if paper is not None:
        outline(paper, overlay)
    elif overlay:
        raise ValueError("Supply --paper with --overlay")
    plan = (OUT/"PLAN.md").read_bytes()
    if sha256(plan).hexdigest() != "4aa9a9cf659968d49a1545cd3b85e2a7f8c4abe40d537650ac637218fd13df75":
        raise ValueError("Changed numerical protocol")
    pairs, geometry = geography()
    rows = list(comparisons(pairs, geometry))
    files = {"area.svg": figure(rows)}
    for name, values in (("graph", list(graph())), ("map", rows), ("geodesics", pairs)):
        files[name+".csv"] = csv_bytes(list(values[0]), rounded(values))
    stamp = dict(plan_sha256=sha256(plan).hexdigest(), pdf_sha256=PAPER,
                 evidence={f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(SOURCE.glob("S11-F[78]*.csv"))},
                 affine=geometry, triangle_body_x109_5=geography(marker=True)[1]["all"],
                 digests={k: sha256(v).hexdigest() for k, v in files.items()})
    files["diagnostic.json"] = (json.dumps(rounded(stamp), indent=2, ensure_ascii=False)+"\n").encode()
    for name, data in files.items():
        path = OUT/name
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Changed {path}")
        else:
            path.write_bytes(data)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="Stern et al. (2011) publisher PDF")
    parser.add_argument("--overlay", type=Path, help="Place local review overlays in this directory")
    parser.add_argument("--write", action="store_true", help="Regenerate public summaries")
    args = parser.parse_args()
    for row in audit(not args.write, args.paper, args.overlay):
        if row["formula"] == "polygon":
            print(row["reader"], row["label_cm"], round(row["root_km"], 2), round(row["graph_km"], 2),
                  round(row["area_over_graph"], 2))
