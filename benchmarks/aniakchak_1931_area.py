"""Post-registration check of the published Aniakchak thickness–area graphs.

All source contours, marks and areas refer to Nicholson (2003). These are
geometric comparisons of published interpretations, never model inputs.
Only numerical summaries are retained. The original review overlays stay local.
"""
import argparse
from hashlib import sha256
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label
from shapely.geometry import Polygon

from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.aniakchak_1931_figure import FIGURES, page
from benchmarks.european_airfall import ROOT, read_csv

# Half-open map windows (left, top, right, bottom) on the native page.
# Components are numbered in raster order. Retain only the listed dashes
# identified by visual inspection. The first contour also has a solid part.
WINDOWS = {"10": (837, 1128, 3911, 4044), "11": (715, 1032, 3989, 3638),
           "12": (696, 1097, 3980, 3501)}
COUNTS = {"10": 279, "11": 364, "12": 4589}
# Extent in km, representative x centres of end ticks in native pixels.
SCALES = {"10": (4., 953., 1481.5), "11": (2., 968., 1221.5), "12": (20., 868., 1430.5)}
DASHES = {
    ("10", 10): [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 18, 20, 25, 26, 27, 39, 53, 77],
    ("11", 10): [6, 7, 8, 10, 11, 12, 15, 16, 21, 23, 24, 25, 26, 27, 30, 31, 34, 36,
                 38, 39, 41, 42, 50, 54, 67, 68, 83, 87, 114, 116, 134, 136, 157, 159, 191,
                 193, 212, 216, 249, 257, 281, 284, 292, 298, 305, 308, 315, 321, 324, 326,
                 331, 333, 338, 343, 344, 351, 358, 359, 360, 361, 362, 363, 364],
    ("12", 1): [640, 641, 651, 652, 672, 692, 712, 783, 806, 886, 992, 1017, 1064,
                1151, 1278, 1299, 1405, 1533, 1554, 1720, 1805, 1892, 2166, 2196, 2458,
                2831, 2962, 3119, 3212, 3355, 3408, 3543, 3557, 3713, 3772, 3884, 4003,
                4040, 4191, 4236, 4309, 4341, 4388, 4434, 4439, 4460, 4472, 4474,
                4487, 4489, 4494, 4495],
    ("12", 10): [2980, 2992, 3071, 3120, 3211, 3327, 3416, 3512, 3608, 3716, 3788,
                 3965, 3971, 4011],
}


def point_sequence(components, boxes, panel, cm):
    """Close the visible strokes with chords. No further smoothing."""
    left, top, _, _ = WINDOWS[panel]
    points = []
    for index in DASHES[panel, cm]:
        y, x = boxes[index-1]
        dy, dx = np.where(components[y, x] == index)
        if not 500 < len(dx) < 1500:
            raise ValueError("Check the labelled dash")
        points.append([dx.mean()+x.start, dy.mean()+y.start])
    if panel == "10":
        # The east to south and southwest arc is one component. Sample the
        # two visible branches separately and skip crowded numbers at right.
        for east, start in [(True, 1985), (False, 2500)]:
            for y in range(start, 3200, 45):
                if east and (2660 <= y <= 2750 or 2900 <= y <= 2950):
                    continue
                dark = np.flatnonzero(components[y-top] == 30)
                groups = np.split(dark, np.where(np.diff(dark) > 1)[0]+1)
                band = groups[-1 if east else 0]
                if not len(band):
                    raise ValueError("Check the solid contour")
                if len(band) < 30:
                    points.append([band.mean(), y-top])
    p = np.array(points) + .5
    dx, dy = (p-p.mean(axis=0)).T
    p = p[np.argsort(np.arctan2(dy, dx))]
    if not Polygon(p).is_valid:
        raise ValueError("Self-intersecting polygon")
    return p + [left, top]


def areas(panel, points, plate):
    span, start, end = SCALES[panel]
    pixel_area = Polygon(points).area
    bar_area = pixel_area*(span/(end-start))**2
    x, y = (np.column_stack([points, np.ones(len(points))]) @ plate.coefficients.T).T
    area, perimeter = geo.GEOD.polygon_area_perimeter(x, y)
    return dict(n=len(points), pixels_squared=f"{pixel_area:.1f}",
                scale_km2=f"{bar_area:.3f}", graticule_km2=f"{abs(area)/1.e6:.3f}",
                perimeter_km=f"{perimeter/1.e3:.3f}")


def trace(native, output=None):
    if output:
        if output.resolve().is_relative_to((ROOT/"data").resolve()):
            raise ValueError("Keep marked scans outside tracked data")
        output.mkdir(parents=True, exist_ok=True)
    plates = geo.plates()
    for panel, window in WINDOWS.items():
        p = page(panel)
        file = native/f"native-{p['pdf_page']}.jpg"
        if sha256(file.read_bytes()).hexdigest() != p["image_sha256"]:
            raise ValueError("Review original plate stream")
        with Image.open(file) as source:
            image = source.convert("L").crop(window)
        components, n = label(np.asarray(image) <= 110, np.ones((3, 3)))
        if n != COUNTS[panel]:
            raise ValueError(f"Check raster decode and threshold on Fig. {panel}")
        boxes = find_objects(components)
        for figure, cm in DASHES:
            if panel != figure:
                continue
            points = point_sequence(components, boxes, panel, cm)
            for kind, group in (("full", points), ("even", points[::2]), ("odd", points[1::2])):
                yield dict(figure=panel, cm=cm, points=kind, **areas(panel, group, plates[panel]))
            if output:
                copy = image.convert("RGB")
                draw = ImageDraw.Draw(copy)
                line = [tuple(xy) for xy in points-window[:2]]
                draw.line(line+[line[0]], fill="#cc2341", width=3)
                for x, y in line:
                    draw.ellipse((x-8, y-8, x+8, y+8), fill="#ffdb2f", outline="#07564b", width=4)
                copy.save(output/f"area-{panel}-{cm}cm.png", compress_level=2)


def graph_checks(readings):
    """Compare charts to stated dispersal and outer map areas, without a new fit."""
    areas12 = [r for r in readings if r["figure"] == "12" and str(r["cm"]) == "1"]
    full, = [r for r in areas12 if r["points"] == "full"]
    samples = {f"figure-12-{r['points']}": float(r["graticule_km2"]) for r in areas12}
    samples["figure-12-bar"] = float(full["scale_km2"])
    mp, = [r for r in read_csv(geo.SOURCE/"checks/mp164-contours.csv") if r["fig_num"] == "12"]
    samples["mp164"] = float(mp["straight_closure_km2"])
    for v in read_csv(geo.AUDIT/"published-volume.csv"):
        if not v["method"].startswith("published-stroke"):
            continue
        intercept = float(v["far_T0_cm"])
        k = float(v["far_k_per_km"])
        start = float(v["last_sqrt_area_km"])
        tail = float(v["beyond_last_km3"])
        if v["unit"] == "T1":
            # Printed Walker dispersal area 181 km², p. 42. Try both
            # the measured maximum and the near-line intercept.
            cases = [("p42-observed", 181., 1.64), ("p42-near-intercept", 181., .01*float(v["near_T0_cm"]))]
        else:
            cases = [(key, a, 1.) for key, a in samples.items()]
        for key, published, t in cases:
            target = (log(intercept/t)/k)**2
            if min(target, published) <= start**2:
                raise ValueError("Read the near or measured interval separately")
            bound = t*(published-start**2)*1.e-5
            yield dict(unit=v["unit"], reading=v["method"], check=key,
                       last_graph_area_km2=f"{start**2:.3f}", graph_tail_km3=f"{tail:.7f}",
                       target_cm=f"{t:.5f}", area_km2=f"{published:.3f}",
                       extrapolated_area_km2=f"{target:.3f}",
                       extrapolated_cm_at_area=f"{intercept*exp(-k*sqrt(published)):.5f}",
                       minimum_tail_if_monotone_km3=f"{bound:.7f}", required_minus_graph_km3=f"{bound-tail:.7f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--overlay-dir", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.overlay_dir is not None and args.native_dir is None:
        parser.error("Supply --native-dir to inspect the original")
    path = FIGURES/"contour-areas.csv"
    files = {}
    if args.native_dir is not None:
        rows = list(trace(args.native_dir, args.overlay_dir))
        files[path] = geo.table(rows)
    else:
        rows = read_csv(path)
    files[FIGURES/"graph-check.csv"] = geo.table(graph_checks(rows))
    for name, body in files.items():
        if args.verify:
            if name.read_bytes() != body:
                raise ValueError(f"Check {name}")
        else:
            name.write_bytes(body)


if __name__ == "__main__":
    main()
