"""Check the four published Tambora core leads. No fitting or network access."""

import argparse
from fractions import Fraction as F
import json
from math import ceil, cos, floor, radians, sin
from pathlib import Path

import numpy as np

from .tambora_archive import AUDIT, ROOT, build, digest, encode, km, rows, verify_inputs

HERE = AUDIT / "marine"
TILE = "ETOPO_2022_v1_15s_N00E105_surface.tif"
RELIEF = ROOT / "src/empirical_isopach/assets/relief/isopach-sources.json"
# Longitude east, latitude south, both positive until passing a position to Geod.
CANDIDATES = {"table": (117.8, 4.46), "supplied": (118.8, 4.46)}
# van Weering (1986) pp. 17–18. Keep the CTD separate from the two cores.
CONTROLS = {
    "42-CTD": (116 + 17.5 / 60, 10 + 49 / 60, 3157),
    "5-CTD": (118 + 28.5 / 60, 9 + 11.5 / 60, 2010),
    "5-BX": (118 + 37.5 / 60, 9 + 13 / 60, 2085),
    "5-PC": (118 + 28 / 60, 9 + 13.2 / 60, 2070),
}
BOXES = ((0.005, 0.05), (0.05, 0.05), (0.15, 0.15))  # half-width south, east
# 2013 Table 1 against the existing crosswalk. Preserve displayed decimal places.
SITES = {
    "T84-27": ("117.8", "4.46", 3, 1990),
    "T84-37": ("116.33", "7.86", 20, 1530),
    "T84-42": ("116.3", "10.78", 4, 3150),
    "G6.5": ("118.46", "9.21", 20, 2070),
}
# Part 2 index, then Part 3A position digits and sounder. No coordinate on 3-0206/0225.
OPERATIONS = (
    ("T84-37", "1-1780", "box", 116.30, 7.85, "1161809", "075102", 1530),
    ("T84-37", "1-1781", "piston", 116.33, 7.87, "1162004", "075203", 1530),
    ("T84-42", "1-0285", "box", 116.30, 10.78, "1161801", "104709", 3122),
    ("T84-42", "1-0304", "piston", 116.30, 10.78, "1161807", "104700", 3150),
    ("G6.5", "1-0301", "box", 118.62, 9.22, "1183700", "091300", 2090),
    ("G6.5", "1-0320", "piston", 118.47, 9.22, "1182800", "091302", 2070),
)


def check_sites():
    verify_inputs()
    for name, records in build().items():
        if encode(records) != (AUDIT / name).read_bytes():
            raise ValueError(f"Recheck {name}")
    decisions = {r["location"]: r["treatment"] for r in rows(AUDIT / "decisions.csv")}
    sites = [r for r in rows(AUDIT / "supplied-crosswalk.csv") if r["reference"] == "K2013"]
    if len(sites) != 4 or {r["location"] for r in sites} != SITES.keys():
        raise ValueError("Reconcile the published marine keys")
    for r in sites:
        key = r["location"]
        lon, south, bed, _ = SITES[key]
        if ((r["compiled_lon"], r["compiled_lat"], r["compiled_cm"]) != (lon, "-" + south, str(bed))
                or decisions[key] != "core_pending"):
            raise ValueError(f"Reconcile {key} before using this comparison")
        if key == "T84-27":
            for which, prefix in (("table", "compiled"), ("supplied", "supplied")):
                if CANDIDATES[which] != (float(r[prefix + "_lon"]), -float(r[prefix + "_lat"])):
                    raise ValueError("Changed 84-27 position")


def coordinate(raw, divisor):
    """Read the last two digits as units of 1/divisor minutes, for comparison only."""
    return int(raw[:-4]) + (int(raw[-4:-2]) + F(int(raw[-2:]), divisor)) / 60


def compare_forms():
    for key, form, gear, east, south, x, y, sounding in OPERATIONS:
        lon, lat, _, depth = SITES[key]
        row = dict(sample=key, form=form, gear=gear, sounder_minus_paper_m=sounding - depth,
                   index_offset_km=f"{km((east, -south), (float(lon), -float(lat))):.3f}")
        # Require both axes to match. Half-unit intervals are closed on both sides.
        for divisor, unit in ((100, "hundredths"), (60, "seconds"), (10, "tenths")):
            error = []
            for raw, printed in ((x, lon), (y, lat)):
                step = F(1, 10 ** len(printed.split(".")[1]))
                delta = coordinate(raw, divisor) - F(printed)
                error.append((abs(delta) <= step / 2 + F(1, 120 * divisor), 0 <= delta < step))
            row[unit + "_round"] = int(all(a for a, _ in error))
            row[unit + "_truncate"] = int(all(b for _, b in error))
        yield row


def centre(east, south):
    # Stabilize exact grid ties in decimal coordinates before taking floors.
    return round((south * 240) - 0.5, 8), round((east - 105) * 240 - 0.5, 8)


def window(point, half=(0, 0)):
    """Smallest grid window spanning every bilinear stencil for the rectangle."""
    return tuple(slice(floor(z - 240 * h), ceil(z + 240 * h) + 1)
                 for z, h in zip(centre(*point), half, strict=True))


def windows():
    for key, point in CANDIDATES.items():
        yield key, window(point, BOXES[-1])
    for key, (east, south, _) in CONTROLS.items():
        yield key, window((east, south))


def extract(tile):
    from PIL import Image

    entry, = [r for r in json.loads(RELIEF.read_text())["sources"] if r["file"] == TILE]
    if digest(tile) != entry["sha256"]:
        raise ValueError(f"Need the original {TILE}")
    with Image.open(tile) as im:
        if (im.size != (3600, 3600) or im.tag_v2[33922] != (0, 0, 0, 105, 0, 0)
                or im.tag_v2[33550][:2] != (1 / 240, 1 / 240)):
            raise ValueError("Unexpected ETOPO registration")
        for key, (i, j) in windows():
            block = -np.asarray(im.crop((j.start, i.start, j.stop, i.stop)))
            if not (np.isfinite(block) & (block == np.rint(block)) & (block > 0) & (block < 12000)).all():
                raise ValueError("Expected valid submerged cells with integral metre depths")
            for k, values in enumerate(block.astype(int), i.start):
                yield dict(window=key, row=k, first_col=j.start, depths_m=" ".join(map(str, values)))


def read_cells(path):
    if digest(path) != "c100ca9b36d0d35dcf9d937cabd32397d698c31e43d0e663b44d1ec88f3c4479":
        raise ValueError("Changed ETOPO windows")
    cells = {}
    for r in rows(path):
        for j, d in enumerate(r["depths_m"].split(), int(r["first_col"])):
            cells[int(r["row"]), j] = int(d)
    return cells


def sample(cells, point):
    y, x = centre(*point)
    i, j = floor(y), floor(x)
    a, b = y - i, x - j
    value = sum(cells[i + di, j + dj] * wy * wx
                for di, wy in enumerate((1 - a, a)) for dj, wx in enumerate((1 - b, b)))
    return cells[floor(y + 0.5), floor(x + 0.5)], round(value, 6)


def envelope(cells, point, half):
    iy, ix = window(point, half)
    depths = [cells[i, j] for i in range(iy.start, iy.stop) for j in range(ix.start, ix.stop)]
    return min(depths), max(depths)


def screen(ranges, margin, level):
    def touches(pair):
        return pair[0] <= 1990 + margin and pair[1] >= 1954 - margin

    for candidate, other in (("table", "supplied"), ("supplied", "table")):
        if not touches(ranges[candidate][level]) and touches(ranges[other][0]):
            return f"{candidate} disfavoured"
    return "inconclusive"


PUMP = (118 + 1 / 60, -4.5)
STOP = (118 + 6 / 60, -4 - 34 / 60)


def knots(kilometres, minutes):
    return kilometres * 60 / (minutes * 1.852)


def motion(east, south):
    """Conditional travel to 3-1149. Neither end is an exact corer fix."""
    d = km((east, -south), PUMP)
    # Lower bound on straight-line distance between ECEF points even at the
    # closest allowed longitudes. Horizontal radius >= a*cos(max |latitude|).
    gap = abs(east - PUMP[0]) - 0.05 - 0.5 / 60
    radius = 6378.137 * cos(radians(max(south + 0.005, abs(PUMP[1]) + 0.5 / 60)))
    lower = 2 * radius * sin(radians(max(0, gap)) / 2)
    return d, knots(d, 55), knots(lower, 56), knots(d, 190)


def calculate(cells):
    errors = []
    for key, (east, south, logged) in CONTROLS.items():
        depths = sample(cells, (east, south))
        errors.extend(abs(d - logged) for d in depths)
        print(key, "m logged, nearest, bilinear", logged, *depths)
    ranges = {}
    for key, point in CANDIDATES.items():
        ranges[key] = [envelope(cells, point, half) for half in BOXES]
        print(key, "m nearest, bilinear, bounds", *sample(cells, point), ranges[key])
        print(key, "km, box kn, lower bound kn, long core kn",
              *(f"{v:.3f}" for v in motion(*point)))
        start = (point[0], -point[1])
        print(key, "box to pump end kn", round(knots(km(start, STOP), 85), 3))
    print("3-1149 underway kn", round(knots(km(PUMP, STOP), 30), 3))
    for allowance in sorted({200, max(errors + [200])}):
        print(f"±{allowance} m", screen(ranges, allowance, 1), "stress", screen(ranges, allowance, 2))
    return ranges


def figure(ranges):
    """Two conditional comparisons, with distinct scales for motion and bathymetry."""
    ink, muted, grid = "#123345", "#435e70", "#d6dfe4"
    colours = {"table": "#08675f", "supplied": "#a8461d"}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 720" role="img" '
           'aria-labelledby="title desc">',
           '<title id="title">Two candidate longitudes for Tyro 84-27</title>',
           '<desc id="desc">The eastern position requires much faster travel after the box core. '
           'Both locations allow plausible depths when station uncertainty increases.</desc>',
           '<rect width="1100" height="720" fill="white"/>',
           f'<g font-family="DejaVu Sans, sans-serif" fill="{ink}">']

    def label(x, y, text, size=17, colour=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{colour}" text-anchor="{anchor}">{text}</text>')

    def bar(x, y, width, height, colour):
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="{height}" fill="{colour}"/>')

    label(42, 46, "Where was Tyro when it sampled station 84-27?", 30, ink, 700)
    label(42, 80, "South Makassar Basin   /   12 November 1984   /   both candidates at 4.46° S", 18, muted)
    bar(42, 103, 1016, 1, grid)
    label(42, 140, "Speed needed to reach the 19:00 water sample", 22, ink, 700)
    label(42, 169, "Minimum speed in knots from each location, starting at the time on each core form.", 17, muted)
    speed_scale = 12
    for n in range(0, 56, 10):
        x = 334 + speed_scale * n
        bar(x, 215, 1, 153, grid)
        label(x, 391, n, 16, muted, anchor="middle")
    mark = 334 + 14 * speed_scale
    label(mark, 204, "14 kn listed speed", 16, muted, 700, "middle")
    label(42, 435, "Sea floor depth near each candidate", 22, ink, 700)
    label(42, 464, "Grid depths in metres within ±0.05° on both axes, including interpolation neighbours.", 17, muted)
    for n in range(0, 2001, 500):
        x = 334 + n * 0.31
        bar(x, 506, 1, 100, grid)
        label(x, 632, f"{n:,}", 16, muted, anchor="middle")
    left = 334 + 1954 * 0.31
    bar(left, 506, (1990 - 1954) * 0.31, 100, "#ecd789")
    label(1048, 494, "Logged 1,954 to 1,990 m", 16, "#73520b", 700, "end")
    for k, (key, point) in enumerate(CANDIDATES.items()):
        c = colours[key]
        name = f"{point[0]}° E"
        label(42, 245 + 83 * k, name, 21, c, 700)
        label(42, 269 + 83 * k, "2013 paper" if k == 0 else "Supplied CSV", 16, muted)
        _, box, _, early = motion(*point)
        for j, (caption, speed) in enumerate((("18:05 box", box), ("15:50 long", early))):
            y = 236 + 83 * k + 30 * j
            label(197, y + 6, caption)
            w = speed_scale * speed
            bar(334, y - 8, w, 16, c)
            label(344 + w, y + 6, f"{speed:.1f}", 17, c, 700)
        lo, hi = ranges[key][1]
        y = 530 + 52 * k
        label(42, y + 6, name, 20, c, 700)
        label(172, y + 6, f"{lo:,}–{hi:,} m", 17, c, 700)
        bar(334 + 0.31 * lo, y - 9, (hi - lo) * 0.31, 18, c)
    for x, top, end, colour in ((mark, 212, 369, ink), (left, 506, 606, "#73520b"),
                                 (334 + 1990 * 0.31, 506, 606, "#73520b")):
        out.append(f'<path d="M{x:.1f} {top} V{end}" stroke="{colour}" stroke-width="2" '
                   'stroke-dasharray="4 3"/>')
    bar(42, 652, 1016, 1, grid)
    label(42, 679, "The box time constrains the long core only if they shared a location and clock.", 17, ink, 700)
    label(42, 704, "Snellius II forms 3-0206, 3-0225, 3-1149   /   Marhisdata 6766   /   NOAA ETOPO 2022", 15, muted)
    return ("\n".join(out + ["</g></svg>"]) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", type=Path, help="Also check extraction against the registered GeoTIFF")
    parser.add_argument("--output", type=Path, help="Rebuild in a new directory instead of comparing")
    args = parser.parse_args()
    check_sites()
    path = HERE / "depths.csv"
    if args.tile and encode(list(extract(args.tile))) != path.read_bytes():
        raise ValueError("Extraction differs from the archived ETOPO cells")
    ranges = calculate(read_cells(path))
    products = {"forms.csv": encode(list(compare_forms())), "longitude.svg": figure(ranges)}
    if args.output:
        args.output.mkdir(parents=True)
    for name, content in products.items():
        if args.output:
            (args.output / name).write_bytes(content)
        elif (HERE / name).read_bytes() != content:
            raise ValueError(f"Changed marine comparison {name}")
    print("Four reported core leads checked. Survey decisions remain pending.")


if __name__ == "__main__":
    main()
