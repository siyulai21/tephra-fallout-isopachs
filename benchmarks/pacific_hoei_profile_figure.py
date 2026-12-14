"""Accessible vector summary from the archived 1707 profile tables. No model fit required."""
import argparse
import csv
from html import escape
from math import log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/"data/audits/fuji-hoei-revision/opening-profiles"
INK, SUBTLE, GRID = "#183240", "#445e6d", "#d8e0e4"
INSIDE, OUTSIDE = "#b24a27", "#116679"


def records(name):
    with (HERE/f"results/{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw():
    text = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="660" viewBox="0 0 1180 660"',
            ' role="img" aria-labelledby="title desc">',
            '<title id="title">Hōei opening pumice. The inferred centre dominates the volume change.</title>',
            '<desc id="desc">The 93-site median map averages hundreds of metres in the first rings, far '
            'inside the first observation. The 69-site integral more than doubles on moving to the opening. '
            'The same change lowers the 93-site integral.</desc>',
            '<rect width="1180" height="660" fill="white"/>',
            '<g font-family="DejaVu Sans, sans-serif" fill="#183240">']

    def label(x, y, content, size=15, color=INK, weight=400, anchor="start"):
        text.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                    f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(content))}</text>')

    def line(x, y, a, b, color=GRID, width=1., dashed=False):
        pattern = ' stroke-dasharray="5 4"' if dashed else ""
        text.append(f'<path d="M{x:.2f},{y:.2f} L{a:.2f},{b:.2f}" fill="none" '
                    f'stroke="{color}" stroke-width="{width}"{pattern}/>')

    def box(x, y, w, h, color):
        text.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    label(38, 33, "FUJI   /   16 DECEMBER 1707   /   OPENING WHITE PUMICE", 14, OUTSIDE, 700)
    label(38, 74, "Changing the source moves the inferred volume in opposite directions", 27, weight=700)
    label(38, 105, "Each pair keeps the same observations. All volumes integrate the pointwise median thickness over Earth.", 17, SUBTLE)
    line(38, 127, 1142, 127)
    label(38, 164, "Thickness by distance", 21, weight=700)
    label(38, 191, "Ring means in metres for the 93-site opening fit", 16, SUBTLE)
    label(622, 164, "Where the integral changes", 21, weight=700)
    label(622, 191, "Bulk volume in km³ by survey and source location", 16, SUBTLE)
    panels = {row["scenario"]: row for row in records("panels")}
    core = panels["core"]
    edge = float(core["inner_km"])

    def project(x):
        return 91.+113.*x

    def height(y):
        return 504.-55.*(log10(y)+2.)

    for y in (.01, .1, 1, 10, 100, 1000):
        line(project(0), height(y), project(4), height(y))
        label(80, height(y)+5, f"{y:g}", 14, SUBTLE, anchor="end")
    for x in range(5):
        label(project(x), 528, str(x), 15, SUBTLE, anchor="middle")
    label(316, 553, "Distance from the opening (km)", 15, SUBTLE, anchor="middle")
    line(project(edge), 226, project(edge), 504, SUBTLE, dashed=True)
    label(project(edge)+7, 248, f"First site at {edge:.2f} km", 14, weight=700)
    for r in records("rings"):
        if r["panel"] != "core" or r["final"] != "True" or r["level"] != "median":
            continue
        a, b = float(r["from_km"]), float(r["to_km"])
        v = float(r["mean_cm"])/100.
        color = INSIDE if b <= edge+1.e-10 else OUTSIDE
        line(project(a), height(v), project(b), height(v), color, 5.)
        if a in (.25, .5, .75, 1., 1.5, 3.):
            label(project((a+b)/2), height(v)-9, f"{v:.2g}" if v < 10. else f"{v:.0f}", 14, color, 700, "middle")
    line(580, 153, 580, 555)
    def right(v):
        return 749.+620.*v
    label(625, 221, "Sites", 13, SUBTLE, 700, "middle")
    for x in (0, .1, .2, .3, .4, .5, .6):
        line(right(x), 229, right(x), 504)
        label(right(x), 528, f"{x:g}", 14, SUBTLE, anchor="middle")
    parts = {r["panel"]: float(r["integral_km3"]) for r in records("cumulative")
             if r["final"] == "True" and r["level"] == "median" and r["radius"] == "inner"}
    cases = [("69", "release", "release-at-opening"), ("93", "core-original", "core"),
             ("98", "origin-original", "candidate")]
    for i, (n, original, moved) in enumerate(cases):
        y = 235+95*i
        label(612, y+36, n, 18, weight=700)
        for j, (name, title) in enumerate(((original, "Original"), (moved, "Opening"))):
            row = panels[name]
            t = y+34*j
            v, part = float(row["median_map_km3"]), parts[name]
            label(735, t+17, title, 15, SUBTLE, anchor="end")
            box(right(0), t, right(part)-right(0), 24, INSIDE)
            box(right(part), t, right(v)-right(part), 24, OUTSIDE)
            label(right(v)+6, t+17, f"{v:.3f}", 15, INK, 700)
    label(935, 553, "Integrated median thickness (km³)", 15, SUBTLE, anchor="middle")
    line(38, 572, 1142, 572)
    box(39, 592, 20, 14, INSIDE)
    label(71, 605, "Inside the first observed radius", 16, weight=700)
    box(395, 592, 20, 14, OUTSIDE)
    label(427, 605, "At larger radii", 16, weight=700)
    label(39, 637, "The first observed radius varies by fit. Rings use equal-area polar distance. Regional thickness can exceed local surviving beds.", 15, SUBTLE)
    return ("\n".join(text+["</g>", "</svg>", ""])).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    figure = HERE/"profiles.svg"
    if args.verify:
        if figure.read_bytes() != draw():
            raise ValueError("Stale figure")
    else:
        figure.write_bytes(draw())


if __name__ == "__main__":
    main()
