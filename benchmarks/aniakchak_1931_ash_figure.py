"""A bearing–range view of the released T1 survey and four omission masks."""
import argparse
from csv import DictReader
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"data/audits/aniakchak-1931/ash"
INK, SUB, BLUE, OCHRE = "#142d3c", "#48606e", "#1b5c7b", "#ac431a"
LIGHT, SHADE = "#edf4f6", "#ffe4cf"


def records(name):
    with (BASE/name).open(encoding="utf-8") as f:
        return list(DictReader(f))


def figure():
    sites = records("sites.csv")
    variants = {r["case"]: r for r in records("geometry.csv")}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 660" role="img" '
           'aria-labelledby="title desc" font-family="DejaVu Sans,sans-serif">',
           '<title id="title">Aniakchak 1931 T1 sampling by bearing and radius</title>',
           '<desc id="desc">The four western ash stations occupy bearings between the grey '
           'pumice at 30 and the tan pumice at AC-01. Removing them opens a 142.5 degree gap. '
           'Repaired station 66 lies to the northeast among many other bearings.</desc>']
    put = svg.append

    def text(x, y, t, size=14, color=INK, anchor="start", weight=400):
        put(f'<text x="{x:.2f}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{escape(t)}</text>')

    def box(x, y, width, height, color):
        put(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{color}"/>')

    def line(x1, y1, x2, y2, color):
        put(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" stroke="{color}" fill="none"/>')

    def xpos(deg):
        return 168 + 2.3*float(deg)

    def ypos(km):
        return 382 - 17*float(km)

    def mark(x, y, ash):
        if ash:
            put(f'<path d="M{x:.2f},{y-7:.2f} l7,7 -7,7 -7,-7z" fill="{OCHRE}" stroke="white"/>')
        else:
            put(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.7" fill="{BLUE}" stroke="white"/>')

    box(0, 0, 1120, 660, "white")
    text(34, 36, "Aniakchak 1931 T1    /    Where the five thin ash beds fall", 24, weight=700)
    text(34, 65, "Each symbol represents one fitted position. The lower strips show bearings retained after omission.", 16, SUB)
    text(34, 102, "Radius (km)", 14, SUB)
    box(168, ypos(10), 828, 17*8.5, LIGHT)
    for k in (0, 4, 8, 12, 16):
        text(146, ypos(k)+5, str(k), 14, SUB, "end")
        line(168, ypos(k), 996, ypos(k), "#cedfe5")
    for k in range(0, 361, 45):
        x = xpos(k)
        line(x, ypos(16), x, 382, "#cedfe5")
        text(x, 100, f"{k}°  {('N','NE','E','SE','S','SW','W','NW','N')[k//45]}", 14, SUB, "middle")
    text(1006, 244, "1.5–10 km", 13, SUB)
    text(1006, 262, "annulus", 13, SUB)
    offset = {"66": (0, -15), "30": (0, 24), "53": (18, -8), "52": (22, 4),
              "AC-01": (0, 26), "AC-02": (7, -17), "AC-03": (0, 27),
              "AC-04": (0, -16), "AC-05": (-8, 26), "63": (7, -16)}
    for site in sites:
        k = site["site"]
        x, y = xpos(site["bearing_deg"]), ypos(site["r_km"])
        ash = site["ash"] == "1"
        put(f'<g><title>{k} · {site["bearing_deg"]}° · {site["r_km"]} km</title>')
        mark(x, y, ash)
        if k in offset:
            dx, dy = offset[k]
            text(x+dx, round(y+dy, 2), k, 14, OCHRE if ash else BLUE, "middle", 700)
        put("</g>")
    mark(177, 405, False)
    text(193, 410, "Pumice described in T1")
    mark(435, 405, True)
    text(452, 410, "Only ash described in T1")
    box(718, 398, 28, 14, SHADE)
    text(756, 410, "Widest unsampled interval")
    text(34, 446, "Stations retained", 14, SUB)
    text(1056, 446, "Gap", 14, SUB, "middle")
    variants_to_draw = [("principal", "All 37"), ("omit-66", "Without 66"),
                        ("omit-AC-02+AC-03+AC-04+AC-05", "Without AC-02–05"),
                        ("omit-ash", "Without all five"), ("complete", "Complete only")]
    for i, (key, name) in enumerate(variants_to_draw):
        r = variants[key]
        y = 455 + 32*i
        start, end = xpos(r["gap_from_deg"]), xpos(r["gap_to_deg"])
        if start >= end:
            raise ValueError(f"Replot gap across north in {key}")
        text(34, y+16, name, 12, INK, weight=600)
        box(168, y, 828, 22, LIGHT)
        box(start, y, end-start, 22, SHADE)
        for site in sites:
            if site["site"] not in r["omitted"].split():
                box(xpos(site["bearing_deg"])-1, y, 2, 22, OCHRE if site["ash"] == "1" else BLUE)
        text(1056, y+16, f'{float(r["gap_deg"]):.1f}°', 15, INK, "middle", 700)
    text(34, 642, "Main Crater origin. Clockwise from north. Each strip spans 0–360°. Overlapping marks can share a pixel.", 15, SUB)
    put("</svg>")
    return ("\n".join(svg)+"\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    file = parser.parse_args().output
    content = figure()
    if file:
        file.write_bytes(content)
    elif content != (BASE/"support.svg").read_bytes():
        raise ValueError("Changed bearing plot")
