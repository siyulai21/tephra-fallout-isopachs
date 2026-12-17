"""Draw the unadjusted Marella positions from the audited source frames."""
import argparse
from html import escape
from pathlib import Path

from .pinatubo_sections import STUDY, local_xy, marks, products

INK = "#163043"
SOFT = "#465e6a"
COLORS = {"P3": "#147a70", "P6": "#99500e", "P7": INK, "P13": "#744b99"}


def layout():
    scores = products()["marella.csv"]
    best = {r["frame"]: r for r in scores if r["adjustment"] == "none" and r["rank"] == 1}
    sites = {p.key: p for f, group in marks().items() if f in COLORS for p in group}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="660" viewBox="0 0 1000 660">',
           '<title>Pinatubo 1991, five groups of mapped positions near Marella</title>',
           '<desc>Four layer maps share a pattern. The group around P7-096 agrees with the early '
           'photograph on A, B and C. The D marker is unresolved.</desc>',
           '<rect width="1000" height="660" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, content, size=18, color=INK, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(content)}</text>')

    text(32, 42, "Five groups of map symbols near the Marella River", 29, weight=700)
    text(32, 77, "Pinatubo 1991   /   Positions from each map’s graticule, before any shift", 19, SOFT)
    svg.append('<rect x="32" y="107" width="370" height="506" rx="9" fill="#f2f6f7"/>')
    text(360, 145, "N", 16, weight=700, anchor="middle")
    svg.append(f'<path d="M360 183v-28m-6 9 6-10 6 10M240 169h70" stroke="{INK}" '
               'stroke-width="2" fill="none"/>')
    text(275, 158, "500 m", 15, SOFT, anchor="middle")
    text(440, 132, "Candidate links  /  printed thickness in cm", 20, weight=700)
    text(440, 179, "C marker", 16, SOFT, 700)
    for i, (frame, label) in enumerate(zip(COLORS, "ABCD", strict=True)):
        text(610 + 105*i, 179, label, 21, COLORS[frame], 700, "middle")

    positions = [(93, 65, 178), (94, 65, 299), (95, 309, 321), (97, 269, 508), (96, 121, 587)]
    for row, (number, lx, ly) in enumerate(positions):
        key = f"P7-{number:03}"
        text(lx, ly, f"{number:03}", 17, weight=700)
        y = 221 + row*48
        if number == 96:
            svg.append(f'<rect x="427" y="{y-31}" width="542" height="45" rx="6" fill="#e4f3f0"/>')
        text(440, y, key, 18, weight=700)
        for i, (frame, color) in enumerate(COLORS.items()):
            point = sites[key if frame == "P7" else best[frame][key]]
            east, north = local_xy(point)
            x0, y0 = 95 + 0.14*(east+7200), 137 - 0.14*(north+5150)
            svg.append(f'<circle cx="{x0:.2f}" cy="{y0:.2f}" r="6.5" fill="{color}" '
                       f'stroke="white" stroke-width="1"><title>{point.key}</title></circle>')
            value = "?" if point.label == "unclear" else point.label
            text(610 + 105*i, y, value, 21, color, 700, "middle")

    text(440, 473, "Photo 4B   /   12 July 1991", 19, weight=700)
    text(440, 507, "A about 4 cm, B 2.5–5 cm and C 33 cm", 18)
    text(440, 536, "agree with the group around P7-096.", 18)
    text(440, 575, "Two D beds flank water-reworked ash.", 18)
    text(440, 604, "The photo cannot establish the final D thickness.", 18)
    text(32, 643, "Paladio-Melosantos et al. (1996), Figs. 3, 6, 7 and 13.   ?  Unresolved in the archive.", 16, SOFT)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new SVG instead of verifying.")
    args = parser.parse_args()
    if args.output:
        args.output.write_text(layout(), encoding="utf-8")
    elif (STUDY / "marella.svg").read_text(encoding="utf-8") != layout():
        raise ValueError("Check the Marella diagram against the tables")
