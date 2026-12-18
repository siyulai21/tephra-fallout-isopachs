"""Build the Taal summary graphic from verified public comparison tables."""
import argparse
from html import escape

import pandas as pd

from .taal_volume import HOME


def figure(directory):
    outline = pd.read_csv(directory/"map.csv")
    volume = pd.read_csv(directory/"volumes.csv").set_index(["case", "law"])
    ink, soft, grid = "#122d3e", "#466173", "#d4e0e3"
    direct, summed = "#265d98", "#b7441c"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 646" '
           'width="1200" height="646" role="img" aria-labelledby="title desc">',
           '<title id="title">Taal, January 2020. How much ground lies inside each contour?</title>',
           '<desc id="desc">The three outer map areas agree with running sums. Using sums raises '
           'volume under all three thinning laws. The capped Weibull gives lower volumes.</desc>',
           '<rect width="1200" height="646" fill="#f6f9fa"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=16, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x:.3f}" y="{y}" fill="{color}" font-weight="{weight}" '
                   f'font-size="{size}" text-anchor="{anchor}">{escape(text)}</text>')

    def line(x, y, a, b, color=grid, width=1, dash="none"):
        out.append(f'<line x1="{x:.3f}" y1="{y}" x2="{a:.3f}" y2="{b:.3f}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    label(34, 39, "TAAL   /   JANUARY 2020", 16, soft, 700)
    label(34, 84, "The map encloses more ground than the volume plot uses", 31, ink, 700)
    for x, color, text in [(36, direct, "Each table entry"), (296, summed, "Running sum of entries")]:
        line(x, 123, x+28, 123, color, 12)
        label(x+39, 129, text, 17, color, 700)
    line(632, 123, 659, 123, ink, 3)
    for x in (632, 659):
        line(x, 116, x, 130, ink, 2)
    label(674, 129, "Map trace with scale bar and grid", 17)
    line(34, 155, 1166, 155)
    line(578, 178, 578, 518)
    label(34, 197, "Enclosed area  /  km²", 22, ink, 700)
    label(606, 197, "Bulk fallout volume  /  km³", 22, ink, 700)
    label(34, 225, "Three outer contours from Figure 4a", 16, soft)
    label(606, 225, "Seven levels with 45 cm at the innermost contour", 16, soft)

    def area(v):
        return 127+v*.041

    def vol(v):
        return 787+v*2170

    for tick in [0, 3000, 6000, 9000]:
        line(area(tick), 248, area(tick), 495)
        label(area(tick), 517, f"{tick:,}", 15, soft, anchor="middle")
    for i, row in enumerate(outline.itertuples()):
        y = 278+86*i
        label(34, y+5, f"{row.cm:.2f} cm", 16)
        for offset, value, color in [(-17, row.printed_km2, direct), (0, row.summed_km2, summed)]:
            line(area(0), y+offset, area(value), y+offset, color, 12)
            label(area(value)+7, y+offset+5, f"{value:,.0f}", 15, color, 700)
        left, right = area(row.bar_km2), area(row.ticks_km2)
        line(left, y+18, right, y+18, ink, 3)
        for x in (left, right):
            line(x, y+11, x, y+25, ink, 2)
    for tick in [0., .05, .1, .15]:
        line(vol(tick), 248, vol(tick), 495, soft if tick == .1 else grid,
             dash="5 4" if tick == .1 else "none")
        label(vol(tick), 517, f"{tick:.2f}", 15, soft, anchor="middle")
    for i, (law, text) in enumerate([("exponential", "Two segments"), ("power", "Power law"),
                                     ("weibull", "Weibull"), ("weibull", "Weibull, 1 m cap")]):
        y = 274+63*i
        label(606, y+5, text, 17)
        for offset, case, color in [(-9, "direct45", direct), (9, "bands45", summed)]:
            v = volume.loc[(case, law), "capped_km3" if i == 3 else "km3"]
            line(vol(0), y+offset, vol(v), y+offset, color, 13)
            line(vol(v)+4, y+offset, vol(v)+60, y+offset, "#f6f9fa", 16)
            label(vol(v)+7, y+offset+5, f"{v:.3f}", 15, color, 700)
    line(34, 539, 1166, 539)
    label(34, 571, "The map supports running sums. The fitting plot follows individual entries.", 20, ink, 700)
    label(34, 600, "The 1 m limit is hypothetical. The map marks show two scales for one trace. Neither supplies a field station.", 16, soft)
    label(34, 626, "Source data © Balangue-Tarriela et al. (2022), CC BY 4.0, doi 10.1007/s00445-022-01534-y. New traces and fits.", 15, soft)
    return "\n".join(out+["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    svg = figure(HOME/"results")
    path = HOME/"comparison.svg"
    if args.write:
        path.write_text(svg, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != svg:
        raise SystemExit("Taal graphic differs from archived tables")
    print("Wrote" if args.write else "Verified", path.name)
