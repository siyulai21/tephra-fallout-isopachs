"""Draw the Pinatubo scatter comparison from the study tables."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from benchmarks.pinatubo_marella import OUT


def figure(folder):
    ranges = pd.read_csv(folder / "ranges.csv").query("window == 'core' and power == 13")
    ranges = ranges.set_index(["panel", "field"])
    local = pd.read_csv(folder / "withheld.csv").query(
        "kind == 'measurement' and panel == 'independent_outer' and power == 13")
    events = pd.read_csv(folder / "events.csv")
    same = events.query("Kind == 'measurement' and design == 'quadrants' and fold == 2 and power == 13")
    same = same[same.EvidenceID.isin(local.id)]
    if len(same) != 5 or set(same.EvidenceID) != set(local.id):
        raise ValueError("Different southwest sites")
    folds = pd.read_csv(folder / "folds.csv").query("Kind == 'measurement' and power == 13")
    folds = folds.set_index(["design", "fold"])
    if len(local) != 5 or len(folds) != 9 or not folds.index.is_unique or not ranges.index.is_unique:
        raise ValueError("Check score roster")

    ink, muted, teal, ochre = "#152f44", "#486374", "#007369", "#aa4c1d"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="706" viewBox="0 0 1240 706">',
           '<title>Pinatubo 1991, climactic fallout</title>',
           '<desc>Allowing spatially shared variation separates the bed and field medians. '
           'Independent scatter scores better at five Marella beds but worse across most larger groups.</desc>',
           '<rect width="1240" height="706" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, s, size=18, color=ink, bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{align}" '
                   f'font-weight="{700 if bold else 400}">{escape(s)}</text>')

    def line(x, y, u, v, color="#d7e1e5", width=1):
        svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    text(32, 39, "PINATUBO   /   15 JUNE 1991     •     CLIMACTIC FALLOUT", 17, teal, True)
    text(32, 86, "The local score gain disappears in wider tests", 34, bold=True)
    line(32, 111, 1208, 111)
    line(620, 136, 620, 625)
    text(32, 153, "Thickness near Marella", 24, bold=True)
    text(32, 184, "Range of medians over 95 locations, cm", 19, muted)
    text(32, 222, "Regional field", 18, teal, True)
    text(223, 222, "New bed", 18, ochre, True)
    line(181, 216, 201, 216, teal, 8)
    line(325, 216, 345, 216, ochre, 8)
    text(566, 222, "Section 3", 17, muted, True, "end")

    def horizontal(cm):
        return 205 + (cm-14.)*25.8

    for cm in range(14, 29, 2):
        x = horizontal(cm)
        line(x, 234, x, 573, muted if cm == 28 else "#d7e1e5", 2 if cm == 28 else 1)
        text(x, 602, str(cm), 17, muted, align="middle")
    for y, label in ((260, "Default"), (454, "Independent")):
        text(32, y, label, 19, bold=True)
    for y, panel, label in [(296, "all", "All sites"), (347, "drop_core", "Omit two"),
                            (398, "drop_outer", "Omit eight"), (490, "independent_all", "All sites"),
                            (541, "independent_outer", "Omit eight")]:
        text(32, y+6, label, color=muted)
        for field, offset, color in (("field_cm", -7, teal), ("bed_cm", 7, ochre)):
            row = ranges.loc[(panel, field)]
            line(horizontal(row.low), y+offset, horizontal(row.high), y+offset, color, 9)

    text(649, 153, "Change in measured-bed score", 24, bold=True)
    text(649, 184, "Independent minus default, mean log score", 19, muted)
    text(649, 222, "Group (beds)", 17, muted, True)
    text(923, 222, "Default", 17, teal, True, "middle")
    text(1110, 222, "Independent", 17, ochre, True, "middle")
    origin, scale = 1037, 705
    for tick in (-.2, -.1, 0., .1):
        x = origin+tick*scale
        line(x, 234, x, 573, muted if tick == 0 else "#d7e1e5", 2 if tick == 0 else 1)
        text(x, 602, f"{tick:+.1f}" if tick else "0", 17, muted, align="middle")

    def bar(y, label, count, gain):
        x = origin+gain*scale
        text(649, y+6, f"{label} ({count})", 17)
        color = ochre if gain > 0 else teal
        line(origin, y, x, y, color, 15)
        text(1206, y+6, f"{gain:+.3f}", 17, color, True, "end")

    bar(251, "Local gap", len(local), local.score_change.mean())
    bar(280, "SW gap", len(same), same.gain.mean())
    line(649, 297, 1208, 297)
    for design, label, start in [("geographic", "Area", 320), ("quadrants", "Quadrant", 436),
                                 ("distal", "Distal", 554)]:
        for k, row in folds.loc[design].iterrows():
            bar(start+26*k, label if design == "distal" else f"{label} {k}", int(row["count"]), row.gain)
    line(32, 628, 1208, 628)
    text(32, 659, "Left   •   The 28 cm bed is a reference. The bars span possible locations, with no assumed site probabilities.", 17, muted)
    text(32, 686, "Right   •   Nats per bed. The top two rows score the same five beds after omitting eight sites or the entire SW quadrant.", 17, muted)
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    chart = args.folder / "comparison.svg"
    content = figure(args.folder)
    if args.write:
        chart.write_text(content, encoding="utf-8")
    elif chart.read_text(encoding="utf-8") != content:
        raise ValueError("Marella chart changed")


if __name__ == "__main__":
    main()
