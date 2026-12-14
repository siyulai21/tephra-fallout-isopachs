"""Display all 36 conditional error rates for the independent volume rule."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

from .volume_reporting_study import HERE, SEEDS
from .volume_reporting_archive import verify

INK = "#192f49"
MUTED = "#415a71"
SMALL = "#ad4718"
FULL = "#006d68"
REPORTS = ("exact", "floor", "both")
LABELS = ("All readings", "Below 2 mm bounded", "Both limits")


def index(path):
    with (path / "risks.csv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["model"] == "independent"]
    keyed = {
        (int(r["layout"]), int(r["truth"]), r["report"], r["mask"]): tuple(
            100 * float(r[k]) for k in ("lo", "estimate", "hi")
        )
        for r in rows
    }
    if len(rows) != 36 or len(keyed) != 36 or any(not 0 <= a <= b <= c <= 80 for a, b, c in keyed.values()):
        raise ValueError("Check the layout or plot range")
    return keyed


def figure(values):
    """Return deterministic SVG. Plot positions use the unrounded table estimates."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1290" height="770" viewBox="0 0 1290 770" role="img">',
        "<title>Which survey reports identify the wrong deposit?</title>",
        "<desc>In three layouts the independent volume rule confuses a large broad deposit with a smaller one more than half the time using the 72 inner sites. Adding the outer 24 sites brings the error below 35 percent under every reporting rule. The reverse confusion is less common.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]
    add = parts.append

    def text(x, y, value, size=16, colour=INK, bold=False, anchor="start"):
        w = 700 if bold else 400
        add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{colour}" font-weight="{w}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    def line(x0, y0, x1, y1, colour, width=1, dash="none"):
        add(
            f'<line x1="{x0:.3f}" y1="{y0:.3f}" x2="{x1:.3f}" y2="{y1:.3f}" stroke="{colour}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def interval(x, y, length, colour):
        line(x - length, y, x + length, y, colour, 3)
        for edge in (x - length, x + length):
            line(edge, y - 5, edge, y + 5, colour, 1.5)

    text(34, 47, "Adding distant sites reduces errors most for the broader deposit", 29, INK, True)
    text(35, 78, "Probability of a wrong shape decision with the independent volume prior", 19, MUTED)
    interval(48, 119, 12, SMALL)
    text(73, 125, "72 inner sites", 17, SMALL, True)
    interval(270, 119, 12, FULL)
    text(295, 125, "All 96 sites", 17, FULL, True)
    line(468, 119, 502, 119, MUTED, 2, "5 4")
    text(513, 125, "50% error", 17)
    text(1247, 125, "Whiskers show simultaneous simulation limits", 16, MUTED, anchor="end")
    for k in range(2):
        base = 201 + k * 234
        title = ("Broader deposit true   ·   121.31 km³", "Smaller deposit true   ·   50 km³")[k]
        text(34, base + 6, title, 20, INK, True)
        line(455, base, 1253, base, "#c5d2dc")
        for i, label in enumerate(LABELS):
            text(35, base + 55 + i * 54, label, 15, INK)
        for j, layout in enumerate(SEEDS):
            left = 258 + 340 * j
            slope = 3.6
            if k == 0:
                text(left + 144, 166, f"Layout {layout}", 18, INK, True, "middle")
            for tick in [0, 20, 40, 50, 60, 80]:
                x = left + tick * slope
                ref = tick == 50
                line(
                    x,
                    base + 24,
                    x,
                    base + 179,
                    MUTED if ref else "#cfdae2",
                    1.4 if ref else 1,
                    "5 4" if ref else "none",
                )
                if not ref:
                    text(x, base + 202, f"{tick}%", 14, MUTED, anchor="middle")
            for i, report in enumerate(REPORTS):
                y = base + 50 + i * 54
                for mask, dy, colour in (("truncated", -10, SMALL), ("uncensored", 10, FULL)):
                    lo, point, hi = values[layout, 1 - k, report, mask]
                    a, b = left + slope * lo, left + slope * hi
                    interval((a + b) / 2, y + dy, (b - a) / 2, colour)
                    x = left + slope * point
                    line(x, y + dy - 3.5, x, y + dy + 3.5, colour, 2.2)
                    text(b + 8, y + dy + 5, f"{point:.1f}", 14, colour, True)
    line(35, 671, 1253, 671, "#b5c5d2")
    text(
        35,
        702,
        "Each layout uses 65,536 repeated surveys. The same errors are reused across reporting rules, true deposits and survey sizes.",
        15,
        MUTED,
    )
    text(
        35,
        728,
        "Below 2 mm, reports retain an upper bound. Both limits also retain a lower bound above 1 m. All sites enter the likelihood.",
        15,
        MUTED,
    )
    text(
        35,
        751,
        "The 95% family limits cover finite simulation error, including unresolved decisions. They do not cover errors in the assumed fields.",
        15,
        MUTED,
    )
    return ("\n".join(parts + ["</g>", "</svg>"]) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new SVG rather than checking the published one")
    args = parser.parse_args()
    verify(HERE)
    data = figure(index(HERE))
    if args.output is None:
        if (HERE / "reach.svg").read_bytes() != data:
            raise ValueError("Archived figure is inconsistent")
        print("Verified all 36 plotted risks")
    else:
        with args.output.open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
