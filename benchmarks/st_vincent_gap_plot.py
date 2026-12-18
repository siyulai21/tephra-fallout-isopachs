"""Draw the St Vincent development comparison from the archived scores."""
import argparse
from html import escape
from pathlib import Path

import pandas as pd

from benchmarks.st_vincent_phase_gaps import OUT

INK, MUTED, TEAL, BLUE = "#152f40", "#425f6c", "#006d63", "#394c9d"


def figure(folder):
    data = pd.read_csv(folder/"forecasts.csv")
    groups = data[data.case == "base"].groupby(["panel", "gap_m", "group"]).sum_loss.mean()
    scores = groups.groupby(level=[0, 1]).mean().unstack()
    eff = pd.read_csv(folder/"effects.csv").groupby("panel").mean()
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="640" '
           'viewBox="0 0 1160 640" role="img" aria-labelledby="title desc">',
           '<title id="title">Does a visible layer help predict the sum?</title>',
           '<desc id="desc">Error increases with the gap for all seven strategies. '
           'U1 and U2 each help on average over omission at 4 km. At 1 km U1 hurts. '
           'Removing nearby sums increases the relative benefit of each layer.</desc>',
           '<rect width="1160" height="640" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, s, size=17, color=INK, bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(s)}</text>')

    def line(x, y, u, v, color="#d8e2e6", width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>')

    def symbol(x, y, gap):
        if gap == 1:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{TEAL}"/>')
        else:
            svg.append(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" fill="{BLUE}"/>')

    label(34, 36, "LA SOUFRIÈRE  /  ST VINCENT     •     APRIL 2021     /     58 SITES IN 19 GROUPS", 15, TEAL, True)
    label(32, 80, "How much does a layer tell us about the first two beds?", 32, INK, True)
    line(34, 101, 1126, 101)
    label(34, 141, "Error in the predicted sum", 22, INK, True)
    label(34, 170, "Mean squared log error across groups. Lower is better.", 17, MUTED)
    label(34, 211, "Near the vent", 16, MUTED, True)
    for j, gap in enumerate((1, 4)):
        x = 516 + 82*j
        symbol(x, 205, gap)
        label(x+12, 211, f"{gap} km", 16, TEAL if j == 0 else BLUE, True)
    for tick in range(5):
        x = 220+65*tick
        line(x, 223, x, 531)
        label(x, 211, f"{tick/10:.1f}", 14, MUTED, anchor="middle")
    rows = [("No depth", "omit"), ("U1 as sum", "literal1"), ("U2 as sum", "literal2"),
            ("U1 as a layer", "joint_u1"), ("U2 as a layer", "joint_u2"),
            ("Both layers", "joint_near_pairs"), ("Sum alone", "sums")]
    for i, (name, panel) in enumerate(rows):
        y = 246+44*i
        if i in (1, 3, 5):
            line(34, y-22, 654, y-22)
        label(34, y+6, name, 17, INK, i in (3, 4))
        a, b = [scores.loc[panel, gap] for gap in (1000, 4000)]
        left, right = [round(220+650*s, 2) for s in (a, b)]
        line(left, y, right, y, "#a0afbb", 3)
        symbol(left, y, 1)
        symbol(right, y, 4)
        label(565, y+6, f"{a:.3f}", 17, TEAL, True, "end")
        label(647, y+6, f"{b:.3f}", 17, BLUE, True, "end")

    line(676, 125, 676, 535)
    label(703, 141, "Gain over no proximal depth", 22, INK, True)
    label(703, 170, "Positive means less error. Gaps vary separately.", 17, MUTED)
    for j, panel in enumerate(("joint_u1", "joint_u2")):
        y = 208+166*j
        label(703, y+4, f"Keep U{j+1}", 18, INK, True)
        for i, gap in enumerate((1, 4)):
            label(913+142*i, y+4, f"{gap} km sums", 15, MUTED, True, "middle")
        for r, p in enumerate((1, 4)):
            top = y+18+54*r
            label(703, top+31, f"{p} km layers", 16, MUTED)
            for col, s in enumerate((1, 4)):
                x = 844+142*col
                v = eff.loc[panel, f"D{p}{s}"]
                bg, fg = ("#f0f3f5", MUTED) if abs(v) < .0005 else (
                    ("#fbe6d7", "#97430e") if v < 0 else ("#d6efe7", "#005a4e"))
                svg.append(f'<rect x="{x}" y="{top}" width="138" height="50" fill="{bg}"/>')
                text = "≈ 0" if abs(v) < .0005 else f"{v:+.3f}".replace("-", "−")
                label(x+69, top+32, text, 20, fg, True, "middle")
    line(34, 551, 1126, 551)
    label(34, 585, "Within 5 km of the vent, vary which layers are visible. Farther out, keep only U1 + U2.", 18, INK, True)
    label(34, 614, "Each gap excludes observations around every test site. Joint phase model, base case. The early sum excludes later beds.", 16, MUTED)
    return "\n".join(svg+["</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    path = args.output/"gaps.svg"
    content = figure(args.output)
    if args.write:
        path.write_text(content, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != content:
        raise ValueError("Figure differs from the archived scores")


if __name__ == "__main__":
    main()
