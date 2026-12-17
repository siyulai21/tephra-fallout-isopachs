"""Plot the seven predictive margins from the checked run. Contains data supplied by UKRI."""

from datetime import date
from html import escape
import json
from math import log10
from pathlib import Path

FOLDER = (Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
          / "calibration/calbuco-2015/qualifiers/withheld")


def figure(result):
    teal, orange, ink, muted = "#00675d", "#a74411", "#152e39", "#44616b"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 684" width="1140" height="684" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Calbuco 2015, predictive probabilities of seven selected reports</title>',
        '<desc id="desc">Each row compares one observed inequality at a held-out site. '
        'CAL022 is the only one more likely under the spatial model than under the control.</desc>',
        '<rect width="1140" height="684" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, label, size=17, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(label)}</text>')

    def marker(x, y, control=False):
        if control:
            svg.append(f'<path d="M{x:.2f} {y-7}l7 7 -7 7 -7 -7z" fill="white" stroke="{orange}" stroke-width="3"/>')
        else:
            svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="7" fill="{teal}"/>')

    def position(p):
        if not .0005 <= p <= 1:
            raise ValueError("Outside the displayed probability range")
        return 352 + 485 * log10(p / .0005) / log10(2000)

    text(30, 34, "CALBUCO    /    22–23 APRIL 2015", 15, teal, 700)
    text(30, 75, "How likely was each reported thickness limit?", 29, ink, 700)
    text(30, 108, "Seven sites selected after map inspection. Both models used the same 198 other observations.", 18)
    marker(39, 145)
    text(57, 151, "Spatial model with local variation and scatter", 17, teal, 700)
    marker(590, 145, True)
    text(609, 151, "Control ignoring location", 17, orange, 700)
    for x, label in ((30, "Site"), (168, "Date"), (257, "Limit")):
        text(x, 206, label, 16, muted, 700)
    text(592, 181, "Probability of crossing the limit in the reported direction", 15, muted, 400, "middle")
    text(965, 206, "Spatial", 16, teal, 700, "end")
    text(1105, 206, "Control", 16, orange, 700, "end")
    svg.append('<rect x="19" y="279" width="1102" height="150" fill="#eef6f6"/>')
    for p in (.0005, .001, .005, .01, .05, .1, .5, 1):
        x = round(position(p), 2)
        text(x, 207, f"{100*p:g}%", 14, muted, 400, "middle")
        svg.append(f'<path d="M{x} 218v376" stroke="#cbd8da"/>')
    rows = zip(result["events"], result["fine"]["observed"], result["location_blind"]["probabilities"], strict=True)
    for i, (event, spatial, null) in enumerate(rows):
        y = 250 + i * 52 + (10 if i >= 4 else 0)
        day = date.fromisoformat(event["date"])
        text(30, y + 6, event["site"].removeprefix("V-"), 17, ink, 700)
        text(168, y + 6, f'{day.day} {"Apr" if day.month == 4 else "Jul"}', 16)
        text(257, y + 6, f'{event["direction"]}{event["limit_cm"]:g}', 17)
        a, b = position(spatial), position(null)
        svg.append(f'<path d="M{a:.2f} {y+4}L{b:.2f} {y-4}" stroke="#869ca1" stroke-width="2"/>')
        marker(b, y - 4, True)
        marker(a, y + 4)
        text(965, y + 6, f"{100*spatial:.3g}%", 18, teal, 700, "end")
        text(1105, y + 6, f"{100*null:.3g}%", 18, orange, 700, "end")
    text(30, 625, "Limits in cm. The probability axis is logarithmic. Shading groups the three 30 April visits.", 16, muted)
    text(30, 655, "Van Eaton et al. (2016), Table S3. Contains data supplied by UKRI. Joint probabilities use site dependence.", 15, muted)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    print(figure(json.loads((FOLDER / "ratio.json").read_text())), end="")
