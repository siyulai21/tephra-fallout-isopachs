"""Draw the Bariloche chart using the IEM classification and aggregate ISD counts."""
from html import escape
import json
from pathlib import Path

FOLDER = (Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
          / "calibration/calbuco-2015/timing")


def chart(record):
    ink, muted, grid = "#122f3b", "#465f6c", "#d7e0e3"
    teal, blue, red = "#00685e", "#355998", "#b34513"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="788" viewBox="0 0 1140 788" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Bariloche airport reports around the third Calbuco pulse</title>',
        '<desc id="desc">The Iowa archive records ash before the 13:08 eruption and vicinity ash on both sides. '
        'The separate NOAA monthly summary shows that the deposition code persisted through December.</desc>',
        '<rect width="1140" height="788" fill="white"/><g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, label, size=17, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}" '
                   f'font-size="{size}">{escape(str(label))}</text>')

    def line(x, y, end_x, end_y, color=grid, thickness=1):
        out.append(f'<path d="M{x} {y}L{end_x} {end_y}" stroke="{color}" stroke-width="{thickness}"/>')

    def symbol(x, y, item):
        if item == "VA":
            out.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{teal}"/>')
        elif item == "VCVA":
            out.append(f'<path d="M{x} {y-11}l11 11 -11 11 -11 -11z" fill="{blue}"/>')
        elif item is None:
            out.append(f'<circle cx="{x}" cy="{y}" r="8" fill="white" stroke="{muted}" stroke-width="2.5"/>')
        elif item == "missing":
            line(x-7, y, x+7, y, muted, 3)
        else:
            raise ValueError(item)

    text(41, 38, "CALBUCO  /  BARILOCHE AIRPORT, ARGENTINA", 16, teal, 700)
    text(40, 83, "Ash was reported before the third eruption", 34, ink, 700)
    text(41, 119, "30 April 2015   ·   Hourly aviation reports in the Iowa archive   ·   Local time (UTC−3)", 19)
    for x, mark, label in [(52, "VA", "At airport"), (262, "VCVA", "In vicinity"), (482, None, "No ash code"),
                           (726, "missing", "Report missing from this archive")]:
        symbol(x, 161, mark)
        text(x+19, 167, label)
    x0, step = 64, 44
    onset = round(x0 + step * (13 + 8/60), 2)
    text(onset, 210, "13:08 eruption begins", 17, red, 700, "middle")
    line(onset, 218, onset, 234, red, 3)
    line(onset, 259, onset, 267, red, 3)
    hours = record["iem_april30"]
    if len(hours) != 24:
        raise ValueError("Expected one local day")
    for i, item in enumerate(hours):
        x = x0 + i*step
        symbol(x, 247, item)
        text(x, 285, f"{i:02d}", 16, muted, 400, "middle")
    text(40, 324, "The timing of the three field visits is unknown. An airport report cannot date the ash on a field surface.", 17)
    line(40, 353, 1100, 353)
    text(40, 396, "The deposition code persisted for months", 27, ink, 700)
    text(40, 429, "Share of all synoptic reports at Bariloche with each code, by UTC month in 2015", 18)
    months = record["utc_months"]["bariloche"]
    out.append(f'<rect x="42" y="450" width="17" height="17" rx="2" fill="{teal}"/>')
    text(69, 465, "Deposition reported (96120)", 17, teal, 700)
    out.append(f'<circle cx="443" cy="459" r="7" fill="white" stroke="{red}" stroke-width="3"/>')
    text(463, 465, "Ash aloft reported (96104)", 17, red, 700)
    for value in (0, 25, 50, 75, 100):
        y = 675 - value*1.8
        line(110, y, 1095, y)
        text(98, y+6, f"{value}%", 15, muted, 400, "end")
    for i, (month, row) in enumerate(zip("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), months, strict=True)):
        x = 148 + 82*i
        height = 180*row["deposition"]/row["reports"]
        y = 675 - 180*row["aloft"]/row["reports"]
        out.append(f'<rect x="{x-22}" y="{675-height:.2f}" width="44" height="{height:.2f}" rx="2" fill="{teal}"/>')
        out.append(f'<circle cx="{x}" cy="{y:.2f}" r="6.5" fill="white" stroke="{red}" stroke-width="3"/>')
        text(x, 707, month, 16, muted, 400, "middle")
    text(40, 745, "A report can carry both codes. Repeated deposition codes do not count separate falls.", 17)
    text(40, 772, "Iowa Environmental Mesonet, Iowa State University   ·   NOAA NCEI Integrated Surface Database   ·   WMO 87765", 15, muted)
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    print(chart(json.loads((FOLDER / "weather.json").read_text())), end="")
