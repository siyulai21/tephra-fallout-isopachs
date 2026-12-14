"""Draw the fixed all-point arithmetic comparison and leave-one-system ranges."""

import argparse
from html import escape
from benchmarks.wrapped_angular.idw_balance import OUT, build

RULES = {
    "survey_region": "Survey  ·  regions equal",
    "survey_bed": "Survey  ·  beds equal",
    "system_region": "System  ·  regions equal",
    "system_bed": "System  ·  beds equal",
    "pooled": "All beds pooled",
}
LABELS = {"geographic": "Geographic blocks", "quadrants": "Missing quadrants", "distal": "Outer distances"}
NAVY = "#132e40"
GRAY = "#4c6573"
TEAL = "#006c69"
RUST = "#a34017"


def signed(value):
    return f"{value:+.4f}".replace("-", "−")


def drawing(results):
    data = [r for r in results["sensitivity.csv"] if r["policy"] == "fitted" and r["control"] == "arithmetic"]
    rows = {(r["design"], r["rule"]): r for r in data}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="984" viewBox="0 0 1160 984"'
        ' role="img" aria-labelledby="title desc">',
        '<title id="title">Does the choice of target change the lower-error forecast?</title>',
        '<desc id="desc">Differences in mean absolute log error. Equal survey and equal system results '
        "favor the wrapped bed for geographic blocks and outer distances. For missing quadrants, "
        "inverse distance is slightly ahead when every bed in a survey is weighted equally. "
        "Whiskers give ranges from removing each volcanic system.</desc>",
        '<rect width="1160" height="984" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="17">',
    ]

    def text(x, y, s, size=17, colour=NAVY, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{colour}" '
            f'font-size="{size}" font-weight="{weight}">{escape(s)}</text>'
        )

    def line(x0, y0, x1, y1, colour, width=1):
        svg.append(f'<path d="M{x0:.2f} {y0} L{x1:.2f} {y1}" stroke="{colour}" stroke-width="{width}"/>')

    def pos(val):
        return 350 + 900 * (val + 0.5)

    text(34, 50, "Which method predicts an unseen bed more closely?", 30, weight=700)
    text(
        35,
        85,
        "Mean absolute log error of the wrapped bed minus that of arithmetic inverse-distance weighting.",
        19,
        GRAY,
    )
    text(
        35,
        113,
        "Historical surveys   /   Both use the original fitting policy. Only measured beds are scored.",
        16,
        GRAY,
    )
    text(36, 158, "Forecast target", 17, weight=700)
    text(350, 158, "←  Wrapped bed closer", 17, TEAL, 700)
    text(910, 158, "IDW closer  →", 17, RUST, 700, "end")
    text(1108, 158, "Difference", 17, weight=700, anchor="end")
    line(34, 175, 1125, 175, NAVY, 1.6)
    for j, (design, name) in enumerate(LABELS.items()):
        top = 180 + 227 * j
        (mix,) = [
            r
            for r in results["mixtures.csv"]
            if r["design"] == design and r["control"] == "arithmetic" and r["policy"] == "fitted"
        ]
        fill = "#faeee6" if design == "quadrants" else "#edf4f6"
        svg.append(f'<rect x="34" y="{top}" width="1092" height="39" fill="{fill}"/>')
        text(46, top + 26, name, 19, weight=700)
        text(
            1109,
            top + 26,
            f"{mix['surveys']} surveys    /    {mix['systems']} systems    /    {mix['beds']:,} measured beds",
            16,
            GRAY,
            400,
            "end",
        )
        for tick in range(-5, 2):
            x = pos(tick / 10.0)
            line(x, top + 39, x, top + 220, GRAY if tick == 0 else "#d9e3e6", 1.8 if tick == 0 else 1.0)
            if j == 2:
                text(
                    x,
                    top + 247,
                    "0" if tick == 0 else f"{tick / 10:+.1f}".replace("-", "−"),
                    15,
                    GRAY,
                    400,
                    "middle",
                )
        for i, (key, label) in enumerate(RULES.items()):
            y = top + 60 + 35 * i
            r = rows[design, key]
            colour = TEAL if r["delta"] < 0 else RUST
            text(47, y + 6, label, 17)
            a, x, b = [pos(r[k]) for k in ("minimum", "delta", "maximum")]
            line(a, y, b, y, GRAY, 2)
            for z in (a, b):
                line(z, y - 5, z, y + 5, GRAY, 1.8)
            svg.append(
                f'<circle cx="{x:.2f}" cy="{y}" r="7.5" fill="{colour}" stroke="white" stroke-width="1.5"/>'
            )
            text(1107, y + 6, signed(r["delta"]), 18, colour, 700, "end")
    line(34, 900, 1126, 900, "#c8d4db")
    text(
        36,
        929,
        "Dots use every eligible survey. Lines span the results when each volcanic system is omitted in turn.",
        17,
        weight=700,
    )
    text(
        36,
        958,
        "These are influence ranges. Each outer-distance survey has one scored region, so its two target weights agree.",
        16,
        GRAY,
    )
    return ("\n".join([*svg, "</g>", "</svg>"]) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    path = OUT / "influence.svg"
    body = drawing(build())
    if parser.parse_args().verify:
        if path.read_bytes() != body:
            raise ValueError("Regenerate the target weighting figure")
    else:
        path.write_bytes(body)


if __name__ == "__main__":
    main()
