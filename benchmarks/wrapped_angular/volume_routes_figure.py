"""Draw the broad-truth route comparison from the released ranges."""

import csv
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[2] /
        "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/routes")
COLORS = {"72437": "#006e78", "191411": "#ac461a", "333667": "#5749ad"}
RULES = {"logged": "Visit log kept", "independent": "Independent stops", "one": "One of each pair",
         "together": "Both or neither", "ring": "Whole ring", "sector": "Whole sector"}


def draw(rows):
    limits = {(x["layout"], x["rule"], x["mask"]): (float(x["low"]), float(x["high"]))
              for x in rows if x["truth"] == "1" and x["metric"] == "minimum"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="554" viewBox="0 0 1100 554" role="img" aria-labelledby="title desc">',
             '<title id="title">Which survey best distinguishes a broad deposit?</title>',
             '<desc id="desc">72437 leads on the eight rings. 191411 leads on the outer two rings. Changing routes preserves both orders.</desc>',
             '<rect width="1100" height="554" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#182d3c">']

    def label(x, y, s, size=16, weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    def mark(x, y, name):
        color = COLORS[name]
        if name == "72437":
            parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')
        elif name == "191411":
            parts.append(f'<rect x="{x-4.5:.2f}" y="{y-4.5}" width="9" height="9" fill="{color}"/>')
        else:
            parts.append(f'<path d="M{x:.2f} {y-6}l6 6 -6 6 -6 -6z" fill="{color}"/>')

    label(25, 38, "Which survey best distinguishes a broad deposit?", 24, 700)
    label(25, 68, "Expected log likelihood ratio in nats after fitting one rival scale. Larger values give stronger evidence.", 17)
    for i, name in enumerate(COLORS):
        mark(40 + i * 162, 101, name)
        label(55 + i * 162, 107, name, 17, 700)
    label(562, 107, "Each planned station has a 50% chance of a visit.")
    for j, title in enumerate(RULES.values()):
        y = 191 + 51 * j
        if j % 2 == 0:
            parts.append(f'<rect x="15" y="{y-25}" width="1070" height="50" fill="#f2f6f8"/>')
        label(25, y+6, title)
    for mask, title, x0, first, step in (("all", "All 96 sites", 234, .25, .05),
                                         ("outer", "Outer 24 sites alone", 691, .04, .0125)):
        label(x0, 151, title, 20, 700)
        for i in range(7):
            x = x0 + 60*i
            parts.append(f'<path d="M{x} 166v305" stroke="#d0dbe1"/>')
            if mask == "all" or i % 2 == 0:
                label(x, 495, f"{first+i*step:.{2 if mask == 'all' else 3}f}", 14, anchor="middle")
        for j, law in enumerate(RULES):
            for i, name in enumerate(COLORS):
                y = 179 + 51*j + 12*i
                a, b = [x0 + (value-first) * 60/step for value in limits[name, law, mask]]
                if not x0 <= a <= b <= x0 + 360:
                    raise ValueError("Coordinate outside chart")
                if a == b:
                    mark(a, y, name)
                else:
                    parts.append(f'<path d="M{a:.2f} {y}H{b:.2f}M{a:.2f} {y-4}v8M{b:.2f} {y-4}v8" stroke="{COLORS[name]}" stroke-width="3"/>')
    label(25, 535, "Bars span all adjacent pairings. Symbols show single designs. The two panels use different scales.", 16)
    return ("\n".join(parts) + "\n</g></svg>\n").encode()


if __name__ == "__main__":
    with (ROOT / "ranges.csv").open(encoding="ascii", newline="") as stream:
        if (ROOT / "routes.svg").read_bytes() != draw(csv.DictReader(stream)):
            raise ValueError("Route figure differs")
