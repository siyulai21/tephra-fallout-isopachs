"""Check and draw the paired diffuse-field experiment with the Python standard library."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/volume-prior/diffuse"
LAYOUTS = (72437, 191411, 333667)
MASKS = ("truncated", "uncensored", "random", "sector")
SHIFTS = ("small", "reference", "large")
INK, MUTE, GRID = "#172d40", "#455d6b", "#dce3e7"
BLUE, RUST = "#006772", "#ad421b"


def differences(home=HERE):
    raw = (home / "paired.csv").read_bytes()
    if sha256(raw).hexdigest() != json.loads((home / "receipt.json").read_bytes())["sha256"]["paired.csv"]:
        raise ValueError("Check the paired table against the receipt")
    table = {}
    for r in csv.DictReader(StringIO(raw.decode("ascii"))):
        key = (int(r["scale_km"]), int(r["layout"]), r["mask"], r["prior"], int(r["truth"]))
        value = float(r["independent_minus_shared"])
        discrepancy = float(r["independent_error"]) - float(r["shared_error"]) - value
        if key in table or not -1 <= value <= 1 or not abs(discrepancy) < 1e-12:
            raise ValueError(f"Inconsistent paired errors for {key}")
        table[key] = value * 100
    if set(table) != set(product((625, 1875, 2500), LAYOUTS, MASKS, SHIFTS, (0, 1))):
        raise ValueError("Require the full 216 paired comparisons")
    return table


def render(table):
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 696" width="1060" height="696" role="img" aria-labelledby="head desc">',
        '<title id="head">Change in the risk of choosing the wrong shape</title>',
        '<desc id="desc">Under the reference prior the independent-volume rule more often misses a broad deposit. Extending the survey reduces the difference. Shifting the prior reverses the sign.</desc>',
        '<rect width="1060" height="696" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="16">',
    ]

    def label(x, y, words, size=16, color=INK, anchor="start", weight=400):
        elements.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{words}</text>'
        )

    def line(x, y, x2, y2, color=GRID, width=1):
        elements.append(f'<path d="M{x:g} {y:g}L{x2:g} {y2:g}" stroke="{color}" stroke-width="{width}"/>')

    def axis(y, levels, step, h):
        for tick in levels:
            u = 546 + step * tick
            line(u, y, u, y + h, MUTE if tick == 0 else GRID, 1.7 if tick == 0 else 1)
            label(u, y - 9, f"{tick:+d}".replace("-", "−") if tick else "0", 14, MUTE, "middle")

    def row(mask, shift, y, step):
        for t, colour in enumerate((BLUE, RUST)):
            values = [table[2500, l, mask, shift, t] for l in LAYOUTS]
            base = y + 10 * (2 * t - 1)
            for j, v in enumerate(values):
                pos = 546 + step * v
                z = base + 6 * (j - 1)
                line(546, z, pos, z, colour, 1.15)
                if t:
                    elements.append(f'<circle cx="{pos:.3f}" cy="{z}" r="3.6" fill="{colour}"/>')
                else:
                    elements.append(
                        f'<rect x="{pos - 3.3:.3f}" y="{z - 3.3:.1f}" width="6.6" height="6.6" fill="{colour}"/>'
                    )
            caption = f"{min(values):+.1f} to {max(values):+.1f}".replace("-", "−")
            label(1013, base + 5, caption, 15, colour, "end", 600)

    label(37, 42, "A volume prior changes which deposit is missed", 29, weight=700)
    label(
        38,
        76,
        "Wrong-shape probability with independent volume minus that with shared amplitude, in percentage points",
        17,
        MUTE,
    )
    label(38, 111, "■   50 km³ truth", 17, BLUE, weight=700)
    label(236, 111, "●   121.31 km³ truth", 17, RUST, weight=700)
    label(1009, 111, "Positive values mean more errors", 16, MUTE, "end")
    line(38, 130, 1014, 130)
    label(38, 160, "Reference prior", 19, weight=700)
    label(1009, 160, "Across layouts", 14, MUTE, "end")
    axis(187, range(-20, 21, 5), 14, 221)
    items = (
        ("Inner six rings", "72"),
        ("All eight rings", "96"),
        ("Random omission", "72"),
        ("Sector omission", "72"),
    )
    for i, (mask, (name, n)) in enumerate(zip(MASKS, items)):
        y = 215 + 55 * i
        label(38, y + 1, name, 16, weight=600)
        label(38, y + 18, n + " readings", 13, MUTE)
        row(mask, "reference", y, 14)
    line(38, 426, 1014, 426)
    label(38, 457, "Moving the prior centres on the inner six rings", 19, weight=700)
    label(1009, 457, "Wider scale below", 14, MUTE, "end")
    axis(486, range(-40, 41, 10), 6.55, 152)
    for j, (shift, name) in enumerate(zip(SHIFTS, ("Divided by 100", "Reference", "Multiplied by 100"))):
        y = 511 + 51 * j
        label(38, y + 5, name, 16, weight=600)
        row("truncated", shift, y, 6.55)
    label(
        38,
        670,
        "Three fixed layouts per row, ordered 72437, 191411, 333667 within each colour. All readings here are uncensored.",
        15,
        MUTE,
    )
    elements.extend(("</g>", "</svg>", ""))
    return "\n".join(elements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write to a fresh SVG path instead of checking the saved figure"
    )
    args = parser.parse_args()
    chart = render(differences()).encode("utf-8")
    if args.output:
        with args.output.open("xb") as file:
            file.write(chart)
    elif (HERE / "paired.svg").read_bytes() != chart:
        raise ValueError("The saved figure does not match the paired table")
    else:
        print("Verified the paired figure from 216 differences")


if __name__ == "__main__":
    main()
