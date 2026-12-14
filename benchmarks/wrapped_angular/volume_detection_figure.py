"""Create or check the detection experiment figure using the published CSVs only."""

import argparse
from csv import DictReader
from pathlib import Path

STUDY = (
    Path(__file__).resolve().parents[2]
    / "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information"
)
INK = "#152f41"
MUTED = "#456376"
TEAL = "#006D72"
GOLD = "#EAA948"


def panel(file, mask):
    with file.open(encoding="utf-8", newline="") as f:
        rows = [r for r in DictReader(f) if r["mask"] == mask]
    if [(r["layout"], r["truth"]) for r in rows] != [
        (l, t) for l in ("72437", "191411", "333667") for t in ("0", "1")
    ]:
        raise ValueError("Unexpected experiment sequence")
    return rows


def chart(root=STUDY):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1170 502" width="1170" height="502" role="img" aria-labelledby="title desc">',
        '<title id="title">Information in detecting ash and measuring its thickness</title>',
        '<desc id="desc">With the alternative at its original scale, knowing where ash was detected supplies most outer-ring information. After optimizing the scale it supplies most in only one layout. Using all stations partly restores the discrimination.</desc>',
        '<rect width="1170" height="502" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def txt(x, y, s, size=16, bold=False, color=INK, align="start"):
        weight = "bold" if bold else "normal"
        lines.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    def box(x, y, w, h, color):
        lines.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    txt(25, 38, "What distinguishes the two deposits?", 25, True)
    box(27, 59, 16, 16, TEAL)
    txt(52, 73, "Detection alone")
    box(246, 59, 16, 16, GOLD)
    txt(271, 73, "Gain from measured depths")
    txt(1140, 73, "Expected log likelihood ratio (nats)", 16, False, MUTED, "end")
    txt(25, 123, "Layout", 16, True)
    txt(113, 123, "Truth", 16, True)
    for j, (name, desc, f, m) in enumerate(
        [
            ("Outer 24", "Fixed scale", "coverage", "outer"),
            ("Outer 24", "Free scale", "profiled", "outer"),
            ("All 96", "One free scale", "profiled", "all"),
        ]
    ):
        x = 205 + j * 329
        rows = panel(root / (f + ".csv"), m)
        txt(x, 115, name, 18, True)
        txt(x, 137, desc, 16, False, MUTED)
        for t in (0, 0.5, 1):
            box(x + t * 200, 156, 1, 255, "#c7d5de")
            txt(x + t * 200, 433, f"{t:g}", 14, False, MUTED, "middle")
        for i, r in enumerate(rows):
            y = 163 + (i // 2) * 92 + (i % 2) * 37
            if not j:
                if i % 2 == 0:
                    txt(25, y + 33, r["layout"], 16, True)
                txt(113, y + 16, "Small" if i % 2 == 0 else "Broad")
            a = float(r["binary"])
            b = float(r["depth"])
            total = float(r["reported"])
            if min(a, b) < 0 or abs(total - a - b) > 1e-10 or not 0 < total < 1.33:
                raise ValueError("Unplottable contribution")
            box(x, y, 200 * a, 21, TEAL)
            box(x + 200 * a, y, 200 * b, 21, GOLD)
            txt(x + 200 * total + 7, y + 16, f"{total:.2f}", 15)
    box(25, 452, 1110, 1, "#c7d5de")
    txt(
        25,
        480,
        "Each bar is a separate experiment. When scale is free, the rival can adjust it to the available observations.",
        16,
        False,
        MUTED,
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = chart().encode()
    if args.out:
        with args.out.open("xb") as f:
            f.write(result)
    elif result != (STUDY / "information.svg").read_bytes():
        raise SystemExit("Figure differs from the archive")
    else:
        print("Verified all 18 bars")
