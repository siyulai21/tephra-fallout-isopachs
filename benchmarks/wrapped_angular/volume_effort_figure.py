"""Draw the two station subsets from the synthetic survey comparison."""

import argparse
from csv import DictReader
from math import isfinite
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parents[2]
    / "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort"
)
INK = "#162f44"
MUTED = "#465e6f"
GRID = "#d8e1e6"
LAYOUTS = {"72437": "#00776e", "191411": "#b9531a", "333667": "#526298"}
STAGES = {
    "complete": ("Every site visited", "All limits recorded"),
    "visits": ("50% visit chance", "All limits recorded"),
    "sparse": ("50% visit chance", "Only detections saved"),
    "halfmarks": ("Same detections", "Use only their depths"),
}


def chart(root=ROOT):
    with (root / "surveys.csv").open(encoding="ascii", newline="") as f:
        rows = [
            r
            for r in DictReader(f)
            if r["truth"] == "1" and r["mask"] in ("all", "outer") and r["experiment"] in STAGES
        ]
    data = {(r["mask"], r["experiment"], r["layout"]): float(r["minimum"]) for r in rows}
    if len(rows) != 24 or len(data) != 24:
        raise ValueError("Need 24 distinct synthetic comparisons")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="640" viewBox="0 0 1180 640" role="img" aria-labelledby="title desc">',
        '<title id="title">Survey records and evidence for the broad synthetic deposit</title>',
        '<desc id="desc">Each bar gives expected log evidence after adjusting the competing thickness. Layout 72437 leads in the whole survey. Layout 191411 leads on the outer sites alone. The axes use different scales.</desc>',
        '<rect width="1180" height="640" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, body, size=16, bold=False, color=INK, align="start"):
        weight = "bold" if bold else "normal"
        lines.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{body}</text>'
        )

    def box(x, y, w, h, fill):
        lines.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.3f}" height="{h:.2f}" fill="{fill}"/>')

    text(26, 41, "How much evidence survives an incomplete survey?", 27, True)
    text(
        27,
        73,
        "Broad deposit as truth  ·  Rival scale adjusted for each experiment  ·  Expected log likelihood ratio in nats",
        17,
        False,
        MUTED,
    )
    text(27, 112, "Layout", 16, True)
    for x, (label, fill) in zip((112, 256, 412), LAYOUTS.items(), strict=True):
        box(x, 98, 24, 15, fill)
        text(x + 34, 112, label)
    text(1155, 112, "Compare lengths within each panel", 15, False, MUTED, "end")
    for step, (law, (main, sub)) in enumerate(STAGES.items()):
        center = 227 + step * 105
        text(27, center - 6, main, 17, True)
        text(27, center + 18, sub, 15, False, MUTED)
        if step:
            box(27, center - 53, 1128, 1, GRID)
    for tag, name, x, w, cap, n in [
        ("all", "All 96 sites", 292, 352, 1.2, 4),
        ("outer", "Outer 24 sites alone", 782, 352, 0.25, 5),
    ]:
        text(x, 153, name, 19, True)
        for j in range(n + 1):
            a = x + w * j / n
            box(a, 178, 1, 407, GRID)
            text(a, 606, f"{cap * j / n:g}", 14, False, MUTED, "middle")
        for step, law in enumerate(STAGES):
            for j, (layout, fill) in enumerate(LAYOUTS.items()):
                k = data[tag, law, layout]
                if not isfinite(k) or k < 0 or k >= cap:
                    raise ValueError("Value outside plotted range")
                y = 227 + 105 * step + (j - 1) * 26
                length = k * w / cap
                box(x, y - 8, length, 16, fill)
                text(x + length + 7, y + 5, f"{k:.3f}", 15, True)
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    content = chart().encode()
    if opt.out:
        with opt.out.open("xb") as f:
            f.write(content)
    elif content != (ROOT / "effort.svg").read_bytes():
        raise SystemExit("Study figure differs")
    else:
        print("Verified 24 bars")
