"""Reconcile the printed June volume with the two lines in USGS OFR 01-370 Fig. 9B.

Standard library for the replay. PyMuPDF 1.26.6 only for --extract.
This diagnostic never produces observations for the field estimator.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data/sources/spurr-1992/usgs-ofr-01-370.pdf"
SOURCE_HASH = "4a24e1d2339d9c74a5aabf78fbafabae697d559fa5640deb9d5258d5e8613119"
PAGE = 21
FOLDER = ROOT / "data/audits/spurr-1992/june/figure9"
PRINTED = 0.044  # km³, Table 7
DRAWINGS = {
    0: ("A", "axes"), 33: ("B", "axes"),
    **{i: ("A", "x_tick") for i in range(1, 16, 2)},
    **{i: ("A", "y_tick") for i in (17, 20, 22, 24, 26, 28, 30, 32)},
    **{i: ("B", "x_tick") for i in range(34, 49, 2)},
    **{i: ("B", "y_tick") for i in range(50, 54)},
    **{i: ("A", "filled") for i in range(55, 62)},
    **{i: ("B", "filled") for i in range(62, 68)},
    68: ("B", "open"), 69: ("B", "proximal_line"), 70: ("B", "distal_line"),
}


def table(rows):
    data = StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return data.getvalue().encode()


def extract():
    """PDF points, upper-left origin. The endpoint boxes determine both lines."""
    import fitz
    rows = []
    with fitz.open(PDF) as document:
        paths = document[PAGE-1].get_drawings()
        for i, (panel, mark) in sorted(DRAWINGS.items()):
            p = paths[i]
            if mark.endswith("_line"):
                [(kind, left, right)] = p["items"]
                if (kind != "l" or left.x >= right.x or left.y >= right.y
                        or p["width"] != .75):
                    raise ValueError("Reinspect the two fitted strokes")
            box = p["rect"]
            rows.append(dict(panel=panel, drawing=i, mark=mark,
                             left=f"{box.x0:.5f}", top=f"{box.y0:.5f}",
                             right=f"{box.x1:.5f}", bottom=f"{box.y1:.5f}",
                             stroke_pt=p["width"] if p["width"] is not None else ""))
    return table(rows)


def read_boxes(data):
    boxes = {}
    for row in csv.DictReader(data.decode().splitlines()):
        i = int(row["drawing"])
        if (row["panel"], row["mark"]) != DRAWINGS[i] or i in boxes:
            raise ValueError("Unexpected drawing index or panel")
        if i in (69, 70) and float(row["stroke_pt"]) != .75:
            raise ValueError("Unexpected stroke width")
        boxes[i] = tuple(float(row[key]) for key in ("left", "top", "right", "bottom"))
    if set(boxes) != set(DRAWINGS):
        raise ValueError("Incomplete figure extraction")
    return boxes


def middle(box):
    a, b, c, d = box
    return (a+c)/2, (b+d)/2


def linear(pairs):
    """Return the least-squares slope and intercept."""
    x, y = zip(*pairs)
    u, v = sum(x)/len(x), sum(y)/len(y)
    slope = sum((i-u)*(j-v) for i, j in zip(x, y))/sum((i-u)**2 for i in x)
    return slope, v-slope*u


def calibration(boxes, panel, mode):
    a = panel == "A"
    l, t, r, b = boxes[0 if a else 33]
    step = 20 if a else 5
    if mode == "frame":
        # Panel B mistakenly prints a zero at the bottom of a log scale.
        # Read it as 0.1 cm in this check only.
        horizontal = [(l, 0), (r, 8*step)]
        vertical = [(b, 0 if a else -1), (t, 160 if a else 3)]
    elif mode == "ticks":
        xt = range(15, 0, -2) if a else range(48, 33, -2)
        horizontal = [(l, 0)] + [(middle(boxes[j])[0], step*k)
                                 for k, j in enumerate(xt, start=1)]
        if a:
            yt = (17, 20, 22, 24, 26, 28, 30, 32)
            vertical = [(b, 0)] + [(middle(boxes[j])[1], 20*k)
                                   for k, j in enumerate(yt, start=1)]
        else:
            vertical = [(middle(boxes[j])[1], j-50) for j in range(50, 54)]
    else:
        raise ValueError("Unknown calibration")
    ux, vx = linear(horizontal)
    uy, vy = linear(vertical)

    def transform(pixel):
        x, y = pixel
        ordinate = uy*y + vy
        return ux*x + vx, ordinate if a else 10**ordinate

    return transform


def exponential(points):
    """Parameters T0 (cm), k (/km) for T = T0 exp(−k√A)."""
    slope, intercept = linear([(x, math.log(y)) for x, y in points])
    if slope >= 0:
        raise ValueError("Nondecreasing segment")
    return math.exp(intercept), -slope


def segment(box, transform, shift=(0,)*4):
    a, b, c, d = (x+dx for x, dx in zip(box, shift, strict=True))
    return exponential([transform((a, b)), transform((c, d))])


def tail(parameters, x):
    """Volume above areas A >= x². The factor 1e-5 converts cm km² to km³."""
    t, k = parameters
    return 2e-5*t*(1+k*x)*math.exp(-k*x)/k**2


def integrate(first, second):
    a, k = first
    b, s = second
    if a <= b or s >= k:
        raise ValueError("Unexpected segment order")
    hinge = math.log(a/b)/(k-s)
    proximal = tail(first, 0)-tail(first, hinge)
    distal = tail(second, hinge)
    return hinge, proximal, distal


def summary(mode, definition, first, second, split_inside=None):
    x, near, far = integrate(first, second)
    return dict(calibration=mode, lines=definition,
                proximal_intercept_cm=f"{first[0]:.6f}", proximal_k_per_km=f"{first[1]:.8f}",
                distal_intercept_cm=f"{second[0]:.6f}", distal_k_per_km=f"{second[1]:.8f}",
                intersection_x_km=f"{x:.6f}", intersection_cm=f"{first[0]*math.exp(-first[1]*x):.6f}",
                inside_split="" if split_inside is None else str(split_inside[0] <= x <= split_inside[1]),
                proximal_km3=f"{near:.9f}", distal_km3=f"{far:.9f}", volume_km3=f"{near+far:.9f}",
                beyond_last_tick_km3=f"{tail(second, 40):.9f}",
                sum_untruncated_km3=f"{tail(first, 0)+tail(second, 0):.9f}",
                published_km3=PRINTED, multiplier_to_printed=f"{PRINTED/(near+far):.6f}")


def diagnostics(boxes):
    readings, volumes, perturbations = [], [], []
    for mode in ("ticks", "frame"):
        transforms = {p: calibration(boxes, p, mode) for p in ("A", "B")}
        points = {}
        for i in (*range(61, 54, -1), 68, *range(62, 68)):
            panel, mark = DRAWINGS[i]
            points[i] = transforms[panel](middle(boxes[i]))
            x, y = points[i]
            readings.append(dict(calibration=mode, panel=panel, drawing=i, mark=mark,
                                 quantity="distance" if panel == "A" else "sqrt_area",
                                 x_km=f"{x:.5f}", thickness_cm=f"{y:.5f}"))
        measure = transforms["B"]
        first, second = (segment(boxes[i], measure) for i in (69, 70))
        volumes.append(summary(mode, "printed", first, second))
        # All contiguous splits with at least two points on each side.
        # The caption does not assign the open symbol to a segment.
        for include in (True, False):
            group = [points[i] for i in ([68] if include else [])+list(range(62, 68))]
            names = "all" if include else "filled"
            for count in range(2, len(group)-1):
                fits = exponential(group[:count]), exponential(group[count:])
                adjacent = group[count-1][0], group[count][0]
                volumes.append(summary(mode, f"{names}-split-{count}", *fits, adjacent))
        # Eight endpoint coordinates. Each is shifted by half a stroke.
        # These are the sampled corners, not a bound on the figure's accuracy.
        altered = []
        for signs in product((-.375, .375), repeat=8):
            first = segment(boxes[69], measure, signs[:4])
            second = segment(boxes[70], measure, signs[4:])
            _, near, far = integrate(first, second)
            altered.append(near+far)
        perturbations.append(dict(calibration=mode, shift_pt=.375, corners=len(altered),
                                  smallest_km3=f"{min(altered):.9f}",
                                  largest_km3=f"{max(altered):.9f}"))
    return {"points.csv": table(readings), "volumes.csv": table(volumes),
            "stroke-check.csv": table(perturbations)}


def build(reextract=False):
    if sha256(PDF.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Check OFR 01-370 source edition")
    data = extract() if reextract else (FOLDER / "drawings.csv").read_bytes()
    outputs = {"drawings.csv": data, **diagnostics(read_boxes(data))}
    receipt = dict(source=PDF.relative_to(ROOT).as_posix(), source_sha256=SOURCE_HASH,
                   pdf_page=PAGE, printed_page=15, figure=9, table=7,
                   reported_bulk_km3=PRINTED,
                   axes="Panel A distance km and thickness cm. Panel B assumes sqrt(area) in km.",
                   integration="Fierstein & Nathenson 1992, doi:10.1007/BF00278005, eqs. 15–18.",
                   sha256={key: sha256(value).hexdigest() for key, value in outputs.items()})
    outputs["receipt.json"] = (json.dumps(receipt, ensure_ascii=False, indent=2)+"\n").encode()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Read original PDF paths with PyMuPDF.")
    parser.add_argument("--verify", action="store_true", help="Require byte agreement with the audit.")
    args = parser.parse_args()
    for name, data in build(args.extract).items():
        file = FOLDER / name
        if args.verify:
            if file.read_bytes() != data:
                raise SystemExit(f"Review changed data: {file}")
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)


if __name__ == "__main__":
    main()
