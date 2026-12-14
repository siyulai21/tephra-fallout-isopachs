"""Cross-check equivalent section drawings without redistributing the figures.

PyMuPDF 1.26.6 is optional. The core survey build reads only the resulting
numeric checks. Coordinates are PDF points from the upper left.
"""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"data/sources/chaiten-2008"
OUT = SOURCE/"teo/graphics.csv"
# Zero-based display list positions from page.get_cdrawings(). Each tick
# tuple corresponds to 0, 100, 200 and 300 cm, except for the broken axis.
LOGS = {
    ("LT", 13): [
        ("LTT-1", 3627, (3595, 3600, 3605, 3610)),
        ("Pumalín-2", 2491, (2513, 2511, 2512, 2514)),
    ],
    ("Q", 32): [
        ("LTT-1", 4162, (4185, 4190, 4195, 4200)),
        ("Pumalín-2", 3047, (3069, 3067, 3068, 3070)),
        ("Section 11", 10, (521, 524, 526)),
    ],
    ("Q", 34): [
        ("LTT-1", 3217, (3240, 3245, 3250, 3255)),
        ("Pumalín-2", 2212, (2234, 2232, 2233, 2235)),
    ],
}


def profile(path):
    """Vertical cuts through the central 90% of the colored bed.

    This is the extent of a fill path before overprinting, not the bed's
    field variability. Do not impose a quantitative bound from the range.
    """
    points = path["items"]
    if len(points) == 1 and points[0][0] == "re":
        x0, y0, x1, y1 = path["rect"]
        return [y1-y0]*90
    if not points or any(k[0] != "l" for k in points):
        raise ValueError("Changed contact paths")
    edges = [(k[1], k[2]) for k in points]
    if edges[0][0] != edges[-1][1]:
        edges.append((edges[-1][1], edges[0][0]))
    x0, _, x1, _ = path["rect"]
    result = []
    for i in range(5, 95):
        x = x0+(x1-x0)*(i+.5)/100
        cuts = sorted(a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]) for a, b in edges
                      if min(a[0], b[0]) <= x < max(a[0], b[0]))
        if len(cuts) != 2:
            raise ValueError("Ambiguous cut through a section")
        result.append(cuts[1]-cuts[0])
    return result


def inspect(display, label, k, ticks):
    path = display[k]
    x0, y0, x1, y1 = path["rect"]
    if path["fill"] is None or x1-x0 < 10 or y1-y0 > 15:
        raise ValueError("Unexpected target")
    scale = []
    for tick in ticks:
        a, b, c, d = display[tick]["rect"]
        if c-a < 1 or abs(b-d) > .02:
            raise ValueError("Unexpected scale tick")
        scale.append(b)
    height = profile(path)
    broken = label == "Section 11"
    if broken and not (y0 <= display[522]["rect"][1] <= y1 < scale[0]):
        raise ValueError("Check top marker and axis break")
    local = (scale[1]-scale[0])/100
    def f(v):
        return f"{v:.5f}"

    return dict(section=label, path=k, tick_paths=" ".join(map(str, ticks)),
                tick_rows_pt=" ".join(map(f, scale)), top_pt=f(y0), base_pt=f(y1),
                width_pt=f(x1-x0), filled_span_pt=f(y1-y0), path_stroke_pt=f(path.get("width") or 0),
                cuts=len(height), min_height_pt=f(min(height)), median_height_pt=f(median(height)),
                max_height_pt=f(max(height)), scale_status="broken" if broken else "continuous",
                local_top_cm="" if broken else f((y0-scale[0])/local),
                local_base_cm="" if broken else f((y1-scale[0])/local),
                local_span_cm="" if broken else f((y1-y0)/local),
                local_median_cm="" if broken else f(median(height)/local))


def render(dr, paper):
    import fitz
    with (SOURCE/"search/originals.csv").open(encoding="utf8") as f:
        wanted = {x["id"]: x["sha256"] for x in csv.DictReader(f)}
    files = {"LT": dr, "Q": paper}
    for source, path in files.items():
        if sha256(path.read_bytes()).hexdigest() != wanted[source]:
            raise ValueError(f"Check edition {source}")
    rows = []
    for (source, page), cases in LOGS.items():
        with fitz.open(files[source], filetype="pdf") as doc:
            display = doc[page-1].get_cdrawings()
            for label, k, ticks in cases:
                rows.append(dict(source=source, page=page, **inspect(display, label, k, ticks)))
            del display
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dr", type=Path, required=True)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = render(args.dr, args.paper)
    if args.verify:
        if data != OUT.read_bytes():
            raise ValueError("Check Chaitén section scale audit")
    else:
        OUT.write_bytes(data)
