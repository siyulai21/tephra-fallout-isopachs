"""Optional re-extraction of Spurr plate markers and visual checks (PyMuPDF 1.26.6).

The plate labels were read manually. Drawing order alone does not identify a station.
The main audit replays from markers.csv and does not require this PDF dependency.
"""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/spurr-1992"
PLATES = ROOT / "data/audits/spurr-1992/plates"

# Figure, panel, numbers in the selected circular-path order. September 9–10
# appear once in the regional view and again on the near-vent enlargement.
LABELS = {
    8: {"main": [2, 1, 3, 4, 6, 5, 7, 8, 9, 10]},
    11: {
        "main": [25, 17, 18, 21, 19, 20, 22, 23, 24, 26, 27, 28, 29, 32, 31, 35,
                 30, 36, 34, 37, 41, 38, 39, 40, 42, 43, 44, 45, 46, 33, 47],
        "inset": [16, 14, 15, 13, 12, 11, 10, 8, 7, 5, 9, 4, 3, 2, 1, 6],
        "locator": [49, 50, 48, 51],
    },
    16: {
        "main": [10, 9, 11, 12, 13, 14, 19, 20, 18, 17, 16, 15, 21, 22, 23, 24,
                 25, 26, 27, 28, 29, 32, 33, 30, 31, 34, 35, 36, 37, 38, 39, 40,
                 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 54, 53, 56, 52, 55],
        "inset": [10, 9, 8, 1, 6, 4, 7, 3, 5, 2, 51],
    },
}
# Already numbered by the authors. Keep complete plates and link enlarged
# regions showing every station, including the four unmeasured distant reports.
CROPS = {
    8: [("main", (298, 1341, 414, 1512), 6, range(1, 8)),
        ("main", (275, 961, 460, 1340), 3, range(8, 11))],
    11: [("inset", (310, 109, 800, 365), 3, range(1, 17)),
         ("main", (321, 590, 638, 842), 3, [*range(17, 30), 47]),
         ("main", (560, 610, 851, 955), 3, range(30, 42)),
         ("main", (820, 672, 1284, 1000), 2.5, range(42, 47)),
         ("locator", (1550, 273, 1750, 448), 4, range(48, 52))],
    16: [("inset", (280, 114, 736, 404), 3, [*range(1, 11), 51]),
         ("main", (275, 656, 690, 1027), 3, [*range(9, 24), 53, 54, 56]),
         ("main", (604, 650, 1028, 969), 3, [*range(24, 44), 52]),
         ("main", (976, 658, 1315, 934), 3, [*range(44, 51), 55])],
}


def panel_for(figure, path):
    """Return the map containing one circular sample marker, skipping legends."""
    box = path["rect"]
    x, y = (box.x0 + box.x1)/2, (box.y0 + box.y1)/2
    if abs(box.width - box.height) > 0.1 or [e[0] for e in path["items"]] != ["c"] * 4:
        return
    if figure == 11 and x > 1550 and 310 < y < 460 and abs(box.width - 5.5) < .2:
        if path["type"] == "f" and max(path["fill"]) < .02:
            return "locator"
    if path["type"] != "fs" or not .2 < min(path["fill"]) <= max(path["fill"]) < .55:
        return
    if figure == 8 and x < 430 and abs(box.width - 5.13) < .1:
        return "main"
    if figure == 11 and abs(box.width - 11.97) < .1:
        return "inset" if y < 400 else "main"
    if figure == 16 and abs(box.width - 11.38) < .1:
        return "main"
    if figure == 16 and abs(box.width - 19.2) < .1:
        return "inset"


def centroid(rect):
    x0, y0, x1, y1 = rect
    return (x0+x1)/2, (y0+y1)/2


def token(figure, number, x, y, words):
    """Locate the nearby printed number. Some numbers have leader lines."""
    targets = [str(number)]
    if figure == 11 and number in (26, 27):
        targets.append("2627")  # one run of PDF text spanning two labels
    candidates = []
    for word in words:
        if word[4] in targets:
            a, b = centroid(word[:4])
            candidates.append(((a-x)**2 + (b-y)**2, a, b, word[4]))
    d2, a, b, value = min(candidates)
    if d2 > 100**2:
        raise ValueError(f"No nearby label for figure {figure} station {number}")
    return value, a, b


def extract(figure, page):
    markers = {key: [] for key in LABELS[figure]}
    words = page.get_text("words")
    for index, path in enumerate(page.get_drawings()):
        panel = panel_for(figure, path)
        if panel:
            markers[panel].append((index, path))
    for panel, paths in markers.items():
        for station, (index, path) in zip(LABELS[figure][panel], paths, strict=True):
            box = path["rect"]
            x, y = centroid(box)
            text, a, b = token(figure, station, x, y, words)
            detail, = [i for i, (part, _, _, ids) in enumerate(CROPS[figure], 1)
                       if part == panel and station in ids]
            x0, y0, x1, y1 = CROPS[figure][detail-1][1]
            if any(not (x0 < u < x1 and y0 < v < y1) for u, v in ((x, y), (a, b))):
                raise ValueError(f"Detail misses figure {figure} station {station}")
            yield dict(figure=figure, panel=panel, station=station, drawing=index,
                       x_pt=f"{x:.4f}", y_pt=f"{y:.4f}", diameter_pt=f"{box.width:.4f}",
                       label=text, label_x_pt=f"{a:.3f}", label_y_pt=f"{b:.3f}",
                       detail=f"fig{figure}-{detail}.png")


def outputs(include_crops=True):
    import fitz

    rows = []
    for figure in LABELS:
        with fitz.open(SOURCE / f"usgs-ofr-01-370-fig{figure}.pdf") as doc:
            page = doc[0]
            rows.extend(extract(figure, page))
            if include_crops:
                for i, (_, rect, zoom, _) in enumerate(CROPS[figure], 1):
                    clip = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect)
                    yield PLATES / f"fig{figure}-{i}.png", clip.tobytes("png")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (r["figure"], r["station"], r["panel"])))
    yield SOURCE / "markers.csv", buf.getvalue().encode()


def verify_bulletin(path):
    """Compare native embedded source pixels against the archived Bulletin excerpts."""
    import fitz
    from PIL import Image, ImageChops

    checks = {
        17: (96, "p011-manley", (1642, 1490, 3056, 2120)),
        73: (429, "p067-manley", (1630, 755, 3070, 1338)),
        74: (435, "p068-fig2", (1664, 2670, 3150, 4220)),
        88: (518, "p082", None),
        139: (823, "p133-manley", (271, 1412, 1670, 2133)),
    }
    with (SOURCE / "files.csv").open(encoding="utf-8") as f:
        receipts = {r["file"]: r for r in csv.DictReader(f) if r["file"].startswith("usgs-b2139-")}
    if {r["parent_sha256"] for r in receipts.values()} != {sha256(path.read_bytes()).hexdigest()}:
        raise ValueError("Expected the full USGS Bulletin 2139 edition named in files.csv")
    with fitz.open(path) as doc:
        for pg, (xref, source, box) in checks.items():
            if xref not in {x[0] for x in doc[pg-1].get_images()}:
                raise ValueError(f"Review source image on Bulletin PDF page {pg}")
            name = f"usgs-b2139-{source}.png"
            with Image.open(io.BytesIO(doc.extract_image(xref)["image"])) as full, Image.open(SOURCE / name) as crop:
                expected = full.crop(box) if box else full
                if expected.size != crop.size or ImageChops.difference(expected.convert("RGB"), crop).getbbox():
                    raise ValueError(f"Review Bulletin pixels at {name}")
            if sha256((SOURCE / name).read_bytes()).hexdigest() != receipts[name]["sha256"]:
                raise ValueError(f"Review archived Bulletin bytes at {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--markers-only", action="store_true")
    parser.add_argument("--bulletin", type=Path, help="Also check native excerpts against the full Bulletin PDF.")
    args = parser.parse_args()
    if args.bulletin:
        verify_bulletin(args.bulletin)
    for path, data in outputs(not args.markers_only):
        if args.verify:
            if path.read_bytes() != data:
                raise SystemExit(f"Different extraction at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
