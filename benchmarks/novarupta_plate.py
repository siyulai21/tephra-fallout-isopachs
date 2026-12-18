"""Number the public-domain USGS logs and expose every pick without painting over the source."""
import argparse
from hashlib import sha256
from math import comb
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path

from benchmarks.novarupta import AUDIT, SOURCE, read_csv

# Page coordinates in points, relative to the top left of the PDF page.
CENTRES = {2: 72, 1: 124, 3: 177, 4: 230, 5: 281, 6: 335, 7: 387, 8: 440, 9: 493}
COLOURS = ("#a6a6ac", "#285997", "#bd5704", "#007568")
INK = "#162e44"


def font(size):
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), size)


def png(image):
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def plates():
    source = Image.open(SOURCE / "figure-20.png").convert("RGB")
    width, height = source.size
    assert (width, height) == (2152, 2036)
    beds = read_csv(SOURCE / "contacts.csv")
    adopted = {r["id"]: r["adopted_cm"] for r in read_csv(AUDIT / "localities.csv")}
    # Separate caption and logs in the existing white space. Preserve all original pixels.
    split = (660 - 239) * 4
    marked = Image.new("RGB", (width, height + 92), "#eaf1f7")
    marked.paste(source.crop((0, 0, width, split)))
    marked.paste(source.crop((0, split, width, height)), (0, split + 92))
    pen = ImageDraw.Draw(marked)
    for n, centre in CENTRES.items():
        x = 4 * (centre - 32)
        key = f"S{n}"
        pen.polygon([(x, split + 3), (x - 14, split + 23), (x + 14, split + 23)], fill=INK)
        pen.text((x, split + 54), key, font=font(41), anchor="mm", fill=INK)
        column = [r for r in beds if int(r["section"]) == n]
        top = int(float(column[-1]["top_pt"])) - 40
        y = (top - 239) * 4
        crop = source.crop((x - 158, y, x + 158, split))
        crop = crop.resize((632, crop.height * 2), Image.Resampling.NEAREST)
        card = Image.new("RGB", (742, crop.height + 96), "white")
        card.paste(crop, (30, 88))
        draw = ImageDraw.Draw(card)
        draw.rectangle((0, 0, 742, 78), fill=INK)
        draw.text((23, 40), f"{key}   ·   {adopted[key]} cm", font=font(33), anchor="lm", fill="white")
        draw.text((711, 40), f"x = {x} px", font=font(26), anchor="rm", fill="white")
        for bed in column:
            a, b = (88 + round(8 * (float(bed[k]) - top)) for k in ("top_pt", "base_pt"))
            draw.rectangle((678, a, 707, b - 1), fill=COLOURS[int(bed["phase"])])
            draw.line((671, a, 715, a), fill=INK, width=2)
        yield key + ".png", card
    yield "numbered.png", marked


def contact(paths, index):
    parts = paths[index]["items"]
    if index in (3282, 3294):
        return parts[1][1].y
    bounds = paths[index]["rect"]
    if bounds.height < .016:
        return (bounds.y0 + bounds.y1) / 2
    if index not in (3323, 3329, 3427, 3428):
        raise ValueError("Unexpected irregular contact")
    # Intersect the irregular paths near their mid-width. Allow the curved
    # margin to contribute its control points only through the Bézier curve.
    mid = (bounds.x0 + bounds.x1) / 2
    points = []
    for _, *controls in parts:
        n = len(controls) - 1
        for i in range(1001):
            t = i / 1000
            points.append([sum(comb(n, j) * t**j * (1-t)**(n-j) * p[axis]
                               for j, p in enumerate(controls)) for axis in (0, 1)])
    return min(points, key=lambda xy: abs(xy[0] - mid))[1]


def verify_document(pdf):
    import pymupdf  # Optional. Only needed for direct verification of the source vectors.
    if sha256(pdf.read_bytes()).hexdigest() != "e2fdedb34c0ab3166e0a1d057876d28157f7a7d7ae455401eee13f5c4a41c57c":
        raise ValueError("Different edition of PP1791")
    with pymupdf.open(pdf) as document:
        page = document[65]
        paths = page.get_drawings()
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=pymupdf.Rect(32, 239, 570, 748))
    if pix.samples != Image.open(SOURCE / "figure-20.png").convert("RGB").tobytes():
        raise ValueError("Different source pixels. Use PyMuPDF 1.26.6.")
    ticks = [round(contact(paths, i), 5) for i in (4087, 4088, 4089)]
    if ticks != [404.31839, 435.37671, 467.05670]:
        raise ValueError("Check ruler scale")
    for r, control in zip(read_csv(SOURCE / "contacts.csv"), read_csv(AUDIT / "picks.csv"), strict=True):
        for side in ("base", "top"):
            y = contact(paths, int(control[side + "_path"]))
            if r["section"] != control["section"] or f"{y:.4f}" != r[side + "_pt"]:
                raise ValueError(f"Check {side} of {r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create absent plates")
    parser.add_argument("--pdf", type=Path, help="Check every contact and the ruler on the original page")
    args = parser.parse_args()
    if args.pdf:
        verify_document(args.pdf)
    for name, image in plates():
        path = AUDIT / "logs" / name
        if args.write and not path.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(png(image))
        if Image.open(path).convert("RGB").tobytes() != image.tobytes():
            raise ValueError(f"Review {path}")


if __name__ == "__main__":
    main()
