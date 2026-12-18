"""Number the public-domain USGS logs and expose every pick without painting over the source."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create absent plates")
    args = parser.parse_args()
    for name, image in plates():
        path = AUDIT / "logs" / name
        if args.write and not path.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(png(image))
        if Image.open(path).convert("RGB").tobytes() != image.tobytes():
            raise ValueError(f"Review {path}")


if __name__ == "__main__":
    main()
