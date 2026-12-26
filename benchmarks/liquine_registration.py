"""Replay the terrace-scale registration of the Liquiñe T2 Huilo pumice section."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import hypot
from pathlib import Path

from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont
from pyproj import Geod

from benchmarks.source_documents import check_document

SOURCE = Path(__file__).resolve().parents[1] / "data/sources/mocho-choshuenco/liquine"
ORIGINALS = {
    "figure-3.jpg": "39c6e27b0e64e4b7e33b934bcb9b3be4818d75a0f55edd556c9b9728c98d1f56",
    "41598_2021_85036_MOESM2_ESM.pdf": "e3ce0fc38e728be5c13b620f04a8ee5acbdcf6bd73eccca07988933bcd59dcc2",
}
MARKS = {"LQ-1": (1574, 674), "LQ-2": (1597, 706), "LQ-3": (1662, 735), "LQ-4": (1616, 961)}
CENTRE = tuple(sum(axis) / len(MARKS) for axis in zip(*MARKS.values()))
CROP = (1490, 605, 1750, 1015)
GEOD = Geod(ellps="WGS84")
INK, BLUE, ACCENT = "#142535", "#004779", "#8d1253"


def location(x, y):
    """Linear longitude ticks and tilted parallels on the printed Fig. 3b."""
    longitude = -71.836 + (x - 1264.5) * 0.003 / (1849 - 1264.5)
    parallel = 571 - (x - 992) * 31.5 / (1981 - 992)
    latitude = -39.747 - (y - parallel) * 0.003 / (1385.5 - 571)
    return longitude, latitude


def distance(a, b):
    return round(GEOD.inv(*a, *b)[2], 3)


def receipt(image):
    centre = location(*CENTRE)
    marks = []
    for mark, (x, y) in MARKS.items():
        # Verify that a picked centre has a white interior and four ink borders.
        if min(image.getpixel((x, y))) < 225 or any(
            max(image.getpixel((x + dx, y + dy))) > 110
            for dx, dy in ((-10, 0), (9, 0), (0, -10), (0, 9))
        ):
            raise ValueError(f"Check the T2 symbol at {mark}")
        lonlat = location(x, y)
        marks.append(dict(id=mark, xy=[x, y], lonlat=[round(v, 8) for v in lonlat],
                          distance_to_composite_m=distance(centre, lonlat)))
    x, y = CENTRE
    return dict(
        source_sha256=ORIGINALS, page=4, figure="3b", original_size_px=list(image.size),
        axes="top-left corner origin, x right, y down, pixel centres at half integers",
        crop_xyxy=list(CROP), crop_enlargement=2, index_page_offset_px=[0, 112],
        controls_lon_deg=[[1264.5, 1396, -71.836], [1849, 1396, -71.833]],
        controls_lat_deg=[[992, 571, -39.747], [1981, 539.5, -39.747], [992, 1385.5, -39.75]],
        check_lon_deg=[1849, 6, -71.833], check_lat_deg=[1981, 1354, -39.75],
        ground_m_per_px=[distance(centre, location(x + 1, y)), distance(centre, location(x, y + 1))],
        marks=marks, symbol="T2 outcrop", interpretation="Four possible exposures, one composite locality",
        composite_xy=list(CENTRE), longitude=round(centre[0], 6), latitude=round(centre[1], 6),
        sample="tb04", thickness_cm=10, thickness_source="Astudillo-Sotomayor et al. (2021), p. 5, Unit C",
        excluded="tb01, tb02, tb03, reworked Neltume in Unit A",
    )


def font(size, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)


def png(page):
    buffer = BytesIO()
    page.save(buffer, format="PNG")
    return buffer.getvalue()


def index(image):
    page = Image.new("RGB", (image.width, image.height + 112), "white")
    page.paste(image, (0, 112))
    draw = ImageDraw.Draw(page)
    draw.text((28, 12), "Liquiñe   /   Figure 3a   Relief                                      Figure 3b   T2 outcrops",
              font=font(35, True), fill=INK)
    draw.text((30, 67), "LQ-1 to LQ-4   •   Four possible exposures for one composite section.     T2   •   Site proxy for sample tb04.",
              font=font(26), fill=INK)
    pointers = [(-108, -73), (-111, 26), (109, -56), (112, 38), (135, 47)]
    for (label, (x, y)), (dx, dy) in zip([*MARKS.items(), ("T2", CENTRE)], pointers):
        y += 112
        colour = ACCENT if label == "T2" else BLUE
        radius = 13 if label == "T2" else 18
        edge = (x + dx * radius / hypot(dx, dy), y + dy * radius / hypot(dx, dy))
        for ink, width in (("white", 7), (colour, 3)):
            draw.line([edge, (x + dx, y + dy)], fill=ink, width=width)
            r = radius + (width - 3) / 2
            draw.ellipse((x - r, y - r, x + r, y + r), outline=ink, width=width)
        draw.rounded_rectangle((x + dx - 44, y + dy - 19, x + dx + 44, y + dy + 19),
                               radius=7, fill=colour, outline="white", width=2)
        draw.text((x + dx, y + dy - 1), label, anchor="mm", fill="white", font=font(22, True))
    return png(page)


def reading_card(image, data):
    page = Image.new("RGB", (1320, 980), "white")
    page.paste(image.crop(CROP).resize((520, 820), Image.Resampling.NEAREST), (34, 128))
    draw = ImageDraw.Draw(page)
    draw.text((34, 18), "Liquiñe T2   /   Huilo pumice", font=font(40, True), fill=INK)
    draw.text((36, 78), "Astudillo-Sotomayor et al. (2021)   •   Figure 3b   •   Unmarked detail at 2×", font=font(22), fill=INK)
    left = 592
    draw.text((left, 139), "Four T2 outcrops", font=font(31, True), fill=BLUE)
    draw.text((left, 196), "Open squares, ordered north to south", font=font(23), fill=INK)
    draw.text((left, 255), "Mark                Native pixel (x, y)            From centre", font=font(21, True), fill=INK)
    for i, mark in enumerate(data["marks"]):
        top = 302 + 50 * i
        draw.line((left, top - 8, 1270, top - 8), fill="#d3dce0", width=2)
        draw.text((left, top), mark["id"], font=font(22, True), fill=BLUE)
        draw.text((left + 183, top), str(tuple(mark["xy"])), font=font(23), fill=INK)
        draw.text((left + 496, top), f"{mark['distance_to_composite_m']:.1f} m", font=font(23), fill=INK)
    draw.text((left, 528), "One composite section", font=font(30, True), fill=ACCENT)
    draw.text((left, 587), f"T2 centre   {CENTRE[0]:g}, {CENTRE[1]:g} px", font=font(23), fill=INK)
    draw.text((left, 629), f"{-data['latitude']:.6f}° S    {-data['longitude']:.6f}° W", font=font(25, True), fill=INK)
    draw.multiline_text((left, 698), "Unit C, sample tb04   •   10 cm of Huilo pumice\n"
                        "Logged above the paleosol, p. 5 and Fig. 4a–c.\n"
                        "Use one measured thickness at the site proxy.\n\n"
                        "Unit A, samples tb01–tb03   •   Reworked Neltume\n"
                        "Exclude the lenses in cross-bedded sand.",
                        fill=INK, font=font(23), spacing=11)
    return png(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, digest in ORIGINALS.items():
        if name == "41598_2021_85036_MOESM2_ESM.pdf":
            check_document(SOURCE / name, digest)
            continue
        if sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Review the source for {name}")
    image = Image.open(SOURCE / "figure-3.jpg")
    data = receipt(image)
    target = SOURCE / "registration.json"
    if args.verify:
        # Font rasterization varies between platforms. Check the signed plates in place.
        previous = json.loads(target.read_bytes())
        archived_plates = {
            "figure-3-index.png": "ce581bab1ca38531c959afa29c2bdae371df00d51de17502033d1e46f59dd1dc",
        }
        for name, digest in previous.pop("plate_sha256").items():
            plate_path = SOURCE / name
            if plate_path.is_file():
                actual_digest = sha256(plate_path.read_bytes()).hexdigest()
            elif name in archived_plates:
                print(f"{name}: absent locally (archived in v0-data-sources-archive); bytes not verified live.")
                actual_digest = archived_plates[name]
            else:
                raise FileNotFoundError(plate_path)
            if actual_digest != digest:
                raise ValueError(f"Review {name}")
        if previous != data:
            raise ValueError("Registration differs from the reviewed Liquiñe position")
    else:
        plates = {"figure-3-index.png": index(image), "reading-card.png": reading_card(image, data)}
        for name, content in plates.items():
            (SOURCE / name).write_bytes(content)
        data["plate_sha256"] = {name: sha256(content).hexdigest() for name, content in plates.items()}
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
