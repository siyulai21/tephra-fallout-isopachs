"""Cross-check Mocho-Choshuenco stations and the two Moreno-Yaeger Neltume logs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, floor
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
from pyproj import Geod

from benchmarks.source_documents import check_document
from benchmarks.european_airfall import SOURCE, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes, sheet

BASE = SOURCE / "mocho-choshuenco"
FOLDER = BASE / "fontijn"
S1 = "1-s2.0-S0277379116300476-mmc1.xlsx"
S2 = "1-s2.0-S0277379116300476-mmc2.kmz"
S3 = "1-s2.0-S0277379116300476-mmc3.xlsx"
TABLES = "445_2026_2043_MOESM1_ESM.xlsx"
FIGURES = "445_2026_2043_MOESM2_ESM.docx"
RAWSON = "Supplementary_material_Rawson.xlsx"
HASH = {
    RAWSON: "34e1474a75447b192865977c2f04b10f70b849d88d1359f5e8e9cb2afee6f089",
    S1: "7273e55f61de412932144908e4ecb991675fb08ea2c12ef4946c0cab5f7f10ed",
    S2: "257b14e7b115f25c5c8394e7d2fa357c4b6e0cf81e07e918adb3544c42cb63e0",
    S3: "2d8cac6f0fea6d0c80658eca152ce96dde10f8c7ca93bc95e184deddbe4e0fef",
    TABLES: "3cf8aa23a0632f6cb47dccfbfe51fd3a78b9a5d7a62d43f6a010ae55b07953c6",
    FIGURES: "96e0b241d5e1cd70e277e0eccbc2d3b0705035f24b1b1364c949851016a971b7",
}
GEOD = Geod(ellps="WGS84")


def workbook(name, number=1):
    path = (BASE if name == RAWSON else FOLDER) / name
    return sheet(path, number, expected_sha256=HASH[name])


def member(archive, key):
    path = FOLDER / archive
    if sha256(path.read_bytes()).hexdigest() != HASH[archive]:
        raise ValueError(f"Source changed: {archive}")
    with ZipFile(path) as files:
        return files.read(key)


def compare(unit, name, lon, lat, stations):
    """Resolve reused stations by ID or collocation. Keep distinct sites separate."""
    if name == "Mocho-Choshuenco":
        return "", "", "", "Volcano marker"
    possible = []
    for number, cells in stations:
        if "B" in cells and "C" in cells:
            distance = GEOD.inv(float(lon), float(lat), float(cells["C"]), float(cells["B"]))[2]
            possible.append((name != cells["A"], distance, number, cells["A"]))
    different_code, metres, row, site = min(possible)
    if (unit, name) == ("MC4", "130120-06"):
        decision = "Same code, longitude conflict. Use SD6 and Rawson A6"
    elif not different_code and metres <= 61:
        decision = "Same station code"
    elif metres < 0.1:
        decision = "Coincident station, alternative code"
    elif name in {"LR0901B", "VILLAR1", "RIN2"}:
        decision = "Core, geochemical identification only"
    elif name == "CLD158":
        decision = "Distinct MC4 occurrence only"
    elif name in {"CLD013", "CLD014"}:
        decision = "Unmeasured occurrence, possibly a repeat exposure"
    elif name in {"CLD008", "CLD009", "CLD010", "CLD150", "CLD151"}:
        decision = "Enco sequence, no individual MC15C thickness"
    else:
        raise ValueError(f"Check new station association: {name}")
    # A nearest neighbour is never a thickness transfer.
    return row, site, f"{metres:.2f}", decision


def crosswalk():
    s1 = list(workbook(S1))
    folders = ElementTree.fromstring(member(S2, "doc.kml")).findall(".//{*}Folder")
    analyses = [(cells["B"], cells["C"]) for _, cells in workbook(S3) if cells.get("B") in ("MC4", "MC15")]
    sd6 = list(workbook(RAWSON, 6))
    rows = []
    for unit, alias, first, last, count in [("MC4", "Neltume", 8, 95, 68), ("MC15", "Enco", 178, 231, 54)]:
        stations = [(n, c) for n, c in sd6 if first <= n <= last]
        folder, = [f for f in folders if f.findtext("{*}name").startswith(unit + " ")]
        points = {}
        for i, point in enumerate(folder.findall("{*}Placemark"), 1):
            lon, lat, _ = point.findtext("{*}Point/{*}coordinates").split(",")
            points[point.findtext("{*}name")] = (i, lon, lat)
        if len(points) != count:
            raise ValueError(f"Review {unit} publisher inventory")
        for _, cells in s1:
            if alias in cells.get("D", ""):
                points.setdefault(cells["A"], ("", "", ""))
        samples = defaultdict(Counter)
        for eruption, sample in analyses:
            if eruption == unit:
                code, = [name for name in points if sample.startswith(name)]
                samples[code][sample] += 1
        for name, (index, x, y) in points.items():
            candidates = [(n, c) for n, c in s1 if c["A"] == name]
            if candidates:
                if index:
                    # CLD005 is printed twice in S1. Only row 10 reproduces the S2 coordinates.
                    candidates = [(n, c) for n, c in candidates
                                  if GEOD.inv(float(x), float(y), -float(c["C"]), -float(c["B"]))[2] < 0.2]
                (s1_row, cells), = candidates
                lon, lat = "-" + cells["C"], "-" + cells["B"]
            else:
                s1_row, cells, lon, lat = "", {}, x, y
            row, code, metres, decision = compare(unit, name, lon, lat, stations)
            rows.append(dict(unit=unit, name=name, S2_ordinal=index, S2_lon=x, S2_lat=y, S1_row=s1_row,
                             longitude=lon, latitude=lat, S1_description=cells.get("D", ""),
                             S3_samples=" / ".join(samples[name]), S3_analyses=sum(samples[name].values()),
                             SD6_comparison_row=row, SD6_comparison_code=code, distance_m=metres, decision=decision))
    if len(rows) != 130 or sum(r["S3_analyses"] for r in rows) != 255:
        raise ValueError("Review the S1–S3 reconciliation")
    return rows


# Contact centres and scale ticks in the original image, y increasing downwards.
# Tick order follows the 100 cm labels from the top of each axis to zero.
LOGS = [
    ("Chinay", 685.5, 736.5, (25.5, 117.5, 216.5, 314, 413.5, 510.5, 608.5, 707.5, 805, 908.5),
     (750, 570, 1310, 831), "Check only, use Rawson SD6 row 28"),
    ("Palguín", 1514.5, 1549.5, (985.5, 1079.5, 1176.5, 1274.5, 1373.5, 1471, 1574.5),
     (750, 1350, 1310, 1605), "MC4-PAL"),
]


def profile_table(image):
    if image.size != (1352, 1750):
        raise ValueError("Unexpected S3 image size")
    grey = image.convert("L")
    chemistry = dict(workbook(TABLES, 1))
    ages = dict(workbook(TABLES, 7))
    if chemistry[57]["A"] != "VR-22-13B" or not chemistry[57]["F"].startswith("Neltume"):
        raise ValueError("Check Chinay assignment")
    readings = []
    for index, (name, top, base, ticks, crop, decision) in enumerate(LOGS, 1):
        if index == 1:
            lon, lat = -float(ages[47]["C"]), -float(ages[47]["B"])
        else:
            lon, lat = float(chemistry[62]["C"]), float(chemistry[62]["B"])
            for n in (42, 45):
                if GEOD.inv(lon, lat, -float(ages[n]["C"]), -float(ages[n]["B"]))[2] > 10:
                    raise ValueError("Revisit Palguín coordinates")
        for y in ticks:
            if max(grey.getpixel((x, int(y))) for x in range(809, 814)) >= 180:
                raise ValueError(f"Check axis at {y}")
        # Confirm the hand picks against dark horizontal rules across the full patterned bed.
        ruled = [y + 0.5 for y in range(int(top)-3, int(base)+4)
                 if all(grey.getpixel((x, y)) < 180 for x in range(821, 922))]
        if ruled != [top, base]:
            raise ValueError(f"Check {name} bed contacts: {ruled}")
        steps = [b-a for a, b in zip(ticks, ticks[1:])]
        width = base - top
        lower = floor(100 * (width - 1) / (max(steps) + 1))
        upper = ceil(100 * (width + 1) / (min(steps) - 1))
        readings.append(dict(panel=index, section=name, lon=f"{lon:.8f}", lat=f"{lat:.8f}",
                             ticks_y_px=" ".join(map(str, ticks)), crop_xyxy_px=" ".join(map(str, crop)),
                             top_y_px=top, base_y_px=base, pixels=width, full_axis_cm=f"{width*100*len(steps)/sum(steps):.2f}",
                             lower_cm=lower, upper_cm=upper, decision=decision))
    selected, = [r for r in read_csv(BASE / "sections.csv") if r["id"] == "MC4-PAL"]
    pal = readings[1]
    if (selected["thickness_cm"] != f"{pal['lower_cm']}-{pal['upper_cm']}" or selected["decision"] != "interval"
            or -float(selected["south"]) != float(pal["lat"]) or -float(selected["west"]) != float(pal["lon"])):
        raise ValueError("MC4-PAL differs from S3 and Table S1")
    return readings


def figures(image):
    """Draw margin pointers, with native and nearest-neighbour evidence beside the numbered plate."""
    from matplotlib import get_data_path

    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    color = "#005a8a"
    font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 25)
    for index, (name, top, base, _, crop, _) in enumerate(LOGS, 1):
        x, y = 936, int(top)
        draw.line([(x-8, y), (x, y), (x, int(base)), (x-8, int(base))], fill=color, width=3)
        draw.line([(x, y), (x+32, y), (x+76, y-44), (x+99, y-44)], fill=color, width=3)
        draw.rounded_rectangle((x+99, y-66, x+290, y-22), 8, fill=color)
        draw.text((x+114, y-60), f"{index}   {name}", fill="white", font=font)
        original = image.crop(crop)
        original.save(FOLDER / f"s3-{index}-crop.png")
        original.resize((original.width*3, original.height*3), Image.Resampling.NEAREST).save(
            FOLDER / f"s3-{index}-detail.png")
    marked.save(FOLDER / "s3-numbered.png")


def registration():
    for name, _, _, ticks, _, _ in LOGS:
        top = (len(ticks) - 1) * 100
        for i, y in enumerate(ticks):
            value = top - i*100
            interpolated = top * (ticks[-1] - y) / (ticks[-1] - ticks[0])
            yield dict(section=name, tick_cm=value, tick_y_px=y,
                       role="axis endpoint" if value in (0, top) else "check",
                       from_endpoints_cm=f"{interpolated:.2f}", residual_cm=f"{interpolated-value:.2f}")


def receipt():
    springer = "https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-026-02043-y/MediaObjects/"
    urls = {name: "https://ars.els-cdn.com/content/image/" + name for name in (S1, S2, S3)}
    urls.update({name: springer + name for name in (TABLES, FIGURES)})
    cards = ["s3-numbered.png"] + [f"s3-{i}-{role}.png" for i in (1, 2) for role in ("crop", "detail")]
    data = {
        "retrieved": "2026-12-12",
        "source_sha256": HASH,
        "supplements": urls,
        "publication_sha256": {
            "https://biblio.ugent.be/publication/7144061/file/8518317.pdf":
                "009bcd77d56f7ae1ce17256871377ef65d7c8f88a2f859d5d43b9f222b2f86f7",
            "https://link.springer.com/content/pdf/10.1007/s00445-026-02043-y.pdf":
                "376826def0a4f13b046e72c4a591f8c37f5f53da8a004dc7b0eea68c32425f91",
        },
        "review_sha256": {
            k: (
                sha256((FOLDER / k).read_bytes()).hexdigest()
                if (FOLDER / k).is_file()
                else (
                    print(f"{k}: absent locally (archived in v0-data-sources-archive); bytes not verified live.")
                    or {"s3-numbered.png": "0d4233c23f7b6545ba08e723bb033eec31fd5056d39003ec74d7b814fc870fe1"}[k]
                )
            )
            for k in ["crosswalk.csv", "profiles.csv", "ticks.csv", "s3.jpeg", *cards]
        },
    }
    return (json.dumps(data, indent=2) + "\n").encode()


def build():
    if check_document(FOLDER / FIGURES, HASH[FIGURES]):
        original = member(FIGURES, "word/media/image3.jpeg")
    else:
        # The signed S3 raster still supports profile and tick replay.
        original = (FOLDER / "s3.jpeg").read_bytes()
        if sha256(original).hexdigest() != "df0d3ba1410e81db57527125d73f0b063e91f1f084960db0fe67c7ca88213f01":
            raise ValueError("Figure S3 differs from the original extraction")
    image = Image.open(BytesIO(original)).convert("RGB")
    outputs = {"s3.jpeg": original}
    for name, data in [("crosswalk.csv", crosswalk()), ("profiles.csv", profile_table(image)),
                       ("ticks.csv", list(registration()))]:
        outputs[name] = csv_bytes(list(data[0]), data)
    return outputs, image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    outputs, image = build()
    for name, content in outputs.items():
        path = FOLDER / name
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source check differs: {path}")
        else:
            path.write_bytes(content)
    if args.verify:
        if (FOLDER / "upstream.json").read_bytes() != receipt():
            raise ValueError("Check the reviewed plate, close-ups and source receipt")
    else:
        figures(image)
        (FOLDER / "upstream.json").write_bytes(receipt())
