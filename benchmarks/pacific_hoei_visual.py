"""Verify local copies of the Hōei papers. Keep article images outside the release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import center_of_mass, distance_transform_edt, find_objects, label, maximum_filter

from benchmarks.european_airfall import read_csv
from benchmarks.pacific_fuji_sources import FOLDER
from benchmarks.pacific_hoei_gsj import load as load_gsj
from benchmarks.pacific_fuji_miyaji_visual import extract as load_reprint, lettering
from benchmarks.pacific_hoei_makuiwa import load
from benchmarks.pacific_hoei_miyaji import PAPER, density_marks, require, tables, xy
from benchmarks.pacific_hoei_nihon import SOURCE as NI_SOURCE, load as load_nihon

# PDF page, image size, SHA-256 of the 8-bit monochrome rows. Pixel coordinates
# everywhere use the native x-right, y-down scan without page-margin cropping.
MY84 = {
    2: ((2752, 3950), "1d25bb96076b937362408f797c83c34e113eef873e2d0024e977f92bb0358a3e"),
    3: ((2752, 3953), "a285556fb509f96aa10c3bd07b45a027e1eec6733e60dcad9ab0c1b83aded4eb"),
    4: ((2752, 3953), "335394845d8ff3cf9dd6b769ccd8ac9e9cc22ed9ff1fde88f18975891f3153dc"),
    5: ((2752, 3950), "b07577a02e2b6bdcc6219cd510fe53d41614b5f19166417e8c6662c140774ee8"),
    6: ((2752, 3950), "827af8dda1a18c72cce7646b5fe69cfaa28335e22e8faa32d2d984113fe20407"),
    7: ((2752, 3950), "4982b09ffd758414f87025f4c3d71fa6476021cdaa216974a9ac7a3e3e3f771a"),
    9: ((2752, 3951), "77718e1bf1a002d23ff293a6571ed9b0956f23f15287cf2b02360ad3eba82e64"),
    10: ((2752, 3951), "381819f212e78c1b53d1953e4cb8050506613a48e4dad84a68181a7f625737aa"),
}
MK85 = {
    2: ((4182, 5987), "d678de4f6bda035ee3848211da8c8df5cdf69a9d9b798023b097c9f0639d67fa"),
    3: ((4182, 5987), "41d71addc2a61448f1efd0050dd952892fd50f34bf1d159b2351c89d594dcdca"),
    4: ((4182, 5987), "ee6bada59663d2e803ac1e6fe8fbc03e3548774289bb8004441e16191df5bbe4"),
}
CROPS = {
    "R": (2, 560, 520, 2200, 1670), "A": (5, 565, 540, 2155, 1440),
    "B": (5, 565, 1430, 2160, 2330), "M": (6, 590, 515, 2170, 1398),
    "L": (6, 583, 1400, 2167, 2290), "D": (6, 579, 2298, 2155, 3174),
    "V": (7, 553, 539, 2138, 1488),
    "T": (9, 568, 534, 2158, 1420), "U": (9, 568, 1424, 2158, 2305),
    "P": (9, 560, 2306, 2158, 3192),
}
ACCEPT, UNCERTAIN, OTHER = "#006e68", "#be3514", "#666964"


def pages(path, expected_pdf, images):
    require(sha256(path.read_bytes()).hexdigest() == expected_pdf, f"Different paper edition at {path.name}")
    with TemporaryDirectory() as tmp:
        for number, (size, expected) in images.items():
            root = Path(tmp)/str(number)
            run(["pdfimages", "-png", "-f", str(number), "-l", str(number), str(path), str(root)], check=True)
            with Image.open(f"{root}-000.png") as original:
                scan = original.convert("L")
            require(scan.size == size and sha256(scan.tobytes()).hexdigest() == expected,
                    f"Unexpected native image on PDF page {number}")
            yield number, scan


def components(crop, left, top):
    """Recover candidate compact black components. Dashes and serifs stay in the inventory."""
    field, _ = label(np.asarray(crop) < 128, structure=np.ones((3, 3), int))
    for idx, (v, u) in enumerate(find_objects(field), 1):
        h, w = v.stop-v.start, u.stop-u.start
        if min(h, w) < 4 or max(h, w) > 11 or min(h, w) < .55*max(h, w):
            continue
        y, x = np.where(field[v, u] == idx)
        if len(x) >= 22 and len(x)/(h*w) >= .48:
            yield round(x.mean()+u.start+left, 2), round(y.mean()+v.start+top, 2), w, h, len(x)


def verify_marks(crop, left, top, records):
    expected = [(*xy(r), int(r["width"]), int(r["height"]), int(r["area"]))
                for r in records if r["method"] == "component"]
    if expected:
        require(expected == list(components(crop, left, top)), f"Mark inventory changed at {records[0]['mark']}")
    for row in records:
        if row["method"] == "manual":
            x, y = (round(q) for q in xy(row))
            box = x-left-10, y-top-10, x-left+11, y-top+11
            require(crop.crop(box).getextrema()[0] == 0, f"Empty patch at {row['mark']}")


def render(path, crop, left, top, rows):
    """Local derivative for inspection. Contact sheets preserve all original ink."""
    marked = crop.convert("RGB")
    draw = ImageDraw.Draw(marked)
    face = lettering(13)
    ncols = 5
    sheet = Image.new("RGB", (225*ncols, 153*((len(rows)+ncols-1)//ncols)), "white")
    labels = ImageDraw.Draw(sheet)
    for j, row in enumerate(rows):
        cx, cy = xy(row)
        x, y = round(cx)-left, round(cy)-top
        name = row["mark"]
        shown = row.get("reviewed", row.get("reading", ""))
        color = (OTHER if not shown else UNCERTAIN if ("?" in shown or name in ("B065", "B075", "T009", "T011"))
                 else ACCEPT)
        draw.ellipse((x-8, y-8, x+8, y+8), outline=color, width=2)
        draw.text((x-8, y-6), name, font=face, fill=color, anchor="rb")
        ix, iy = (j % ncols)*225, (j // ncols)*153
        frame = Image.new("L", (108, 59), "white")
        frame.paste(crop, (54-x, 29-y))
        sheet.paste(frame.resize((216, 118), Image.Resampling.NEAREST), (ix, iy))
        labels.text((ix, iy+122), f"{name}  ({cx:g},{cy:g})  {shown or 'skip'}", fill=color, font=face)
    crop.save(path/"plain.png")
    marked.save(path/"indexed.png")
    sheet.save(path/"marks.png")


def inspect_1984(path, out):
    from benchmarks.pacific_hoei_regional import HASHES, WATER
    marks, grain, _, _ = tables()
    grain.extend(density_marks())
    for n, image in pages(path, PAPER["sha256"], MY84):
        if n == 2:
            require(sha256(WATER.read_bytes()).hexdigest() == HASHES[WATER], "Check regional shore picks")
            for mark in read_csv(WATER):
                x, y = int(mark["x"]), int(mark["y"])
                require(image.crop((x-1, y-1, x+2, y+2)).getextrema()[0] < 100,
                        f"Check regional landmark at ({x},{y})")
        if n == 10 and out:
            image.crop((350, 2410, 2520, 2980)).save(out/"MY84-p26.png")
        for key, (page, left, top, right, bottom) in CROPS.items():
            if page != n:
                continue
            crop = image.crop((left, top, right, bottom))
            rows = [r for r in marks+grain if r["mark"][0] == key]
            verify_marks(crop, left, top, rows)
            if out:
                folder = out/key
                folder.mkdir(exist_ok=True, parents=True)
                render(folder, crop, left, top, rows)
            print(key, len(rows), "screened")


def check_contact(pixels, pick):
    x, width, threshold, lower, upper, centre = pick
    ink = (pixels[lower:upper+1, x-width:x+width] < 128).sum(axis=1)
    keep = np.flatnonzero(ink >= threshold)
    require(len(keep) and np.all(np.diff(keep) == 1), f"Missing or split contact near ({x},{centre})")
    actual = round(float(np.average(keep, weights=ink[keep])+lower), 2)
    require(actual == centre, f"Contact differs near ({x},{centre}). Read {actual}.")


def inspect_1985(path, out):
    control = load("readings.json")
    chart = control["p247_Fig2"]
    digest = load("papers.json")["MK85"]["sha256"]
    for n, image in pages(path, digest, MK85):
        if n == 2:
            plan = control["p246_Fig1"]
            pixels = np.asarray(image)
            for spot in ("MK2", "MK5"):
                x, y = [round(q) for q in plan[spot]]
                require(np.all(pixels[y-4:y+5, x-4:x+5] == 0), f"Map dot differs at {spot}")
            for x, y in plan["scale_bar"]:
                cols = np.arange(round(x-3.5), round(x+3.5)+1)
                require(np.all(pixels[round(y)-20:round(y)-7, cols] == 0), "Scale tick moved")
            if out:
                out.mkdir(parents=True, exist_ok=True)
                image.crop((784, 2590, 3370, 5110)).save(out/"MK-plan.png")
        if n == 3:
            pixels = np.asarray(image)
            picks = chart["scale_ticks"]+[chart[key][face] for key in ("MK4", "MK2", "MK5")
                                           for face in ("top", "base", "upper") if face in chart[key]]
            for pick in picks:
                check_contact(pixels, pick)
            if out:
                chart_crop = image.crop((300, 2800, 2510, 5220))
                chart_crop.save(out/"MK-sections.png")
                chart_crop = chart_crop.convert("RGB")
                draw = ImageDraw.Draw(chart_crop)
                for x, width, *_, y in picks:
                    draw.line((x-width-300, y-2800, x+width-301, y-2800), fill=UNCERTAIN, width=2)
                chart_crop.save(out/"MK-picks.png")
            print(len(picks), "ruler and contact strokes")
        if n == 4 and out:
            image.crop((370, 451, 3890, 5310)).save(out/"MK-samples.png")


def inspect_1988(path, out):
    image = load_reprint(path)["ho"]
    _, _, links, marks = tables()
    revised = {r["reprint"]: r for r in links if r["revised_x_px"]}
    rows = []
    for mark in marks:
        key = mark["key"]
        row = dict(mark=key, method="manual", x_px=mark["x_px"], y_px=mark["y_px"],
                   reviewed=mark["literal_cm"])
        if key in revised:
            r = revised[key]
            row.update(x_px=r["revised_x_px"], y_px=r["revised_y_px"])
        rows.append(row)
    verify_marks(image, 0, 0, rows)
    if out:
        (out/"H").mkdir(parents=True, exist_ok=True)
        render(out/"H", image, 0, 0, rows)
    print(len(revised), "reinspected centres among", len(rows), "reprint candidates")


def verify_figure3(pixels, chart):
    """Isolate ruler strokes and full-width contacts at preselected levels."""
    for group, values in (("ruler", chart["ruler_y"]), ("window", chart["y"].values())):
        x0, x1, count = chart[group]
        for y in values:
            reach = 9 if y == 408.5 else 3
            lower, upper = round(y)-reach, round(y)+reach
            ink = (pixels[lower:upper+1, x0:x1] < 180).sum(axis=1)
            rows = np.flatnonzero(ink >= count)
            require(len(rows) and np.all(np.diff(rows) == 1), f"Check Fig. 3 contact near y={y}")
            require(abs(np.average(rows+lower, weights=ink[rows])-y) < .01, f"Review Fig. 3 y={y}")


def verify_figure5(pixels, panel, rows):
    """Recover centres. DND has two touching clusters, including marks on a dashed guide."""
    x0, y0, x1, y1 = panel["plot"]
    depth = distance_transform_edt(pixels[y0:y1, x0:x1] < 128)
    peaks = (depth > 4.4) & (maximum_filter(depth, size=3) == depth)
    labels, count = label(peaks, np.ones((3, 3)))
    centres = center_of_mass(peaks, labels, range(1, count+1))
    picked = [(round(float(x+x0), 2), round(float(y+y0), 2)) for y, x in centres]
    if "no_contact_y" in panel:
        # A saddle appears as an extra peak in the K pair. G and F need visual picks.
        picked = [(x, y) for x, y in picked if not (977 < y < 979 or 1088 < y < 1106)]
        ink = (pixels[742:750, 460:531] < 180).sum(1)
        require(np.flatnonzero(ink >= 60).mean()+742 == panel["no_contact_y"], "Review N/O guide")
    require(picked == [xy(row) for row in rows if row["method"] == "peak"], "Review median dots")
    for row in rows:
        if row["method"] == "manual":
            x, y = map(round, xy(row))
            require(np.all(pixels[y-3:y+4, x-3:x+4] < 128), "Check overlapping grain marks")


def inspect_2011(path, out):
    source = load_nihon()
    specs = {int(p): ((2067, 2923), v) for p, v in source["pixels_sha256"].items()}
    marks = read_csv(NI_SOURCE/"fig5-marks.csv")
    if out:
        out.mkdir(exist_ok=True, parents=True)
    for page, image in pages(path, source["sha256"], specs):
        if page == 5:
            for chart in source["fig3"].values():
                verify_figure3(np.asarray(image), chart)
        if page == 13:
            for key, panel in source["fig5"].items():
                verify_figure5(np.asarray(image), panel, [r for r in marks if r["loc_id"] == key])
        if out:
            if page == 14:
                for key, t in source["table2"].items():
                    image.crop(t["crop"]).save(out/f"NI-Table2-{key}.png")
            else:
                image.save(out/f"NI-{page+218}.png")
    print(len(marks), "grain marks. Figures 3 and 5 checked")


def horizontal(pixels, x0, x1, y, *, minimum=.8):
    """Check a measured stroke against the dark row nearest its recorded midpoint."""
    start = round(y)-3
    rows = np.flatnonzero((pixels[start:start+7, x0:x1] < 128).mean(axis=1) >= minimum)
    require(len(rows) and abs(rows.mean()+start-y) <= .55, f"Check line at ({x0}, {y})")


def inspect_gsj(path, out, year):
    literature = json.loads((FOLDER/"upstream.json").read_text())["literature"]
    digest = literature[f"Yamamoto et al. ({year})"]["sha256"]
    plots = {int(r["pdf_page"]): r for r in load_gsj()[1] if r["year"] == str(year)}
    specs = {p: ((int(r["width"]), int(r["height"])), r["raster_sha256"]) for p, r in plots.items()}
    for page, scan in pages(path, digest, specs):
        plate = plots[page]
        pixels = np.asarray(scan)
        x0, x1 = int(plate["scale_x0"]), int(plate["scale_x1"])
        ticks = [float(plate[k+"_tick_y"]) for k in ["upper", "lower"]]
        for y in ticks:
            horizontal(pixels, x0, x1, y)
        lines = [float(plate[k]) for k in ("top_y", "white_top_y", "white_base_y")]
        for y in lines:
            horizontal(pixels, 108, 197 if (year, page) == (2011, 4) else 270, y, minimum=.9)
        print(year, plate["page"], plate["site_id"], "upper boundary, white bed and scale checked")
        if out:
            out.mkdir(parents=True, exist_ok=True)
            image = scan.crop((0, 0, 1570, int(max(ticks))+60)).convert("RGB")
            draw = ImageDraw.Draw(image)
            for y in ticks:
                draw.line((x0-4, y, x1+24, y), fill=UNCERTAIN, width=2)
            for y in lines:
                draw.line((128, y, 206, y), fill=ACCEPT, width=2)
            image.save(out/f"YA-{year}-{page}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--my84", type=Path, help="Miyaji (1984) article PDF")
    parser.add_argument("--mk85", type=Path, help="Miyaji et al. (1985) forest article PDF")
    parser.add_argument("--my88", type=Path, help="Miyaji (1988) article PDF")
    parser.add_argument("--ni11", type=Path, help="Miyaji et al. (2011) Nihon University article PDF")
    parser.add_argument("--ya11", type=Path, help="Yamamoto et al. (2011) GSJ article PDF")
    parser.add_argument("--ya20", type=Path, help="Yamamoto et al. (2020) GSJ article PDF")
    parser.add_argument("--out", type=Path, help="Optional local inspection directory outside the release.")
    args = parser.parse_args()
    if not any((args.my84, args.mk85, args.my88, args.ni11, args.ya11, args.ya20)):
        parser.error("Specify one or more local article PDFs.")
    for source, check in ((args.my84, inspect_1984), (args.mk85, inspect_1985),
                          (args.my88, inspect_1988), (args.ni11, inspect_2011)):
        if source:
            check(source.resolve(), args.out)
    for source, year in ((args.ya11, 2011), (args.ya20, 2020)):
        if source:
            inspect_gsj(source.resolve(), args.out, year)


if __name__ == "__main__":
    main()
