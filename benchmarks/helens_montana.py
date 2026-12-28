"""Check whether a Butte-area row belongs on the mapped Missoula traverse."""
import argparse
import csv
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw

from benchmarks import helens_wood as wood
from benchmarks import helens_reinspection as h
from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.helens_loading import AUDIT, SOURCE


def fit_order(pixels, stations, origin, omitted, plate):
    valid = [site for site in stations if site["id"] not in omitted]
    positions = [h.position(site) for site in valid]
    km = np.array([wood.xy(origin, point) for point in positions])
    if len(valid) != len(pixels):
        raise ValueError("One distinct station per mark is required")
    scale, shift = wood.transform(pixels, km, np.arange(len(valid)))
    residuals = [h.distance(wood.lonlat(origin, xy), point) / 1000
                 for xy, point in zip(scale*pixels + shift, positions, strict=True)]
    bar = float(plate["bar_km"]) / math.hypot(
        int(plate["end_x"]) - int(plate["start_x"]), int(plate["end_y"]) - int(plate["start_y"]))
    return dict(figure=plate["figure"], symbols=len(pixels), omitted=" ".join(omitted),
                km_per_pixel=f"{abs(scale):.6f}", bar_km_per_pixel=f"{bar:.6f}",
                rms_km=f"{np.sqrt(np.mean(np.square(residuals))):.4f}",
                maximum_km=f"{max(residuals):.4f}", largest_error=valid[np.argmax(residuals)]["id"])


def station_links(stations, origin, maps):
    """Predict each numbered mark without its own fix, then drop a second control."""
    positions = [h.position(station) for station in stations]
    km = np.array([wood.xy(origin, point) for point in positions])
    indices = np.arange(len(stations))
    results = []
    for i, (site, position) in enumerate(zip(stations, positions, strict=True)):
        half_gap = min(h.distance(position, p) for j, p in enumerate(positions) if j != i) / 2000
        record = dict(section=site["id"], source_line=site["source_line"], north_order=i+1,
                      mm=site["source_mm"], half_gap_km=f"{half_gap:.4f}")
        passes = 0
        worst = 0.
        for j in indices:
            # j == i is the basic leave-one-out check, otherwise leave two out.
            keep = indices[(indices != i) & (indices != j)]
            errors = []
            for figure in ("1", "2", "336"):
                pixels = maps[figure]
                scale, shift = wood.transform(pixels, km, keep)
                predicted = wood.lonlat(origin, scale * pixels[i] + shift)
                error = h.distance(position, predicted) / 1000
                if j == i:
                    record[f"km_{figure}"] = f"{error:.4f}"
                errors.append(error)
            passes += int(max(errors) < half_gap)
            worst = max(worst, *errors)
        record.update(worst_km=f"{worst:.4f}", passes=passes)
        results.append(record)
    return results


def build():
    with (SOURCE / "gnis-montana.txt").open(encoding="utf-8") as stream:
        towns = {r["feature_name"]: (float(r["prim_long_dec"]), float(r["prim_lat_dec"]))
                 for r in csv.DictReader(stream, delimiter="|")}
    stations = [row for row in h.original.survey()[1] if row["source_class"] == "TB"]
    unknown, = [s for s in stations if s["site"] == "TBUNKNOWN"]
    anchor, = [s for s in stations if s["site"] == "TB1"]
    numbered = sorted((s for s in stations if s != unknown), key=lambda r: -h.position(r)[1])
    if len(numbered) != 32 or h.position(unknown)[1] <= h.position(numbered[-1])[1]:
        raise ValueError("Revisit station order in the Montana survey")
    point = h.position(unknown)
    gap, nearest = min((h.distance(point, h.position(s)), s["id"]) for s in numbered)
    plates = read_csv(wood.SOURCE / "plates.csv")
    marks = read_csv(SOURCE / "montana-marks.csv")
    paths = [SOURCE / "gnis-montana.txt", SOURCE / "montana-marks.csv",
             wood.SOURCE / "plates.csv", h.original.FOLDER / h.original.FIELD]
    tests = []
    maps = {}
    for plate in plates:
        figure = plate["figure"]
        path = (wood.SOURCE / plate["file"]).resolve()
        if wood.digest(path) != plate["image_sha256"]:
            raise ValueError("Unrecognized source plate")
        paths.append(path)
        selected = [r for r in marks if r["figure"] == figure]
        if [r["north_to_south"] for r in selected] != [str(i+1) for i in range(len(selected))]:
            raise ValueError("Montana mark sequence differs")
        pixels = np.array([wood.mark(r) for r in selected])
        if not np.all(np.diff(pixels.imag) < 0):
            raise ValueError("Check the north to south order")
        order = sorted(stations, key=lambda r: -h.position(r)[1])
        if len(pixels) == 32:
            maps[figure] = pixels
            # Try every single omitted record, even if Butte would be included.
            options = [(s["id"],) for s in order]
        elif figure == "338" and len(pixels) == 31:
            # Try every pair of omitted records.
            options = [(s["id"], t["id"]) for j, s in enumerate(order) for t in order[j+1:]]
        else:
            raise ValueError("Revisit the number of marks")
        results = [fit_order(pixels, order, towns["Missoula"], option, plate) for option in options]
        tests.extend(sorted(results, key=lambda r: float(r["rms_km"])))
    receipt = dict(butte_to_TBUNKNOWN_m=round(h.distance(towns["Butte"], point), 1),
                   missoula_to_TB1_m=round(h.distance(towns["Missoula"], h.position(anchor)), 1),
                   closest_numbered=nearest, distance_from_TBUNKNOWN_m=round(gap, 1),
                   source_sha256={str(p.relative_to(h.ROOT)): wood.digest(p) for p in paths})
    return {"montana-order.csv": h.table(tests), "montana.json": json_bytes(receipt),
            "station-links.csv": h.table(station_links(numbered, towns["Missoula"], maps))}


def locator():
    """Mark the observed order without assigning any transect identifier."""
    from benchmarks.helens_reinspection_figures import (
        ACCEPT, DOT, LINE, NAVY, PAPER, WHITE, label, page_header, triangle,
    )

    out = Image.new("RGB", (2160, 2030), PAPER)
    draw = ImageDraw.Draw(out)
    page_header(draw, out.width, "Missoula traverse   ·   Four USGS plates",
                "Numbers follow the marks from north to south on each plate. The symbols carry no printed station codes.",
                "Mount St. Helens    /    May 18, 1980")
    crop = {"1": (3550, 215, 1), "2": (3590, 265, 1),
            "336": (1910, 650, 2), "338": (1940, 2000, 2)}
    marks = read_csv(SOURCE / "montana-marks.csv")
    for j, p in enumerate(read_csv(wood.SOURCE / "plates.csv")):
        fig = p["figure"]
        picked = [r for r in marks if r["figure"] == fig]
        x0, y0, scale = crop[fig]
        a, b = 24 + 534*j, 197
        ink = DOT if p["quantity"] == "thickness" else ACCEPT
        label(draw, a, 145, f'Fig. {fig}    {p["quantity"].capitalize()}    ·    {len(picked)} marks', 25, ink, True)
        with Image.open(wood.SOURCE / p["file"]) as page:
            view = page.crop((x0, y0, x0 + 510//scale, y0 + 1580//scale))
            out.paste(view.resize((510, 1580), Image.Resampling.NEAREST), (a, b))
            if fig in {"336", "338"}:
                cx, cy = {"336": (2339, 1328), "338": (2351, 2694)}[fig]
                town = page.crop((cx-45, cy-55, cx+165, cy+35))
                out.paste(town.resize((420, 180), Image.Resampling.NEAREST), (a, 1794))
        draw.rectangle((a, b, a+510, b+1580), outline=LINE)
        for i, r in enumerate(picked):
            side = -1 if i % 2 == 0 else 1
            x = a + (int(r["x_px"]) - x0)*scale
            y = b + (int(r["y_px"]) - y0)*scale
            tip, center = x+19*side, x+68*side
            if not a+20 <= center <= a+490 or not b+15 <= y <= b+1565:
                raise ValueError("Outside the locator panel")
            for color, width in [(WHITE, 6), (ink, 3)]:
                draw.line((tip+10*side, y, center, y), fill=color, width=width)
            triangle(draw, tip, y, "R" if side < 0 else "L", ink)
            draw.rounded_rectangle((center-19, y-14, center+19, y+14), 5, fill=ink, outline=WHITE)
            label(draw, center, y-1, r["north_to_south"], 17, WHITE, True, "mm")
    label(draw, 25, 1815, "Early plates     USGS OFR 80-1078   ·   original pixels", 24, NAVY, True)
    label(draw, 25, 1870, "Later plates    USGS PP 1250   ·   twofold enlargement", 24, NAVY, True)
    label(draw, 25, 1925, "Butte town squares in the later plates appear at right.", 24, NAVY, True)
    label(draw, 25, 1990, "These maps draw on the same survey. The southern marks require separate identification checks.", 21, NAVY)
    stream = BytesIO()
    out.save(stream, format="PNG")
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    products = build()
    if args.figures:
        products["montana.png"] = locator()
    for name, payload in products.items():
        path = AUDIT / name
        if args.verify:
            if path.read_bytes() != payload:
                raise ValueError(f"Montana registration differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)


if __name__ == "__main__":
    main()
