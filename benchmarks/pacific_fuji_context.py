"""Independent older Fuji sections and distal occurrence checks."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from benchmarks.european_airfall import accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import HISTORY, TO_WGS84, lake_boundary

PANELS = HISTORY/"context-map.json"
REFERENCES = HISTORY/"context-references.json"
LOCATIONS = HISTORY/"context-sections.json"
HOLDS = HISTORY/"context-sites.csv"
TERRAIN = HISTORY/"koyama-terrain.json"
VENT = (138.730920105, 35.362832811)
RULE_98 = (2327, 2472, 2616)
RULE_CM = 200
STROKE_98 = 2
# In Fig. 3 the wavy bottom of 77 is the end of the drawing, with its nearest
# edge at y 2439. A narrow band immediately above Yu-2 at 58 may belong to it.
SECTIONS = {
    "KO98-77": (1196, 2029, 2439, 2456),
    "KO98-58": (1494, 1813, 1995, 1797),
    "KO98-67": (603, 646, 675, None),
    "KO98-67-S18": (603, 725, 746, None),
}
KO98 = "Koyama (1998), doi:10.18940/kazan.43.5_349, pp. 352–354 Figs. 2 and 3"


def source(path):
    return json.loads(path.read_bytes())


def project(panel, mark, *, tilt=False, shift=(0, 0)):
    x, y = np.subtract(mark, panel["summit"])
    a, b = panel["bar"]
    heading = math.degrees(math.atan2(x, -y)) - (panel["west_north_deg"] if tilt else 0)
    distance = math.hypot(x, y)*panel["scale_m"]/(b-a)
    key = GEOD.fwd(*VENT, heading, distance)[:2]
    if shift == (0, 0):
        return key
    # Translation in east and south using the measured map pixel residuals.
    east, south = shift
    return GEOD.fwd(*key, math.degrees(math.atan2(east, -south)), math.hypot(east, south))[:2]


def location(panel, mark, **kwargs):
    x, y = project(panel, mark, **kwargs)
    return f"{x:.5f}", f"{y:.5f}"


def map_checks():
    lake = lake_boundary()
    rows = []
    for code, panel in source(PANELS)["panels"].items():
        for i, mark in enumerate(panel["lake"], 1):
            row = dict(source=code, shore_mark=i, x_px=mark[0], y_px=mark[1])
            for tilt, prefix in [(False, ""), (True, "tilted_")]:
                x, y = project(panel, mark, tilt=tilt)
                distance = GEOD.inv(np.full_like(lake[0], x), np.full_like(lake[1], y), *lake)[2]
                row[prefix+"longitude"] = round(x, 7)
                row[prefix+"latitude"] = round(y, 7)
                row[prefix+"distance_to_shore_m"] = round(float(np.min(distance)), 1)
            rows.append(row)
    return rows


def context_position(entry):
    code, key = entry["source"], entry["location"]
    if not key:
        return "", ""
    if code in {"UE87", "IZ77"}:
        panel = source(PANELS)["panels"][code]
        return location(panel, panel["points"][key])
    if code == "TA16":
        pair = source(LOCATIONS)["TA16"][key]
        return tuple(f"{v:.4f}" for v in pair)
    if code != "JA96":
        raise ValueError(f"Unknown station map {code}")
    doc = source(REFERENCES)
    if key == "KT27":
        return "", ""
    if key == "NZ":
        g = doc["GSI"]["nazukari"]
        u, v = [(n+f/256)/2**15 for n, f in zip(g["origin_tile"], g["map_pixel"], strict=True)]
        x, y = 360*u-180, math.degrees(math.atan(math.sinh(math.pi*(1-2*v))))
    else:
        if key == "KT40":
            raise ValueError("KT-40 printed coordinates conflict with the district")
        raw = doc["inventory_lon_lat_dms"][key]
        x, y = TO_WGS84.transform(*(d+m/60+s/3600 for d, m, s in raw))
    return f"{x:.5f}", f"{y:.5f}"


def apply_context(rows, unit, extra):
    records = []
    for entry in read_csv(HOLDS):
        if entry["unit"] != unit:
            continue
        key = entry["id"]
        xy = context_position(entry)
        r = dict.fromkeys(rows[0], "")
        r.update(record(key, entry["site"], *xy, entry["bed_cm"], "Published comparison",
                        entry["reference"]))
        r.update(site_id=key, history_group=entry["review"])
        hold(r, entry["reading"], entry["decision"], entry["accepted_id"])
        rows.append(r)
        records.append(dict(**entry, longitude=xy[0], latitude=xy[1]))
    extra["comparison-sites.csv"] = records


def dem_cell(lon, lat):
    n = 2**22
    x = int(n*(lon+180)/360)
    y = int(n*(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2)
    return x//256, y//256, y % 256, x % 256


def terrain(folder):
    """Additional, non-thickness evidence. Do not move stations to fit a field value."""
    info = source(REFERENCES)["GSI"]["dem"]
    data = {}
    for name, signature in info["tiles"].items():
        path = folder/f"dem-14-{name.replace('/', '-')}.txt"
        if sha256(path.read_bytes()).hexdigest() != signature["sha256"]:
            raise ValueError(f"Different elevation tile: {name}")
        data[tuple(map(int, name.split("/")))] = np.loadtxt(path, delimiter=",")
    for key, point in info["checks"].items():
        a, b, r, c = point["tile_and_rc"]
        if dem_cell(*point["approx_lonlat"]) != (a, b, r, c) or data[a, b][r, c] != point["gsi_m"]:
            raise ValueError(f"Recheck spot height: {key}")

    panel = source(PANELS)["panels"]["KO98"]
    # Elevation controls are distinct from the three exposed target sections.
    controls = [64, 42, 36, 28, 17, 12, 11]

    def errors(dx, dy, stations):
        residuals = []
        for n in stations:
            a, b, r, c = dem_cell(*project(panel, panel["points"][str(n)]))
            q, u = divmod(c+dx, 256)
            s, v = divmod(r+dy, 256)
            residuals.append(float(data[a+q, b+s][v, u])-info["checks"][f"KO98-{n}"]["level_m"])
        return np.array(residuals)

    def cost(i, j):
        return float(np.mean(np.hypot(errors(i, j, controls), 15)))

    # Locally one raster cell is about 7.79 m. Do not search beyond 200 m.
    step = 2*math.pi*6378137*math.cos(math.radians(35.38))/2**22
    score, dx, dy = min((cost(i, j), i, j) for i in range(-25, 26) for j in range(-25, 26)
                        if math.hypot(i, j)*step <= 200)
    tests = {}
    for n in [*controls, 58, 67, 77]:
        tests[str(n)] = dict(fit_control=n in controls, initial_m=round(float(errors(0, 0, [n])[0]), 2),
                             shifted_m=round(float(errors(dx, dy, [n])[0]), 2))
    # Check distance to the *nearest* DEM cell compatible with the reported
    # elevation at Loc. 58. Elevation alone cannot establish an exact point.
    a, b, u, v = info["checks"]["KO98-58"]["tile_and_rc"]
    i, j, w, h = info["checks"]["FJ702-147"]["tile_and_rc"]
    if (a, b) != (i, j):
        raise ValueError("Check tile coverage")
    rr, cc = np.indices(data[a, b].shape)
    search = np.hypot(rr-u, cc-v)*step <= 250
    apart = np.hypot(rr-w, cc-h)*step
    comparisons = []
    for tol in (10, 20, 40):
        mask = search & (abs(data[a, b]-1320) <= tol)
        comparisons.append(dict(tolerance_m=tol, cells=int(mask.sum()),
                                min_distance_to_147_m=round(float(apart[mask].min()), 1),
                                median_distance_to_147_m=round(float(np.median(apart[mask])), 1)))
    return dict(map_sha256=sha256(PANELS.read_bytes()).hexdigest(),
                evidence_sha256=sha256(REFERENCES.read_bytes()).hexdigest(),
                grid_m=round(step, 5), offset_grid=[dx, dy], east_south_m=[round(x*step, 2) for x in (dx, dy)],
                loss_m=round(score, 3), residuals=tests, which_58=comparisons)


def chart_readings():
    """Read visible bed extent at the shortest end and propagate line widths."""
    a, c, b = RULE_98
    span = b-a
    if abs(2*c-a-b) > 2:
        raise ValueError("Check Koyama metre ticks")
    values = []
    e = 2*STROKE_98
    for key, (x, top, base, alternate) in SECTIONS.items():
        pixels = base-top
        low = RULE_CM*(pixels-e)/(span+e)
        high = RULE_CM*(pixels+e)/(span-e)
        measure = dict(key=key, x_px=x, top_px=top, base_px=base, alternate_px=alternate or "",
                       ticks_px=" / ".join(str(t) for t in RULE_98), span_cm=RULE_CM, ink_px=STROKE_98,
                       exposed_cm=RULE_CM*pixels/span, low_cm=low, high_cm=high,
                       derived_limit_cm=5*math.floor(low/5) if key == "KO98-77" else "", text_cm="")
        if key == "KO98-58":
            if not RULE_CM*pixels/span <= 130 <= RULE_CM*(base-alternate)/span:
                raise ValueError("Recheck the thin upper band at 58")
            measure.update(text_cm=130)
        elif key == "KO98-67":
            if not low <= 20 <= high:
                raise ValueError("Check chart and prose at 67")
            measure.update(text_cm=20)
        values.append(measure)
    return values


def apply_koyama(rows, unit, extra):
    if unit == "Syk":
        return
    panel = source(PANELS)["panels"]["KO98"]
    results = source(TERRAIN)
    if (results["map_sha256"], results["evidence_sha256"]) != (
            sha256(PANELS.read_bytes()).hexdigest(), sha256(REFERENCES.read_bytes()).hexdigest()):
        raise ValueError("Changed independent map data")
    shift = tuple(results["east_south_m"])
    charts = {r["key"]: r for r in chart_readings()}
    extra["koyama-sections.csv"] = [q for k, q in charts.items() if k.endswith("-S18") == (unit == "Msd")]
    name = "Yu-2" if unit == "Kng" else "S-18"
    for n, site in [(58, "Connecting road"), (77, "West of connecting road"), (67, "Umagaeshi")]:
        if n != 67 and unit != "Kng":
            continue
        key = f"KO98-{n}"
        chart = charts[key if unit == "Kng" else key+"-S18"]
        mark = panel["points"][str(n)]
        xy = location(panel, mark)
        alt = location(panel, mark, shift=shift)
        raw = str(chart["text_cm"])
        if n == 77:
            raw = f"{chart['exposed_cm']:.2f} exposed"
        elif unit == "Msd":
            raw = f"{math.floor(chart['low_cm'])}–{math.ceil(chart['high_cm'])}"
        r = dict.fromkeys(rows[0], "")
        r.update(record(key, f"{site} ({n})", *xy, raw, "Historical flank section", f"{KO98}, Loc. {n} {name}"))
        r.update(site_id=key, historical_station=n, history_group="Koyama", alternate_longitude=alt[0],
                 alternate_latitude=alt[1])
        rows.append(r)
        if n == 58:
            accept(r, "measurement", chart["text_cm"],
                   "The published 130 cm agrees with the graph. The 1320 m road exposure is separated by a drainage "
                   "from the 1379 m site at Loc. 147. Test each in isolation. The Yu-2 assignment is conditional. "
                   "The fifth-station reappraisal by Kobayashi et al. (2007) does not explicitly identify this lower road section.")
        elif n == 77:
            accept(r, "lower_limit", chart["derived_limit_cm"],
                   "Yu-2 extends to the end of the scaled drawing. The basal contact is unexposed. "
                   "The shortest extent is 410 px over 289 px per 2 m. Allow 2 px at each endpoint of bed and scale, "
                   "then round the 277.13 cm minimum down to 275 cm. Derived chart limit, conditional on scale and correlation.")
        else:
            hold(r, "attribution_uncertain",
                 "Distinct scoria on the north flank. Correlation to the dated eastern sequence is untested. "
                 "S-19 lies between Yu-2 and S-18. Test the published identification.")


def paper(path, code):
    panel = source(PANELS)["panels"][code]
    if sha256(path.read_bytes()).hexdigest() != panel["pdf_sha256"]:
        raise ValueError(f"Use recorded paper edition for {code}")
    first = panel["start"]
    with TemporaryDirectory() as d:
        subprocess.run(["pdfimages", "-png", "-f", str(first), "-l", str(first+2), str(path), str(Path(d)/"page")], check=True)
        for j in range(3):
            entry = panel["rasters"][str(first+j)]
            im = Image.open(Path(d)/f"page-{j:03d}.png").convert("L")
            if im.size != (entry["width"], entry["height"]) or sha256(im.tobytes()).hexdigest() != entry["luminance_sha256"]:
                raise ValueError(f"Different native raster on PDF p. {first+j}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="append", nargs=2, default=[], metavar=("KEY", "PDF"))
    parser.add_argument("--dem", type=Path, help="Directory of dem-14-X-Y.txt files")
    parser.add_argument("--write-terrain", action="store_true")
    args = parser.parse_args()
    for code, path in args.paper:
        paper(Path(path), code)
    if args.write_terrain and not args.dem:
        parser.error("Specify --dem with --write-terrain")
    if args.dem:
        result = json_bytes(terrain(args.dem))
        if args.write_terrain:
            TERRAIN.write_bytes(result)
        elif TERRAIN.read_bytes() != result:
            raise ValueError("Different elevation control results")
    print(len(chart_readings()), "chart readings and", len(map_checks()), "map controls checked")


if __name__ == "__main__":
    main()
