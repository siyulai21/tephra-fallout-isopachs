"""Independent attribution check. Reconcile the lithic statistics with T1 correlations.

The inputs are numerical facts transcribed from Nicholson (2003), p. 18
and Figs. 16–17, pp. 35–36. No lithic diameter supplies a bed measurement.
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from pathlib import Path
from statistics import stdev

import numpy as np
from PIL import Image, ImageDraw

from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.aniakchak_1931_figure import FIGURES, page
from benchmarks.european_airfall import ROOT, read_csv

# Table 2, p.18. Long dimensions only (mm). Asterisk denotes a shaded pair.
LONG = """7 I 29 30 26 22 21 25.6
7 C 26 22 19 20 19 21.2
7 A 29 24 21 22 19 23.0
9 G 22 23 19 16 16 19.2
9 E 17 17 16 14 17 16.2
9 C 20 15 15 15 13 15.6
14 A 51 54 36 33 36 42.0
15 A 113* 82 61 65 49 64.3
16 U-I 47 39 37 29 29 36.2
16 S-I 37 38 28 32 28 32.6
16 O 46 39 36 31 28 36.0
16 M-I 75 91 74 80 83 80.6
16 K 82 63 87 76 86 78.8
30 D-I 41 42 41 34 34 38.4
41 A 20 13 16 13 10 14.4
42 A-II 17 16 16 15 15 15.8
42 A-I 23 21 24 22 19 21.8
43 A-II 16 17 15 16 16 16.0
43 A-I 27 22 22 21 19 22.2
44 A-II 14 9 10 11 9 10.6
44 A-I 11 11 11 12 10 11.0
45 A-II 23 21 19 16 17 19.2
45 A-I 25 23 25 23 21 23.4
56 A-I 24 21 22 21 21 21.8
57 A 18 19 24 17 17 19.0
58 A 17 18 16 18 18 17.4
60 A 23 21 21 21 19 21.0
63 A-II 25 21 20 16 17 19.8
63 A-I 19 20 19 18 14 18.0
64 A-II 26 21 16 18 18 19.8
64 A-I 20 15 12 13 14 14.8
AC-01 BB 50 48 47 45 50 48.0
AC-01 U-II 30 28 26 25 30 27.8
AC-01 U-I 25 28 22 23 24 24.4
AC-01 Q-I 41 30 25 35 31 32.4
AC-01 A-II 80* 55 45 35 40 43.8
AC-01 A-I 43 50 41 37 38 41.8
41-BB A 60 55 35 35 45 46.0"""
# Dot centres and labels in native pixels. The top and base panels are
# registered independently. Paired x,y columns address p. 35, then p. 36.
PICKS = """7 3210 3045 - 3217 3047 23
9 3315 2995 15.6 3326 2995 -
14 2880 3618 42 2894 3619 -
15 2819 3594 64.3 2833 3595 -
41 3495 2392 - 3505 2390 14.4
42 3345 2424 21.8 3354 2425 15.8
43 3125 2463 22.2 3138 2461 16
44 3114 2030 11 3129 2030 10.6
45 2354 2960 23.4 2364 2958 19.2
56 2946 3273 21.8 2960 3274 -
57 3129 3278 - 3141 3279 19
58 3203 3308 17.4 3214 3308 -
60 3195 3192 21 3204 3193 -
63 1628 2351 18 1639 2350 19.8
64 2146 2279 14.8 2157 2279 19.8
AC-01 1712 3305 41.8 1724 3304 43.8"""
# First four control longitude at 158°15′ W and 158°10′ W. Last four
# control latitude at 56°57.5′ N and 56°55′ N. Top/bottom or left/right pairs.
TICKS = {
    "16": [(1717, 1103.5), (1720.5, 4159.5), (3059.5, 1099.5), (3070.5, 4157),
           (698.5, 2194.5), (3933.5, 2183.5), (698.5, 3434.5), (3941, 3425.5)],
    "17": [(1728.5, 1101.5), (1733, 4159.5), (3076.5, 1099.5), (3083, 4157.5),
           (711.5, 2194.5), (3945.5, 2183.5), (711, 3434.5), (3950, 3426.5)],
}
ANGLES = [-158.25]*2 + [-158-10/60]*2 + [56+57.5/60]*2 + [56+55/60]*2


def averages():
    for n, line in enumerate(LONG.splitlines(), 1):
        site, bed, *dimensions, printed = line.split()
        total = [int(x.rstrip("*")) for x in dimensions]
        selected = [int(x) for x in dimensions if not x.endswith("*")]
        avg = Decimal(sum(selected))/len(selected)
        if len(total) != 5 or avg.quantize(Decimal(".1"), rounding=ROUND_HALF_UP) != Decimal(printed):
            raise ValueError(f"Recheck maximum length at Table 2 row {n}")
        issue = {("AC-01", "Q-I"): "Third pair 25 max and 26 min",
                 ("41-BB", "A"): "Fourth pair 35 max and 40 min"}.get((site, bed), "")
        yield dict(table2_row=n, site=site, layer=bed, maximum_lengths_mm=" ".join(dimensions),
                   all_five_mean_mm=f"{sum(total)/5:.1f}", unshaded_n=len(selected), unshaded_mean_mm=str(avg),
                   unshaded_sample_sd_mm=f"{stdev(selected):.2f}", printed_mm=printed, issue=issue)


def register(panel):
    controls = np.column_stack((TICKS[panel],np.ones(8)))
    terms = [np.linalg.lstsq(controls[s:s+4], ANGLES[s:s+4], rcond=None)[0] for s in (0,4)]
    checks = []
    for i, (xy, angle) in enumerate(zip(controls, ANGLES, strict=True)):
        axis = i//4
        ll = np.dot(terms, xy)
        cmp = ll.copy()
        cmp[axis] = angle
        checks.append(dict(figure=panel, x=xy[0], y=xy[1], axis=["lon","lat"][axis],
                           tick_deg=f"{angle:.9f}", fitted_deg=f"{ll[axis]:.9f}",
                           axis_residual_m=f"{geo.distance(ll,cmp):.2f}"))
    return np.array(terms), checks


def crosswalk():
    lithics = list(averages())
    sections = {r["site"]: r for r in read_csv(geo.AUDIT/"T1.csv")}
    stations = {r["site"]: (float(r["adopted_lon"]), float(r["adopted_lat"]))
                for r in read_csv(geo.AUDIT/"positions.csv")}
    matched, controls = [], []
    for figure, column in (("16", 1), ("17", 4)):
        transform, checks = register(figure)
        controls.extend(checks)
        for line in PICKS.splitlines():
            parts = line.split()
            site = parts[0]
            x,y,value = parts[column:column+3]
            q = transform @ [int(x),int(y),1.]
            d = geo.distance(q,stations[site])
            nearest = min(stations, key=lambda k: geo.distance(q,stations[k]))
            row = {}
            if value != "-":
                row, = [r for r in lithics if r["site"] == site and Decimal(r["printed_mm"]) == Decimal(value)]
                row["figure"] = figure
            t1 = sections[site]
            eligible = bool(t1["fitted_kind"])
            if not eligible and site != "15":
                raise ValueError("Check discordant lithic attribution")
            matched.append(dict(figure=figure, site=site, x=x, y=y, label_mm="" if value == "-" else value,
                                table2_row=row.get("table2_row",""), layer=row.get("layer",""),
                                offset_m=f"{d:.1f}", nearest_register=nearest,
                                t1_components_cm=t1["components"], fig10_cm=t1["map_statistic_cm"],
                                attribution="agreement" if eligible else "T2 in Appendix A"))
    for row in lithics:
        row.setdefault("figure","")
    return {"lithics.csv": geo.table(lithics), "lithic-map.csv": geo.table(matched),
            "lithic-ticks.csv": geo.table(controls)}


def local_review(native, output):
    """Compare the original lithic symbols and candidate identities locally."""
    if output.resolve().is_relative_to((ROOT/"data").resolve()):
        raise ValueError("Retain the original pixels only locally")
    output.mkdir(parents=True,exist_ok=True)
    for figure,column in (("16",1), ("17",4)):
        p = page(figure)
        source = native/f"native-{p['pdf_page']}.jpg"
        if sha256(source.read_bytes()).hexdigest() != p["image_sha256"]:
            raise ValueError("Check original page stream")
        with Image.open(source) as raster:
            im = raster.convert("L")
        panel = Image.new("RGB",(1408,920),"white")
        draw = ImageDraw.Draw(panel)
        for i,row in enumerate(PICKS.splitlines()):
            info = row.split()
            x,y = map(int,info[column:column+2])
            dx,dy = 352*(i%4),230*(i//4)
            draw.text((dx+2,dy+1),f"Site {info[0]}    ({x}, {y})",fill="black")
            panel.paste(im.crop((x-174,y-102,x+174,y+102)),(dx,dy+19))
            draw.ellipse((dx+158,dy+105,dx+190,dy+137),outline="#c52267",width=2)
        panel.save(output/f"lithics-{figure}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--native-dir",type=Path)
    parser.add_argument("--overlay-dir",type=Path)
    args = parser.parse_args()
    if (args.native_dir is None) != (args.overlay_dir is None):
        parser.error("Supply both local paths together")
    for name,body in crosswalk().items():
        path = FIGURES/name
        if args.verify:
            if path.read_bytes() != body:
                raise ValueError(f"Changed lithic reading in {name}")
        else:
            FIGURES.mkdir(parents=True,exist_ok=True)
            path.write_bytes(body)
    if args.native_dir is not None:
        local_review(args.native_dir,args.overlay_dir)


if __name__ == "__main__":
    main()
