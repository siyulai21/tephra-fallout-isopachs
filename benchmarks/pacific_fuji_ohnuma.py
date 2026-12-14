"""Reconstruct Miyaji and Suzuki (1986) field beds and the ungridded Fig. 1 map.

Offline replay uses the preserved topographic registration. Optionally check the
original local paper scans and recompute the registration from GSI DEM tiles.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from benchmarks.european_airfall import accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import HISTORY

SOURCE = "Miyaji and Suzuki (1986), doi:10.4116/jaqua.25.225"
CONTROL = HISTORY/"ohnuma.json"
RESULT = HISTORY/"ohnuma-registration.json"
RAW = HISTORY/"ohnuma-logs.csv"
PIXELS = 256*2**14
XS = range(14513, 14519)
YS = range(6470, 6477)
O = np.array([XS.start, YS.start])*256 + .5
CHECKS = {
    951: "Separate southern depression SE of the Gotenba interchange. Discrete scoria within silt. Focusing or loss in the lake cannot be quantified.",
    361: "The table combines profiles. Both subbeds and the lower bed match 361 only. Peat and continuous thin units favour primary preservation here (§3).",
    953: "A separate, poorly preserved section about 200 m from 361 (§3). The basal Yu-2 lies directly above gravel.",
    923: "Separate northern basin. The pair is continuous across the panel (§2, Fig. 2). Exclude the thin intervening band. No local redeposition demonstrated. Focusing or loss remains possible.",
    927: "A distinct exposure above Gomf near the eastern edge of the central depression. Clear contacts within weathered tephra.",
}


def source():
    return json.loads(CONTROL.read_bytes())


def point(lon, lat):
    x = (lon+180)/360
    y = (1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2
    return np.array([x, y])*PIXELS-O


def location(x, y):
    u, v = (np.array([x, y])+O)/PIXELS
    return 360*u-180, math.degrees(math.atan(math.sinh(math.pi*(1-2*v))))


def offset(panel, points):
    """North up and constant ground scale at 35.29° N. Solve only for translation."""
    a, b = panel["bar"]
    step = math.cos(math.radians(35.29))*2*math.pi*6378137/PIXELS
    origin = panel["stations"][str(panel["anchor"])]
    return (np.asarray(points)-origin)*(panel["scale_m"]/(b-a)/step)


def tile(folder, x, y, expected):
    p = folder/f"dem-14-{x}-{y}.txt"
    if sha256(p.read_bytes()).hexdigest() != expected[f"{x}/{y}"]:
        raise ValueError(f"GSI DEM tile differs at {p}")
    z = np.loadtxt(p, delimiter=",")
    if z.shape != (256, 256) or not np.isfinite(z).all():
        raise ValueError("Check GSI elevation tile")
    return z


def register(folder):
    """Translate the historic paper over modern relief. Check two disjoint height subsets."""
    data = source()
    panel = data["map"]
    keys = list(panel["controls"])
    expected = data["sources"]["dem_sha256"]
    z = np.block([[tile(folder, x, y, expected) for x in XS] for y in YS])
    smooth = gaussian_filter(z, 3)
    labels, pts, targets = [], [], []
    for region, pairs in panel["controls"].items():
        labels.extend([region]*len(pairs))
        pts.extend(pairs)
        targets.extend([int(region[:3])]*len(pairs))
    delta = offset(panel, pts)
    targets, labels = np.asarray(targets), np.asarray(labels)

    def grid(a, b, step):
        return np.array(np.meshgrid(np.arange(a[0], b[0], step), np.arange(a[1], b[1], step))).reshape(2, -1).T

    def losses(xy):
        pos = xy[:, None, :]+delta
        values = map_coordinates(smooth, pos[:, :, ::-1].transpose(2, 0, 1), order=1, cval=np.nan)
        if not np.isfinite(values).all():
            raise ValueError("Insufficient coverage of the registration search")
        return np.hypot(values-targets, 5)

    def refine(p, which):
        # Subpixel grid refinement so that the result is independent of optimiser tolerances.
        for step, radius in [(1, 9), (.125, 1.5)]:
            for _ in range(10):
                cand = grid(p-radius, p+radius+step/2, step)
                value = losses(cand)[:, which].mean(axis=1)
                j = np.argmin(value)
                best = cand[j]
                edge = max(abs(best-p)) >= radius-1.e-8
                p = best
                if not edge:
                    break
            else:
                raise ValueError("Review search region")
        return float(value[j]), tuple(p)

    coarse = grid(point(138.924, 35.316), point(138.964, 35.259), 8)
    loss = losses(coarse)
    fit = {}
    for name, groups in [("all", keys), ("low", keys[:2]), ("high", keys[2:])]:
        chosen = np.isin(labels, groups)
        seeds = []
        for i in np.argsort(loss[:, chosen].mean(axis=1)):
            if all(math.dist(coarse[i], seed) >= 25 for seed in seeds):
                seeds.append(coarse[i])
                if len(seeds) == 5:
                    break
        solutions = sorted(set(refine(p, chosen) for p in seeds))
        score, peak = solutions[0]
        residuals = np.abs(map_coordinates(z, (peak+delta)[:, ::-1].T, order=1)-targets)
        fit[name] = dict(groups=groups, anchor_lonlat=[round(float(v), 7) for v in location(*peak)],
                         anchor_pixel_xy=[round(float(v), 5) for v in peak],
                         best_loss_m=round(score, 4), tested_minima=[
                             dict(loss_m=round(val, 4), lonlat=[round(float(v), 7) for v in location(*p)])
                             for val, p in solutions],
                         median_abs_residual_m={k: round(float(np.median(residuals[labels == k])), 2) for k in keys})
    return dict(source_sha256=sha256(CONTROL.read_bytes()).hexdigest(), controls=len(pts), fits=fit)


def coordinates():
    registration = json.loads(RESULT.read_bytes())
    if registration["source_sha256"] != sha256(CONTROL.read_bytes()).hexdigest():
        raise ValueError("Registration refers to different map controls")
    panel = source()["map"]
    places = {}
    for key, xy in panel["stations"].items():
        shift = offset(panel, xy)
        fits = {k: location(*(p["anchor_pixel_xy"]+shift)) for k, p in registration["fits"].items()}
        separation = GEOD.inv(*fits["low"], *fits["high"])[2]
        if separation > 50:
            raise ValueError("Conflicting registrations")
        lon, lat = fits["all"]
        places[int(key)] = dict(map_x=xy[0], map_y=xy[1], longitude=f"{lon:.5f}", latitude=f"{lat:.5f}",
                                check_shift_m=round(separation, 1))
    return places


def chart(r, sec):
    """Union of two reads with independent ink widths, rounded out to half centimetres."""
    a, b = 2*sec["ink_radius_px"], sec["scale_cm"]
    lower, upper, estimates = [], [], []
    for prefix in ("", "second_"):
        top, mid, base = sec[prefix+"y_px"] if prefix else sec["scale_y_px"]
        width = base-top
        segment = float(r[prefix+"base_px"])-float(r[prefix+"top_px"])
        if abs((mid-top)*2-width) > a or segment <= a:
            raise ValueError("Invalid scale or contacts")
        estimates.append(round(segment*b/width, 2))
        lower.append((segment-a)*b/(width+a))
        upper.append((segment+a)*b/(width-a))
    if abs(estimates[0]-estimates[1]) > .5:
        raise ValueError("Conflicting reads of Fig. 2")
    return estimates, math.floor(2*min(lower))/2, math.ceil(2*max(upper))/2


def readings():
    sec = source()["section"]
    places = coordinates()
    entries = []
    for r in read_csv(RAW):
        n, name = int(r["section"]), r["name"]
        out = dict(**r, **places[n], first_cm="", second_cm="", low_cm="", high_cm="", table_cm="")
        if n == 953 and name == "S-18":
            if r["top_px"] or r["base_px"]:
                raise ValueError("No exposed S-18 at 953")
        else:
            (first, second), lo, hi = chart(r, sec)
            out.update(first_cm=first, second_cm=second, low_cm=f"{lo:g}", high_cm=f"{hi:g}")
            if n == 361:
                table = sec["table_1_cm"][name]
                if not lo <= sum(table) <= hi:
                    raise ValueError("Table and chart disagree")
                if name == "Yu-2":
                    split = sec["subdivision_y_px"]
                    t = sec["scale_y_px"]
                    y = [float(r["top_px"]), split[0], float(r["base_px"])]
                    if abs(split[1]-split[0]) > 3 or not np.allclose(100*np.diff(y)/(t[-1]-t[0]), table, rtol=0, atol=.5):
                        raise ValueError("Check Yu-2 subbeds")
                out.update(table_cm="+".join(str(v) for v in table))
        entries.append(out)
    if len(entries) != 10 or {(int(r["section"]), r["name"]) for r in entries} != {
            (n, k) for n in CHECKS for k in ("Yu-2", "S-18")}:
        raise ValueError("Incomplete 1986 exposure review")
    return entries


def apply_ohnuma(rows, unit, extra):
    if unit == "Syk":
        return
    name = {"Kng": "Yu-2", "Msd": "S-18"}[unit]
    selected = [q for q in readings() if q["name"] == name]
    extra["ohnuma-sections.csv"] = selected
    for q in selected:
        n = int(q["section"])
        key = f"MS86-{n}"
        table = q["table_cm"]
        raw = str(sum(map(int, table.split("+")))) if table else (
            f"{q['low_cm']}–{q['high_cm']}" if q["low_cm"] else "")
        ref = f"{SOURCE}, pp. 226–227 Figs. 1–2, Loc. {n} {name}"
        if table:
            ref += ", Table 1"
        r = dict.fromkeys(rows[0], "")
        r.update(record(key, f"Ohnuma-aisawa {n}", q["longitude"], q["latitude"], raw,
                        "Historical lake succession", ref))
        r.update(site_id=key, historical_station=n, history_group="Ohnuma")
        rows.append(r)
        if n == 953:
            if name == "Yu-2":
                mark = next(item for item in rows if item["id"] == "MY88-Y081")
                d = GEOD.inv(float(r["longitude"]), float(r["latitude"]),
                             float(mark["longitude"]), float(mark["latitude"]))[2]
                if d > 400 or not float(q["low_cm"]) <= float(mark["value_cm"]) <= float(q["high_cm"]):
                    raise ValueError("Recheck probable 953 recurrence")
                hold(r, "duplicate", CHECKS[n]+f" Possible shared site with Y081 at {d:.0f} m. Keep the compatible 8 cm mark once and test this section in its place.", mark["id"])
            else:
                hold(r, "", CHECKS[n]+" The underlying S-18 is unexposed, with no detection limit.")
        elif table:
            accept(r, "measurement", raw, CHECKS[n])
        else:
            accept(r, "interval", q["low_cm"], CHECKS[n], q["high_cm"])


def paper(path):
    spec = source()
    if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Use the specified 1986 paper")
    raster = spec["raster"]
    with TemporaryDirectory() as d:
        subprocess.run([*raster["tool"].split(), str(path), str(Path(d)/"page")], check=True)
        for j, (page, expected) in enumerate(raster["pages"].items()):
            im = Image.open(Path(d)/f"page-{j:03d}.png").convert("L")
            if list(im.size) != raster["pixels"] or sha256(im.tobytes()).hexdigest() != expected:
                raise ValueError(f"Different native raster on p. {page}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--dem", type=Path, help="Directory of dem-14-X-Y.txt files")
    parser.add_argument("--write-registration", action="store_true")
    args = parser.parse_args()
    if args.write_registration and not args.dem:
        parser.error("Specify --dem to renew the registration")
    if args.paper:
        paper(args.paper)
    if args.dem:
        result = json_bytes(register(args.dem))
        if args.write_registration:
            RESULT.write_bytes(result)
        elif RESULT.read_bytes() != result:
            raise ValueError("Registration differs")
    print(len(readings()), "site and horizon combinations checked")


if __name__ == "__main__":
    main()
