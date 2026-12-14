"""Locate the 1986 Midono Hōei profile by its independent topographic contours."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi, optimize

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_baba_map import INDEX, altitude, distance, neighbours, rounded
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, records
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, kml_ll, require
from benchmarks.pacific_hoei_regional import GEOCODE

SOURCE = BASE/"midono-1986"
OUTPUT = REVIEW/"midono-1986"
CONTROLS = SOURCE/"controls.json"
GEOCODES = SOURCE/"geocoder.csv"
TERRAIN = SOURCE/"terrain.json"
SURVEY = REVIEW/"station-registration/positions.csv"
PLOTS = REVIEW/"magill-review/whole-sequence.csv"
SYMBOLS = REVIEW/"baba-2022/symbols.csv"
CHECKS = {
    CONTROLS: "6c5eb8019fec0d4221587c11c7d624c20df4d739204215b5e1edace892f07174",
    SYMBOLS: "9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780",
    GEOCODES: "c4eb88217bf0a6f4d851595570fc34cb45ced16893d7a733d14d2e1ce06c7a51",
    SURVEY: "1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b",
    PLOTS: "31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14",
    TERRAIN: "ab42185cd70e6a054f2c91da928f687924e118fc219b04c56d7234701fed25a0",
}
W = 2**21
X, Y = range(7252, 7259), range(3233, 3238)
ORIGIN = np.array([X.start, Y.start])*256+.5
URL = "https://cyberjapandata.gsi.go.jp/xyz/dem/13/{x}/{y}.txt"
LEVELS = {"printed": 0, "offset": 100, "printed_refined": 0, "offset_refined": 100}
MODES = ("frame", "scale_only", "similarity", "affine", "west", "east", "north", "south",
         "without_east_edge", "east_edge_only", "nominal_ppi", *LEVELS)
MASKS = [(1070, 1406, 1200, 1273), (1248, 1337, 890, 925), (1260, 1304, 854, 888),
         (705, 746, 611, 788), (1250, 1360, 1090, 1184)]


def sources():
    require(sha256(CONTROLS.read_bytes()).hexdigest() == CHECKS[CONTROLS], "Different Midono source")
    return json.loads(CONTROLS.read_bytes())


def native(path, selected):
    from benchmarks.pacific_hoei_visual import pages
    meta = sources()
    images = {n: (tuple(dim), h) for n in selected for dim, h in [meta["pages"][str(n)]]}
    return {n: np.array(im) < 128 for n, im in pages(path, meta["paper"]["sha256"], images)}


def grid(lon, lat):
    return np.array([W*(lon+180)/360, W*(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2])-ORIGIN


def lonlat(p):
    x, y = np.asarray(p)+ORIGIN
    return np.array([x*360/W-180, np.degrees(np.arctan(np.sinh(np.pi*(1-2*y/W))))])


def ratio(peak, fig, mode):
    first, last = fig["bar_4000m_x"]
    aspect = 325/337 if mode in ("frame", "nominal_ppi") else 1
    cell_m = np.array([distance(lonlat(peak), lonlat(peak+d)) for d in np.eye(2)])
    return np.array([1, aspect])*(4000/(last-first))/cell_m


def transform(beta):
    b = np.asarray(beta[2:])
    if not len(b):
        return np.eye(2)
    if len(b) == 2:
        b = np.array([b[0], -b[1], b[1], b[0]])
    return np.eye(2)+b.reshape(2, 2)/600


def map_pick(xy, fig, mode, data):
    beta = data["fits"][mode]["beta"]
    delta = np.asarray(xy)-fig["summit_triangle"]
    scale = ratio(data["peak_xy"], fig, mode)
    return np.array(beta[:2])+transform(beta)@(delta*scale)


def landmarks(fig, data):
    positions = {mode: map_pick(fig["midono"], fig, mode, data) for mode in MODES}
    for mode in ("frame", "scale_only", "similarity", "affine", *LEVELS):
        for x, y, _, _ in height_marks(fig):
            positions[f"{mode}-{x}-{y}"] = map_pick((x, y), fig, mode, data)
    return positions


def height_marks(fig):
    for x, y, label in fig["check_points"]:
        yield x, y, label, "label"
    for x, y, label in fig["flank_crossings"]:
        yield x, y, label, "inferred_contour"
    for x, y in fig["trace_east"][1:]:
        yield x, y, 500, "traced_contour"


def masked_ink(ink, fig):
    # Marker and lettering removed before any fit. The dashed outlines and minor
    # text remnants are nuisance strokes, handled by the bounded contour score.
    field, _ = ndi.label(ink[851:896, 1271:1305], np.ones((3, 3), int))
    y, x = np.where(field == field[26, 19])
    require(len(x) == fig["marker_ink_px"] and
            np.round([x.mean()+1271, y.mean()+851], 2).tolist() == fig["midono"], "Check Midono marker")
    left, right = fig["bar_4000m_x"]
    part = ink[1239:1268, left-8:right+9]
    cols = np.where(part.sum(axis=0) > 7)[0]+left-8
    require((cols[0], cols[-1]) == (left, right), "Different Midono scale")
    for a, b, _, kind in height_marks(fig):
        if kind != "label":
            require(ink[b, a], f"Check trace at x={a}, y={b}")
    y, x = np.where(ink)
    keep = (x > 331) & (x < 1412) & (y > 528) & (y < 1286)
    for a, c, b, d in MASKS:
        keep &= ~((x > a) & (x < c) & (y > b) & (y < d))
    return x[keep], y[keep]


def score(beta, xy, scene):
    points = np.asarray(beta[:2])[:, None]+transform(beta)@xy
    return ndi.map_coordinates(scene, points[::-1], order=1, prefilter=False)


def region(x, y, mode):
    return {"west": x < 785, "east": x >= 785, "north": y < 872, "south": y >= 872,
            "without_east_edge": x < 1090, "east_edge_only": x > 1090}.get(mode, np.ones_like(x, dtype=bool))


def constrain_labels(fig, dem, fits, peak, mode):
    """Attempt direct level matches as counterchecks. Two starting geometries."""
    x, y, h = np.asarray(fig["check_points"], float).T
    xy = np.stack([x-fig["summit_triangle"][0], y-fig["summit_triangle"][1]])
    xy *= ratio(peak, fig, mode)[:, None]
    start = fits["similarity"]["beta"] if mode.endswith("refined") else [*peak, 0., 0.]
    result = optimize.least_squares(lambda b: score(b, xy, dem)-h-LEVELS[mode], start,
                                    x_scale=10, max_nfev=200, diff_step=1.e-5)
    require(result.success, f"Constrained registration failed at {mode}")
    return result.x


def estimate(fig, dem, ink):
    """Match the repeated 100 m level set. Use no known 1707 survey points."""
    x, y = masked_ink(ink, fig)
    peak = np.array(np.unravel_index(dem.argmax(), dem.shape)[::-1])
    gradient = np.hypot(*np.gradient(dem))
    dist = np.abs((dem+50) % 100-50)/np.maximum(.5, gradient)
    surfaces = [ndi.gaussian_filter(np.exp(-.5*(dist/s)**2), 1.) for s in (4., 1.7)]
    fits = {}
    for mode in MODES:
        subset = region(x, y, mode)
        use = subset & (np.arange(len(x)) % 5 == 0)
        px, py = fig["summit_triangle"]
        xy = np.stack([x-px, y-py])*ratio(peak, fig, mode)[:, None]
        matrix = xy[:, use]
        beta = np.zeros({"affine": 6, "frame": 2}.get(mode, 4))
        beta[:2] = peak
        if mode in LEVELS:
            beta = constrain_labels(fig, dem, fits, peak, mode)
        elif mode not in ("frame", "scale_only"):
            for surface in surfaces:
                opt = optimize.minimize(lambda b: -score(b, matrix, surface).mean(), beta,
                                        method="L-BFGS-B", options={"ftol": 1.e-9, "eps": 1.e-4})
                require(opt.success, f"Check contour optimization {mode}")
                beta = opt.x
        residual = score(beta, xy, dist)
        count = 0 if mode in ("frame", "scale_only") else len(fig["check_points"]) if mode in LEVELS else int(use.sum())
        fit = dict(beta=np.round(beta, 6).tolist(), fitting_controls=count,
                   median_distance_cells=rounded(np.median(residual[subset]), 4),
                   score=rounded(score(beta, matrix, surfaces[1]).mean(), 6))
        if not subset.all():
            fit.update(held_pixels=int((~subset).sum()),
                       held_median_cells=rounded(np.median(residual[~subset]), 4))
        fits[mode] = fit
    return dict(peak_xy=peak.tolist(), peak_m=float(dem.max()), scanned_pixels=len(x), fits=fits)


def replay(article, folder):
    fig = sources()["fig1"]
    paths = {(x, y): folder/f"dem-13-{x}-{y}.txt" for x in X for y in Y}
    tiles = {URL.format(x=x, y=y): sha256(path.read_bytes()).hexdigest()
             for (x, y), path in paths.items()}
    dem = np.block([[np.loadtxt(paths[x, y], delimiter=",") for x in X] for y in Y])
    require(dem.shape == (1280, 1792) and np.isfinite(dem).all(), "Unexpected GSI tile mosaic")
    fit = estimate(fig, dem, native(article, [2])[2])
    return dem, dict(source=INDEX, provider="Geospatial Information Authority of Japan", layer="DEM 10 m",
                     z=13, origin_tile_xy=[X.start, Y.start], tiles=tiles,
                     indexing="Mosaic row,column from top left at zero. x east, y south.", **fit)


def sampled(dem, receipt):
    points = landmarks(sources()["fig1"], receipt)
    return {f"{r},{c}": float(dem[r, c]) for r, c in sorted(set(neighbours(points)))}


def verify_fit(article, folder, receipt):
    dem, calculated = replay(article, folder)
    for k, value in calculated.items():
        if k != "fits":
            require(receipt[k] == value, f"Check Midono source {k}")
    for name, fit in calculated["fits"].items():
        expected = receipt["fits"][name]
        for k in fit:
            limit = .03 if k == "beta" else .001 if k == "score" else .02 if "cells" in k else 0
            require(np.allclose(fit[k], expected[k], rtol=0, atol=limit), f"Check alignment {name} {k}")
    require(receipt["cells_m"] == sampled(dem, receipt), "Check elevation controls")


def registered(data, xy):
    selected = lonlat(xy["similarity"])
    symbols = {r["symbol"]: kml_ll(r) for r in read_csv(SYMBOLS)}
    fig = sources()["fig1"]
    for mode in MODES:
        fit = data["fits"][mode]
        site = lonlat(xy[mode])
        summit = lonlat(fit["beta"][:2])
        bar = np.asarray(fig["bar_4000m_x"])
        west, east = [lonlat(map_pick([x, 1248], fig, mode, data)) for x in bar]
        craters = {f"label_to_crater_{name}_m":
                   rounded(distance(lonlat(map_pick(uv, fig, mode, data)), symbols[name]), 1)
                   for name, uv in fig["crater_labels_px"].items()}
        yield dict(mode=mode, longitude=rounded(site[0], 7), latitude=rounded(site[1], 7),
                   height_m=rounded(altitude(data["cells_m"], xy[mode]), 1),
                   to_selected_m=rounded(distance(site, selected), 1),
                   opening_km=rounded(distance(site, symbols["opening"])/1000, 3),
                   bar_4000m=rounded(distance(west, east), 1),
                   summit_shift_m=rounded(distance(summit, lonlat(data["peak_xy"])), 1), **craters,
                   fitted=fit["fitting_controls"], score=fit["score"], median_cells=fit["median_distance_cells"],
                   held=fit.get("held_pixels", ""), held_median_cells=fit.get("held_median_cells", ""))


def heights(fig, data, xy):
    for x, y, level, kind in height_marks(fig):
        p = xy[f"similarity-{x}-{y}"]
        z = altitude(data["cells_m"], p)
        lon, lat = lonlat(p)
        residuals = {f"{mode}_minus_label_m": rounded(altitude(data["cells_m"], xy[f"{mode}-{x}-{y}"])-level, 1)
                     for mode in ("frame", "scale_only", "affine", *LEVELS)}
        yield dict(x=x, y=y, kind=kind, level_m=level, longitude=rounded(lon, 7), latitude=rounded(lat, 7),
                   height_dem_m=rounded(z, 1), offset_m=rounded(z-level, 1), **residuals)


def comparisons(positions, folder):
    rows = read_csv(GEOCODES)
    survey = records()
    hs = {int(r["loc_id"]): r["measured_axis_cm"] for r in read_csv(PLOTS) if r["loc_id"]}
    panels = {r["mark"]: r for r in read_csv(SURVEY)}
    origin = kml_ll(positions["similarity"])
    keys = {"NK86-fit": "similarity", "NK86": "affine", "NK86-only": "frame", "NK86-west": "west"}
    named = {"MDN01": 20, "Pond": 16}
    for r in rows:
        key = r["key"]
        pair = kml_ll(r)
        reading = ""
        if key in keys:
            target = kml_ll(positions[keys[key]])
        elif key in named:
            code = named[key]
            require(survey[code]["site"] == key, f"Changed KML identity {code}")
            target = kml_ll(survey[code])
            reading = f"HS axis {rounded(hs[code], 2)} cm"
        else:
            target = kml_ll(panels[key])
            reading = panels[key]["reading"]
        require(pair == target, f"Check comparison coordinates {key}")
        if folder:
            raw = (folder/f"{key}.json").read_bytes()
            info = json.loads(raw)["results"]
            require(sha256(raw).hexdigest() == r["sha256"] and info["muniCd"] == r["municipality"]
                    and info["lv01Nm"] == r["district"], f"Check geocoder {key}")
        yield dict(key=key, longitude=pair[0], latitude=pair[1], district=r["district"],
                   to_selected_m=rounded(distance(origin, pair), 1), reading=reading,
                   url=GEOCODE.format(lon=pair[0], lat=pair[1]))


def build(article=None, tiles=None, geocoder=None):
    for path, digest in CHECKS.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Reassess {path}")
    meta = sources()
    info = json.loads(TERRAIN.read_bytes())
    if article or tiles:
        require(article and tiles, "Need both --article and --tiles")
        verify_fit(article, tiles, info)
    points = landmarks(meta["fig1"], info)
    positions = {r["mode"]: r for r in registered(info, points)}
    tables = {"registration.csv": list(positions.values()),
              "height-checks.csv": list(heights(meta["fig1"], info, points)),
              "identity.csv": list(comparisons(positions, geocoder))}
    files = {OUTPUT/k: as_csv(rows) for k, rows in tables.items()}
    receipt = dict(sources_sha256={p.name: h for p, h in CHECKS.items()} | {KMZ: SOURCES[KMZ]},
                   selection="similarity", paper=meta["paper"], z=13,
                   geocoder=GEOCODE, tables_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"map-provenance.json"] = json_bytes(receipt)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--article", type=Path)
    parser.add_argument("--tiles", type=Path)
    parser.add_argument("--geocoder", type=Path)
    args = parser.parse_args()
    for path, b in build(args.article, args.tiles, args.geocoder).items():
        if args.verify:
            require(path.read_bytes() == b, f"Check Midono file {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b)


if __name__ == "__main__":
    main()
