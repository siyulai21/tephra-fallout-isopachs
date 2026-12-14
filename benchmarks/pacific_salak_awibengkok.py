"""Compare the 2000 pumice-source proposal, the 2013 engineering sections and the 2019 field reports."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from benchmarks.pacific_salak_dates import csv_bytes, digest, require
from benchmarks.pacific_salak_registration import (
    AUDIT, FWD, INV, SOURCE, TILE_HASH, URL, dsm, read_csv, rms, save,
)


INPUT = SOURCE / "awibengkok"
OUTPUT = AUDIT / "awibengkok"
FIELDS = AUDIT / "marks/positions.csv"
SYMBOLS = AUDIT / "registration/features.csv"
INITIAL = np.array([678150., 9259350.])
STEP = np.array([19.2, -19.2])
TICKS = np.array([52., 92., 133., 173., 214., 254., 295., 335.])
ELEVATIONS = np.arange(1210., 1139., -10.)


def publications(folder):
    """Authenticate the operator-supplied files and native rasters. Keep the source PDFs external."""
    with TemporaryDirectory() as temporary:
        for paper in read_csv(INPUT / "papers.csv"):
            path = folder / paper["file"]
            require(path.stat().st_size == int(paper["bytes"]) and digest(path) == paper["sha256"],
                    f"Wrong edition of {paper['file']}")
            rasters = [r for r in read_csv(INPUT / "rasters.csv") if r["id"] == paper["id"]]
            if not rasters:
                continue
            prefix = Path(temporary) / paper["id"]
            last = str(max(int(r["page"]) for r in rasters))
            subprocess.run(["pdfimages", "-l", last, "-png", path, prefix], check=True)
            for r in rasters:
                fp = Path(f"{prefix}-{int(r['index']):03d}.png")
                with Image.open(fp) as im:
                    rgb = im.convert("RGB")
                require(rgb.size == (int(r["width"]), int(r["height"]))
                        and sha256(rgb.tobytes()).hexdigest() == r["rgb_sha256"], r["role"])
                if r["role"] == "terrain":
                    image = rgb
                if r["role"] == "boreholes":
                    check_intervals(np.asarray(rgb, dtype=float))
    return image


def check_intervals(rgb):
    """Check that the y-axis and the picked band in each log agree with the native figure."""
    ticks = np.array([int(y) for y in TICKS])
    require(np.all(rgb[ticks, 35].mean(axis=1) < 168), "Axis tick centres")
    for r in read_csv(INPUT / "fig5.csv"):
        x0, x1 = int(r["x_min"]), int(r["x_max"]) + 1
        a, b = float(r["top_y"]), float(r["base_y"])
        red, green, blue = rgb[:, x0:x1, :].mean(axis=1).T
        yellow = np.minimum(red, green) - blue
        y = np.arange(len(yellow))
        inner = yellow[(y > a) & (y < b)]
        above = yellow[(y > a-6) & (y < a)]
        below = yellow[(y > b) & (y < b+5)]
        require(np.median(inner) > max(np.median(above), np.median(below)) + 10, r["log"])


def texture(image):
    """Exclude most lettering and overlaid linework from the 2010 structural map."""
    from scipy.ndimage import gaussian_filter

    rgb = np.asarray(image, dtype=float)
    lum = np.asarray(image.convert("L"), dtype=float)
    y, x = np.indices(lum.shape)
    r, g, b = rgb.transpose(2, 0, 1)
    valid = ((lum > 12) & (lum < 232) & (r-g < 54) & (r-b < 77) & (np.ptp(rgb, axis=2) >= 8)
             & (x > 19) & (x < 609) & (y > 7) & (y < 492))
    valid &= np.abs(gaussian_filter(lum, .65) - gaussian_filter(lum, 2.)) < 40.
    mask = valid.astype(float)

    def smooth(s):
        return gaussian_filter(np.where(valid, lum, 0.), s) / np.maximum(1.e-4, gaussian_filter(mask, s))

    weight = gaussian_filter(mask, 1.) > .89
    return weight, np.clip(smooth(.6) - smooth(8.), -25., 25.) * weight


def relief_observations(image, tile):
    """Extract one horizontal offset maximum from each of 36 disjoint printed patches."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.signal import fftconvolve

    relief = dsm(tile)
    weight, raw = texture(image)
    lim = 16
    grid = INITIAL + np.array([[0, 0], [100, 0], [0, 100]]) * STEP
    ll = np.array(INV.transform(*grid.T)).T
    p = (ll - [106., -6.]) * [3600., -3600.]
    y, x = np.mgrid[-lim:lim+raw.shape[0], -lim:lim+raw.shape[1]]
    i, j = (p[0, :, None, None] + x * (p[1]-p[0])[:, None, None] / 100
            + y * (p[2]-p[0])[:, None, None] / 100)
    require(i.min() > 0 and j.min() > 0 and max(i.max(), j.max()) < 3599., "Tile bounds")
    heights = map_coordinates(relief, [j, i], order=1)
    gy, gx = np.gradient(gaussian_filter(heights, .8))
    shade = (gx + gy + STEP[0]) / np.sqrt(STEP[0]**2 + gx**2 + gy**2)
    residual = shade - gaussian_filter(shade, 8.)

    def product(a, b):
        return fftconvolve(a, b[::-1, ::-1], mode="valid")

    result = []
    h, w = 81, 98
    for row in range(6):
        for col in range(6):
            y, x = 7 + h*row, 20 + w*col
            u = raw[y:y+h, x:x+w]
            m = weight[y:y+h, x:x+w]
            v = residual[y:y+h+2*lim, x:x+w+2*lim]
            den = product(v**2, m) * (u**2).sum()
            require(np.all(den > 0), "Blank patch")
            scores = product(v, u) / np.sqrt(den)
            j, i = np.unravel_index(np.argmax(scores), scores.shape)
            require(0 < i < 2*lim and 0 < j < 2*lim, "Edge maximum")
            result.append(dict(row=row, col=col, x=x+(w-1)/2, y=y+(h-1)/2,
                               dx=int(i)-lim, dy=int(j)-lim, pixels=int(m.sum()),
                               peak=f"{scores[j, i]:.6f}"))
    return result


def controls(replay=None):
    archived = read_csv(INPUT / "terrain.csv")
    require(len(archived) == 36, "Terrain controls")
    for idx, r in enumerate(archived):
        row, col = divmod(idx, 6)
        require([int(r["row"]), int(r["col"])] == [row, col]
                and float(r["x"]) == 68.5 + 98*col and float(r["y"]) == 47 + 81*row
                and min(int(r["pixels"]), float(r["peak"])) > 0
                and max(abs(int(r[k])) for k in ("dx", "dy")) < 16, "Window bounds")
    if replay is not None:
        for a, b in zip(archived, replay, strict=True):
            require(all(abs(float(v) - float(b[k])) <= 1.e-5 for k, v in a.items()),
                    f"Terrain search at row {a['row']} column {a['col']}")
    return np.array([[float(r[k]) for k in ("row", "col", "x", "y", "dx", "dy")]
                     for r in archived])


def design(xy):
    return np.column_stack([np.ones(len(xy)), xy])


def align(obs, center_only=True):
    delta = obs[:, 4:]
    keep = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) <= 6
    if not center_only:
        keep[:] = True
    pts = obs[:, 2:4]
    adjustment, _, rank, _ = np.linalg.lstsq(design(pts[keep]), delta[keep], rcond=None)
    model = (np.vstack([np.zeros(2), np.eye(2)]) + adjustment) * STEP
    model[0] += INITIAL
    require(rank == 3 and np.linalg.det(model[1:]) < 0., "Terrain geometry")
    return model.round(8), keep


def validate_terrain(obs):
    summaries, predictions, models = [], [], {}
    all_rows = np.ones(len(obs), dtype=bool)
    folds = [("all", all_rows, all_rows), ("screened", all_rows, all_rows)]
    for axis, names in enumerate((("north", "middle", "south"), ("west", "central", "east"))):
        k = obs[:, axis]
        for i, name in enumerate(names):
            folds.append((name, (k < 2*i-1) | (k > 2*i+2), (k >= 2*i) & (k < 2*i+2)))
    for key, training, testing in folds:
        model, keep = align(obs[training], center_only=key != "all")
        models[key] = model
        checks = obs[testing]
        xy, delta = checks[:, 2:4], checks[:, 4:]
        gross = np.linalg.norm(delta - np.median(obs[training, 4:], axis=0), axis=1) > 6
        error = design(xy) @ model - (INITIAL + (xy+delta) * STEP)
        distance = np.linalg.norm(error, axis=1)
        for i, r in enumerate(checks):
            predictions.append(dict(block=key, row=int(r[0]), col=int(r[1]), gross=bool(gross[i]),
                                    east_error_m=f"{error[i, 0]:.2f}", north_error_m=f"{error[i, 1]:.2f}",
                                    horizontal_m=f"{distance[i]:.2f}"))
        summaries.append(dict(block=key, training=len(keep), retained=int(keep.sum()), n=len(checks),
                              gross=int(gross.sum()), rms_all_m=f"{rms(distance):.2f}",
                              rms_screened_m="" if gross.all() else f"{rms(distance[~gross]):.2f}",
                              **{k:f"{v:.8f}" for k,v in zip(
                                  ("e0", "n0", "ex", "nx", "ey", "ny"), model.flat, strict=True)}))
    return summaries, predictions, models


def georeference():
    def en(r):
        return np.array(FWD.transform(float(r["longitude"]), float(r["latitude"])))

    anchors = {r["candidate"]:en(r) for r in read_csv(FIELDS)
               if r["candidate"] in {"A061", "A062", "B035", "B036"}}
    features = {r["feature"]:en(r) for r in read_csv(SYMBOLS)
                if r["method"] == "terrain" and r["panel"] == "a" and r["part"] == "center"}
    require(len(anchors) == 4 and len(features) == 3, "Reference marker inventory")
    return anchors, features


def similarity(a, b, fixed=None):
    """Fit a similarity with the vertical reflection from page coordinates into UTM."""
    src = a[:, 0] - 1j*a[:, 1]
    dst = b[:, 0] + 1j*b[:, 1]
    z = src - src.mean()
    if fixed is None:
        fixed = np.vdot(z, dst - dst.mean()) / np.vdot(z, z)
    origin = dst.mean() - fixed*src.mean()
    return np.array([[origin.real, origin.imag], [fixed.real, fixed.imag],
                     [fixed.imag, -fixed.real]])


def landmarks(model):
    data = read_csv(INPUT / "links.csv")
    old = {r["map_label"]:np.array([float(r["x_2000_pt"]), float(r["y_2000_pt"])]) for r in data}
    measured = [r for r in data if r["link"] in ("probable", "tentative")]
    ids = [r["map_label"] for r in measured]
    require("1" not in ids and "14" in ids and len(ids) == 9, "Landmark count")
    a = np.array([old[k] for k in ids])
    b = design(np.array([[float(r["x_2010_px"]), float(r["y_2010_px"])]
                         for r in measured])) @ model
    preferred = np.array([r["link"] == "probable" for r in measured])
    all_links = np.ones(len(ids), dtype=bool)
    fits = {}
    results = []
    for method, keep, scale in (("probable", preferred, None),
                                ("inclusive", all_links, None),
                                ("bar", preferred, 2000/(358.823-306.622)),
                                ("stroke", preferred, 2000/53.305)):
        m = similarity(a[keep], b[keep], scale)
        fits[method] = m
        for i, r in enumerate(measured):
            use = keep & (np.arange(len(a)) != i)
            point = np.r_[1., a[i]]
            error = np.linalg.norm(point @ m - b[i])
            withheld = np.linalg.norm(point @ similarity(a[use], b[use], scale) - b[i])
            results.append(dict(method=method, landmark=ids[i], link=r["link"], used=bool(keep[i]),
                                scale_m_pt=f"{np.linalg.norm(m[1]):.4f}",
                                angle_deg=f"{np.degrees(np.arctan2(m[1, 1], m[1, 0])):.3f}",
                                residual_m=f"{error:.2f}", withheld_m=f"{withheld:.2f}"))
    thermal = [old[r["map_label"]] for r in data if r["link"] == "thermal"]
    require(len(thermal) == 5, "Cibeureum symbols")
    return old, np.mean(thermal, axis=0), fits, results


def vent_placements(models, features):
    """Transfer older geometric proposals. These geometries do not enter the terrain fit."""
    positions = []
    checks = []
    cibeureum = features["cibeureum"]
    southwest = features["southwest-crater"]
    for method, model in models.items():
        loc, cluster, fits, results = landmarks(model)
        if method == "screened":
            checks = results
        keys = ["1", "14", "midpoint", "thermal-group"]
        pts = design(np.stack([loc["1"], loc["14"], (loc["1"]+loc["14"])/2, cluster]))
        for fit, transfer in fits.items():
            values = pts @ transfer
            v = values[1] - values[0]
            t = np.clip((cibeureum-values[0]) @ v / (v @ v), 0., 1.)
            distance = np.linalg.norm(cibeureum-values[0]-t*v)
            for k, xy in zip(keys, values, strict=True):
                lon, lat = INV.transform(*xy)
                positions.append(dict(terrain=method, transfer=fit, feature=k,
                                      east_m=f"{xy[0]:.2f}", north_m=f"{xy[1]:.2f}",
                                      longitude=f"{lon:.7f}", latitude=f"{lat:.7f}",
                                      southwest_m=f"{np.linalg.norm(southwest-xy):.1f}",
                                      cibeureum_m=f"{np.linalg.norm(cibeureum-xy):.1f}",
                                      segment_length_m=f"{np.linalg.norm(v):.1f}",
                                      segment_to_cibeureum_m=f"{distance:.1f}"))
    return checks, positions


def grid(fig):
    e = np.array([float(fig[f"e{i}"]) for i in range(300, 701, 100)])
    n = np.array([float(fig[f"n{i}"]) for i in range(800, 599, -100)])
    X = np.stack([np.ones(len(e)), e], axis=1)
    Y = np.stack([np.ones(len(n)), n], axis=1)
    expected_x = np.arange(684300., 684701., 100)
    expected_y = np.arange(9252800., 9252599., -100)
    fit_x = np.linalg.lstsq(X, expected_x, rcond=None)[0]
    fit_y = np.linalg.lstsq(Y, expected_y, rcond=None)[0]
    require(fit_x[1] > 0 > fit_y[1], "Section maps face north")
    residual = np.r_[X @ fit_x - expected_x, Y @ fit_y - expected_y]
    return np.array([fit_x, fit_y]), float(np.max(np.abs(residual)))


def geography(anchors, models):
    """Use a broad window around the 2013 section. Individual borehole locations are not resolved."""
    footprints, distances = [], []
    for fig in read_csv(INPUT / "grid.csv"):
        fit, error = grid(fig)
        x0, x1, y0, y1 = (float(fig[f"section_{k}"]) for k in ("left", "right", "top", "bottom"))
        low = fit[:, 0] + [x0, y1]*fit[:, 1]
        high = fit[:, 0] + [x1, y0]*fit[:, 1]
        require(error < 2. and np.all(high > low), "Recheck grid")
        footprints.append(dict(figure=fig["figure"], control_max_m=f"{error:.2f}",
                               east_per_px=f"{fit[0, 1]:.6f}", north_per_px=f"{fit[1, 1]:.6f}",
                               west_m=f"{low[0]:.1f}", east_m=f"{high[0]:.1f}",
                               south_m=f"{low[1]:.1f}", north_m=f"{high[1]:.1f}"))
        site = next(r for r in read_csv(INPUT / "links.csv") if r["map_label"] == "14")
        pixel = np.array([1., float(site["x_2010_px"]), float(site["y_2010_px"])])
        for method, model in models.items():
            centre = pixel @ model
            for k, xy in anchors.items():
                sep = np.linalg.norm(centre - xy)
                clear = np.linalg.norm(xy - np.clip(xy, low, high))
                distances.append(dict(figure=fig["figure"], terrain=method, marker=k,
                                      to_2010_label_m=f"{sep:.1f}", to_2013_window_m=f"{clear:.1f}"))
    return footprints, distances


def engineering():
    # The 70 m vertical axis is rounded to pixel centres. Interior ticks supply a separate check.
    metres = (ELEVATIONS[0] - ELEVATIONS[-1]) / (TICKS[-1] - TICKS[0])
    maximum = max(abs(ELEVATIONS[0] - (TICKS-TICKS[0])*metres - ELEVATIONS))
    require(maximum < .25, "Recheck Figure 5 tick spacing")
    records = []
    for row in read_csv(INPUT / "fig5.csv"):
        y0, y1 = float(row["top_y"]), float(row["base_y"])
        require(52 < y0 < y1 < 335, "Section coordinates")
        records.append(dict(log=row["log"], y_top=y0, y_bottom=y1, pixels=y1-y0,
                            upper_elev_m=f"{1210 - (y0-52)*metres:.2f}",
                            lower_elev_m=f"{1210 - (y1-52)*metres:.2f}",
                            yellow_m=f"{(y1-y0)*metres:.2f}",
                            short_m=f"{(y1-y0-2)*70/285:.2f}", long_m=f"{(y1-y0+2)*70/281:.2f}",
                            decision="engineering-only"))
    return records


def output(replay=None):
    summaries, residuals, models = validate_terrain(controls(replay))
    anchors, features = georeference()
    crosswalk, vents = vent_placements(models, features)
    boxes, separations = geography(anchors, models)
    rows = (("terrain", summaries), ("residuals", residuals), ("crosswalk", crosswalk),
            ("transfer", vents), ("boxes", boxes), ("separations", separations), ("logs", engineering()))
    products = {name+".csv":csv_bytes(values) for name, values in rows}
    source = {"fig5.csv":3, "grid.csv":2, "links.csv":15, "papers.csv":5, "rasters.csv":8,
              "terrain.csv":36}
    for name, n in source.items():
        data = read_csv(INPUT / name)
        require(len(data) == n and all(None not in r and None not in r.values() for r in data), name)
    receipt = dict(source={name:digest(INPUT / name) for name in source},
                   dsm_url=URL, dsm_sha256=TILE_HASH,
                   positions_sha256=digest(FIELDS), features_sha256=digest(SYMBOLS),
                   method_sha256=digest(Path(__file__)),
                   outputs={k:sha256(v).hexdigest() for k,v in products.items()})
    products["receipt.json"] = (json.dumps(receipt, indent=2) + "\n").encode()
    return products


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--papers", type=Path, help="Folder containing the five original PDFs")
    parser.add_argument("--dsm", type=Path, help="Optional Copernicus tile for original registration replay")
    args = parser.parse_args()
    if args.dsm and not args.papers:
        parser.error("--dsm requires --papers")
    image = publications(args.papers) if args.papers else None
    replay = relief_observations(image, args.dsm) if args.dsm else None
    products = output(replay)
    save(args.out, products, args.verify)
    print(products["logs.csv"].decode(), end="")


if __name__ == "__main__":
    main()
