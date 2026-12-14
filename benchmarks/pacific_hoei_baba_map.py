"""Locate the 1707 opening proposed in Baba et al. (2022) by matching relief.

Offline replay uses the fitted transforms, figure picks and point DEM checks.
Pass both the original PDF and 12 original GSI tiles to re-estimate the fits.
No reconstruction of the publisher's map or transfer of their artwork is needed.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize, signal

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_sources import FOLDER, centre, crater_rims
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, records
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, kml_ll, require

SOURCE = BASE/"baba-2022"
OUTPUT = REVIEW/"baba-2022"
PAPER = {
    "doi": "10.18940/kazan.67.3_351",
    "title": "Formation Process of Mt. Hoei, Fuji Volcano",
    "authors": "A. Baba, T. Fujii, M. Yoshimoto, T. Chiba and H. Shibuya (2022)",
    "url": "https://www.jstage.jst.go.jp/article/kazan/67/3/67_351/_pdf/-char/ja",
    "sha256": "bbeee94b105384f40bd749a2535e0110954e8c4fbda5cd0548d193fd73071efa",
}
PAGE = {3: ((1754, 2618), "1f065ad0eb391a4387f39ab6ed4072f366cb4b03a7b426f3fb4ce1ce146f8479")}
POSITIONS = REVIEW/"station-registration/positions.csv"
MK85 = REVIEW/"makuiwa/registration.csv"
RIMS = FOLDER/"Fuji_craters.zip"
LOCALITIES = SOURCE/"localities.csv"
RECEIPT = SOURCE/"terrain.json"
DIGESTS = {
    POSITIONS: "1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b",
    MK85: "4650029e7f441b99c76b61d01f8452962cea75e30a95419507847740f1ec7831",
    RIMS: "12d52a5417e2c8a2d9c3ee0212992d54f7dde665d2f9fee7bddff320817bfa95",
    LOCALITIES: "36fe5479e733420e335b1fcee64b52dd9a612fe6a6d751cfc443f852e7582a5d",
    RECEIPT: "6574ee26a1b57b51ce27bad39aeafdd8ccccc4875e3cfed478189baa66f3757c",
}
# World width in GSI DEM cells, origin of the top left cell, XYZ tiles at z=14.
WIDTH = 2**22
X, Y = range(14505, 14509), range(6469, 6472)
ORIGIN = np.array([X.start, Y.start])*256+.5
INDEX = "https://maps.gsi.go.jp/development/ichiran.html"
URL = "https://cyberjapandata.gsi.go.jp/xyz/dem/14/{x}/{y}.txt"
STAR = np.array([608.38, 1941.13])
SCALE_BAR = 359
ROUGH_TIE = np.array([138.77281, 35.32645])
PARAMETERS = {"translation": 2, "similarity": 4, "affine": 6, "west": 4, "east": 4,
              "north": 4, "south": 4, "near": 4, "outside": 4}


def rounded(x, digits):
    return round(float(x), digits)+0.


def distance(p, q):
    return GEOD.inv(*p, *q)[2]


def marks():
    points = {r["symbol"]: np.array([float(r[k]) for k in ("x_px", "y_px")])
              for r in read_csv(LOCALITIES) if r["shape"] != "bar"}
    require(np.array_equal(points["opening"], STAR), "Unexpected reference symbol")
    return points


def verify_marks(pic):
    dark, light = (ndimage.label(m)[0] for m in (pic < 35, pic > 235))
    for r in read_csv(LOCALITIES):
        xy = np.array([float(r[k]) for k in ("x_px", "y_px")])
        x, y = np.rint(xy).astype(int)
        if r["shape"] == "obscured-disk":
            require(pic[y, x] < 35 and np.sum(pic[y-8:y+9, x-8:x+9] < 35) >= 190, "Check Ho-03")
            continue
        field = light if r["shape"] in ("star", "bar") else dark
        j = field[y, x]
        require(j > 0, f"Missing {r['symbol']} centre")
        ys, xs = np.where(field == j)
        require(len(xs) == int(r["component_pixels"]) and
                np.array_equal(np.round([xs.mean(), ys.mean()], 2), xy), f"Recheck {r['symbol']}")
        if r["shape"] == "bar":
            require((xs.min(), xs.max()) == (143, 501) and np.ptp(xs)+1 == SCALE_BAR, "Wrong scale")


def grid(lon, lat):
    return np.array([WIDTH*(lon+180)/360,
                     WIDTH*(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2])-ORIGIN


def ll(p):
    a, b = np.asarray(p)+ORIGIN
    return np.array([a*360/WIDTH-180, np.degrees(np.arctan(np.sinh(np.pi*(1-2*b/WIDTH))))])


def start():
    tie = grid(*ROUGH_TIE)
    pixel_m = np.array([distance(ll(tie), ll(tie+delta)) for delta in np.eye(2)])
    ratio = (1000/SCALE_BAR)/pixel_m
    return tie-(marks()["MK2"]-STAR)*ratio, ratio


def samples(pic):
    """Suppress labels and stipple. Form image observations at ~8 m spacing."""
    py, px = np.indices(pic.shape)
    w = (px >= 10) & (px < 1743) & (py >= 1450) & (py < 2605) & ~((px > 1290) & (py < 2045))
    w &= (pic > 38) & (pic < 220)
    f = np.clip(pic, 35, 220)
    n = ndimage.gaussian_filter(f*w, 3)/np.maximum(ndimage.gaussian_filter(w.astype("f"), 3), .02)
    weight = (w & (np.abs(f-n) < 24)).astype("f")
    _, ratio = start()
    x, y = np.meshgrid(np.arange(-209, 401), np.arange(-174, 237))
    ix = np.rint(x/ratio[0]+STAR[0]).astype(int)
    iy = np.rint(y/ratio[1]+STAR[1]).astype(int)

    def smooth(a):
        return ndimage.gaussian_filter(a, 1.35)[iy, ix]

    den = smooth(weight)
    obs = smooth(f*weight)/np.maximum(.01, den)
    return obs, den, x, y


def search(scene, obs, w, x, y):
    """Coarse translation search. There is no control-point penalty in the score."""
    origin = np.rint(start()[0]).astype(int)
    ix, iy = origin+[x.min(), y.min()]
    radius = 50
    area = scene[iy-radius:iy+obs.shape[0]+radius, ix-radius:ix+obs.shape[1]+radius]

    def conv(a, b):
        return signal.correlate(a, b, mode="valid", method="fft")

    residual = obs-np.sum(w*obs)/w.sum()
    scale = (w*residual**2).sum()*(conv(area*area, w)-conv(area, w)**2/w.sum())
    cross = conv(area, w*residual)/np.sqrt(scale)
    dy, dx = np.unravel_index(np.argmax(cross), cross.shape)
    return origin+[dx-radius, dy-radius], rounded(cross[dy, dx], 6)


def transform(beta):
    """x rightwards, y downwards. Coefficients are displacements per 200 cells."""
    t = np.asarray(beta[:2])
    if len(beta) == 2:
        return t, np.eye(2)
    if len(beta) == 4:
        extra = np.array([[beta[2], -beta[3]], [beta[3], beta[2]]])
    else:
        require(len(beta) == 6, "Bad alignment")
        extra = np.asarray(beta[2:]).reshape(2, 2)
    return t, np.eye(2)+extra/200


def locations(beta):
    _, ratio = start()
    t, matrix = transform(beta)
    return {k: t+matrix@((xy-STAR)*ratio) for k, xy in marks().items()}


def fit(scene, initial, obs, den, x, y, mode):
    masks = {
        "west": x < -72, "east": x > 160, "north": y < -46, "south": y > 124,
        "near": (x > -72) & (y > -140) & (x < 135) & (y < 140),
        "outside": (x < -72) | (y < -140) | (x > 135) | (y > 140),
    }
    keep = masks.get(mode, True) & (den >= .26) & (x % 3 == 0) & (y % 3 == 0)
    weights = den[keep].astype(float)
    weights /= weights.sum()
    scaled = obs[keep]-np.dot(weights, obs[keep])
    scaled = scaled*weights/np.sqrt(np.dot(weights, scaled*scaled))
    xy = np.stack([x[keep], y[keep]])

    def objective(beta):
        t, matrix = transform(beta)
        coords = matrix@xy+t[:, None]
        mod = ndimage.map_coordinates(scene, coords[::-1], order=1, prefilter=False)
        residual = mod-np.dot(mod, weights)
        return -float(np.dot(residual, scaled)/np.sqrt(np.dot(weights, residual*residual)))

    result = optimize.minimize(
        objective, [*initial, *np.zeros(PARAMETERS[mode]-2)], method="L-BFGS-B",
        options={"ftol": 1e-10, "eps": 1e-5, "maxiter": 35})
    require(result.success, f"Convergence failed for {mode}")
    return dict(components=np.round(result.x, 6).tolist(), n=len(weights), r=rounded(-result.fun, 8))


def fit_all(dem, pic):
    # A simple brightness proxy using relative elevation and slope. No assumption
    # that the publisher used the same data or the same visualization algorithm.
    scene = dem-ndimage.gaussian_filter(dem, 4)-1.2*np.hypot(*np.gradient(dem))
    data = samples(pic)
    xy, rho = search(scene, *data)
    return dict(coarse_xy=xy.tolist(), coarse_r=rho,
                fits={k: fit(scene, xy, *data, k) for k in PARAMETERS})


def rim_centres():
    """Centres of older mapped Hōei craters. Straight joins fill arc gaps."""
    lines = crater_rims(include_hoei=True)
    first = lines[82]
    ends = [lines[85][0], lines[110][-1]]
    i, j = [min(range(len(first)), key=lambda k: distance(end, first[k])) for end in ends]
    require((i, j) == (6, 86), "Unexpected joins for the second rim")
    second = lines[85]+lines[141][::-1]+lines[110]+first[j:i-1:-1]
    third = lines[113]+lines[64]+lines[141]
    return {"I": centre(first), "II": centre(second), "III": centre(third)}


def check_points(fits):
    px = locations(fits["similarity"]["components"])
    px.update({k: grid(*p) for k, p in rim_centres().items()})
    return px


def neighbours(points):
    for x, y in points.values():
        col, row = math.floor(x), math.floor(y)
        for r in range(row, row+2):
            for c in range(col, col+2):
                yield r, c


def altitude(cells, p):
    x, y = p
    col, row = math.floor(x), math.floor(y)
    return sum((1-abs(x-c))*(1-abs(y-r))*cells[f"{r},{c}"]
               for r in range(row, row+2) for c in range(col, col+2))


def replay(pdf, folder):
    from benchmarks.pacific_hoei_visual import pages
    pic = np.array(dict(pages(pdf, PAPER["sha256"], PAGE))[3], dtype=np.float32)
    verify_marks(pic)
    paths = {(x, y): folder/f"dem-14-{x}-{y}.txt" for y in Y for x in X}
    tiles = {URL.format(x=x, y=y): sha256(p.read_bytes()).hexdigest() for (x, y), p in paths.items()}
    dem = np.block([[np.loadtxt(paths[x, y], delimiter=",") for x in X] for y in Y])
    require(dem.shape == (768, 1024) and np.isfinite(dem).all(), "Check GSI tile mosaic")
    data = fit_all(dem, pic)
    return dem, dict(
        article=PAPER, page=353, figure="1c", native_l8_sha256=PAGE[3][1],
        attribution="Sampled from the Geospatial Information Authority of Japan 10 m DEM",
        source=INDEX, z=14, origin_tile_xy=[X.start, Y.start], tiles=tiles,
        indexing="Mosaic row,column from top left at zero. x east, y south.",
        **data,
    )


def sampled(dem, fits):
    return {f"{r},{c}": float(dem[r, c]) for r, c in sorted(set(neighbours(check_points(fits))))}


def verify_sources(pdf, folder, receipt):
    dem, result = replay(pdf, folder)
    for key, value in result.items():
        if key != "fits":
            require(receipt[key] == value, f"Check map replay {key}")
    for mode, actual in result["fits"].items():
        expected = receipt["fits"][mode]
        require(actual["n"] == expected["n"] and abs(actual["r"]-expected["r"]) < .0001 and
                np.allclose(actual["components"], expected["components"], atol=.02, rtol=0),
                f"Check map replay {mode}")
    require(sampled(dem, receipt["fits"]) == receipt["cells_m"], "Unexpected local relief")


def alignments(fits):
    main = locations(fits["similarity"]["components"])
    for mode in PARAMETERS:
        fit_record = fits[mode]
        beta = fit_record["components"]
        require(len(beta) == PARAMETERS[mode], f"Unexpected fit {mode}")
        xy = locations(beta)
        lon, lat = ll(xy["opening"])
        distance_m = {k: distance(ll(xy[k]), ll(other)) for k, other in main.items()}
        _, a = transform(beta)
        yield dict(mode=mode, n=fit_record["n"], r=fit_record["r"],
                   opening_lon=rounded(lon, 7), opening_lat=rounded(lat, 7),
                   opening_shift_m=rounded(distance_m["opening"], 2),
                   max_shift_m=rounded(max(distance_m.values()), 2),
                   px_per_km=rounded(SCALE_BAR/np.linalg.norm(a[:, 0]), 2),
                   x_clockwise_deg=rounded(math.degrees(math.atan2(a[1, 0], a[0, 0])), 3))


def station_checks(sites):
    survey = records()
    require(np.array_equal(kml_ll(survey[60]), ROUGH_TIE), "Unexpected initial MK2 coordinate")
    old = {r["place"]: kml_ll(r) for r in read_csv(MK85)}
    measures = {r["mark"]: r for r in read_csv(POSITIONS)}
    for assigned in ("MK2", "MK4", "MK5", "Loc4", "Loc5"):
        p = sites[assigned]
        others = {f"KML{k}": kml_ll(survey[k]) for k in (40, 60, 61, 62)}
        others.update({f"1985-{k}": old[k] for k in ("MK2", "MK4_northwest", "MK4_southeast", "MK5")})
        others.update({k: sites[k] for k in ("MK2", "MK4", "MK5", "Loc4", "Loc5") if k != assigned})
        for mark in ("B060", "B065", "B067"):
            row = measures[mark]
            others[f"{mark}-station"] = kml_ll(row)
            for tag, prefix in (("published", "original_"), ("block", "block_")):
                others[f"{mark}-{tag}"] = float(row[prefix+"lon"]), float(row[prefix+"lat"])
        for name, other in others.items():
            yield dict(baba=assigned, comparison=name,
                       comparison_lon=rounded(other[0], 7), comparison_lat=rounded(other[1], 7),
                       distance_m=rounded(distance(p, other), 2))


def mapped(positions, cells):
    ref = ll(positions["opening"])
    for name, p in positions.items():
        lon, lat = ll(p)
        yield dict(symbol=name, longitude=rounded(lon, 7), latitude=rounded(lat, 7),
                   x_cell=rounded(p[0], 4), y_cell=rounded(p[1], 4),
                   elevation_m=rounded(altitude(cells, p), 2), to_opening_m=rounded(distance(ref, (lon, lat)), 2))


def build(pdf=None, folder=None):
    for path, digest in DIGESTS.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Source changed at {path}")
    receipt = json.loads(RECEIPT.read_bytes())
    require(receipt["article"] == PAPER and receipt["native_l8_sha256"] == PAGE[3][1], "Check source version")
    if pdf is not None or folder is not None:
        require(pdf is not None and folder is not None, "Map replay needs both --article and --tiles")
        verify_sources(pdf, folder, receipt)
    fits = receipt["fits"]
    points = check_points(fits)
    sites = {k: ll(p) for k, p in points.items()}
    tables = {
        "alignments.csv": list(alignments(fits)),
        "symbols.csv": list(mapped(points, receipt["cells_m"])),
        "distances.csv": list(station_checks(sites)),
    }
    files = {OUTPUT/k: as_csv(rows) for k, rows in tables.items()}
    meta = dict(sources_sha256={p.name: h for p, h in DIGESTS.items()} | {KMZ: SOURCES[KMZ]},
                selection="similarity", origin_lon_lat=ROUGH_TIE.tolist(),
                coarse_search_radius_cells=50, scale_bar_px=SCALE_BAR, axes="x east and y south",
                tables_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"map-provenance.json"] = json_bytes(meta)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--article", type=Path)
    parser.add_argument("--tiles", type=Path)
    args = parser.parse_args()
    for path, data in build(args.article, args.tiles).items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
