"""Transfer Tsuya's 1955 locator map by matching terrain orientation.

All angles have period pi. The local printed line field is compared with
level sets of the modern GSI DEM. Source stations do not enter the objective.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage as ndi, optimize

from benchmarks.european_airfall import read_csv
from benchmarks.pacific_fuji_sources import FOLDER, centre, crater_rims
from benchmarks.pacific_hoei_baba_map import INDEX, distance, neighbours, rounded
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, require

SOURCE = BASE/"tsuya-1955"
OUTPUT = REVIEW/"tsuya-1955"
CONTROLS = SOURCE/"controls.json"
TRACE = SOURCE/"traces.json"
TERRAIN = SOURCE/"terrain.json"
FIG4 = SOURCE/"fig4.csv"
RIMS = FOLDER/"Fuji_craters.zip"
DIGESTS = {
    CONTROLS: "398e80be54fe8fd8762a7d3ce1d9a16b35a006a0663dee5a06807c8cd7347418",
    TRACE: "95196c402a80c10d0b014a50ecd995cdb668d160973b71e037610a36af903060",
    FIG4: "7e67f5b361486fcaf4bc6a14f190569506f303d4aec10e3fb45bfb072def0c8d",
    RIMS: "12d52a5417e2c8a2d9c3ee0212992d54f7dde665d2f9fee7bddff320817bfa95",
    TERRAIN: "14d62cbddc488cc7e142f74c92bc11710e177067c9732b78f6dfc61fe6a9e03c",
}
X, Y = range(7252, 7260), range(3232, 3238)
WIDTH = 2**21
ORIGIN = np.array([X.start, Y.start])*256+.5
URL = "https://cyberjapandata.gsi.go.jp/xyz/dem/13/{x}/{y}.txt"
MODES = ("frame", "shore", "similarity", "affine", "no_lake", "west", "east",
         "south", "north", "without_eastern_plain", "without_summit")


def check(files):
    for path, expected in files.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Check {path.name}")


def controls():
    check({CONTROLS: DIGESTS[CONTROLS]})
    return json.loads(CONTROLS.read_bytes())


def page(path, n):
    """Render a grayscale proof for visual and digital checks, without archiving the image."""
    info = controls()
    check({path: info["paper"]["sha256"]})
    target = info["pages"][str(n)]
    with TemporaryDirectory() as tmp:
        prefix = Path(tmp)/"proof"
        subprocess.run(["pdftoppm", "-r", "400", "-f", str(n), "-l", str(n), "-singlefile",
                        "-gray", str(path), str(prefix)], check=True)
        with Image.open(prefix.with_suffix(".pgm")) as image:
            proof = image.transpose(Image.Transpose.ROTATE_270) if target["turn_clockwise"] else image
            require(list(proof.size) == target["size"] and sha256(proof.tobytes()).hexdigest() == target["sha256"],
                    f"Check PDF rendering at page {n}")
            return np.asarray(proof, float)


def grid(lon, lat):
    return np.array([WIDTH*(lon+180)/360,
                     WIDTH*(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2])-ORIGIN


def lonlat(p):
    x, y = np.asarray(p)+ORIGIN
    return np.array([x*360/WIDTH-180, np.degrees(np.arctan(np.sinh(np.pi*(1-2*y/WIDTH))))])


def scales(p):
    return np.array([distance(lonlat(p), lonlat(p+d)) for d in np.eye(2)])


def seed(fig):
    """Start at the GSJ OFR 777 inner summit rim, using the 4 km bar."""
    summit = grid(*centre(crater_rims()[56]))
    left, right = fig["bar_4000m_x"]
    factor = (4000/(right-left))/scales(summit)
    return dict(summit=summit, centre=np.array(fig["summit"]), factor=factor,
                lake=np.array(fig["shore_xy"]), angle=fig["angle_ratio"]*1000)


def start(info, n):
    r = info["angle"]
    return np.r_[info["summit"], [0., r] if n == 4 else [0., -r, r, 0.]]


def matrix(beta):
    v = np.array(beta[2:])
    if len(v) == 2:
        v = np.array([v[0], -v[1], v[1], v[0]])
    return np.eye(2)+v.reshape(2, 2)/1000


def positions(beta, info, pixels):
    xy = (np.asarray(pixels)-info["centre"])*info["factor"]
    return np.asarray(beta[:2])+(matrix(beta)@xy.T).T


def gradients(dem, proof):
    """Smoothed gradient outer products. Retain weak responses on flat ground."""
    gy, gx = np.gradient(ndi.gaussian_filter(dem, .95))
    field = np.array([gx*gx, gy*gy, gx*gy])/(gy*gy+gx*gx+.4)
    py, px = np.gradient(ndi.gaussian_filter(proof, .9))
    strength = py*py+px*px+2
    ink = np.array([(px*px-py*py)/strength, 2*py*px/strength])
    return field, ndi.gaussian_filter(ink, (0, 5, 5))


def oriented(beta, xy, ink, field):
    """Compare axial orientations by cos(2 angle), attenuated by local contrast."""
    m = matrix(beta)
    yx = (beta[:2, None]+m@xy)[::-1]
    i, j, k = [ndi.map_coordinates(channel, yx, order=1, prefilter=False) for channel in field]
    a, b, c, d = m.ravel()
    # Pull back the sampled gradient tensor through the residual map transform.
    xx = a*a*i+2*a*c*k+c*c*j
    yy = b*b*i+2*b*d*k+d*d*j
    cross = a*b*i+(a*d+b*c)*k+c*d*j
    return ((xx-yy)*ink[0]+2*cross*ink[1])*(i+j)/np.maximum(1.e-7, xx+yy)


def samples():
    x, y = np.meshgrid(np.arange(959, 3291, 17), np.arange(608, 2087, 17))
    keep = ~((y > 1900) & (x < 1460))
    x, y = x[keep], y[keep]
    masks = dict(all=np.ones_like(x, bool), no_lake=(x < 1950) | (x > 2590) | (y > 855),
                 west=x < 1990, east=x >= 1990, north=y < 1345, south=y >= 1345,
                 without_eastern_plain=x < 2670, without_summit=x > 1340)
    return x, y, masks


def shoreline(dem):
    groups, _ = ndi.label(dem == 980.5)
    water = groups == np.bincount(groups.ravel())[1:].argmax()+1
    bank = water ^ ndi.binary_erosion(water)
    return ndi.distance_transform_edt(~bank), water


def shore_distances(beta, info, bank):
    yx = positions(beta, info, info["lake"]).T[::-1]
    return ndi.map_coordinates(bank, yx, order=1)*np.mean(scales(info["summit"]))


def lake_alignment(info, bank):
    def residual(beta):
        summit = info["summit"]
        return np.r_[shore_distances(beta, info, bank), 2*(beta[:2]-summit)*scales(summit)]

    result = optimize.least_squares(residual, start(info, 4), x_scale=10, max_nfev=120)
    require(result.success, "Check summit and lake alignment")
    return result.x


def estimate(dem, proof, info, bank):
    field, ink = gradients(dem, proof)
    x, y, masks = samples()
    xy = np.stack([x-info["centre"][0], y-info["centre"][1]])*info["factor"][:, None]
    values = ink[:, y, x]
    surfaces = [ndi.gaussian_filter(field, (0, s, s)) for s in (7, 2., .5)]
    results = {}
    for key in MODES:
        use = masks.get(key, masks["all"])
        beta = start(info, 4 if key == "similarity" else 6)
        if key == "shore":
            beta = lake_alignment(info, bank)
        elif key in masks:
            # Controlled deletions with the same initial point. Not blind estimates.
            beta = np.asarray(results["affine"]["beta"])
        if key not in ("frame", "shore"):
            subset, picks = values[:, use].copy(), xy[:, use].copy()
            for scene in surfaces:
                fit = optimize.minimize(lambda b: -oriented(b, picks, subset, scene).mean(), beta,
                                        method="L-BFGS-B", options={"ftol": 1.e-10, "eps": .001, "gtol": 2.e-6})
                require(fit.success, f"Orientation fit failed at {key}")
                beta = fit.x
        score = oriented(beta, xy, values, surfaces[-1])
        results[key] = dict(beta=beta.round(5).tolist(), score=rounded(score.mean(), 6),
                            train=rounded(score[use].mean(), 6),
                            hold=None if use.all() else rounded(score[~use].mean(), 6),
                            shore=rounded(np.mean(shore_distances(beta, info, bank)), 1),
                            det=rounded(np.linalg.det(matrix(beta)), 6))
    return results


def stations():
    rows = read_csv(FIG4)
    require([int(r["number"]) for r in rows] == list(range(1, 29)), "Check Figure 4 order")
    return np.array([[float(r[c]) for c in ("x", "y")] for r in rows])


def cells(field, xy):
    return {f"{r},{c}": float(field[r, c]) for r, c in sorted(set(neighbours(dict(enumerate(xy)))))}


def load_dem(folder):
    tiles = {(x, y): folder/f"dem-13-{x}-{y}.txt" for x in X for y in Y}
    receipts = {URL.format(x=x, y=y): sha256(p.read_bytes()).hexdigest() for (x, y), p in tiles.items()}
    dem = np.block([[np.loadtxt(tiles[x, y], delimiter=",") for x in X] for y in Y])
    require(dem.shape == (1536, 2048) and np.isfinite(dem).all(), "Check GSI mosaic")
    return dem, receipts


def receipt(dem, tiles, info, estimates, bank, water):
    """Archive interpolation neighbours for offline checks. No map images."""
    beta = estimates["affine"]["beta"]
    shore = np.vstack([positions(r["beta"], info, info["lake"]) for r in estimates.values()])
    return dict(source=INDEX, provider="Geospatial Information Authority of Japan", layer="DEM 10 m",
                z=13, origin_tile_xy=[X.start, Y.start], tiles=tiles,
                summit_xy=info["summit"].tolist(), factor=info["factor"].tolist(), water_pixels=int(water.sum()),
                fits=estimates, cells_m=cells(dem, positions(beta, info, stations())),
                shore_distance_cells=cells(bank, shore))


def verify_native(article, tiles, info, saved):
    dem, receipts = load_dem(tiles)
    require(saved["tiles"] == receipts, "Check GSI 13 tile versions")
    proof = page(article, 21)
    for i, rec in enumerate(read_csv(FIG4), 1):
        x, y = int(rec["x"]), int(rec["y_approx"])
        if rec["historical_cm"]:
            require(proof[y-16:y+17, x-27:x+28].min() < 170, f"Check parenthesis {i}")
        else:
            values = np.percentile(proof[y-6:y+13, x-12:x+12], 84, axis=1)
            require(y-6+int(values.argmin()) == int(rec["y"]), f"Check fraction bar {i}")
    bank, water = shoreline(dem)
    recalculated = receipt(dem, receipts, info, saved["fits"], bank, water)
    for key, value in recalculated.items():
        if key != "fits":
            require(value == saved[key], f"Check terrain record {key}")
    fitted = estimate(dem, proof, info, bank)
    for name, row in fitted.items():
        for k, v in row.items():
            expected = saved["fits"][name][k]
            if v is None:
                require(expected is None, f"Unexpected split {name}")
            else:
                tol = {"beta": .06, "shore": 2., "det": .0005}.get(k, .0001)
                require(np.allclose(v, expected, rtol=0., atol=tol), f"Registration drift in {name}, {k}")
