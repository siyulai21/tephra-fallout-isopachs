"""Check the published 2021 St Vincent vent positions against georeferenced terrain.

No upper-air or fallout observations enter the matches. The raster and PDF
inputs stay in the external source cache. Positions are in WGS84 / UTM 20N.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy import ndimage as nd
from scipy.optimize import least_squares
from scipy.signal import correlate

from benchmarks.st_vincent_sources import AUDIT, VENT, json_bytes, upstream

EAST, NORTH, STEP = 690010, 1478990, 20
LL = Transformer.from_crs(32620, 4326, always_xy=True)
XY = Transformer.from_crs(4326, 32620, always_xy=True)
# Physical EPSG:32620 alternatives, rounded to tens of metres. The model uses VENT.
RADAR = {"radar-3": (696620, 1474590), "radar-7": (696710, 1474540)}
PLATES = {
    # PDF byte offsets, byte lengths, raw JPEG digests. Pixel centres use
    # integer indices with the top left at (0, 0), x right and y down.
    "G3": ("pdc21-1.pdf", 1512017, 386301, "c0a76ab878dcc381646be66bfaf12e13032fc0b57be398c75e04a5b5e2101dd8"),
    "G7": ("pdc21-1.pdf", 2778737, 269894, "aceb6e9f050cb23f58cbd015c4ccb1b6e77b91efb20590fab4e187221475e314"),
    "F1": ("esp21-pearl.pdf", 354024, 81796, "cb8a37136f394f5c5dcd660cadeddae00096fd94279c97ca5d397885f43df452"),
    "C2": ("seq21-uea.pdf", 452788, 273824, "8c82cf26234886e03014bfef7e1d29d6754b345caef310c603960ee4d6bf9f9f"),
    "C3": ("seq21-uea.pdf", 726789, 802268, "a54433a5fd69dfce6b0834d884d6e6b808f15eac2ca30a331742a1650aaf90ec"),
    "C10": ("seq21-uea.pdf", 3766332, 267059, "0a92a6f556baf94b3c44d3874f7687ebe8e805c526436af3d057b80e4c6d53df"),
    "J9": ("joseph2022.pdf", 6081671, 495483, "2d041cbfa00b5dfe7e4968436ed1951487d32d0b82b3630f9b06a54e78580238"),
}
# Analysis windows x0,x1,y0,y1, centre picks and graphical scale in px/m.
CROPS = {
    "G3": (440, 1268, 58, 685, 1023, 210, .109),
    "G7": (81, 1382, 29, 794, 900, 296.5, .1445),
}


def jpeg(inputs, key):
    source, offset, length, digest = PLATES[key]
    data = inputs[source][offset:offset + length]
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Check native JPEG in {source} for {key}")
    return data


def terrain(payload):
    """Resample a point-registered 1 arcsec GLO-30 tile at 20 m UTM pixel centres."""
    with Image.open(io.BytesIO(payload)) as raster:
        if (raster.size != (3600, 3600) or raster.tag_v2[33922] != (0, 0, 0, -62, 14, 0)
                or raster.tag_v2[33550] != (1 / 3600, 1 / 3600, 0)):
            raise ValueError("Recheck Copernicus DEM tie point or scale")
        dem = np.asarray(raster, float)
    y, x = np.indices((450, 550))
    lon, lat = LL.transform(EAST + x * STEP, NORTH - y * STEP)
    heights = nd.map_coordinates(dem, [(14 - lat) * 3600, (lon + 62) * 3600], order=1)
    if not np.all(np.isfinite(heights)) or heights.min() < 0 or not 1200 < heights.max() < 1300:
        raise ValueError("Check DEM coverage and vertical units")
    return heights


def translation(z, q, crop):
    """Global 20 m translation search from shading texture, allowing either light direction."""
    x0, x1, y0, y1, u, v, scale = crop
    xs = np.arange(x0 + 2, x1 - 2, STEP * scale)
    ys = np.arange(y0 + 2, y1 - 2, STEP * scale)
    sample = nd.map_coordinates(q, np.meshgrid(ys, xs, indexing="ij"), order=1)
    target = nd.gaussian_filter(sample, .9) - nd.gaussian_filter(sample, 2.8)
    target -= target.mean()
    dy, dx = np.gradient(nd.gaussian_filter(z, 1), STEP)
    normal = (1 + dy**2 + dx**2)**-.5
    score = 0
    for shade in (dx * normal, dy * normal):
        band = shade - nd.gaussian_filter(shade, 2.8)
        dot = correlate(band, target, mode="valid")
        sums = correlate(band**2, np.ones_like(target), mode="valid").clip(0)
        score += dot**2 / (sums * np.sum(target**2) + 1e-12)
    j, i = np.unravel_index(score.argmax(), score.shape)
    return EAST + i * STEP + (u - xs[0]) / scale, NORTH - j * STEP - (v - ys[0]) / scale


def match(z, data, key):
    """Independent robust local affine check on monochrome patches and opposite halves."""
    crop = CROPS[key]
    x0, x1, y0, y1, u, v, scale = crop
    pixels = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), float)
    q = pixels.mean(axis=2)
    initial = translation(z, q, crop)
    grey = (np.ptp(pixels, axis=2) < 11) & (q < 246) & (q > 16)
    support = nd.uniform_filter(grey.astype(float), 13)
    y, x = np.mgrid[y0 + 13:y1 - 13:6, x0 + 13:x1 - 13:6]
    good = (support[y, x] > .70) & grey[y, x]
    y, x = y[good], x[good]
    target = (nd.gaussian_filter(q, 23 * scale) - nd.gaussian_filter(q, 89 * scale))[y, x]
    dy, dx = np.gradient(nd.gaussian_filter(z, .56), STEP)
    # NW illumination with the raster y axis pointing south.
    shade = (dx - dy + 1.4) * (1 + dx**2 + dy**2)**-.5
    shade = nd.gaussian_filter(shade, .9) - nd.gaussian_filter(shade, 4.45)
    a, b = (x - u) / scale, (v - y) / scale
    masks = {"all": np.ones_like(x, bool), "west": x < np.median(x), "east": x >= np.median(x),
             "north": y < np.median(y), "south": y >= np.median(y)}
    fitted = {}
    for name, mask in masks.items():
        def residual(p):
            e, n, xx, xy, yx, yy, gain = p
            east = e + xx * a[mask] + xy * b[mask]
            north = n + yx * a[mask] + yy * b[mask]
            model = nd.map_coordinates(shade, [(NORTH - north) / STEP, (east - EAST) / STEP], order=1)
            return gain * model - target[mask]
        fit = least_squares(residual, [*initial, 1, 0, 0, 1, 93],
                            x_scale=[40, 40, .01, .01, .01, .01, 50],
                            loss="soft_l1", f_scale=10, max_nfev=50)
        corr = np.corrcoef(target[mask], target[mask] + fit.fun)[0, 1]
        if not fit.success or corr < .6 or hypot(*np.subtract(initial, fit.x[:2])) > 50:
            raise ValueError(f"Review map registration for {key} {name}")
        fitted[name] = dict(patches=int(mask.sum()), east_m=round(fit.x[0], 1), north_m=round(fit.x[1], 1),
                            affine=np.round(fit.x[2:6], 4).tolist(), correlation=round(corr, 3))
    e, n = fitted["all"]["east_m"], fitted["all"]["north_m"]
    estimates = {name: hypot(f["east_m"] - e, f["north_m"] - n) for name, f in fitted.items()}
    if hypot(*np.subtract(RADAR[f"radar-{key[-1]}"], (e, n))) > 8:
        raise ValueError(f"Revisit adopted rounded centre for {key}")
    return dict(pixel_xy=[u, v], px_per_m=scale, coarse_xy_m=np.round(initial, 1).tolist(),
                robust=fitted, furthest_half_shift_m=round(max(estimates.values()), 1))


def other_positions():
    # F1 longitude ticks every 2 arcmin starting at 61°22′ W. Latitude 13°24′ N down.
    fx = [74, 181, 288, 395, 502, 608.5, 715.5, 822.5, 929]
    fy = [32, 141.5, 250.5, 360, 469.5, 579, 688, 797.5, 907, 1016.5]
    lon = np.polyval(np.polyfit(fx, -61 - np.arange(22, 5, -2) / 60, 1), 673.5)
    lat = np.polyval(np.polyfit(fy, 13 + np.arange(24, 5, -2) / 60, 1), 229)
    # J9 registration from the side ticks 13°20'10"–13°19'40", top and bottom
    # 61°11'20"–61°11'00". Allow the very small image grid rotation.
    controls = []
    for x1, x2, sec in ((365, 375, 20), (733, 743.5, 10), (1103, 1113, 0)):
        controls.extend(([x1, 41, -61 - 11 / 60 - sec / 3600], [x2, 1459, -61 - 11 / 60 - sec / 3600]))
    jx, jy, jl = np.array(controls).T
    pos = [837.5, 813.5, 1]
    jlon = pos @ np.linalg.lstsq(np.c_[jx, jy, np.ones_like(jx)], jl, rcond=None)[0]
    controls = []
    for y1, y2, sec in ((283, 272, 10), (659, 649, 0), (1036, 1026, -10), (1414, 1403, -20)):
        controls.extend(([42, y1, 13 + 20 / 60 + sec / 3600], [1460, y2, 13 + 20 / 60 + sec / 3600]))
    jx, jy, jl = np.array(controls).T
    jlat = pos @ np.linalg.lstsq(np.c_[jx, jy, np.ones_like(jx)], jl, rcond=None)[0]
    # The S2 triangle denotes the volcano. Use the mid-height of the red mark,
    # calibrating the otherwise unnumbered x ticks via S1 points 1 and 9 in U2.
    easting = 689991 + (537 - 385) * (703963 - 689991) / (677 - 385)
    northing = 1470000 + (345.5 - 230) * 15000 / (659 - 345.5)
    return {"PEST": VENT, "F1_2021_crater": XY.transform(lon, lat),
            "S2_volcano": (easting, northing), "J9_effusive_vent": XY.transform(jlon, jlat),
            "Frey_S1_dome_sample": XY.transform(-61.18472, 13.33111), **RADAR}


def origins():
    positions = {}
    for label, (x, y) in other_positions().items():
        lon, lat = LL.transform(x, y)
        positions[label] = dict(east_m=round(x), north_m=round(y), longitude=round(lon, 7),
                                latitude=round(lat, 7), offset_from_PEST_m=round(hypot(x - VENT[0], y - VENT[1])))
    return positions


def build(inputs):
    z = terrain(inputs["demcop.tif"])
    heights = {name: round(float(z[round((NORTH - y) / STEP), round((x - EAST) / STEP)]))
               for name, (x, y) in other_positions().items()}
    return {"positions": origins(), "nearest_resampled_DSM_m": heights, "terrain_registration":
            {key: match(z, jpeg(inputs, key), key) for key in CROPS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    reference = build(upstream(args.cache, {"terrain", "map"}, args.fetch))
    out = AUDIT / "vent-registration.json"
    payload = json_bytes(reference)
    if args.write:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    if out.read_bytes() != payload:
        raise ValueError("Recheck the terrain-based vent comparison")
    print("St Vincent vent registration and alternatives verified")


if __name__ == "__main__":
    main()
