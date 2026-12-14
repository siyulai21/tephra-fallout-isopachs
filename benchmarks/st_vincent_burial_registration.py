"""Test Cole 4a and Gueugneau 1c against pre-existing terrain without any station ties."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.optimize import least_squares
from scipy.signal import correlate

from benchmarks import st_vincent_sources as src
from benchmarks.st_vincent_crater import EAST, NORTH, STEP, terrain

AUDIT = src.AUDIT / "burial"
SOURCE = src.SRC / "burial"
PLAN = AUDIT / "PLAN.md"
PLAN_HASH = "a1cc0ceacc5ebc2668a35d27c0c1c1b93ce7fbd686dd8be0fe5194f48f9be553"
REGISTRATION = AUDIT / "registration.json"
MARKS = SOURCE / "marks.csv"
MARK_HASH = "3ecf951f81c6e78d6c56017860f2d74c3ff996e53fe0a8d11282f6c898c07b69"
PLATES = {
    "C4": ("seq21-uea.pdf", 1529578, 572439, "7feccfa4de4702711e09047df4a308afb49dc95a360c5c7ab4c937bd9925fd24"),
    "G1": ("pdc21-1.pdf", 455028, 354292, "c6e491942d29eaf9f788e2a7ebb72c82a63617341edb2b9d353e36af30f5fde1"),
    "C5": ("seq21-uea.pdf", 2102194, 638898, "fefcb2945ad0eefb0f1885aaa0b8b96938cfc7913eaa401336becee69d8ce1ea"),
}
# First and last pixel centres included. The last quantity is pixels per metre.
CROPS = {"C4": (36, 915, 569, 1184, 514/4000), "G1": (23, 1284, 588, 1535, 686/4000)}
# Auxiliary artwork rectangles. Do not search them for mapped currents.
EXCLUDE = {"C4": [(230, 787, 1136, 1184), (36, 229, 1167, 1184), (788, 915, 1167, 1184)],
           "G1": [(32, 370, 1317, 1518), (405, 1218, 1458, 1512), (23, 1284, 1516, 1535)]}
CUTS = (10, 15, 20, 65, 90, 115)


def check(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Changed record {path.name}")
    return payload


def raw(cache, name):
    digest = next(r["sha256"] for r in src.manifest() if r["file"] == name)
    return check(cache / name, digest)


def plate(cache, key):
    filename, at, size, digest = PLATES[key]
    image = raw(cache, filename)[at:at+size]
    if sha256(image).hexdigest() != digest:
        raise ValueError(f"Changed source JPEG at {key}")
    return Image.open(BytesIO(image)).convert("RGB")


def origin(key):
    x0, x1, y0, y1, _ = CROPS[key]
    return (x0+x1)/2, (y0+y1)/2


def coarse(z, q, key):
    """Same translation search as the vent comparison, retaining a separated second peak."""
    x0, x1, y0, y1, scale = CROPS[key]
    u, v = origin(key)
    xs = np.arange(x0+2, x1-1, STEP*scale)
    ys = np.arange(y0+2, y1-1, STEP*scale)
    sample = nd.map_coordinates(q, np.meshgrid(ys, xs, indexing="ij"), order=1)
    target = nd.gaussian_filter(sample, .9)-nd.gaussian_filter(sample, 2.8)
    target -= target.mean()
    dy, dx = np.gradient(nd.gaussian_filter(z, 1), STEP)
    normal = (1+dy**2+dx**2)**-.5
    score = 0
    for shade in (dx*normal, dy*normal):
        band = shade-nd.gaussian_filter(shade, 2.8)
        dot = correlate(band, target, mode="valid")
        sums = correlate(band**2, np.ones_like(target), mode="valid").clip(0)
        score += dot**2/(sums*np.sum(target**2)+1e-12)

    def point(array):
        j, i = np.unravel_index(array.argmax(), array.shape)
        return (EAST+i*STEP+(u-xs[0])/scale, NORTH-j*STEP-(v-ys[0])/scale), array[j, i], i, j

    best, peak, i, j = point(score)
    yy, xx = np.indices(score.shape)
    other, secondary, _, _ = point(np.where(((xx-i)**2+(yy-j)**2)*STEP**2 > 500**2, score, -1))
    if secondary < 0 or peak <= 0:
        raise ValueError("No valid translation comparison")
    return best, dict(coarse=np.round(best, 2).tolist(), peak=round(float(peak), 7),
                      other=np.round(other, 2).tolist(), second=round(float(secondary), 7),
                      separated=bool(secondary < .9*peak))


def solve(a, b, target, shade, initial):
    """Use physical units for origins, and avoid steps that would change with UTM offsets."""
    def residual(p):
        e, n, xx, xy, yx, yy, gain = p
        east = e+xx*a+xy*b
        north = n+yx*a+yy*b
        prediction = nd.map_coordinates(shade, [(NORTH-north)/STEP, (east-EAST)/STEP], order=1)
        return gain*prediction-target

    def jacobian(p):
        steps = np.array([.04, .04, 1e-5, 1e-5, 1e-5, 1e-5, .01])
        return np.column_stack([(residual(p+h)-residual(p-h))/(2*s)
                                for h, s in zip(np.diag(steps), steps, strict=True)])

    fit = least_squares(residual, [*initial, 1, 0, 0, 1, 93], jac=jacobian, loss="soft_l1", f_scale=10,
                        x_scale=[40, 40, .01, .01, .01, .01, 50], max_nfev=50)
    corr = float(np.corrcoef(target, target+fit.fun)[0, 1])
    matrix = fit.x[2:6].reshape(2, 2)
    scale = np.linalg.svd(matrix, compute_uv=False)
    shift = dist(initial, fit.x[:2])
    positive = bool(np.linalg.det(matrix) > 0)
    ok = fit.success and corr >= .50 and scale[0] <= 1.12 and scale[1] >= .88 and shift <= 120 and positive
    return dict(n=len(a), converged=bool(fit.success), positive=positive, correlation=round(corr, 4),
                scales=np.round(scale, 5).tolist(), shift_m=round(shift, 2), retained=bool(ok),
                xy_m=np.round(fit.x[:2], 2).tolist(), matrix=np.round(matrix, 6).tolist(),
                gain=round(float(fit.x[-1]), 3))


def register(z, pixels, key):
    x0, x1, y0, y1, scale = CROPS[key]
    u, v = origin(key)
    q = pixels.mean(axis=2)
    initial, diagnostics = coarse(z, q, key)
    y, x = np.mgrid[y0+13:y1-12:6, x0+13:x1-12:6]
    target = (nd.gaussian_filter(q, 23*scale)-nd.gaussian_filter(q, 89*scale))[y, x]
    dy, dx = np.gradient(nd.gaussian_filter(z, .56), STEP)
    shade = (dx-dy+1.4)*(1+dx**2+dy**2)**-.5
    shade = nd.gaussian_filter(shade, .9)-nd.gaussian_filter(shade, 4.45)
    a, b = (x-u)/scale, (v-y)/scale
    masks = {}
    for name, eligible in [("grey", np.ptp(pixels, axis=2) < 11), ("pink", strength(pixels) < 90)]:
        eligible = eligible & (q < 246) & (q > 16)
        support = nd.uniform_filter(eligible.astype(float), 13)
        keep = eligible[y, x] & (support[y, x] > .7)
        masks[name] = keep
        if name == "grey":
            for lo, hi, values in [("west", "east", x), ("north", "south", y)]:
                mid = np.median(values[keep])
                masks[lo], masks[hi] = keep & (values < mid), keep & (values >= mid)
    fits = {k: solve(a[t], b[t], target[t], shade, initial) for k, t in masks.items()}
    used = [k for k, fit in fits.items() if fit["retained"]]
    stable = diagnostics["separated"] and "grey" in used and len(set(used)-{"grey", "pink"}) >= 2
    spread = max((dist(fits[k]["xy_m"], fits["grey"]["xy_m"]) for k in used), default=None)
    return dict(**diagnostics, fits=fits, used=used, eligible=stable,
                centre_spread_m=round(spread, 2) if spread is not None else None)


def strength(pixels):
    """Combined red screen. Convert before subtracting to avoid unsigned wraparound."""
    r, g, b = np.moveaxis(pixels.astype("int16"), -1, 0)
    return r-np.maximum(g, b)


def categories(pixels, key):
    """Store thresholds only. No basemap, imagery or inference of a physical boundary."""
    x0, x1, y0, y1, _ = CROPS[key]
    data = strength(pixels)
    values = np.searchsorted(CUTS, data, side="right").astype("uint8")
    for left, right, top, bottom in EXCLUDE[key]:
        values[top:bottom+1, left:right+1] = 255
    return values[y0:y1+1, x0:x1+1]


def build(cache, write=False):
    check(PLAN, PLAN_HASH)
    check(MARKS, MARK_HASH)
    z = terrain(raw(cache, "demcop.tif"))
    all_maps = {}
    for key in CROPS:
        pixels = np.asarray(plate(cache, key))
        result = register(z, pixels, key)
        values = categories(pixels, key)
        path = SOURCE / f"{key}-classes.png"
        if write:
            Image.fromarray(values).save(path)
        if not np.array_equal(np.asarray(Image.open(path)), values):
            raise ValueError(f"Inconsistent screen at {key}")
        all_maps[key] = dict(**result, categories_sha256=sha256(values.tobytes()).hexdigest())
        print(key, result, flush=True)
    payload = src.json_bytes(dict(plan=PLAN_HASH, marks=MARK_HASH, maps=all_maps))
    if write:
        REGISTRATION.write_bytes(payload)
    elif payload != REGISTRATION.read_bytes():
        raise ValueError("Different map registration")
    return all_maps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    build(args.cache, args.write)
