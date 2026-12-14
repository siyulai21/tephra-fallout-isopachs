"""Two published stars near the flow margin. No new observations are created.

Use --cache to recheck the paper figures and PNOA images. Publication keeps
numerical diagnostics only. Coordinates describe labels in a regional map.
They cannot locate the excavation or an individual house.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.signal import correlate
from scipy.spatial import cKDTree
import shapely

from benchmarks.tajogaite_airfall import AUDIT, GEOD, VENT, lava_footprints, read_csv
from benchmarks.tajogaite_outcrops import PROJECT

PAPERS = {
    # file, first byte and length of embedded JPEG, hash, centre search window
    "MANCHAS": ("ssfinal.pdf", 265819, 1638371, "f0ea2b921a4cde63f7c2fc4357b8787ed15eabd7d93bab105d65f7aeb62857d5",
                (418, 424, 28)),
    "TERRACE": ("magnet.pdf", 18444, 812756, "6ca4ac611a11f186171280a2a722d515225b218ac9875e5a02b7776c899f7a33",
                (597, 424, 33)),
}
RESULT = AUDIT / "profile-locations.json"


def inputs():
    rows = read_csv(AUDIT / "literature.csv")
    sources = {}
    for r in rows:
        file = None
        if r["doi"] == "10.1029/2025GL116443":
            file = "magnet.pdf"
        if r["url"].endswith("/bg-23-8319-2026.pdf"):
            file = "ssfinal.pdf"
        if r["source"].startswith("IGN Spain, PNOA") and r["inspection"].startswith(("orthow-", "area-")):
            file = r["inspection"].split()[0]
        if file:
            if Path(file).name != file or file in sources or not r["url"].startswith("https://"):
                raise ValueError("Unexpected source name")
            sources[file] = r
    if len(sources) != 7:
        raise ValueError("Expected two articles, one reference and four local views")
    return sources


def fetch(cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    for name, r in inputs().items():
        file = cache / name
        if not file.exists() and download:
            with urlopen(r["url"], timeout=120) as response:
                data = response.read()
            if sha256(data).hexdigest() != r["sha256"]:
                raise ValueError(f"Upstream response has changed for {name}")
            file.write_bytes(data)
        if sha256(file.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Check cached file {name}")


def mark(cache, key):
    name, start, size, digest, (x, y, h) = PAPERS[key]
    jpeg = (cache / name).read_bytes()[start:start + size]
    if sha256(jpeg).hexdigest() != digest:
        raise ValueError("Unexpected native figure")
    image = np.array(Image.open(io.BytesIO(jpeg)))
    r, g, b = image[y-h:y+h, x-h:x+h].transpose(2, 0, 1)
    v, u = np.where((r > 170) & (g < 80) & (b < 80))
    u += x-h
    v += y-h
    return image, np.array([u.mean(), v.mean()]), [int(u.max()-u.min()+1), int(v.max()-v.min()+1)]


def contrast(values):
    field = np.log(np.maximum(25., values))
    diff = ndimage.gaussian_filter(field, 1.2) - ndimage.gaussian_filter(field, 5)
    return np.clip(diff / (.02 + np.sqrt(ndimage.gaussian_filter(diff**2, 8))), -2, 2)


def matches(image, reference, size):
    """Initial correspondence from the northern harbour and cone, then independent tiles."""
    def seed(x, y):
        return 561 + (x-418) - .025*(y-424), 493 + .026*(x-418) + (y-424)
    yy, xx = np.mgrid[:850, :850]
    u, v = seed(xx, yy)
    target = contrast(ndimage.map_coordinates(reference, [v, u], order=1))
    plate = contrast(image.mean(2))
    half, search = size//2, 24
    w = half + search
    rows = []
    for y in range(78, 751, size):
        for x in range(78, 780, size):
            if x < y/2 or np.hypot(x-418, y-424) < 70:
                continue
            sample = plate[y-half:y+half, x-half:x+half]
            area = target[y-w:y+w, x-w:x+w]
            corr = correlate(area, sample, mode="valid", method="fft")
            norm = correlate(area**2, np.ones_like(sample), mode="valid", method="fft")
            score = corr / np.sqrt(np.maximum(norm * (sample**2).sum(), 1e-9))
            j, i = np.unravel_index(np.argmax(score), score.shape)
            if score[j, i] >= .30 and max(abs(i-search), abs(j-search)) < search:
                a, b = seed(x+i-search, y+j-search)
                rows.append((x, y, a, b))
    return np.asarray(rows)


def soil(image, reference, star):
    """Check the effect of control density and local versus global affine geometry."""
    results = []
    for size in (64, 76, 88, 104):
        data = matches(image, reference, size)
        if len(data) < 12:
            raise ValueError("Insufficient soil location controls")
        centred = data[:, :2] - star
        distance = np.linalg.norm(centred, axis=1)
        X = np.column_stack((np.ones(len(data)), centred))
        Y = data[:, 2:]
        for local in (False, True):
            weights = np.exp(-.5*(distance/150.)**2) if local else np.ones(len(X))

            def estimate(keep):
                def residual(t):
                    return ((X[keep] @ t.reshape(3, 2) - Y[keep])*np.sqrt(weights[keep, None])).ravel()
                guess = np.linalg.lstsq(X[keep], Y[keep], rcond=None)[0]
                fit = least_squares(residual, guess.ravel(), loss="soft_l1", f_scale=1.)
                if not fit.success:
                    raise ValueError("Soil registration failed")
                return fit.x.reshape(3, 2)
            shifts = estimate(np.ones(len(X), bool))
            unit_m = 15.625
            u, v = shifts[0]
            pos = np.array([208000 + (u+.5)*unit_m, 3176000 - (v+.5)*unit_m])
            inner = np.argsort(distance)[:6]
            errors = []
            for i in inner:
                loo = estimate(np.arange(len(X)) != i)
                errors.append(np.linalg.norm(X[i] @ loo - Y[i])*unit_m)
            results.append((pos, dict(tile_size=size, local=local, controls=len(X),
                                      nearest_control_px=round(float(distance.min()), 1),
                                      six_nearest_loo_m=np.round(errors, 1).tolist(),
                                      scale_m_per_px=np.round(np.linalg.norm(shifts[1:], axis=1)*unit_m, 3).tolist())))
    return results


def terrace(image, star, lava):
    """Register the 2021 flow colour footprint to the final Copernicus outline.

    Omit the region of the red star. Fit a similarity from multiple starts
    with iteratively reweighted nearest neighbours to the outer flow boundary.
    """
    r, g, b = image.astype(int).transpose(2, 0, 1)
    colour = ((g > b+80) & (g > 130) & (g > r+15)) | (
        (r >= 180) & (g >= 80) & (b < 135) & (r > b+75) & (r >= g-15))
    colour[:188] = colour[550:] = False
    colour[:, :50] = colour[:, 730:] = False
    curves = [np.asarray(shapely.segmentize(p.exterior, 8.).coords)
              for p in shapely.get_parts(lava) if p.area > 1e5]
    tree = cKDTree(np.vstack(curves))
    results = []
    for closing in (3, 5, 7):
        labels = ndimage.label(ndimage.binary_fill_holes(
            ndimage.binary_closing(colour, iterations=closing)))[0]
        mask = labels == np.bincount(labels.ravel())[1:].argmax() + 1
        y, x = np.nonzero(mask & ~ndimage.binary_erosion(mask))
        xy = np.column_stack((x, y)) - star
        xy = xy[np.linalg.norm(xy, axis=1) > 36]
        u, v = xy.T
        A = np.zeros((len(xy), 2, 4))
        A[:, 0, 0] = A[:, 1, 1] = 1.
        A[:, 0, 2], A[:, 0, 3] = u, v
        A[:, 1, 2], A[:, 1, 3] = -v, u

        def fit(p):
            for scale in (140., 60., 25.):
                for _ in range(120):
                    dist, near = tree.query(A @ p)
                    weights = (1 + (dist/scale)**2)**(-.25)
                    obs = tree.data[near]
                    coeff = (A * weights[:, None, None]).reshape(-1, 4)
                    target = (obs * weights[:, None]).ravel()
                    new = np.linalg.lstsq(coeff, target, rcond=None)[0]
                    if np.max(np.abs(A @ (new - p))) < .01:
                        p = new
                        break
                    p = new
            return p

        start = [[219100, 3168100, 11.55, 0], [219000, 3168100, 13., 0],
                 [219350, 3168100, 11.3, 0], [219180, 3168180, 11.55, -.25]]
        for first in start:
            solution = fit(np.array(first))
            distances = tree.query(A @ solution)[0]
            results.append((solution[:2], dict(closing_px=closing, start=first, edge_pixels=len(xy),
                           scale_m_per_px=round(float(np.linalg.norm(solution[2:])), 4),
                           residual_q50_q90_m=np.percentile(distances, [50, 90]).round(1).tolist())))
    return results


def describe(pos, flow):
    point = shapely.Point(*pos)
    sign = -1 if flow.covers(point) else 1
    disk = point.buffer(250., quad_segs=128)
    lon, lat = PROJECT.transform(*pos, direction="INVERSE")
    az, _, dist = GEOD.inv(*VENT, lon, lat)
    return dict(label_utm_m=np.rint(pos).astype(int).tolist(), range_m=round(dist, 1), azimuth_deg=round(az%360, 2),
                final_flow_margin_m=round(sign * flow.boundary.distance(point), 1),
                disk_250m_flow_fraction=round(flow.intersection(disk).area / disk.area, 4))


def build(cache):
    flow = lava_footprints()[63]
    reference = np.asarray(Image.open(cache / "orthow-2024.jpg")).mean(2)
    out = dict(source_sha256={k: v["sha256"] for k, v in inputs().items()})
    for key in PAPERS:
        image, centre, size = mark(cache, key)
        tests = soil(image, reference, centre) if key == "MANCHAS" else terrace(image, centre, flow)
        rows = [{**stats, **describe(pos, flow)} for pos, stats in tests]
        out[key] = dict(native_image_width_height=list(image.shape[1::-1]),
                        red_pixel_centroid=centre.round(3).tolist(), red_width_height=size,
                        checks=rows)
    return out


def verify(results):
    if results["source_sha256"] != {k: v["sha256"] for k, v in inputs().items()}:
        raise ValueError("Revisit original files")
    ledger = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    for key, expected in (("MANCHAS", 8), ("TERRACE", 12)):
        rows = results[key]["checks"]
        if (len(rows) != expected or ledger[key]["kind"] or
                any(not 0 < r["disk_250m_flow_fraction"] < 1 for r in rows)):
            raise ValueError("Review proximity, site support and the primary field ledger")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Local directory of original papers and PNOA data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.cache and (args.download or not args.verify):
        parser.error("Use --verify or give a local source cache")
    if args.cache:
        fetch(args.cache, args.download)
        result = build(args.cache)
    else:
        result = json.loads(RESULT.read_text())
    verify(result)
    if args.verify:
        if json.loads(RESULT.read_text()) != result:
            raise ValueError("Profile geometry changed")
    else:
        RESULT.write_text(json.dumps(result, indent=2) + "\n")
