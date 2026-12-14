"""Test apparent bright-band crossings in every catalogued GIBS display, without inferring ash."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks import andes_chaiten_modis as mod
from benchmarks import andes_chaiten_weather as weather
from benchmarks.european_airfall import json_bytes, read_csv

PLAN = "6022799a3d0617bdb86e537da313e24e4e4de82f0cb18271a063f4d391369014"
HEIGHTS = ((0, 0), (1, 0), (4, 0), (7, 0), (4, -100), (4, 100))
LEVELS = (128, 170, 204)
SPAN = np.arange(-20., 20.01, 0.5)
ACROSS = np.arange(-1., 1.01, 0.5)


def coordinates():
    """WGS84 range offsets and right-hand normal distances, both in kilometres."""
    az, _, metres = mod.GEOD.inv(*mod.VENT, *weather.VILLAGE)
    lon, lat, reverse = mod.GEOD.fwd(*[np.full(len(ACROSS), x) for x in (*mod.VENT, az)],
                                     metres+ACROSS*1000.)
    # reverse points back toward vent. Reverse -90 is +90 relative to forward heading.
    args = np.broadcast_arrays(lon[:, None], lat[:, None], reverse[:, None]-90., SPAN[None, :]*1000)
    x, y, _ = mod.GEOD.fwd(*[np.ascontiguousarray(z) for z in args])
    np.testing.assert_allclose([x[2, 40], y[2, 40]], weather.VILLAGE, atol=1.e-10, rtol=0.)
    return x, y


def lookup(coords, direction, shift):
    lon, lat = coords
    lon, lat, _ = mod.GEOD.fwd(lon, lat, np.full_like(lon, direction+180.),
                               np.full_like(lon, 1000.*shift))
    x = np.floor((lon+75.)*1344./5.).astype(int)
    y = np.floor((-41.2-lat)*1080./3.).astype(int)
    if np.any((x < 0) | (x >= 1344) | (y < 0) | (y >= 1080)):
        raise ValueError("Transect outside WMS bounds")
    return y, x


def threshold(score, level):
    mask = score >= level
    bounds = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)
    if not len(bounds):
        return dict(at_centre=False, n_samples=0, fraction=0., runs=0, left_km="", right_km="")
    limits = [(SPAN[i], SPAN[j-1]) for i, j in bounds]
    def proximity(run):
        a, b = run
        return (max(0., a, -b), a)
    lo, hi = min(limits, key=proximity)
    return dict(at_centre=bool(mask[40]), n_samples=int(mask.sum()), fraction=round(float(mask.mean()), 6), runs=len(bounds),
                left_km=lo, right_km=hi)


def inventory(root, *, strict=True):
    coords = coordinates()
    reader = {f["image_id"]:(f["sector"], f["apparent"]) for f in linked_readings()}
    for r in read_csv(mod.OUT/"offsets.csv"):
        if r["target"] != "village":
            continue
        key = r["image_id"]
        with Image.open(weather.data_path(root, key, strict=strict)) as im:
            if im.size != (1344, 1080):
                raise ValueError("Unsupported WMS size")
            pixels = np.asarray(im.convert("RGBA"))
        az, dist = float(r["toward_track_deg"]), float(r["to_track_km"])
        for height, delta in HEIGHTS:
            _, shift = mod.parallax(max(0., dist+delta), height)
            y, x = lookup(coords, az, shift)
            samples = pixels[y, x]
            if not (samples[:, :, 3] == 255).all():
                raise ValueError("Transparent pixel on transect")
            rgb = samples[:, :, :3]
            for metric, values in (("minimum", rgb.min(axis=2)), ("mean", rgb.mean(axis=2))):
                score = np.median(values, axis=0)
                for level in LEVELS:
                    trial = threshold(score, level)
                    yield dict(image_id=key, platform=r["platform"], start_utc=r["start_utc"],
                               candidates=r["candidates"], visible=reader[key][0],
                               apparent=reader[key][1], height_km=height, delta_km=delta,
                               shift_km=round(shift, 5), metric=metric, level=level,
                               centre=round(float(score[40]), 3), **trial)


def linked_readings():
    lookup = mod.images()
    for r in read_csv(mod.SOURCE/"scenes.csv"):
        yield dict(image_id=lookup[r["date_utc"], r["platform"]], **r)


def validate(rows):
    from itertools import product

    design = set(product([r["start_utc"] for r in read_csv(mod.SOURCE/"granules.csv")],
                         HEIGHTS, ("minimum", "mean"), LEVELS))
    got = set()
    for r in rows:
        key = r["start_utc"], (int(r["height_km"]), int(r["delta_km"])), r["metric"], int(r["level"])
        got.add(key)
        hit = str(r["at_centre"]) == "True"
        if (float(r["centre"]) >= key[3]) != hit:
            raise ValueError("Invalid centre flag")
        n, k = int(r["n_samples"]), int(r["runs"])
        if (not 0 <= k <= n <= len(SPAN) or (k == 0) != (n == 0)
                or abs(float(r["fraction"])-n/len(SPAN)) > 5.1e-7
                or k > len(SPAN)-n+1):
            raise ValueError("Inconsistent transect length")
        if k:
            lo, hi = float(r["left_km"]), float(r["right_km"])
            if (lo not in SPAN or hi not in SPAN or lo > hi or (lo <= 0 <= hi) != hit
                    or (hi-lo)/0.5+1 > n):
                raise ValueError("Inconsistent nearest bright run")
        elif r["left_km"] != "" or r["right_km"] != "":
            raise ValueError("Unexpected empty run values")
    if len(got) != len(rows) or got != design:
        raise ValueError("Changed coverage")


def run(root=None, *, verify=True, output=mod.OUT):
    if sha256((mod.OUT/"TRANSECTS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed exploratory plan")
    mod.run(verify=True)
    path = output/"transects.csv.gz"
    if root:
        rows = list(inventory(root))
        body = weather.csv_data(rows, compressed=True)
        if verify and path.read_bytes() != body:
            raise ValueError("Replayed GIBS measurements differ")
    else:
        if not verify:
            raise ValueError("Supply original GIBS images for extraction")
        from csv import DictReader
        import gzip
        with gzip.open(path, "rt", newline="") as f:
            rows = list(DictReader(f))
        body = path.read_bytes()
    validate(rows)
    coverage = (mod.OUT/"coverage.json").read_bytes()
    receipt = json_bytes(dict(plan_sha256=PLAN, coverage_sha256=sha256(coverage).hexdigest(),
                              script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                              records=len(rows), transects_sha256=sha256(body).hexdigest()))
    signature = output/"transects.json"
    if verify:
        if signature.read_bytes() != receipt:
            raise ValueError("Transect results changed")
    else:
        output.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body)
        signature.write_bytes(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=mod.OUT)
    args = parser.parse_args()
    run(args.originals, verify=args.verify, output=args.output)
