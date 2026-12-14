"""Locate the Hōei opening symbol from relief, independently of the GSI transform.

Offline replay starts at the stored transform coefficients.
Pass both original sources to check the fit as well. Only numerical summaries
and point positions are distributed. This calculation does not identify a vent.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Geod
from scipy import ndimage, optimize, signal

from benchmarks.pacific_hoei_baba_map import LOCALITIES, PAGE, PAPER
from benchmarks.pacific_hoei_visual import pages

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/fuji-hoei-revision/opening-relief"
GSI = AUDIT.parent / "baba-2022" / "symbols.csv"
PICKS = "36fe5479e733420e335b1fcee64b52dd9a612fe6a6d751cfc443f852e7582a5d"
JAPAN = "9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780"
TILE = "Copernicus_DSM_COG_10_N35_00_E138_00_DEM"
TILE_HASH = "06d8b0fa3ebe34ec2c2d2900d7576aeb457beb40f0216d9bebd234610e5ecf03"
URL = f"https://copernicus-dem-30m.s3.amazonaws.com/{TILE}/{TILE}.tif"
GEOD = Geod(ellps="WGS84")
# Rough search centre. This need only place the search in the right neighbourhood.
ORIGIN = (138.7495, 35.3392)
X, Y = 608.7, 1941.5
METRES = 1000 / 359
STEP = 10
# The GLO-30 grid is posted at points. North-west sample is exactly 138° E, 36° N.
XI = (ORIGIN[0] - 138) * 3600 - 2430
YI = (36 - ORIGIN[1]) * 3600 - 2090
DX = GEOD.inv(*ORIGIN, ORIGIN[0] + 1 / 3600, ORIGIN[1])[2]
DY = GEOD.inv(*ORIGIN, ORIGIN[0], ORIGIN[1] + 1 / 3600)[2]
KINDS = {"translation": 2, "similarity": 4, "affine": 6}
SPLITS = ("north", "south", "east", "west", "centre", "exterior")
ROSTER = [(m, "all") for m in KINDS] + [("similarity", s) for s in SPLITS]


def read_signed(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Recheck source edition {path.name}")
    return raw


def load_dsm(path):
    with Image.open(io.BytesIO(read_signed(path, TILE_HASH))) as src:
        if (
            src.size != (3600, 3600)
            or tuple(src.tag_v2[33922]) != (0, 0, 0, 138, 36, 0)
            or tuple(src.tag_v2[33550]) != (1 / 3600, 1 / 3600, 0)
            or tuple(src.tag_v2[34735][8:12]) != (1025, 0, 1, 2)
        ):
            raise ValueError("Unexpected grid registration")
        z = np.array(src.crop((2430, 2090, 3030, 2610)), dtype=float)
    if not np.isfinite(z).all() or np.min(z) < 0:
        raise ValueError("Missing or invalid elevation in the search window")
    return z


def offsets(x, y):
    return (x - X) * METRES, (Y - y) * METRES


def transform(params, east, north):
    a, b, r, s, t, u = params
    return a + (1 + r / 1000) * east + (s / 1000) * north, b + (t / 1000) * east + (1 + u / 1000) * north


def geographic(e, n):
    return GEOD.fwd(*ORIGIN, math.degrees(math.atan2(e, n)), math.hypot(e, n))[:2]


def sample(field, e, n):
    y, x = np.broadcast_arrays(YI - n / DY, XI + e / DX)
    if x.min() < 0 or y.min() < 0 or x.max() > field.shape[1] - 1 or y.max() > field.shape[0] - 1:
        raise ValueError("Search left the DSM window")
    return ndimage.map_coordinates(field, (y, x), order=1, prefilter=False)


def relief(z):
    blur = ndimage.gaussian_filter
    gy, gx = np.gradient(blur(z, 0.5), DY, DX)
    slope = np.arctan(np.hypot(gy, gx))
    return (
        blur(z, 0.5) - blur(z, 3.3),
        blur(z, 1.3) - blur(z, 6.6),
        *(a - blur(a, 4) for a in (slope, gx, gy)),
    )


def scene(pixels):
    # Remove the legend, annotations at tonal extremes and fine stippling.
    y, x = np.mgrid[1455:2605:STEP, 15:1740:STEP]
    valid = ((pixels > 36) & (pixels < 232)).astype(float)

    def avg(s):
        w = ndimage.gaussian_filter(valid, s)[y, x]
        v = ndimage.gaussian_filter(valid * pixels, s)[y, x]
        return v / np.maximum(1e-4, w), w

    local, w = avg(5)
    base, _ = avg(40)
    use = (w > 0.72) & ((y > 2048) | (x < 1290))
    return (*offsets(x, y), np.clip(local - base, -55, 55), use)


def locate(features, e, n, values, use):
    """Rank translations by the norm of five masked feature correlations."""
    pad = round(900 / (METRES * STEP))
    a = np.arange(-pad, e.shape[1] + pad) * METRES * STEP + e[0, 0]
    b = n[0, 0] - np.arange(-pad, e.shape[0] + pad) * METRES * STEP
    ee, nn = np.meshgrid(a, b)
    w = use.astype(float)
    target = (values - values[use].mean()) * w

    def cross(u, v):
        return signal.fftconvolve(u, v[::-1, ::-1], mode="valid")

    scores = []
    for field in features:
        f = sample(field, ee, nn)
        ss = cross(f * f, w) - cross(f, w) ** 2 / w.sum()
        if ss.min() <= 0 or not target.any():
            raise ValueError("Missing contrast in relief search")
        scores.append(cross(f, target) / np.sqrt(ss * np.sum(target**2)))
    total = np.linalg.norm(scores, axis=0)
    iy, ix = np.unravel_index(total.argmax(), total.shape)
    return np.array([(ix - pad) * METRES * STEP, (pad - iy) * METRES * STEP])


def expand(p):
    if len(p) == 2:
        return np.r_[p, 0.0, 0.0, 0.0, 0.0]
    if len(p) == 4:
        a, b, r, t = p
        return np.array([a, b, r, -t, t, r])
    if len(p) != 6:
        raise ValueError("Unexpected transform")
    return np.asarray(p)


def regions(e, n, mask):
    in_radius = np.hypot(e, n) <= 1200
    cuts = (n > 0, n <= 0, e > 600, e <= 600, in_radius, ~in_radius)
    return {"all": mask, **{k: (mask & keep) for k, keep in zip(SPLITS, cuts, strict=True)}}


def align(features, initial, scene_data, kind, part):
    e, n, v, mask = scene_data
    retain = regions(e, n, mask)[part]
    east, north, obs = e[retain], n[retain], v[retain]
    obs = obs - obs.mean()

    def design(params, a, b):
        u, w = transform(params, a, b)
        return np.column_stack([sample(f, u, w) for f in features])

    def profile(p, full=False):
        z = design(expand(p), east, north)
        z -= z.mean(axis=0)
        beta = np.linalg.solve(z.T @ z, z.T @ obs)
        fitted = z @ beta
        score = (fitted @ obs) / math.sqrt((obs @ obs) * (fitted @ fitted))
        return (score, beta) if full else 1 - score

    extra = KINDS[kind] - 2
    opt = optimize.minimize(
        profile,
        np.r_[initial, np.zeros(extra)],
        method="L-BFGS-B",
        bounds=[(-800, 800)] * 2 + [(-40, 40)] * extra,
        options={"ftol": 1e-10, "eps": 1e-4},
    )
    if not opt.success or not np.isfinite(opt.x).all():
        raise ArithmeticError(f"{kind} {part} {opt.message}")
    r, beta = profile(opt.x, True)
    params = expand(opt.x)
    omitted = mask & ~retain
    check = None
    if omitted.any():
        pred = design(params, e[omitted], n[omitted]) @ beta
        check = round(float(np.corrcoef(pred, v[omitted])[0, 1]), 8)
    return dict(
        geometry=kind,
        region=part,
        n=len(obs),
        r=round(float(r), 8),
        other_r=check,
        parameters=np.round(params, 7).tolist(),
        slopes=np.round(beta, 7).tolist(),
    )


def native(paper, tile):
    dem = load_dsm(tile)
    pic = dict(pages(paper, PAPER["sha256"], PAGE))[3]
    fields = relief(dem)
    data = scene(np.asarray(pic, float))
    initial = locate(fields, *data)
    rows = []
    for kind, part in ROSTER:
        row = align(fields, initial, data, kind, part)
        p = transform(row["parameters"], *offsets(608.38, 1941.13))
        row["star_surface_m"] = round(float(sample(dem, *np.atleast_1d(*p))[0]), 2)
        print(kind, part, row["n"], row["r"], row["other_r"], flush=True)
        rows.append(row)
    return dict(
        map_l8=PAGE[3][1],
        paper=PAPER["sha256"],
        terrain=TILE_HASH,
        url=URL,
        picks=PICKS,
        gsi=JAPAN,
        initial_m=np.round(initial, 6).tolist(),
        alignments=rows,
    )


def markers():
    rows = csv.DictReader(io.StringIO(read_signed(LOCALITIES, PICKS).decode()))
    points = {p["symbol"]: offsets(float(p["x_px"]), float(p["y_px"])) for p in rows if p["shape"] != "bar"}
    source = csv.DictReader(io.StringIO(read_signed(GSI, JAPAN).decode()))
    japan = {p["symbol"]: (float(p["longitude"]), float(p["latitude"])) for p in source}
    # The GSI file also lists three crater centres without figure picks.
    if points.keys() | {"I", "II", "III"} != japan.keys() or len(points) != 13:
        raise ValueError("Mismatched GSI/figure keys")
    return points, japan


def validate(d):
    expected = dict(
        paper=PAPER["sha256"], map_l8=PAGE[3][1], terrain=TILE_HASH, url=URL, picks=PICKS, gsi=JAPAN
    )
    if any(d[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected source identity")
    fits = d["alignments"]
    if [(r["geometry"], r["region"]) for r in fits] != ROSTER:
        raise ValueError("Incomplete alignment comparison")
    for r in fits:
        p = r["parameters"]
        if len(p) != 6 or len(r["slopes"]) != 5 or not np.isfinite(p + r["slopes"]).all():
            raise ValueError("Invalid coefficients")
        if max(map(abs, p[:2])) > 800 or max(map(abs, p[2:])) > 40:
            raise ValueError("Transform outside search region")
        if (
            r["geometry"] == "translation"
            and any(p[2:])
            or r["geometry"] == "similarity"
            and (p[2] != p[5] or p[3] != -p[4])
        ):
            raise ValueError("Transform class changed")
        if not 0 <= r["r"] <= 1 or not 0 < r["star_surface_m"] < 3777:
            raise ValueError("Unexpected fit score or elevation")
        if r["region"] == "all":
            if r["other_r"] is not None or r["n"] != fits[0]["n"]:
                raise ValueError("Unexpected full-map mask")
        elif not -1 <= r["other_r"] <= 1 or not 0 < r["n"] < fits[0]["n"]:
            raise ValueError("Invalid split record")
    if any(fits[k]["n"] + fits[k + 1]["n"] != fits[0]["n"] for k in (3, 5, 7)):
        raise ValueError("Split samples do not partition the map")


def separate(a, b):
    return GEOD.inv(*a, *b)[2]


def tables(d):
    validate(d)
    points, japan = markers()

    def render(columns, rows):
        body = io.StringIO()
        w = csv.writer(body, lineterminator="\n")
        w.writerow(columns.split())
        w.writerows(rows)
        return body.getvalue().encode()

    def project(p):
        return {k: geographic(*transform(p, *v)) for k, v in points.items()}

    fitted = project(d["alignments"][1]["parameters"])
    models = []
    positions = []
    for fit in d["alignments"]:
        kind = fit["geometry"]
        part = fit["region"]
        coords = project(fit["parameters"])
        g = []
        shifts = []
        for k, pt in coords.items():
            g.append(separate(pt, japan[k]))
            shifts.append(separate(pt, fitted[k]))
            positions.append(
                [kind, part, k, round(pt[0], 7), round(pt[1], 7), round(g[-1], 2), round(shifts[-1], 2)]
            )
        star = coords["opening"]
        models.append(
            [
                kind,
                part,
                fit["n"],
                fit["r"],
                fit["other_r"],
                round(star[0], 7),
                round(star[1], 7),
                fit["star_surface_m"],
                round(separate(star, japan["opening"]), 2),
                round(max(g), 2),
                round(separate(star, fitted["opening"]), 2),
                round(max(shifts), 2),
            ]
        )
    return {
        "symbols.csv": render(
            "geometry region symbol longitude latitude to_gsi_m to_full_similarity_m", positions
        ),
        "fits.csv": render(
            "geometry region pixels r other_r longitude latitude surface_m star_to_gsi_m max_to_gsi_m star_shift_m max_shift_m",
            models,
        ),
    }


def compare(d, fresh):
    validate(d)
    validate(fresh)
    if d["initial_m"] != fresh["initial_m"]:
        raise ValueError("Coarse search maximum changed")
    points, _ = markers()
    for a, b in zip(d["alignments"], fresh["alignments"], strict=True):
        if (
            a["n"] != b["n"]
            or abs(a["r"] - b["r"]) > 3e-5
            or abs(a["star_surface_m"] - b["star_surface_m"]) > 0.2
            or a["other_r"] is not None
            and abs(a["other_r"] - b["other_r"]) > 3e-5
        ):
            raise ValueError("Check relief fit")
        for xy in points.values():
            if math.dist(transform(a["parameters"], *xy), transform(b["parameters"], *xy)) > 0.25:
                raise ValueError("Independent alignment moved a symbol")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", type=Path)
    ap.add_argument("--dem", type=Path)
    ap.add_argument("--output", type=Path, default=AUDIT)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if bool(args.paper) != bool(args.dem) or args.build and not args.paper:
        ap.error("Supply the source paper and elevation tile together. Both required to build.")
    receipt = args.output / "alignment.json"
    if args.build:
        fitted = native(args.paper, args.dem)
        output = tables(fitted)
        args.output.mkdir(exist_ok=True, parents=True)
        if any((args.output / k).exists() for k in [receipt.name, *output]):
            raise FileExistsError("Choose a separate directory for a new replay")
        with receipt.open("x") as f:
            json.dump(fitted, f, indent=2, allow_nan=False)
            f.write("\n")
        for k, v in output.items():
            with (args.output / k).open("xb") as f:
                f.write(v)
    else:
        fitted = json.loads(receipt.read_bytes())
        output = tables(fitted)
        for k, v in output.items():
            if v != (args.output / k).read_bytes():
                raise ValueError(f"Recomputed {k} differs")
        if args.paper:
            compare(fitted, native(args.paper, args.dem))
    print(
        "Checked nine alignments and 117 symbol positions",
        "with native sources" if args.paper else "from stored coefficients",
    )


if __name__ == "__main__":
    main()
