"""Register Alfano, Swanson, Major and Pierson survey markers against Copernicus GLO-30 terrain."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
from scipy.spatial import Delaunay

from benchmarks.andes_chaiten_tables import FOLDER
from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

AUDIT = ROOT / "data/audits/chaiten-2008"
TERRAIN = "08c55ae1299261ba0fec5b0c5987964ae29f8da0ae307a8f5aef35d55a4e74e4"
TERRAIN_S = "8f5a14b49d7903cca873bbc6c489b61f23fa85c67dfa7e178285d666632494a7"
UTM_TO_GEO = Transformer.from_crs(32718, 4326, always_xy=True)
GEO_TO_UTM = Transformer.from_crs(4326, 32718, always_xy=True)


@dataclass(frozen=True)
class Panel:
    name: str
    file: str
    origin: tuple  # Approximate pixel coordinates of 692000 E, 5255000 N
    scale: tuple  # Initial UTM metres per pixel on each axis
    box: tuple  # Left, top, right, bottom. Right and bottom edges exclusive.
    exclude: tuple  # Changed slopes and higher-resolution inset
    step: int
    radius: int
    mask_inset: tuple | None = None


ALFANO = Panel("A1", "Alfano-1-raw.jpg", (142, 403), (50.4, 51.5), (2, 2, 613, 865),
               (104, 371, 193, 455), 67, 22, (421, 0, 615, 265))
MAJOR = Panel("J12", "major-000.png", (226, 354), (22.7, 22.5), (18, 311, 273, 638),
              (134, 306, 270, 423), 36, 16)
PANELS = (
    Panel("S1", "swanson-000.jpg", (174, 186), (63, 74), (12, 12, 643, 496), (124, 89, 244, 265), 68, 15),
    Panel("S2", "swanson-001.jpg", (326, 256), (23, 23), (7, 10, 589, 524), (154, 74, 453, 454), 73, 24),
    MAJOR,
    Panel("P1", "pierson-000.jpg", (209, 471), (55, 55), (1, 397, 477, 734), (130, 435, 272, 612), 66, 18),
)


def shaded_surface(path, south=None):
    if sha256(path.read_bytes()).hexdigest() != TERRAIN:
        raise ValueError("Source GLO-30 tile mismatch")
    z = np.asarray(Image.open(path))
    if south is not None:
        if sha256(south.read_bytes()).hexdigest() != TERRAIN_S:
            raise ValueError("Source southern GLO-30 tile mismatch")
        z = np.vstack((z, np.asarray(Image.open(south))))
    stop = 5232000 if south is None else 5226000
    # Tile stores point samples at the exact integral arc-second positions.
    ee, nn = np.meshgrid(np.arange(675015, 728999, 30, dtype=float), np.arange(5276985, stop, -30, dtype=float))
    lon, lat = UTM_TO_GEO.transform(ee, nn)
    z = map_coordinates(z, [(-42 - lat) * 3600, (lon + 73) * 3600], order=1, cval=-1)
    y, x = np.gradient(gaussian_filter(z, 1.0) / 30)
    return (x + y + np.sqrt(2)) / np.sqrt(1 + x**2 + y**2)


def projected(panel, x, y):
    east = 692000 + (x - panel.origin[0]) * panel.scale[0]
    north = 5255000 + (panel.origin[1] - y) * panel.scale[1]
    return east, north


def reference(shade, panel):
    r = panel.radius
    yy, xx = np.indices(np.array([panel.box[3], panel.box[2]]) + 2 * r)
    east, north = projected(panel, xx - r + .5, yy - r + .5)
    ref = map_coordinates(shade, [(5276985 - north) / 30, (east - 675015) / 30], order=1)
    return np.clip(np.rint((ref + .55) * 100), 1, 255).astype("u1")


def check_terrain(path, south):
    for region, panels in ((None, PANELS), (south, (ALFANO,))):
        shade = shaded_surface(path, region)
        for panel in panels:
            expected = np.asarray(Image.open(FOLDER / (panel.name + "-terrain.png")))
            if not np.array_equal(reference(shade, panel), expected):
                raise ValueError(f"Different reference image: {panel.name}")


def terrain_match(image, active, search):
    # Local zero-mean, unit-variance cross-correlation. The same source pixels are
    # discarded at every shift, so coloured overlays cannot anchor the transform.
    f = active.astype(float)
    v = (image - np.mean(image[active])) * f

    def correlation(a, b):
        return fftconvolve(a, b[::-1, ::-1], mode="valid")

    variance = correlation(search**2, f) - correlation(search, f)**2 / f.sum()
    surface = correlation(search, v) / np.sqrt(np.maximum(variance, 1e-6) * (v**2).sum())
    y, x = np.unravel_index(np.argmax(surface), surface.shape)
    if min(x, y, surface.shape[0] - 1 - y, surface.shape[1] - 1 - x) == 0:
        return float(x), float(y), float(surface[y, x]), "edge"

    def peak(a, b, c):
        return .5 * (a - c) / (a - 2 * b + c)

    ax = x + peak(*surface[y, x-1:x+2])
    ay = y + peak(*surface[y-1:y+2, x])
    return ax, ay, float(surface[y, x]), ""


def controls(panel, source=FOLDER):
    im = np.asarray(Image.open(source / panel.file).convert("RGB")).astype(float)
    ref = np.asarray(Image.open(FOLDER / (panel.name + "-terrain.png"))).astype(float)
    val = np.mean(im, axis=2)
    yy, xx = np.indices(val.shape)
    a, b, c, d = panel.exclude
    mask = (np.ptp(im, axis=2) < 16) & (val > 92) & ((xx < a) | (xx >= c) | (yy < b) | (yy >= d))
    if panel is MAJOR:
        # Cut white borders, the inset's lower corner, and overprinted lettering.
        # The Major inset also uses a much darker grayscale than the other maps.
        mask = (val > 30) & (val < 240) & ((xx < a) | (xx >= c) | (yy < b) | (yy >= d))
        mask &= ~(((yy > 552) & (xx > 159)) | ((yy > 574) & (xx > 122)) | ((yy > 608) & (xx > 92)))
        for p in read_csv(FOLDER / "figure-picks.csv"):
            if p["id"].startswith("J12-"):
                mask &= (abs(xx - float(p["x"])) > 6) | (abs(yy - float(p["y"])) > 8)
    if panel.mask_inset:
        a, b, c, d = panel.mask_inset
        mask &= ((xx < a) | (xx >= c) | (yy < b) | (yy >= d))
    left, top, right, bottom = panel.box
    width, radius = panel.step, panel.radius
    for j, y in enumerate(range(top, bottom - width + 1, width)):
        for i, x in enumerate(range(left, right - width + 1, width)):
            img = val[y:y+width, x:x+width]
            active = mask[y:y+width, x:x+width]
            cx, cy = x + width / 2, y + width / 2
            row = dict(id=panel.name + f"-{i}-{j}", centre_x=cx, centre_y=cy, active=int(active.sum()),
                       quality="", offset_x="", offset_y="", east_m="", north_m="", status="masked", residual_m="")
            if active.mean() >= .45 and img[active].std() >= 6:
                size = width + 2 * radius
                match = ref[y:y+size, x:x+size]
                u, v, q, flag = terrain_match(img, active, match)
                dx, dy = u - radius, v - radius
                east, north = projected(panel, cx + dx, cy + dy)
                status = flag or ("weak" if q < .55 else ("test" if (i + 2*j) % 4 == 0 else "train"))
                row.update(quality=f"{q:.5f}", offset_x=f"{dx:.5f}", offset_y=f"{dy:.5f}",
                           east_m=f"{east:.3f}", north_m=f"{north:.3f}", status=status)
            yield row


def transform(x, y, scale):
    """Robust affine fit under pseudo-Huber loss on 2-D ground residuals."""
    if len(x) < 4 or np.linalg.matrix_rank(x) != 3:
        raise ValueError("Inadequate registration geometry")
    weights = np.ones((len(x), 1))
    for _ in range(160):
        beta = np.linalg.lstsq(x * weights, y * weights, rcond=None)[0]
        squared = np.sum((x @ beta - y)**2, axis=1)
        updated = (1 + squared[:, None] / scale**2)**(-.25)
        if np.max(np.abs(weights - updated)) < 1e-7:
            return beta
        weights = updated
    raise ValueError("Robust registration failed to converge")


def verify_marker(im, r):
    """A colour or ink check detects an offset dot, but cannot verify a label."""
    x, y = float(r["x"]), float(r["y"])
    i, j = int(x), int(y)
    rgb = np.asarray(im)[j-2:j+3, i-2:i+3, :].astype(float)
    red, green, blue = rgb.transpose((2, 0, 1))
    masks = {
        "orange": (red > 155) & (green < 150) & (red > green + 60) & (green > blue + 20),
        "white": np.min(rgb, axis=2) > 220,
        "black": np.max(rgb, axis=2) < 80,
        "triangle": np.max(rgb, axis=2) < 80,
    }
    if r["shape"].endswith("-letter"):
        # Count letter pixels inside its transcribed box instead of checking
        # for point ink at the centre of an open glyph such as C or D.
        w, h = int(r["width_px"]), int(r["height_px"])
        left, top = int(x - w/2), int(y - h/2)
        crop = np.asarray(im)[top:top+h, left:left+w, :3].astype(float).mean(axis=2)
        pixels = int((crop > 223 if r["shape"] == "white-letter" else crop < 47).sum())
    else:
        pixels = int(masks[r["shape"]].sum())
    if pixels < 12:
        raise ValueError(f"Off-centre marker: {r['id']}")
    return pixels


def calibration(panel, picks):
    # A1 contains a published image that is kept external. Preserve only the
    # matched terrain control pairs, which can be regenerated with --alfano.
    if panel is ALFANO:
        grid = read_csv(FOLDER / "Alfano-1-controls.csv")
    else:
        grid = list(controls(panel))
    matches = [r for r in grid if r["status"] != "masked"]
    train = np.array([r["status"] == "train" for r in matches])
    x = np.array([[float(r["centre_x"]), float(r["centre_y"]), 1.] for r in matches])
    y = np.array([[float(r["east_m"]), float(r["north_m"])] for r in matches])
    xt, yt = x[train], y[train]
    scale = .35 * max(panel.scale)
    beta = transform(xt, yt, scale)
    err = np.linalg.norm(x @ beta - y, axis=1)
    for r, dist in zip(matches, err, strict=True):
        r["residual_m"] = f"{dist:.2f}"
    status = dict(counts=dict(Counter(r["status"] for r in grid)), scale_m=scale,
                  coefficients=np.round(beta, 7).tolist(),
                  metres_per_pixel=np.round(np.linalg.norm(beta[:2], axis=1), 5).tolist())
    for group in ("train", "test"):
        e = [float(r["residual_m"]) for r in grid if r["status"] == group]
        status[group + "_median_max_m"] = np.round([np.median(e), max(e)], 2).tolist()
    hull = Delaunay(xt[:, :2])
    loo = np.stack([transform(np.delete(xt, i, axis=0), np.delete(yt, i, axis=0), scale) for i in range(len(xt))])
    image = None if panel is ALFANO else Image.open(FOLDER / panel.file)
    registered = []
    for row in picks:
        if not row["id"].startswith(panel.name + "-"):
            continue
        pixels = verify_marker(image, row) if image is not None else ""
        u = np.array([float(row["x"]), float(row["y"]), 1.])
        ep = u @ beta
        lon, lat = UTM_TO_GEO.transform(*ep)
        first = np.array([float(row["first_x"]), float(row["first_y"]), 1.])
        width, height = float(row["width_px"]), float(row["height_px"])
        axes = np.linalg.norm(beta[:2], axis=1)
        registered.append(dict(**row, checked_mark_pixels=pixels, east_m=f"{ep[0]:.2f}", north_m=f"{ep[1]:.2f}",
                               longitude=f"{lon:.7f}", latitude=f"{lat:.7f}",
                               in_train_hull="yes" if hull.find_simplex(u[:2]) >= 0 else "no",
                               width_m=f"{width * axes[0]:.1f}", height_m=f"{height * axes[1]:.1f}",
                               repick_difference_m=("" if image is None
                                                    else f"{np.linalg.norm(first @ beta - ep):.1f}"),
                               max_control_deletion_m=f"{np.max(np.linalg.norm(u @ loo - ep, axis=1)):.2f}"))
    return grid, registered, status


def registered_maps():
    picks = read_csv(FOLDER / "figure-picks.csv")
    for i, row in enumerate(read_csv(FOLDER / "Alfano-1.csv"), 1):
        picks.append(dict(id=f"A1-{i:02d}", printed_key=row["station"], link=row["station"], shape=row["colour"],
                          first_x=row["x"], first_y=row["y"], x=row["x"], y=row["y"],
                          width_px=row["width_px"], height_px=row["height_px"]))
    grid, registered, status = [], [], {}
    for panel in (*PANELS, ALFANO):
        controls, projected_sites, summary = calibration(panel, picks)
        grid.extend(controls)
        registered.extend(projected_sites)
        status[panel.name] = summary
    if len({r["id"] for r in registered}) != len(picks):
        raise ValueError("Inconsistent marker inventory")
    return grid, registered, status


def registration_files(grid, registered, status):
    return {
        AUDIT / "figure-controls.csv": csv_bytes(list(grid[0]), grid),
        AUDIT / "figure-sites.csv": csv_bytes(list(registered[0]), registered),
        AUDIT / "registration.json": (json.dumps(status, indent=2, ensure_ascii=False) + "\n").encode(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path, nargs=2, metavar=("NORTH", "SOUTH"),
                        help="Verify crops from local copies of GLO-30 S43 W073 and S44 W073")
    parser.add_argument("--alfano", type=Path, help="Directory with the privately extracted Alfano-1-raw.jpg")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.dem:
        check_terrain(*args.dem)
    if args.alfano:
        entries = list(controls(ALFANO, args.alfano))
        if csv_bytes(list(entries[0]), entries) != (FOLDER / "Alfano-1-controls.csv").read_bytes():
            raise ValueError("Different Alfano terrain controls")
    for path, payload in registration_files(*registered_maps()).items():
        if args.verify:
            if path.read_bytes() != payload:
                raise ValueError(f"Changed registration: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
