"""Independent GLO-30 terrain check for the medial and proximal Alfano maps."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from benchmarks.andes_chaiten_registration import FOLDER, terrain_match
from benchmarks.european_airfall import read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

# Embedded image 337. The three panels share a single raster in the source.
OFFSET = np.array([51.52202224731445, 58.608154296875])
PIXEL = (np.array([544.8779907226562, 596.6041259765625]) - OFFSET) / [1028, 1121]
BOX = {"b": (4, 767, 592, 1115), "c": (600, 767, 1024, 1115)}
SCALE = {"b": 60 / 111 / 103 * PIXEL[0], "c": 20 / 111 / 70.3 * PIXEL[0]}
ORIGIN = {"b": (np.array([87.89, 464.5]) - OFFSET) / PIXEL, "c": (np.array([409.93, 507.8]) - OFFSET) / PIXEL}
RADIUS = 18
STEP = 45


def study_terrain(folder, panel):
    """Illuminate terrain at 4× map resolution and block-average to map pixels."""
    left, top, right, bottom = BOX[panel]
    h, ratio = RADIUS, 4
    x0, y0 = ORIGIN[panel]
    f = SCALE[panel]
    x = np.arange(left - h, right + h, 1 / ratio) + .5 / ratio
    y = np.arange(top - h, bottom + h, 1 / ratio) + .5 / ratio
    u = ((x - x0) * f + .35456) * 3600
    v = ((y - y0) * f + .83300) * 3600
    z = np.zeros((len(v), len(u)), dtype="f")
    sources = {r["id"]: r for r in read_csv(FOLDER / "originals.csv")}
    for j in range(2):
        for i in range(2):
            rows = (v >= 3600 * j) & (v < 3600 * (j + 1))
            cols = (u >= 3600 * i) & (u < 3600 * (i + 1))
            if not (rows.any() and cols.any()):
                continue
            s = sources[("DEME" if i else "DEM") + ("-S" if j else "")]
            path = folder / s["local_name"]
            if sha256(path.read_bytes()).hexdigest() != s["sha256"]:
                raise ValueError("Different GLO-30 tile")
            im = np.asarray(Image.open(path))
            yq, xq = np.meshgrid(v[rows] - 3600 * j, u[cols] - 3600 * i, indexing="ij")
            z[np.ix_(rows, cols)] = map_coordinates(im, [yq, xq], order=1, mode="nearest")
    dy, dx = np.gradient(gaussian_filter(z, .7), f / ratio * 111100, f / ratio * 82000)
    dark = (dx + dy + np.sqrt(2)) / np.sqrt(1 + dx**2 + dy**2)
    dark = dark.reshape(bottom - top + 2*h, ratio, right - left + 2*h, ratio).mean(axis=(1, 3))
    return np.clip(np.rint((dark + .55) * 100), 1, 255).astype("u1")


def controls(img, panel):
    terrain = np.asarray(Image.open(FOLDER / f"A5{panel}-terrain.png")).astype(float)
    left, top, right, bottom = BOX[panel]
    w, h = STEP, RADIUS
    for j, y in enumerate(range(top, bottom-w+1, w)):
        for i, x in enumerate(range(left, right-w+1, w)):
            im = img[y:y+w, x:x+w]
            if im.std() < 3:
                continue
            search = terrain[y-top:y-top+w+2*h, x-left:x-left+w+2*h]
            u, v, q, flag = terrain_match(im, im > 0, search)
            dx, dy = u - h, v - h
            cx, cy = x + w / 2, y + w / 2
            x0, y0 = ORIGIN[panel]
            lon = -72.64544 + (cx + dx - x0) * SCALE[panel]
            lat = -42.83300 - (cy + dy - y0) * SCALE[panel]
            status = flag or ("weak" if q < .45 else "test" if (i + 2*j) % 4 == 0 else "train")
            yield dict(id=f"A5{panel}-{i}-{j}", x=cx, y=cy, longitude=f"{lon:.8f}", latitude=f"{lat:.8f}",
                       corr=f"{q:.5f}", offset_x=f"{dx:.5f}", offset_y=f"{dy:.5f}", status=status)


def control_bytes(originals):
    img = np.asarray(Image.open(originals / "Alfano-5-raw.jpg").convert("L")).astype(float)
    rows = [row for panel in "bc" for row in controls(img, panel)]
    return csv_bytes(list(rows[0]), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_extract", type=Path, help="Private original extracts from andes_chaiten_alfano.py")
    parser.add_argument("--dem", type=Path, help="Directory containing GLO-30 tiles listed in originals.csv")
    args = parser.parse_args()
    if args.dem:
        for panel in "bc":
            expected = np.asarray(Image.open(FOLDER / f"A5{panel}-terrain.png"))
            if not np.array_equal(study_terrain(args.dem, panel), expected):
                raise ValueError("Different terrain image")
    if control_bytes(args.private_extract) != (FOLDER / "Alfano-5-terrain-controls.csv").read_bytes():
        raise ValueError("Different terrain controls")
