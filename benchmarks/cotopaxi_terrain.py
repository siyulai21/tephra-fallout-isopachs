"""Test Cotopaxi terrain registration using a separately obtained article and two public DEMs."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter
from scipy.optimize import minimize
from scipy.signal import correlate

from benchmarks.sakurajima_satsuma import csv_bytes

PDF = "2d00fc0ff8328a951efffda37c78cc6a3fafa6dfd5547511685764ff08e32516"
SKADI = "4335eb5e6d3b71e27ca8d14757b815abceae002fc761f17634666143b0aab720"
COP = "7d6e82079cc2afa4e14684431da25a81d182d6dcd7b2f1c37aa66c5f1b7ede43"
IMAGES = ("745e5b797d1eafff44a16b432c83e35cd15f3aa5f256ac65c63675104738fdc3",
          "9837c776d800f410e3990a0c8e63d7e0457a6ba7c3953cdb217245d5b468b280")


def check(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected source edition {path.name}")
    return path


def backgrounds(pdf, folder):
    subprocess.run(["pdfimages", "-f", "4", "-l", "4", "-j", check(pdf, PDF), folder / "panel"], check=True)
    return [np.asarray(Image.open(check(folder / f"panel-{i:03}.jpg", h)), float)
            for i, h in enumerate(IMAGES)]


def terrains(skadi, cop, folder):
    hgt = np.fromfile(check(skadi, SKADI), ">i2").reshape(3601, 3601)
    yield "Skadi", gaussian_filter(hgt.astype(float), 1)[::3, ::3]
    target = folder / "heights.bin"
    subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-ot", "Float32", check(cop, COP), target],
                   check=True)
    yield "Copernicus", np.fromfile(target, "=f4").reshape(1200, 1200).astype(float)


def prepare(image):
    y, x = np.indices(image.shape)
    valid = ((x > 7) & (x < 360) & (y > 7) & (y < 292) &
             (minimum_filter(image, 4) > 120) & (image < 249))
    a = np.maximum(image, 148)
    signal = np.clip(gaussian_filter(a, 1) - gaussian_filter(a, 12), -45, 45)
    return signal, valid, (x//60 + y//60) % 2 == 1


def relief(z):
    sy, sx = np.gradient(z/92.)
    a = (1 + .707*(sy+sx)) / np.sqrt(1+sx*sx+sy*sy)
    return a - gaussian_filter(a, 11)


def coarse(signal, use, terrain):
    """Search around summit and 5 km bar scale, with uncentred normalized correlations."""
    subset = terrain[485:1060, 140:890]
    results = []
    for scale in np.arange(.84, 1.2, .02):
        y, x = np.indices(tuple(int(k*scale) for k in signal.shape))
        mask = map_coordinates(use.astype(float), [y/scale, x/scale], order=1)
        template = map_coordinates(signal*use, [y/scale, x/scale], order=1)
        num = correlate(subset, template, mode="valid")
        den = correlate(subset**2, mask, mode="valid")
        r = num / np.sqrt(np.sum(template**2) * den)
        j, i = np.unravel_index(r.argmax(), r.shape)
        yy, xx = np.indices(r.shape)
        outside = r[(yy-j)**2 + (xx-i)**2 > 100]
        results.append((r[j, i], outside.max(), i+140, j+485, scale))
    return max(results)


def similarity(a, b):
    u, v = a - a.mean(), b - b.mean()
    return np.sum(u*v) / np.sqrt(np.sum(u*u)*np.sum(v*v))


def score(values, y, x, terrain, params):
    i, j, sx, sy = params
    return similarity(values, map_coordinates(terrain, [j+sy*y, i+sx*x], order=1))


def register(signal, use, terrain):
    peak, rival, i, j, scale = coarse(signal, use, terrain)
    y, x = np.where(use)
    step = np.array([1., 1., 1/300, 1/300])
    start = np.array([i, j, scale, scale])

    def loss(delta):
        return -score(signal[use], y, x, terrain, start+delta*step)

    fit = minimize(loss, np.zeros(4), method="Powell", bounds=[(-5., 5.)]*4, tol=1e-6)
    if not fit.success:
        raise ArithmeticError(fit.message)
    return dict(initial_r=peak, outside_r=rival, training_r=-fit.fun), start + fit.x*step


def offsets(signal, use, terrain, params):
    """Check each disjoint 60 px test patch in a ±10 post square with no rescaling."""
    for row in range(5):
        for column in range(6):
            if (column+row) % 2:
                continue
            y, x = np.indices(signal.shape)
            keep = use & (x//60 == column) & (y//60 == row)
            coords = signal[keep], y[keep], x[keep], terrain
            values = [(score(*coords, params+[i, j, 0, 0]), i, j)
                      for i in range(-10, 11) for j in range(-10, 11)]
            peak, dx, dy = max(values)
            rival = max(r for r, i, j in values if (i-dx)**2+(j-dy)**2 > 16)
            yield dict(row=row, column=column, pixels=int(keep.sum()), dx=dx, dy=dy,
                       at_zero=score(*coords, params), peak=peak, competitor=rival,
                       resolved=bool(peak >= .4 and peak-rival >= .05 and max(abs(dx), abs(dy)) < 10))


def replay(pdf, skadi, cop):
    fits, checks = [], []
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        images = backgrounds(pdf, folder)
        for name, heights in terrains(skadi, cop, folder):
            field = relief(heights)
            for layer, image in zip((3, 5), images, strict=True):
                a, valid, train = prepare(image)
                info, params = register(a, valid & train, field)
                key = dict(layer=layer, terrain=name)
                fits.append(dict(**key, **dict(zip(("i", "j", "sx", "sy"), params, strict=True)), **info))
                checks.extend(dict(**key, **r) for r in offsets(a, valid & ~train, field, params))
    return fits, checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pdf", "skadi", "cop", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    for filename, rows in zip(("terrain", "patches"), replay(args.pdf, args.skadi, args.cop), strict=True):
        with (args.output / f"{filename}.csv").open("xb") as output:
            output.write(csv_bytes(list(rows[0]), rows))
