"""Test the longitude labels in Harpel et al. (2023) Figure 1.

The published graticule, rendered base relief and reference terrain are
different observations. The deposit markers play no role in the alignment.
"""
import argparse
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/sources/misti-sacarosa"
OUT = ROOT / "data/audits/misti-sacarosa/geometry"
PLAN = "748d5911a54b853873469028bcc65208b720ddb3547bc3cdccb464d4dde13635"
NATIVE = "42c3fce41e84891667b31cb3c1646627fd3395d30e7c404f78af35e9ee2a1c1c"
PIXELS = "95cd2b8577bbb8a4278ba1eaecea92f433838c8ca748b68452ce78006f38405a"
GEO = Geod(ellps="WGS84")
VENT = (-71.4056, -16.2991)
PROJECT = Transformer.from_crs(4326, 32719, always_xy=True)
PANELS = {"b": 56, "c": 630}
ORIGINS = {"literal": None, "east": -71.4, "middle": -71.55, "west": -71.7}
LAYERS = {"GLO30": 3600, "GLO90": 1200, "Skadi": 3600}
MASKS = ("primary", "all", "expanded")
PARTS = ("all", "west", "east", "north", "south")
OFFSETS = ("unshifted", "training")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def tab(rows):
    f = StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def encoded(metadata):
    return (json.dumps(metadata, indent=2, allow_nan=False, ensure_ascii=False)+"\n").encode()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source(directory, key):
    record, = (r for r in read(SRC/"geometry-sources.csv") if r["key"] == key)
    path = directory/record["file"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Review changed source {path.name}")
    return path


def native(directory):
    """Use Poppler's embedded JPEG extraction. Rendering would change the marks."""
    with TemporaryDirectory() as tmp:
        stem = Path(tmp)/"fig"
        subprocess.run(["pdfimages", "-f", "2", "-l", "2", "-j", str(source(directory, "F1")),
                        str(stem)], check=True)
        path = stem.with_name("fig-000.jpg")
        if digest(path) != NATIVE:
            raise ValueError("Unexpected JPEG stream")
        with Image.open(path) as image:
            a = np.array(image.convert("L"))
    if a.shape != (1275, 1500) or sha256(a.tobytes()).hexdigest() != PIXELS:
        raise ValueError("Inspect changed decoder")
    return a


def metric(lat):
    """East and north metres per degree from WGS84 ellipsoid radii."""
    factor = 1-GEO.es*np.sin(np.deg2rad(lat))**2
    n = GEO.a/np.sqrt(factor)
    return np.deg2rad(n*np.cos(np.deg2rad(lat))), np.deg2rad(n*(1-GEO.es)/factor)


def axis_reading(x, case):
    """Interpolate the two alternative .10° spacings about a fixed label."""
    ref = ORIGINS[case]
    return x if ref is None else ref+(x-ref)*(2/3)


@dataclass(frozen=True)
class Frame:
    panel: str
    case: str
    coefficients: np.ndarray
    tick_errors: tuple

    def lonlat(self, x, y):
        a, b = self.coefficients
        return (a[0]+a[1]*x+a[2]*y, b[0]+b[1]*x+b[2]*y)

    def xy(self, lon, lat):
        m = self.coefficients
        x = np.asarray(lon)-m[0, 0]
        y = np.asarray(lat)-m[1, 0]
        a, b = np.linalg.inv(m[:, 1:])
        return a[0]*x+a[1]*y, b[0]*x+b[1]*y


def frame(panel, case):
    if digest(SRC/"POSITION.md") != PLAN:
        raise ValueError("Check the registered map comparison")
    marks = [r for r in read(SRC/"graticule.csv") if r["panel"] == panel]
    coeff, errors = [], []
    for axis, count in (("longitude", 6), ("latitude", 8)):
        records = [r for r in marks if r["axis"] == axis]
        if len(records) != count:
            raise ValueError("Missing or repeated graticule mark")
        a = np.array([(1, float(r["x"]), float(r["y"])) for r in records])
        b = np.array([float(r["value"]) for r in records])
        values = axis_reading(b, case) if axis == "longitude" else b
        solution, _, rank, _ = np.linalg.lstsq(a, values, rcond=None)
        if rank != 3:
            raise ValueError("Graticule not identifiable")
        coeff.append(solution)
        errors.append((a@solution-values)/np.linalg.norm(solution[1:]))
    return Frame(panel, case, np.array(coeff), tuple(errors))


def geometry(mapping):
    """Check similarity against 12 inferred graticule intersections in UTM 19S."""
    shift = 575 if mapping.panel == "c" else 0
    origin = mapping.lonlat(714, 239+shift)
    east, north = mapping.lonlat(574, 1222 if shift else 560)
    w, s = mapping.lonlat(866, 1222 if shift else 560)
    height = GEO.inv(*mapping.lonlat(470, 120+shift), *mapping.lonlat(470, 412+shift))[2]
    lon, lat = np.meshgrid(axis_reading(np.array([-71.7, -71.55, -71.4]), mapping.case),
                           np.arange(4)*-.05-16.25)
    x, y = mapping.xy(lon, lat)
    u, v = PROJECT.transform(lon, lat)
    a = (x-x.mean())-1j*(y-y.mean())
    b = (u-u.mean())+1j*(v-v.mean())
    scale = np.vdot(a, b)/np.vdot(a, a)
    error = abs(a*scale-b)
    return dict(panel=mapping.panel, case=mapping.case,
                lon_tick_max_px=round(float(abs(mapping.tick_errors[0]).max()), 3),
                lat_tick_max_px=round(float(abs(mapping.tick_errors[1]).max()), 3),
                horizontal_292px_m=round(GEO.inv(east, north, w, s)[2], 1),
                vertical_292px_m=round(height, 1),
                crater_lon=round(float(origin[0]), 7), crater_lat=round(float(origin[1]), 7),
                from_gvp_m=round(GEO.inv(*origin, *VENT)[2], 1),
                UTM19_m_per_px=round(float(abs(scale)), 5),
                UTM19_deg_counterclockwise=round(float(np.angle(scale, deg=True)), 5),
                UTM19_rms_m=round(float(np.mean(error**2)**.5), 2),
                UTM19_max_m=round(float(error.max()), 2))


def native_region(directory, key):
    """Read the same surrounding region without warping or changing native posts."""
    n = LAYERS[key]
    left, top, width, height = (int(round(v*n)) for v in (.20, .18, .55, .29))
    path = source(directory, key)
    if key == "Skadi":
        z = np.frombuffer(gzip.decompress(path.read_bytes()), dtype=">i2")
        z = z.reshape((n+1, n+1))[top:top+height, left:left+width].copy()
    else:
        meta = json.loads(subprocess.check_output(["gdalinfo", "-json", str(path)]))
        if (meta["size"] != [n, n] or meta["metadata"][""]["AREA_OR_POINT"] != "Point"
                or meta["bands"][0]["type"] != "Float32" or not np.allclose(
                    meta["geoTransform"], (-72-.5/n, 1/n, 0, -16+.5/n, 0, -1/n),
                    atol=1e-11, rtol=0)):
            raise ValueError("Check DEM registration")
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"surface.bin"
            offsets = list(map(str, (left, top, width, height)))
            subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-srcwin", *offsets,
                            str(path), str(file)], check=True)
            if "byte order = 0" not in file.with_suffix(".hdr").read_text():
                raise ValueError("Non-little-endian raster")
            z = np.fromfile(file, dtype="<f4").reshape(height, width)
    if not np.isfinite(z).all() or z.min() <= 0 or z.max() > 7000:
        raise ValueError("Inspect DEM coverage")
    return -72+left/n, -16-top/n, z


@dataclass(frozen=True)
class Relief:
    key: str
    west: float
    north: float
    normals: np.ndarray

    def sample(self, offsets, east, north):
        col, row, px, py = offsets
        u, v = col+px*east, row-py*north
        _, h, w = self.normals.shape
        if (u.min() < 1 or u.max() > w-2 or v.min() < 1 or v.max() > h-2):
            raise ValueError("Normal sample on border")
        z = np.stack((v, u))
        return np.stack([ndimage.map_coordinates(c, z, order=1, prefilter=False)
                         for c in self.normals], axis=-1)


def relief(directory, key):
    west, north, raw = native_region(directory, key)
    n = LAYERS[key]
    dx, dy = metric(north-np.arange(raw.shape[0])/n)
    down, right = np.gradient(raw.astype(float))
    # East, north, up. The height derivative northward has opposite row sign.
    a, b = -right*n/dx[:, None], down*n/dy[:, None]
    inv_length = 1/np.sqrt(1+a*a+b*b)
    normal = np.stack((a*inv_length, b*inv_length, inv_length))
    return Relief(key, west, north, normal)


def offsets(terrain, mapping, x, y):
    lon, lat = mapping.lonlat(x, y)
    dx, dy = metric(lat)
    n = LAYERS[terrain.key]
    return (lon-terrain.west)*n, (terrain.north-lat)*n, n/dx, n/dy

@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    y: np.ndarray
    gray: np.ndarray
    column: np.ndarray
    row: np.ndarray
    clear: np.ndarray

    @property
    def training(self):
        return (self.column+self.row) % 2 == 0

    def keep(self, step, which):
        take = ((self.x-self.x.min()) % step == 0) & ((self.y-self.y.min()) % step == 0)
        if which == "all":
            return take
        if which not in ("primary", "expanded"):
            raise ValueError("Unknown selection")
        baseline = take & (self.gray >= 65) & (self.gray <= 245)
        return baseline & self.clear if which == "expanded" else baseline


def panel_data(image, panel):
    y0 = PANELS[panel]
    r, c = np.indices((504, 888), dtype=np.int32)
    y, x = r+y0, c+24
    a = image[y0-4:y0+508, 490:1386]
    if a.shape != (512, 896):
        raise ValueError("Check native figure area")
    clear = ndimage.minimum_filter(a, size=9)[4:-4, 4:-4] >= 65
    return Panel(x, y, np.asarray(image[y, x+470], float), c//148, r//126, clear)


def fit(normals, intensity):
    """Ordinary least squares with centered predictors and a free intercept."""
    baseline = intensity.mean()
    mean = normals.mean(axis=0)
    x, y = normals-mean, intensity-baseline
    beta = np.linalg.solve(x.T@x, y@x)
    residual = y-x@beta
    return baseline, beta, baseline-mean@beta, float((residual@residual)/(y@y))


def search(terrain, mapping, panel, identity):
    train = panel.training & panel.keep(4, "primary")
    y = panel.gray[train]
    spec = offsets(terrain, mapping, panel.x[train], panel.y[train])
    scores = {}
    records = []

    def attempt(e, n, phase):
        if (e, n) in scores or abs(e) > 1000 or abs(n) > 1000:
            return
        z = terrain.sample(spec, e, n)
        loss = fit(z, y)[-1]
        scores[e, n] = loss
        records.append(dict(**identity, phase=phase, east_m=e, north_m=n,
                            train_fraction_error=round(loss, 9)))

    def best():
        return min(scores, key=lambda v: (scores[v], v[0]**2+v[1]**2, v))

    for e, n in product(range(-1000, 1001, 100), repeat=2):
        attempt(e, n, "coarse")
    e0, n0 = best()
    for a, b in product(range(-100, 101, 20), repeat=2):
        attempt(e0+a, n0+b, "fine")
    return best(), records


def measure(y, prediction, baseline):
    a = y-y.mean()
    b = prediction-prediction.mean()
    length = np.sqrt((a@a)*(b@b))
    norm, diff = y-baseline, y-prediction
    variance = norm@norm
    return dict(n=len(y), correlation=round(float((a@b)/length), 7) if length else "",
                mse_ratio=round(float((diff@diff)/variance), 7) if variance else "")


def evaluate(panel, normals, identity, membership):
    """Evaluate only on odd blocks. No coefficients are fit on holdout pixels."""
    summaries, blocks = [], []
    for step, name, train, valid in membership:
        baseline, beta, const, error = fit(normals[train], panel.gray[train])
        y = panel.gray[valid]
        pred = const+normals[valid]@beta
        c, r = panel.column[valid], panel.row[valid]
        key = dict(**identity, stride=step, mask=name)
        metrics = dict(n_train=int(train.sum()), gray_mean=round(float(baseline), 4),
                       constant=round(float(const), 6), east=round(float(beta[0]), 6),
                       north=round(float(beta[1]), 6), up=round(float(beta[2]), 6),
                       train_fraction_error=round(error, 8))
        for part, where in zip(PARTS, (slice(None), c < 3, c >= 3, r < 2, r >= 2), strict=True):
            summaries.append(dict(**key, region=part, **metrics,
                                  **measure(y[where], pred[where], baseline)))
        for j, i in product(range(4), range(6)):
            if (j+i) % 2 == 0:
                continue
            where = (r == j) & (c == i)
            blocks.append(dict(**key, row=j, column=i, **measure(y[where], pred[where], baseline)))
    return summaries, blocks


def selections(panel):
    train = panel.training
    for step, name in product((1, 2), MASKS):
        members = panel.keep(step, name)
        yield step, name, members & train, members & ~train


def trial(terrain, mapping, panel, membership):
    label = dict(layer=terrain.key, panel=mapping.panel, case=mapping.case)
    shift, history = search(terrain, mapping, panel, label)
    scores, blocks = [], []
    sample = offsets(terrain, mapping, panel.x, panel.y)
    for method, (e, n) in zip(OFFSETS, ((0, 0), shift), strict=True):
        normal = terrain.sample(sample, e, n)
        identity = dict(**label, placement=method, east_m=e, north_m=n,
                        on_boundary=int(max(abs(e), abs(n)) == 1000))
        a, b = evaluate(panel, normal, identity, membership)
        scores.extend(a)
        blocks.extend(b)
        if method == OFFSETS[0]:
            del normal
    return scores, blocks, history


def panel_offset(image):
    """Check for reuse of imagery at every vertical shift between 564 and 584."""
    panel = panel_data(image, "b")
    take = panel.keep(1, "expanded")
    result = []
    for delta in range(564, 585):
        shifted = image[panel.y+delta, panel.x+470]
        common = take & (shifted >= 65) & (shifted <= 245)
        y = panel.gray[common]
        pred = shifted[common].astype(float)
        result.append(dict(delta=delta, **measure(y, pred, y.mean())))
    return result


def write_or_check(path, payload, write):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    elif path.read_bytes() != payload:
        raise ValueError(f"Changed result {path}")


def compare(directory, *, write=False, layers=tuple(LAYERS)):
    maps = {(p, k): frame(p, k) for p, k in product(PANELS, ORIGINS)}
    write_or_check(OUT/"geometry.csv", tab([geometry(m) for m in maps.values()]), write)
    image = native(directory)
    write_or_check(OUT/"offset.csv", tab(panel_offset(image)), write)
    for key in layers:
        terrain = relief(directory, key)
        scores, blocks, coarse = [], [], []
        for name in PANELS:
            panel = panel_data(image, name)
            masks = tuple(selections(panel))
            for case in ORIGINS:
                x, y, z = trial(terrain, maps[name, case], panel, masks)
                scores.extend(x)
                blocks.extend(y)
                coarse.extend(z)
                print(key, name, case, [(v["east_m"], v["north_m"], v["correlation"], v["mse_ratio"])
                                        for v in x if v["stride"] == 1 and v["mask"] == "primary"
                                        and v["region"] == "all"], flush=True)
        for stem, rows in (("scores", scores), ("blocks", blocks), ("search", coarse)):
            write_or_check(OUT/f"{key}-{stem}.csv", tab(rows), write)
        del terrain


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--layers", choices=tuple(LAYERS), nargs="+", default=tuple(LAYERS))
    compare(**vars(cli.parse_args()))
