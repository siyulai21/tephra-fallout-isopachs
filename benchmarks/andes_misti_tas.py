"""Cross-check whole-rock counts and diagram coverage in C100 Figure 3.41."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_geometry as geo


OUT = cs.OUT/"tas"
PIXELS = "1ed1e9a7535dd2153bd8aa15733a59053f07464610316503fa9e66783dd41f33"
WIDTH = {"older": 45., "younger": 53., "2050": 42.}
# Age colours are hypotheses from the named groups and stratigraphy.
# Several sectors or dates are explicitly ambiguous.
OLD_NAMES = set("020A 020D 021A 021D 029A 029C 033A 033Bi 033Bs 033E "
                "034A 034B 035A 035B 035F 038A 038C".split())
YOUNG_NAMES = set("004G 004J 011A 011B 026R".split())


def prior(suffix):
    if suffix in OLD_NAMES:
        return "older", "candidate"
    if suffix == "004I":
        return "2050", "explicit"
    if suffix in YOUNG_NAMES:
        return "younger", "candidate"
    return "younger", "fallback_without_assignment"


def image(path):
    with TemporaryDirectory() as tmp:
        stem = Path(tmp)/"fig"
        subprocess.run(["pdfimages", "-f", "89", "-l", "89", "-png", str(path),
                        str(stem)], check=True)
        with Image.open(stem.with_name("fig-000.png")) as raster:
            a = np.array(raster.convert("RGB"))
    if a.shape != (999, 1376, 3) or sha256(a.tobytes()).hexdigest() != PIXELS:
        raise ValueError("Check the Fig. 3.41 image decoder")
    return a


def ticks(a):
    # Bottom and left axes including the frame ends.
    dark = a.max(axis=2) < 70
    for label, axis, values in (("silica", dark[858], np.arange(40, 78)),
                                ("alkalis", dark[:, 145], np.arange(14, -1, -1))):
        included = np.flatnonzero(axis)
        if label == "alkalis":
            included = included[included < 880]
        parts = np.split(included, np.where(np.diff(included) > 1)[0]+1)
        centres = np.array([np.mean(v) for v in parts])
        if len(parts) != len(values):
            raise ValueError("Check tick count")
        slope, origin = np.polyfit(values, centres, 1)
        fitted = origin+slope*values
        for loc, value, expected in zip(centres, values, fitted, strict=True):
            yield dict(axis=label, printed=int(value), px=float(loc),
                       from_fit=round(float(loc-expected), 3),
                       origin=round(float(origin), 8), slope=round(float(slope), 8))


def symbol_pixels(rgb):
    # Keep data and their immediate surrounds. Remove the legend and tiny
    # fragments from compression of symbol borders and black text.
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    masks = {
        "older": (blue-red > 32) & (blue-green > 32) & (abs(red-green) < 35),
        "younger": (green-red > 60) & (green-blue > 24),
        "2050": (red-green > 45) & (blue-green > 45),
    }
    ys, xs = np.indices(red.shape)
    for label, preliminary in masks.items():
        blocks, _ = ndimage.label(preliminary & (ys >= 270) & (xs >= 130) & (ys < 875))
        counts = np.bincount(blocks.ravel())
        mask = (blocks > 0) & (counts[blocks] >= 20)
        yield label, np.column_stack((xs[mask], ys[mask]))


def classify(silica, alk):
    """Resolve the fields occupied by the 64 records on the printed diagram.

    The right boundary of dacite below y=8 is interpolated from (69,8)
    to the plotted lower end near (73.5,3). Above 8 use the vertical boundary.
    """
    if not 45 <= silica < 77 or not 0 < alk < 9:
        raise ValueError("Out of scope for the occupied TAS fields")
    if silica < 52:
        if alk > 5:
            raise ValueError("Check an unoccupied alkaline field")
        return "basalt"
    if silica < 57:
        if alk > 5+(silica-52)*.9/5:
            if alk > 5.9+(57-silica)*3.4/4:
                return "trachyandesite"
            return "basaltic_trachyandesite"
        return "basaltic_andesite"
    if silica < 63:
        return "trachyandesite" if alk > 5.9+(silica-57)*1.1/6 else "andesite"
    if silica < 69:
        return "trachydacite" if alk > 7+(silica-63)/6 else "dacite"
    return "rhyolite" if silica >= 69+.9*max(0., 8-alk) else "dacite"


def predict(rows, positions):
    params = {r["axis"]: (r["origin"], r["slope"]) for r in positions}
    results = []
    for sample in rows:
        code = sample.code
        given, status = prior(code.rsplit("-", 1)[1])
        for state, values in (("dry", sample.dry), ("raw", sample.raw)):
            s = float(values["SiO2"])
            k = float(values["Na2O"])+float(values["K2O"])
            x, y = (a+b*v for (a, b), v in zip((params["silica"], params["alkalis"]),
                                               (s, k), strict=True))
            field = classify(s, k)
            near = set()
            for ds, dk in product((-.005, .005), (-.01, .01)):
                near.add(classify(s+ds, k+dk))
            results.append(dict(id=code, prior=given, status=status, basis=state,
                                x=round(x, 3), y=round(y, 3), field=field,
                                boundary=" ".join(sorted(near)) if len(near) > 1 else ""))
    return results


def distances(positions, pixels):
    query = np.array([(r["x"], r["y"]) for r in positions])
    d = {key: cKDTree(p).query(query)[0] for key, p in pixels.items()}
    for i, base in enumerate(positions):
        rec = base.copy()
        for name, values in d.items():
            rec[name+"_px"] = round(float(values[i]), 3)
        expected = base["prior"]
        rec["nearest"] = min(d, key=lambda k: d[k][i])
        for label, value in (("same", d[expected][i]/WIDTH[expected]),
                             ("any", min(d[k][i]/WIDTH[k] for k in d))):
            rec[label+"_diameters"] = round(float(value), 6)
            for key, lim in (("quarter", .25), ("half", .5), ("one", 1.)):
                rec[label+"_"+key] = int(value <= lim)
        yield rec


def coverage(positions, pixels):
    for basis in ("dry", "raw"):
        used = [r for r in positions if r["basis"] == basis]
        for name, points in pixels.items():
            pts = np.array([(row["x"], row["y"]) for row in used])
            d, _ = cKDTree(pts).query(points)
            i = d.argmax()
            yield dict(basis=basis, colour=name, n=len(points),
                       far_x=int(points[i, 0]), far_y=int(points[i, 1]),
                       max_px=round(float(d[i]), 3),
                       beyond_half_n=int((d > WIDTH[name]*.5).sum()),
                       beyond_full_n=int((d > WIDTH[name]).sum()))


def analysis(path, columns):
    raster = image(path)
    control = list(ticks(raster))
    data = predict(ch.lab(columns), control)
    points = dict(symbol_pixels(raster))
    return {"ticks": control, "diagram": list(distances(data, points)),
            "coverage": list(coverage(data, points))}


def consistency(rows):
    states = {}
    for basis in ("raw", "dry"):
        sample = [r for r in rows if r["basis"] == basis]
        if len(sample) != 64 or len({s["id"] for s in sample}) != 64:
            raise ValueError("Incomplete diagram predictions")
        totals = Counter(r["field"] for r in sample)
        state = dict(sorted(totals.items()))
        for key in ("same", "any"):
            for criterion in ("quarter", "half", "one"):
                field = key+"_"+criterion
                state[field] = sum(int(r[field]) for r in sample)
        states[basis] = state
    return states


def run(*, directory=None, write=False):
    if directory is None:
        if write:
            raise ValueError("Require original diagram and data")
        records = {s: geo.read(OUT/(s+".csv")) for s in ("ticks", "diagram", "coverage")}
    else:
        paths = cs.filemap(directory)
        records = analysis(paths["saca-c100.pdf"], cs.analyses(paths["saca-rock.docx"]))
    files = {key+".csv": geo.tab(values) for key, values in records.items()}
    info = {"pixels": PIXELS, "design": geo.digest(cs.SRC/"CONTROLS.md"),
            "sources": geo.digest(cs.SRC/"publications.csv"),
            "summary": consistency(records["diagram"])}
    for key in sorted(files):
        info[key] = sha256(files[key]).hexdigest()
    files["diagnostic.json"] = geo.encoded(info)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    for key, payload in files.items():
        if write:
            (OUT/key).write_bytes(payload)
        elif (OUT/key).read_bytes() != payload:
            raise ValueError(f"Check {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
