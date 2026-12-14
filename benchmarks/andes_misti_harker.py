"""Do C100 Harker diagrams explain the apparently missing blue square?

Compare all eight oxide panels, including clipped or covered colour evidence.
A repeated horizontal projection distinguishes only a plotted composition.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from benchmarks import andes_misti_axes as ax
from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_tas as tas


OUT = cs.OUT/"harker"
PIXELS = "a34ffc512e7e2c4f2c41e230a35a42559068acb18c703b871c4b5f175181040f"
COLOURS = {"older": 26., "younger": 31., "2050": 34.}
SYMBOLS = ("M1", "M2", "M3", "M4")
ASSOCIATIONS = {"M1": "33t-MST-R22-038B", "M2": ch.SE,
                "M3": "MIS-VR21-020D", "M4": ""}
MIDDLE = (ch.SW, ch.SE, ASSOCIATIONS["M1"], ASSOCIATIONS["M3"], "33t-MST-R22-032D")
ISOLATED = ("33t-MST-R22-037C", "MIS-VR21-004G", "33t-MST-R22-031A", "MIS-VR21-004I")
CASES = ("raw", "dry", "closed", "FeO", "FeO_display_Fe2O3")


def image(path):
    with TemporaryDirectory() as tmp:
        stem = Path(tmp)/"fig"
        subprocess.run(["pdfimages", "-f", "90", "-l", "90", "-png", str(path),
                        str(stem)], check=True)
        with Image.open(stem.with_name("fig-000.png")) as bitmap:
            a = np.array(bitmap.convert("RGB"))
    if a.shape != (2794, 1808, 3) or sha256(a.tobytes()).hexdigest() != PIXELS:
        raise ValueError("Check Harker raster")
    return a


@dataclass(frozen=True)
class Frame:
    element: str
    x0: float
    dx: float
    y0: float
    dy: float

    def coord(self, x, y):
        return (x-self.x0)/self.dx, (y-self.y0)/self.dy

    def plot(self, sx, sy):
        return self.x0+self.dx*sx, self.y0+self.dy*sy


def panels():
    records = geo.read(cs.SRC/"harker-panels.csv")
    if sorted(r["element"] for r in records) != sorted(set(ch.MAJOR)-{"SiO2", "MnO"}):
        raise ValueError("Review plotted oxides")
    return records


def runs(row):
    indexes = np.flatnonzero(row)
    if not len(indexes):
        return []
    return np.split(indexes, np.where(np.diff(indexes) > 1)[0]+1)


def axes(raster, panel):
    """Locate both tick series, retaining every anchor and fitted residual."""
    l, t, h, b = (int(panel[name]) for name in ("left", "top", "right", "bottom"))
    upper, lower, step = (float(panel[name]) for name in ("high", "low", "step"))
    tx = raster[b-9, l-3:h+4].max(axis=1) < 65
    ty = raster[t-4:b+5, l+8].max(axis=1) < 65
    readings = (("x", np.arange(50, 81, 5), tx, l-3),
                ("y", np.linspace(upper, lower, round((upper-lower)/step)+1), ty, t-4))
    records, frame = [], []
    for key, values, mask, shift in readings:
        centres = np.array([float(segment.mean())+shift for segment in runs(mask)])
        if len(centres) != len(values):
            raise ValueError(f"Check ticks for {panel['element']} axis {key}: {centres}")
        a, c = np.polyfit(values, centres, 1)
        frame.extend((float(c), float(a)))
        for px, v in zip(centres, values, strict=True):
            records.append(dict(element=panel["element"], axis=key, wt_pct=round(float(v), 3),
                                px=px, origin=round(float(c), 7), slope=round(float(a), 7),
                                residual=round(float(px-(c+a*v)), 3)))
    return Frame(panel["element"], *frame), records


def pixels(raster, panel):
    l, t, h, b = (int(panel[name]) for name in ("left", "top", "right", "bottom"))
    red, green, blue = raster[t:b, l:h].astype(np.int16).transpose(2, 0, 1)
    masks = {
        "older": (blue-red > 32) & (blue-green > 32) & (abs(red-green) < 35),
        "younger": (green-red > 60) & (green-blue > 24),
        "2050": (red-green > 45) & (blue-green > 45),
    }
    for colour, mask in masks.items():
        if panel["legend"] == "yes":
            mask[:226-t, 426-l:] = False
        codes, _ = ndimage.label(mask)
        sizes = np.bincount(codes.ravel())
        y, x = np.where((codes > 0) & (sizes[codes] >= 12))
        yield colour, np.column_stack((l+x, t+y))


def composition(sample, case):
    names = ch.MAJOR
    if case in ("raw", "dry"):
        values = sample.raw if case == "raw" else sample.dry
        return {k: float(values[k]) for k in names}
    v = np.array([float(sample.raw[k]) for k in names])
    if case.startswith("FeO"):
        v[names.index("Fe2O3")] /= ch.IRON
    elif case != "closed":
        raise ValueError("Unknown basis")
    w = v*100/v.sum()
    if case == "FeO_display_Fe2O3":
        w[names.index("Fe2O3")] *= ch.IRON
    return dict(zip(names, w, strict=True))


def compare(assays, frame, point_sets):
    trees = {k: cKDTree(v) for k, v in point_sets.items() if len(v)}
    for case in CASES:
        projected = []
        for sample in assays:
            row = composition(sample, case)
            projected.append(frame.plot(row["SiO2"], row[frame.element]))
        dist = {label: tree.query(projected)[0] for label, tree in trees.items()}
        for i, sample in enumerate(assays):
            suffix = sample.code.rsplit("-", 1)[1]
            expected, quality = tas.prior(suffix)
            nearest = min(trees, key=lambda k: dist[k][i])
            closest = min(dist[name][i]/COLOURS[name] for name in trees)
            matched = dist[expected][i]/COLOURS[expected] if expected in dist else None
            p, q = projected[i]
            item = dict(element=frame.element, basis=case, id=sample.code,
                        expected=expected, designation=quality, x=round(float(p), 3),
                        y=round(float(q), 3), nearest=nearest)
            for colour in COLOURS:
                item["d_"+colour] = round(float(dist[colour][i]), 3) if colour in dist else ""
            for key, value in (("any", closest), ("same", matched)):
                item[key+"_diameters"] = "" if value is None else round(float(value), 6)
                for name, cut in (("quarter", .25), ("half", .5), ("whole", 1.)):
                    item[key+"_"+name] = "" if value is None else int(value <= cut)
            yield item


def blue_fit(raster, guess_x, guess_y):
    """Refine a visible square centre within ±3 px of the manual reading.

    Score each plausible border and interior separately against dark and
    light ink. White or green overprint contributes no agreement. A hidden
    corner can be reconstructed from other edges but is never required.
    """
    best = None
    for cx, cy in product(range(guess_x-16, guess_x-9), range(guess_y-16, guess_y-9)):
        for w, h in product((26, 27), repeat=2):
            x, y = cx+(w-1)/2, cy+(h-1)/2
            if max(abs(x-guess_x), abs(y-guess_y)) > 3:
                continue
            red, green, blue = raster[cy:cy+h, cx:cx+w].transpose(2, 0, 1)
            dark = (red < 60) & (green < 60) & (blue > 110)
            fill = (red >= 140) & (red < 205) & (green >= 140) & (green < 205) & (blue > 220)
            outline = np.ones_like(dark)
            outline[3:-3, 3:-3] = False
            score = float(((dark & outline).sum()-(fill & outline).sum()
                           +(fill & ~outline).sum()-(dark & ~outline).sum())/(w*h))
            votes = [int(side.sum()) for side in (dark[:, :3], dark[:3, :],
                                                  dark[:, -3:], dark[-3:, :])]
            candidate = (score, -abs(x-guess_x)-abs(y-guess_y), x, y, w, h, votes)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        raise ValueError("Check square centres")
    score, _, x, y, w, h, votes = best
    return dict(x=x, y=y, width=w, height=h, score=round(score, 6),
                left=votes[0], top=votes[1], right=votes[2], bottom=votes[3])


def squares(raster, frame):
    guesses, = (row for row in geo.read(cs.SRC/"harker-squares.csv")
                if row["element"] == frame.element)
    for label in SYMBOLS:
        x, y = int(guesses[label+"_x"]), int(guesses[label+"_y"])
        box = blue_fit(raster, x, y)
        sx, sy = frame.coord(box["x"], box["y"])
        yield dict(element=frame.element, symbol=label, guess_x=x, guess_y=y, **box,
                   silica=round(sx, 6), oxide=round(sy, 6),
                   x_half_interval=round(box["width"]/(2*frame.dx), 6),
                   y_half_interval=round(-box["height"]/(2*frame.dy), 6),
                   x_two_px=round(2/frame.dx, 6), y_two_px=round(-2/frame.dy, 6))


def recurrences(sq):
    names = {r["element"] for r in sq}
    for label in SYMBOLS:
        subset = [r for r in sq if r["symbol"] == label]
        if len(subset) != 8 or {r["element"] for r in subset} != names:
            raise ValueError("Missing projection of a possible composition")
        horizontal = [float(r["silica"]) for r in subset]
        apparent = float(np.mean(horizontal))+sum(float(r["oxide"]) for r in subset)
        row = dict(symbol=label, assigned=ASSOCIATIONS[label],
                   silica_mean=round(float(np.mean(horizontal)), 6),
                   min=round(min(horizontal), 6), max=round(max(horizontal), 6),
                   total_without_Mn=round(apparent, 6))
        for mode, xkey, ykey in (("two", "x_two_px", "y_two_px"),
                                 ("box", "x_half_interval", "y_half_interval")):
            lower = max(float(r["silica"])-float(r[xkey]) for r in subset)
            upper = min(float(r["silica"])+float(r[xkey]) for r in subset)
            row["silica_"+mode+"_lo"] = round(lower, 6)
            row["silica_"+mode+"_hi"] = round(upper, 6)
            row["sum_"+mode+"_lo"] = round(lower+sum(
                max(0., float(r["oxide"])-float(r[ykey])) for r in subset), 6)
            row["sum_"+mode+"_hi"] = round(upper+sum(
                float(r["oxide"])+float(r[ykey]) for r in subset), 6)
        yield row


def occupied(frame, points, samples):
    """Visible vertical intervals in a ±2 px strip at each dry x coordinate."""
    silica = {code: float(samples[code].dry["SiO2"]) for code in MIDDLE+ISOLATED}
    # Keep the unpaired mark as a separate location hypothesis.
    silica["M4_preliminary"] = 66.9
    for code, x_value in silica.items():
        x, _ = frame.plot(x_value, 0)
        for colour, pts in points.items():
            ix = pts[abs(pts[:, 0]-x) <= 2, 1]
            mask = np.zeros(2794, dtype=bool)
            mask[ix] = True
            intervals = runs(mask)
            base = dict(element=frame.element, id=code, silica=x_value, x=round(x, 4),
                        colour=colour, n=len(intervals))
            if not intervals:
                yield dict(**base, top="", bottom="", lower="", upper="")
            for span in intervals:
                top, bottom = int(span[0]), int(span[-1])
                yield dict(**base, top=top, bottom=bottom,
                           lower=round(frame.coord(x, bottom)[1], 6),
                           upper=round(frame.coord(x, top)[1], 6))


def square_comparison(sq, data):
    lookup = {(r["basis"], r["element"], r["id"]):
              (float(r["x"]), float(r["y"])) for r in data}
    ids = list(dict.fromkeys(r["id"] for r in data))
    for case, sym in product(CASES, SYMBOLS):
        rows = [r for r in sq if r["symbol"] == sym]
        scores = []
        for code in ids:
            delta, width = [], []
            for r in rows:
                x, y = lookup[case, r["element"], code]
                delta.append((abs(float(r["x"])-x), abs(float(r["y"])-y)))
                width.append((float(r["width"])/2, float(r["height"])/2))
            a = np.asarray(delta)
            w = np.asarray(width)
            scores.append(dict(id=code, worst=round(float(np.max(a)), 4),
                               x_median=round(float(np.median(a[:, 0])), 4),
                               y_median=round(float(np.median(a[:, 1])), 4),
                               beyond_half=int((a > w).any(axis=1).sum()),
                               beyond_two_px=int((a > 2).any(axis=1).sum())))
        ordered = sorted(scores, key=lambda r: (r["worst"], r["id"]))
        for rank, info in enumerate(ordered, 1):
            if rank <= 2 or info["id"] in MIDDLE or not info["beyond_half"]:
                yield dict(case=case, symbol=sym, minimax_rank=rank, **info)


def summary(data):
    headings = [r["element"] for r in panels()]
    if len(data) != 64*len(headings)*len(CASES):
        raise ValueError("Incomplete Harker projection")
    for case in CASES:
        for label in ["all", *headings, "four_controls", *MIDDLE]:
            relevant = []
            for r in data:
                if r["basis"] != case:
                    continue
                if (label == "all" or label == r["element"] or label == r["id"]
                        or (label == "four_controls" and r["id"] in ISOLATED)):
                    relevant.append(r)
            base = dict(case=case, series=label, n=len(relevant))
            for key in ("any", "same"):
                dist = [float(r[key+"_diameters"]) for r in relevant if r[key+"_diameters"] != ""]
                base[key+"_available"] = len(dist)
                base[key+"_median"] = round(float(np.median(dist)), 6)
                base[key+"_maximum"] = round(max(dist), 6)
                for level in ("quarter", "half", "whole"):
                    base[key+"_"+level] = sum(int(r[key+"_"+level] or 0) for r in relevant)
            yield base


def recovered(directory):
    paths = cs.filemap(directory)
    raster = image(paths["saca-c100.pdf"])
    samples = ch.lab(cs.analyses(paths["saca-rock.docx"]))
    imgs, positions, intervals, grids = [], [], [], []
    for panel in panels():
        frame, ticks = axes(raster, panel)
        grids.extend(ticks)
        colours = dict(pixels(raster, panel))
        imgs.extend(squares(raster, frame))
        positions.extend(compare(samples, frame, colours))
        intervals.extend(occupied(frame, colours, {r.code: r for r in samples}))
    return {"squares": imgs, "projections": positions, "strips": intervals, "ticks": grids}


def run(*, directory=None, write=False):
    if directory is None:
        if write:
            raise ValueError("Use original data for regeneration")
        records = {key: geo.read(OUT/(key+".csv"))
                   for key in ("squares", "projections", "strips", "ticks")}
    else:
        records = recovered(directory)
    records["recurrences"] = list(recurrences(records["squares"]))
    records["comparisons"] = list(square_comparison(records["squares"], records["projections"]))
    records["statistics"] = list(summary(records["projections"]))
    files = {name+".csv": geo.tab(rows) for name, rows in records.items()}
    receipts = {"pixels": PIXELS, "design": geo.digest(cs.SRC/"HARKER.md"),
                "prior": geo.digest(ax.OUT/"receipt.json"),
                "publications": geo.digest(cs.SRC/"publications.csv")}
    for name in ("harker-panels.csv", "harker-squares.csv"):
        receipts[name] = geo.digest(cs.SRC/name)
    for name in sorted(files):
        receipts[name] = sha256(files[name]).hexdigest()
    files["receipt.json"] = geo.encoded(receipts)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        if write:
            (OUT/name).write_bytes(data)
        elif (OUT/name).read_bytes() != data:
            raise ValueError(f"Review {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
