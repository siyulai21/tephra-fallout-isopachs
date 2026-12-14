"""Locate potential mismatches in the C100 TAS plot on its own axes.

The axis test concerns diagram preparation. It does not move a field site
or turn an unlabelled point into a stratigraphic observation.
"""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_crosswalk as mc
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_tas as tas


OUT = tas.OUT/"axes"
CASES = ("dry", "closed", "FeO", "no_P", "no_P_Mn", "raw", "translate", "scale")
CRITERIA = (2., 5., 10.)
CONTROLS = ("M1", "M2", "M3")
AXIS = ("silica", "alkalis")


def centres():
    rows = geo.read(cs.SRC/"axis-centres.csv")
    if len(rows) != 25 or len({r["id"] for r in rows}) != 25:
        raise ValueError("Check symbols")
    return {r["id"]: r for r in rows}


def controls():
    rows = geo.read(tas.OUT/"ticks.csv")
    return np.array([[float(next(r[k] for r in rows if r["axis"] == dimension))
                      for dimension in AXIS] for k in ("origin", "slope")])


def check_edges(image, marks):
    """For squares, count the dark blue pixels in each nominal outline band.

    For partly hidden squares retain evidence for and against the width and
    centre. For triangles and the diamond, count visible matching pixels near
    the claimed box. Box-centre errors and overprinting are separate risks.
    """
    data = dict(tas.symbol_pixels(image))
    for key, r in marks.items():
        x, y = float(r["x"]), float(r["y"])
        label = {"square": "older", "triangle": "younger", "diamond": "2050"}[r["glyph"]]
        tx, ty = data[label].T
        a, b = np.abs(tx-x), np.abs(ty-y)
        width, height = {"square": (44, 44), "triangle": (53, 46),
                         "diamond": (34, 42)}[r["glyph"]]
        inside = (a <= width/2) & (b <= height/2)
        record = dict(id=key, glyph=r["glyph"], n_inside=int(inside.sum()),
                      left="", top="", right="", bottom="")
        if label == "older":
            dark = image[ty, tx, 0] < 60
            for name, selection in (("left", tx < x-17), ("top", ty < y-17),
                                    ("right", tx > x+17), ("bottom", ty > y+17)):
                record[name] = int((inside & dark & selection).sum())
        yield record


def cell(v, rounding):
    if rounding:
        return ch.rounded_interval(v)
    return float(v), float(v)


def chemistry(assay, method, *, rounding):
    """Enclose each possible dry percentage with monotone endpoint choices."""
    source = assay.dry if method == "dry" else assay.raw
    names = [q for q in ch.MAJOR if not (q == "P2O5" and method in ("no_P", "no_P_Mn"))
             and not (q == "MnO" and method == "no_P_Mn")]
    bounds = np.array([cell(source[q], rounding) for q in names])
    if method == "FeO":
        bounds[names.index("Fe2O3")] /= ch.IRON
    elif method not in CASES[:6]:
        raise ValueError("Unknown analytical convention")
    out = []
    for keys in (("SiO2",), ("K2O", "Na2O")):
        included = np.isin(names, keys)
        x, y = bounds[included].sum(axis=0)
        if method not in ("raw", "dry"):
            lo, hi = bounds[~included].sum(axis=0)
            x, y = 100*x/(x+hi), 100*y/(y+lo)
        out.append([x, y])
    return np.array(out)


def point(row, centre="box"):
    x, y = float(row["x"]), float(row["y"])
    if centre == "centroid" and row["glyph"] == "triangle":
        y += 7.5
    return np.array([x, y])


def corrections(samples, marks, axes):
    ref = np.stack([chemistry(samples[marks[k]["assignment"]], "dry", rounding=False)[:, 0]
                    for k in CONTROLS])
    measured = np.stack([point(marks[k]) for k in CONTROLS])
    intercept, slope = axes
    delta = np.mean(measured-(intercept+slope*ref), axis=0)
    gain = np.sum(ref*(measured-intercept), axis=0)/np.sum(ref**2, axis=0)/slope
    return delta, gain


def predictions(samples, marks, axes):
    delta, gain = corrections(samples, marks, axes)
    for case in CASES:
        subcase = "dry" if case in ("translate", "scale") else case
        inter = axes[0]+(delta if case == "translate" else 0.)
        slope = axes[1]*(gain if case == "scale" else 1.)
        for code, assay in samples.items():
            xy = inter+slope*chemistry(assay, subcase, rounding=False)[:, 0]
            bounds = inter[:, None]+slope[:, None]*chemistry(assay, subcase, rounding=True)
            left, top = bounds.min(axis=1)
            right, bottom = bounds.max(axis=1)
            yield dict(id=code, case=case, x=round(float(xy[0]), 4), y=round(float(xy[1]), 4),
                       left=round(float(left), 4), right=round(float(right), 4),
                       top=round(float(top), 4), bottom=round(float(bottom), 4))


def compare_fixed(marks, data):
    for case in CASES:
        pred = {r["id"]: r for r in data if r["case"] == case}
        for label, r in marks.items():
            if not r["assignment"]:
                continue
            p = pred[r["assignment"]]
            x, y = point(r)
            dx = x-float(p["x"])
            dy = y-float(p["y"])
            cy = point(r, "centroid")[1]-float(p["y"])
            gap_x = max(float(p["left"])-x, x-float(p["right"]), 0.)
            gap_y = max(float(p["top"])-y, y-float(p["bottom"]), 0.)
            yield dict(case=case, role=r["group"], symbol=label, assignment=r["assignment"],
                       dx=round(float(dx), 4), dy_box=round(float(dy), 4),
                       dy_centroid=round(float(cy), 4), gap_x=round(float(gap_x), 4),
                       gap_y_box=round(float(gap_y), 4))


def performance(rows):
    for case, role in product(CASES, ("isolated", "middle")):
        test = [r for r in rows if r["case"] == case and r["role"] == role]
        result = dict(case=case, role=role, n=len(test))
        for name in ("dx", "dy_box", "dy_centroid", "gap_x"):
            values = np.array([abs(float(r[name])) for r in test])
            result[name+"_median"] = round(float(np.median(values)), 5)
            result[name+"_max"] = round(float(values.max()), 5)
        yield result


def match(marks, data):
    summary, selected, unavailable = [], [], []
    areas = ("middle", "high")
    for case in CASES:
        predicted = {r["id"]: np.array([float(r["x"]), float(r["y"])])
                     for r in data if r["case"] == case}
        station_ids = list(predicted)
        pred = np.stack(list(predicted.values()))
        # Every assay is eligible regardless of its interpreted age or rock.
        # Keep a fixed dry-coordinate region for the inverse check.
        dry_x = {r["id"]: float(r["x"]) for r in data if r["case"] == "dry"}
        for region in areas:
            for view in ("squares", "all_box", "all_centroid"):
                measure = "centroid" if view == "all_centroid" else "box"
                ids = [key for key, row in marks.items()
                       if row["group"] == region and (view != "squares" or row["glyph"] == "square")]
                obs = np.stack([point(marks[k], measure) for k in ids])
                matrix = np.linalg.norm(obs[:, None]-pred[None, :], axis=2)
                index = np.argsort(matrix, axis=1, kind="stable")
                details = dict(case=case, group=region, view=view)
                nearest = matrix.min(axis=1)
                choices = {str(int(t)): mc.assign(matrix, t) for t in CRITERIA}
                measured = dict(n=len(ids), median=round(float(np.median(nearest)), 4),
                                maximum=round(float(nearest.max()), 4))
                for key, pairs in choices.items():
                    measured["near_"+key] = int((nearest <= float(key)).sum())
                    measured["unique_"+key] = int((pairs >= 0).sum())
                summary.append(dict(**details, **measured))
                for i, key in enumerate(ids):
                    j, h = index[i, :2]
                    dx, dy = obs[i]-pred[j]
                    row = dict(**details, symbol=key, nearest=station_ids[j],
                               d_px=round(float(matrix[i, j]), 4), dx=round(float(dx), 4),
                               dy=round(float(dy), 4), second=station_ids[h],
                               second_px=round(float(matrix[i, h]), 4))
                    for lim, pairs in choices.items():
                        row["assigned_"+lim] = "" if pairs[i] < 0 else station_ids[pairs[i]]
                    selected.append(row)
                for j, key in enumerate(station_ids):
                    x = dry_x[key]
                    if (region == "high" and x >= 1060) or (region == "middle" and 930 <= x < 1060):
                        i = int(matrix[:, j].argmin())
                        row = dict(**details, id=key, nearest=ids[i],
                                   d_px=round(float(matrix[i, j]), 4))
                        for lim, pairs in choices.items():
                            row["used_"+lim] = int(j in pairs)
                        unavailable.append(row)
    return summary, selected, unavailable


def study(directory):
    originals = cs.filemap(directory)
    raster = tas.image(originals["saca-c100.pdf"])
    samples = {v.code: v for v in ch.lab(cs.analyses(originals["saca-rock.docx"]))}
    marks = centres()
    data = list(predictions(samples, marks, controls()))
    return {"edges": list(check_edges(raster, marks)), "positions": data}


def run(*, directory=None, write=False):
    if directory is None:
        if write:
            raise ValueError("Use originals for regeneration")
        data = {name: geo.read(OUT/(name+".csv")) for name in ("edges", "positions")}
    else:
        data = study(directory)
    data["fixed"] = list(compare_fixed(centres(), data["positions"]))
    data["performance"] = list(performance(data["fixed"]))
    data["matched"], data["centres"], data["reverse"] = match(centres(), data["positions"])
    files = {key+".csv": geo.tab(rows) for key, rows in data.items()}
    metadata = {"protocol": geo.digest(cs.SRC/"AXES.md"),
                "symbols": geo.digest(cs.SRC/"axis-centres.csv"),
                "diagnostic": geo.digest(tas.OUT/"diagnostic.json")}
    for key in sorted(files):
        metadata[key] = sha256(files[key]).hexdigest()
    files["receipt.json"] = geo.encoded(metadata)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        if write:
            (OUT/name).write_bytes(payload)
        elif (OUT/name).read_bytes() != payload:
            raise ValueError(f"Check diagram {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
