"""Check for coloured Harker pixels that the 64 tabulated columns cannot cover.

Intervals are necessary horizontal supports. A set of mutually incompatible
pixels gives a lower bound on further plotted compositions under the stated
symbol and registration assumptions. It cannot establish sample identities.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import label, find_objects

from benchmarks import andes_misti_c100 as cs
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_harker as ht


OUT = ht.OUT/"residuals"
MARGINS = (0, 2, 4, 6)
STANDARD = 2
RX, RY = 16, 19
METHODS = {
    "dry": ("dry",),
    "closed": ("closed",),
    "dry_or_closed": ("dry", "closed"),
    "dry_closed_or_converted": ("dry", "closed", "FeO_display_Fe2O3"),
    "FeO_only": ("FeO",),
    "raw_only": ("raw",),
}


def registry(rows):
    items = defaultdict(dict)
    for r in rows:
        items[r["element"], r["basis"]][r["id"]] = (float(r["x"]), float(r["y"]))
    reference = list(next(iter(items.values())))
    if len(reference) != 64 or any(list(group) != reference for group in items.values()):
        raise ValueError("Need a prediction for every assay in each frame")
    return reference, {key: np.rint(np.asarray(list(group.values()))*1000).astype(np.int32)
                       for key, group in items.items()}


def area(colours):
    points, groups = [], []
    for colour, xy in colours.items():
        points.append(xy)
        groups.extend([colour]*len(xy))
    all_points = np.vstack(points).astype(np.int32)
    ids = np.asarray(groups)
    order = np.lexsort((all_points[:, 0], all_points[:, 1]))
    return all_points[order], ids[order]


def additional(xy, markers):
    """Extra Chebyshev radius beyond the common 32 by 38 px envelope.

    Work in 0.001 pixel units for the rounded centres. An extra 0.001 px
    is allowed for the rounding itself before classifying ink as outside.
    """
    east = np.abs(1000*xy[:, 0, None]-markers[:, 0])-RX*1000
    south = np.abs(1000*xy[:, 1, None]-markers[:, 1])-RY*1000
    return np.maximum(east, south)-1


def selection(xy, predictions, key):
    """Union of placements, then combine known assays."""
    spans = {name: additional(xy, predictions[key, name]) for name in ht.CASES}
    for name, methods in METHODS.items():
        by_assay = spans[methods[0]]
        for mode in methods[1:]:
            by_assay = np.minimum(by_assay, spans[mode])
        radius = by_assay.min(axis=1)
        owner = None
        if name == "dry":
            known = by_assay <= STANDARD*1000
            owner = np.where(known.sum(axis=1) == 1, known.argmax(axis=1), -1)
        yield name, radius, owner


def calibrations():
    ticks = geo.read(ht.OUT/"ticks.csv")
    out = {}
    for p in ht.panels():
        key = p["element"]
        terms = []
        for axis in ("x", "y"):
            fits = {(float(r["origin"]), float(r["slope"])) for r in ticks
                    if r["element"] == key and r["axis"] == axis}
            (a, b), = fits
            terms.extend((a, b))
        out[key] = ht.Frame(key, *terms)
    return out


@dataclass(frozen=True)
class Witness:
    element: str
    colour: str
    x: int
    y: int
    lower: float
    upper: float


def support(frame, x, y, colour, margin):
    # Enlarge by another .001 px for the finite stored frame coefficients.
    r = RX+margin+.001
    return Witness(frame.element, str(colour), int(x), int(y),
                   (float(x)-r-frame.x0)/frame.dx, (float(x)+r-frame.x0)/frame.dx)


def candidates(frame, points, labels, margin):
    """Keep the vertical extremes at each x. All horizontal intervals survive."""
    if len(points) == 0:
        return []
    order = np.lexsort((points[:, 1], points[:, 0]))
    borders = np.diff(points[order, 0]) != 0
    use = order[np.r_[True, borders] | np.r_[borders, True]]
    return [support(frame, *points[i], labels[i], margin) for i in use]


def horizontal(items):
    """An optimal interval packing, allowing a conservative guard at ties."""
    out = []
    for item in sorted(items, key=lambda z: (z.upper, z.y, z.element, z.colour)):
        if not out or item.lower > out[-1].upper+1e-9:
            out.append(item)
    return out


def distinct(a, b, margin):
    if a.upper+1e-9 < b.lower or b.upper+1e-9 < a.lower:
        return True
    return a.element == b.element and abs(a.y-b.y) > 2*(RY+margin+.001)


def combined(items, margin):
    """Seek a larger compatible set, without claiming the largest possible."""
    ordered = list(sorted(items, key=lambda z: (z.upper, z.element, z.y, z.colour)))
    best = horizontal(ordered)
    if not ordered:
        return []
    sequences = [ordered, ordered[::-1],
                 sorted(ordered, key=lambda z: (z.element, z.y, z.x)),
                 sorted(ordered, key=lambda z: (z.y, z.element, z.x), reverse=True)]
    # A horizontal witness in an earlier panel can obscure a stronger
    # vertical conflict. Give each panel first choice in a separate pass.
    for key in sorted({z.element for z in ordered}):
        local = sorted((v for v in ordered if v.element == key),
                       key=lambda z: (z.y, z.x))
        remaining = [v for v in ordered if v.element != key]
        sequences.extend((local+remaining, local[::-1]+remaining))
    for sequence in sequences:
        taken = []
        for v in sequence:
            if all(distinct(v, other, margin) for other in taken):
                taken.append(v)
        if len(taken) > len(best):
            best = taken
    return best


def incompatible(records, margin):
    return all(distinct(a, b, margin) for a, b in combinations(records, 2))


def save_witnesses(view, mode, selected):
    return [dict(**view, rule=mode, element=v.element, colour=v.colour, x=v.x, y=v.y,
                 low_pct=round(v.lower, 7), high_pct=round(v.upper, 7)) for v in selected]


def summary(view, records):
    margin = int(view["additional_px"])
    one, two = horizontal(records), combined(records, margin)
    if not incompatible(two, margin) or not incompatible(one, margin):
        raise ValueError("Certificate has an incompatible assumption")
    row = dict(**view, x_lower=len(one), xy_lower=len(two))
    return row, save_witnesses(view, "x", one)+save_witnesses(view, "xy", two)


def component_report(key, margin, frame, residual, colour):
    """Retain every 4-connected fragment, including single pixels."""
    if not len(residual):
        return
    xa, ya = residual.min(axis=0)
    xb, yb = residual.max(axis=0)
    mask = np.zeros((yb-ya+1, xb-xa+1), dtype=bool)
    mask[residual[:, 1]-ya, residual[:, 0]-xa] = True
    blocks, n = label(mask)
    counts = np.bincount(blocks.ravel(), minlength=n+1)
    for i, (ys, xs) in enumerate(find_objects(blocks), 1):
        x0, x1 = int(xa+xs.start), int(xa+xs.stop-1)
        y0, y1 = int(ya+ys.start), int(ya+ys.stop-1)
        centre_x, centre_y = frame.coord((x0+x1)*.5, (y0+y1)*.5)
        yield dict(mode=key, additional_px=margin, element=frame.element, colour=colour,
                   n=int(counts[i]), left=x0, right=x1, top=y0, bottom=y1,
                   box_centre_x_pct=round(centre_x, 5), box_centre_y_pct=round(centre_y, 5))


def prepare(directory):
    matrices = ht.image(cs.filemap(directory)["saca-c100.pdf"])
    ids, preds = registry(geo.read(ht.OUT/"projections.csv"))
    for panel in ht.panels():
        key = panel["element"]
        xy, labels = area(dict(ht.pixels(matrices, panel)))
        values = {name: (r, owner) for name, r, owner in selection(xy, preds, key)}
        yield key, xy, labels, values, ids


def panel_records(source):
    summaries, checks, fragments, sizes = [], [], [], []
    global_cases = defaultdict(list)
    global_counts = defaultdict(int)
    sole = defaultdict(list)
    sole_counts = defaultdict(int)
    frames = calibrations()
    for key, xy, labels, slices, ids in source:
        sizes.append(dict(element=key, n=len(labels),
                          **{colour: int((labels == colour).sum()) for colour in ht.COLOURS}))
        for method, (r, owner) in slices.items():
            for margin in MARGINS:
                flag = r > margin*1000
                all_v = candidates(frames[key], xy[flag], labels[flag], margin)
                base = dict(case=method, additional_px=margin)
                view = dict(**base, selection=key, ink=int(flag.sum()))
                row, cert = summary(view, all_v)
                summaries.append(row)
                if method == "dry":
                    checks.extend(cert)
                global_cases[method, margin, "all"].extend(all_v)
                global_counts[method, margin, "all"] += int(flag.sum())
                if method in ("dry", "closed", "dry_closed_or_converted"):
                    for colour in ht.COLOURS:
                        mask = flag & (labels == colour)
                        fragments.extend(component_report(method, margin, frames[key], xy[mask],
                                                          colour))
                        bucket = method, margin, colour
                        global_cases[bucket].extend(
                            candidates(frames[key], xy[mask], labels[mask], margin))
                        global_counts[bucket] += int(mask.sum())
            if method == "dry":
                for i, code in enumerate(ids):
                    mask = owner == i
                    sole[code].extend(candidates(frames[key], xy[mask], labels[mask], STANDARD))
                    sole_counts[code] += int(mask.sum())
    for (method, m, group), records in global_cases.items():
        view = dict(case=method, additional_px=m, selection=group, ink=global_counts[method, m, group])
        row, cert = summary(view, records)
        summaries.append(row)
        if group == "all" or method == "dry":
            checks.extend(cert)
    base = global_cases["dry", STANDARD, "all"]
    baseline = len(combined(base, STANDARD))
    for code, points in sole.items():
        # Reuse all baseline witnesses, as further ink cannot disprove them.
        # Whichever order yields the most witnesses supplies a lower bound.
        view = dict(case="omit", additional_px=STANDARD, selection=code, ink=sole_counts[code])
        rec, cert = summary(view, base+points)
        if rec["xy_lower"] < baseline:
            prior = combined(base, STANDARD)
            rec["xy_lower"] = len(prior)
            cert = [r for r in cert if r["rule"] == "x"]+save_witnesses(view, "xy", prior)
        summaries.append(rec)
        checks.extend(cert)
    return {"bounds": summaries, "witnesses": checks, "fragments": fragments, "ink": sizes}


def verify_witnesses(tables):
    """Check the arithmetic from archived coordinates without copying the image."""
    frames = calibrations()
    ids, preds = registry(geo.read(ht.OUT/"projections.csv"))
    verification = defaultdict(list)
    for row in tables["witnesses"]:
        case = row["case"]
        margin = int(row["additional_px"])
        omit = row["selection"] if case == "omit" else None
        frame = frames[row["element"]]
        x, y = int(row["x"]), int(row["y"])
        pixel = support(frame, x, y, row["colour"], margin)
        key = case, margin, row["selection"], row["rule"]
        verification[key].append(pixel)
        if (abs(float(row["low_pct"])-pixel.lower) > 5.1e-8
                or abs(float(row["high_pct"])-pixel.upper) > 5.1e-8):
            raise ValueError("Review support interval")
        for name in METHODS["dry" if omit else case]:
            positions = preds[frame.element, name]
            if omit:
                positions = np.delete(positions, ids.index(omit), axis=0)
            d = np.abs(positions-np.array([x, y])*1000)
            if np.any((d[:, 0] <= 1000*(RX+margin)+1) & (d[:, 1] <= 1000*(RY+margin)+1)):
                raise ValueError("A claimed witness falls within an allowed envelope")
    for row in tables["bounds"]:
        group = row["selection"]
        if row["case"] not in ("dry", "omit") and group != "all":
            continue
        for mode in ("x", "xy"):
            margin = int(row["additional_px"])
            key = row["case"], margin, group, mode
            points = verification[key]
            if len(points) != int(row[mode+"_lower"]):
                raise ValueError("Missing or duplicate certificate")
            if mode == "x" and len(points) != len(horizontal(points)):
                raise ValueError("Overlapping horizontal certificate")
            if not incompatible(points, margin):
                raise ValueError("Witness pair could be one glyph")


def run(*, directory=None, write=False):
    names = ("bounds", "witnesses", "fragments", "ink")
    if directory is None:
        if write:
            raise ValueError("Regenerate from original publications")
        tables = {k: geo.read(OUT/(k+".csv")) for k in names}
    else:
        tables = panel_records(prepare(directory))
    verify_witnesses(tables)
    files = {key+".csv": geo.tab(rows) for key, rows in tables.items()}
    receipts = {"protocol": geo.digest(cs.SRC/"RESIDUALS.md"),
                "panels": geo.digest(ht.OUT/"receipt.json")}
    for key in sorted(files):
        receipts[key] = sha256(files[key]).hexdigest()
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
