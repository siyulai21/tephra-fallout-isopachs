"""Check registration of the repeated map and the relief around Sacarosa marks."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from benchmarks import andes_misti_geometry as geo


SRC, OUT = geo.SRC, geo.OUT.parent/"locations"
SIGNED = {
    "LOCATIONS.md": "89320fa42fbe2769371e0be2e7d4a82a8f5a14899b17dbe3174eeccaa007c42a",
    "labels.csv": "2f4f8214f35991d533f96dec46331419346018e64e3d13f26d59599187c85c84",
    "cuno-points.csv": "1395156c73f5e5ad73f7efb7db5cfaac6320606f6cd29a24106df071e7f51864",
}
RADIUS = 64
THRESHOLDS = (65, 96, 125)


def labels():
    for file, identity in SIGNED.items():
        if geo.digest(SRC/file) != identity:
            raise ValueError(f"Changed signed reading {file}")
    rows = geo.read(SRC/"labels.csv")
    if len(rows) != 38 or sum(bool(r["c_x"]) for r in rows) != 28:
        raise ValueError("Check reading coverage")
    return rows


def marks(rows, panel):
    return {r["id"]: (float(r[f"{panel}_x"]), float(r[f"{panel}_y"]))
            for r in rows if r[f"{panel}_x"]}


def alignment(image):
    """Compare the repeated terrain at each tested integer pixel offset."""
    result = []
    panel = geo.panel_data(image, "b")
    other = geo.panel_data(image, "c")
    clear = np.zeros_like(image, dtype=bool)
    clear[other.y, other.x+470] = other.keep(1, "expanded")
    use = panel.keep(1, "expanded")
    x, y, a = panel.x[use]+470, panel.y[use], panel.gray[use]
    for dx, dy in product(range(-3, 4), range(570, 581)):
        take = clear[y+dy, x+dx]
        result.append(dict(dx=dx, dy=dy, **geo.measure(
            a[take], image[y[take]+dy, x[take]+dx].astype(float), a[take].mean())))
    return result


def best_offset(rows):
    row = max(rows, key=lambda r: float(r["correlation"]))
    return int(row["dx"]), int(row["dy"])


def pairs(rows, dx, dy):
    b = marks(rows, "b")
    for key, (u, v) in marks(rows, "c").items():
        x, y = b[key]
        yield dict(id=key, dx=u-x, dy=v-y,
                   residual_px=round(float(np.hypot((u-x)-dx, (v-y)-dy)), 3))


def window(panel, x, y):
    left = max(0, int(np.ceil(x-RADIUS-panel.x[0, 0])))
    right = int(np.floor(x+RADIUS-panel.x[0, 0]))+1
    top = max(0, int(np.ceil(y-RADIUS-panel.y[0, 0])))
    bottom = int(np.floor(y+RADIUS-panel.y[0, 0]))+1
    rect = np.s_[top:bottom, left:right]
    xx, yy, gray = panel.x[rect], panel.y[rect], panel.gray[rect]
    keep = (gray >= 65) & (gray <= 245) & panel.clear[rect]
    # Same phase in absolute pixel space within each panel across overlapping windows.
    u, v = (xx-panel.x[0, 0]) % 4, (yy-panel.y[0, 0]) % 4
    for k in (0, 2):
        idx = keep & (u == k) & (v == k)
        yield xx[idx], yy[idx], gray[idx]


def local_check(panel, mapping, terrain, x, y, whole_shift, identity):
    (u, v, z), (a, b, check) = window(panel, x, y)
    s = geo.offsets(terrain, mapping, u, v)
    t = geo.offsets(terrain, mapping, a, b)
    errors = {}

    def fit(e, n):
        return geo.fit(terrain.sample(s, e, n), z)

    def try_shift(e, n):
        if (e, n) not in errors and max(abs(e), abs(n)) <= 120:
            errors[e, n] = fit(e, n)[-1]

    def best():
        return min(errors, key=lambda k: (errors[k], k[0]**2+k[1]**2, k))

    for e, n in product(range(-120, 121, 20), repeat=2):
        try_shift(e, n)
    e0, n0 = best()
    for u0, v0 in product(range(-20, 21, 5), repeat=2):
        try_shift(u0+e0, v0+n0)
    for case, (e, n) in zip(("nominal", "panel", "local"),
                            ((0, 0), whole_shift, best()), strict=True):
        base, beta, const, loss = fit(e, n)
        pred = const+terrain.sample(t, e, n)@beta
        values = geo.measure(check, pred, base)
        weak = values["correlation"] == "" or values["correlation"] < .35
        edge = max(abs(e), abs(n)) == 120
        yield dict(**identity, shift=case, centre_x=x, centre_y=y, east_m=e, north_m=n,
                   on_boundary=int(edge), weak=int(weak), clear_train=len(z),
                   test_gray_sd=round(float(np.std(check)), 4),
                   train_fraction_error=round(loss, 7), **values)


def primary_shifts(layer):
    rows = geo.read(geo.OUT/f"{layer}-scores.csv")
    return {r["panel"]: (int(r["east_m"]), int(r["north_m"])) for r in rows
            if (r["case"], r["placement"], r["stride"], r["mask"], r["region"])
            == ("east", "training", "1", "primary", "all")}


def local(directory, image, rows, layer, shift):
    terrain = geo.relief(directory, layer)
    offsets = primary_shifts(layer)
    for p in geo.PANELS:
        delta = shift if p == "c" else (0, 0)
        panel = geo.panel_data(image, p)
        mapping = geo.frame(p, "east")
        for key, (x, y) in marks(rows, "b").items():
            source = dict(layer=layer, panel=p, id=key)
            yield from local_check(panel, mapping, terrain, x+delta[0], y+delta[1],
                                   offsets[p], source)


def components(a, threshold):
    """Use 8-neighbour connectivity. Retain contour contacts as such."""
    ids, count = ndimage.label(a < threshold, np.ones((3, 3), dtype=bool))
    rects = ndimage.find_objects(ids)
    area = np.bincount(ids.ravel(), minlength=count+1)
    return ids, area, rects


def dimensions(groups, sites):
    ids, area, rects = groups
    labels_by_key = {key: int(ids[round(y), round(x)]) for key, (x, y) in sites.items()}
    for key, component in labels_by_key.items():
        coincident = [k for k, v in labels_by_key.items() if v == component and v and k != key]
        if component == 0:
            yield dict(id=key, dark_area=0, width=0, height=0, same_component="")
            continue
        vertical, horizontal = rects[component-1]
        yield dict(id=key, dark_area=int(area[component]),
                   width=horizontal.stop-horizontal.start, height=vertical.stop-vertical.start,
                   same_component=" ".join(coincident))


def map_marks(rows, panel, shape):
    h, w = shape
    # Coordinates refer to pixel centres. The publisher image is a pixel
    # shorter and narrower than the author PDF stream.
    return {k: ((x+470.5)*w/1500-.5, (y+.5)*h/1275-.5)
            for k, (x, y) in marks(rows, panel).items()}


def overlap(image, sites, threshold):
    """Superpose isolated native marks on the identical local background.

    This checks near coincidence in the dark masks only. It cannot exclude
    perfect overprinting or account for every author's printing phase.
    """
    # Chosen after seeing connected area. Each stays separate from text,
    # contours and neighbouring markers under all six readings.
    for key in ("H03", "H06", "H18", "H36", "H37"):
        x, y = map(round, sites[key])
        cut = image[y-3:y+4, x-3:x+4]
        mask = cut < threshold
        group, _, _ = components(cut, threshold)
        mark = (group == group[3, 3]) & mask
        if not mark.any():
            raise ValueError(f"Check marker centre {key}")
        for dx, dy in product(range(9), (0, 1, 2)):
            a = np.zeros((10, 17), dtype=bool)
            a[:7, :7] = mark
            a[dy:dy+7, dx:dx+7] |= mark
            _, count = ndimage.label(a, np.ones((3, 3), dtype=bool))
            ij = np.nonzero(a)
            yield dict(template=key, threshold=threshold, dx=dx, dy=dy,
                       components=count, area=int(a.sum()),
                       width=int(np.ptp(ij[1]))+1, height=int(np.ptp(ij[0]))+1)


def dot_checks(image, directory, rows):
    with Image.open(geo.source(directory, "HTML1")) as im:
        other = np.asarray(im.convert("L"))
    if other.shape != (1274, 1499):
        raise ValueError("Check PNG dimensions")
    shapes, simulations = [], []
    for key, a in (("PDF", image), ("PNG", other)):
        for threshold in THRESHOLDS:
            groups = components(a, threshold)
            for p in geo.PANELS:
                sites = map_marks(rows, p, a.shape)
                identity = dict(source=key, panel=p, threshold=threshold)
                shapes.extend(dict(**identity, **v) for v in dimensions(groups, sites))
            sites = map_marks(rows, "b", a.shape)
            simulations.extend(dict(source=key, **r) for r in overlap(a, sites, threshold))
    return shapes, simulations


def run(directory, *, write=False, layers=tuple(geo.LAYERS)):
    rows, image = labels(), geo.native(directory)
    registration = alignment(image)
    shift = best_offset(registration)
    shapes, simulations = dot_checks(image, directory, rows)
    tables = {"alignment": registration, "paired": list(pairs(rows, *shift)),
              "components": shapes, "overlap": simulations}
    for name, table in tables.items():
        geo.write_or_check(OUT/f"{name}.csv", geo.tab(table), write)
    print("Best offset", shift, flush=True)
    for key in layers:
        result = list(local(directory, image, rows, key, shift))
        geo.write_or_check(OUT/f"{key}-local.csv", geo.tab(result), write)
        print(key, "local shifts", sum(r["shift"] == "local" for r in result), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--layers", choices=tuple(geo.LAYERS), nargs="*", default=tuple(geo.LAYERS))
    run(**vars(cli.parse_args()))
