"""Check placement of phase-map ink independently of the 1980 measured sections.

No raster in this module supplies a field measurement or an inferred absence.
A shifted pattern tests the reproducibility of map drafting, not the identity
or exact coordinates of any particular station.
"""
import math

import numpy as np
from PIL import Image

from benchmarks.european_airfall import read_csv

# Figs. 355, 356, 358, 361 and 362 have the same printed map frame.
PLATES = {355: 604, 356: 605, 358: 608, 361: 612, 362: 614}
CHANNELS = [(355, "blue", "All, including direct blast"), (356, "blue", "Layer A3"),
            (358, "blue", "Unit B"), (358, "red", "Maximum pumice size"),
            (361, "blue", "Unit C"), (362, "blue", "Unit D")]
RANGE = 65
RADIUS = 6.2  # Radius of the printed blue disks, native pixels
HALF_WIDTHS = {dy: int(math.sqrt(RADIUS**2 - dy**2)) for dy in range(-6, 7)}
AREA = sum(2*n+1 for n in HALF_WIDTHS.values())


def frame_fit(ticks):
    """Transfer black frame to black frame. Never register on a colored dot."""
    def points(panel):
        return {r["tick"]: (int(r["x_px"]), int(r["y_px"])) for r in ticks if int(r["figure"]) == panel}

    base = points(355)
    names = list(base)
    matrix = np.asarray([[1, x, y, x*y] for x, y in base.values()], dtype=float)
    fit = np.array([r["role"] == "fit" for r in ticks if r["figure"] == "355"])
    if len(base) != 16 or sum(fit) != 4:
        raise ValueError("Expected four corners and twelve test ticks")
    transforms, residuals = {}, []
    for panel in PLATES:
        table = points(panel)
        if list(table) != names:
            raise ValueError(f"Frame controls do not correspond for Fig. {panel}")
        coordinates = np.asarray(list(table.values()))
        beta = np.linalg.solve(matrix[fit], coordinates[fit])
        transforms[panel] = beta
        predicted = matrix @ beta
        for i, (x, y) in enumerate(predicted):
            residuals.append(dict(figure=panel, tick=names[i], role="fit" if fit[i] else "check",
                                  from_x=base[names[i]][0], from_y=base[names[i]][1],
                                  target_x=table[names[i]][0], target_y=table[names[i]][1],
                                  fitted_x=f"{x:.3f}", fitted_y=f"{y:.3f}",
                                  error_px=f"{math.dist((x, y), coordinates[i]):.2f}"))
    return transforms, residuals


def ink_mask(source, color):
    """Split blue or red printing from the black topographic base."""
    r, g, b = np.asarray(source, dtype=np.int16).transpose((2, 0, 1))
    if color == "blue":
        return (b-r > 88) & (g-r > 55) & (g > 64) & (b > 80)
    if color == "red":
        return (r-g > 90) & (r-b > 35) & (r > 120)
    raise ValueError(f"Unknown ink {color}")


def neighborhood(mask, centers):
    """Exact disk counts on a square of integer displacements around each center."""
    # A row integral uses less work than a full 2-D convolution on the source scan.
    sums = np.pad(np.cumsum(mask, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    data = np.zeros((len(centers), 2*RANGE+1, 2*RANGE+1), dtype=np.int16)
    for i, (x, y) in enumerate(centers):
        if min(x, y, mask.shape[1]-1-x, mask.shape[0]-1-y) < RANGE + int(RADIUS):
            raise ValueError("Incomplete displacement window")
        for dy, half in HALF_WIDTHS.items():
            a, b = x-RANGE, x+RANGE+1
            strip = sums[y+dy-RANGE:y+dy+RANGE+1]
            data[i] += strip[:, a+half+1:b+half+1] - strip[:, a-half:b-half]
    return data


def peak(surface):
    """Break ties first by length, then image row and column."""
    y, x = np.where(surface == surface.max())
    _, dy, dx = min((int(a*a+b*b), int(a), int(b)) for a, b in zip(y-RANGE, x-RANGE, strict=True))
    if max(abs(dx), abs(dy)) == RANGE:
        raise ValueError("Extend displacement search")
    return dx, dy


def fraction(values):
    return f"{np.mean(values)/AREA:.5f}"


def displacements(source_folder, marks):
    """Profile mean ink coverage. Re-estimate after dropping each 500-pixel strip."""
    ticks = read_csv(source_folder / "phase-ticks.csv")
    maps, residuals = frame_fit(ticks)
    scans = {int(r["printed_page"]): r["filename"] for r in read_csv(source_folder / "scans.csv")}
    reference = [r for r in marks if r["map"] == "355"]
    xy = np.asarray([(int(r["x_px"]), int(r["y_px"])) for r in reference])
    xx, yy = xy.T
    design = np.column_stack((np.ones(len(xy)), xx, yy, xx*yy))
    stripe = (xx - 290) // 500
    if len(reference) != 179 or set(stripe) != {0, 1, 2, 3}:
        raise ValueError("Review spatial coverage of the phase-map comparison")
    checks, support = [], []
    for panel, color, unit in CHANNELS:
        centers = np.rint(design @ maps[panel]).astype(int)
        with Image.open(source_folder / scans[PLATES[panel]]) as source:
            masks = ink_mask(source, color)
        data = neighborhood(masks, centers)
        overall = data.sum(axis=0)
        for omitted in [None, 0, 1, 2, 3]:
            assess = np.ones(len(stripe), dtype=bool) if omitted is None else stripe == omitted
            surface = overall if omitted is None else overall-data[assess].sum(axis=0)
            dx, dy = peak(surface)
            unshifted = data[assess, RANGE, RANGE]
            displaced = data[assess, RANGE+dy, RANGE+dx]
            checks.append(dict(figure=panel, ink=color, layer=unit, omitted_strip="none" if omitted is None else omitted,
                               assessed_marks=int(assess.sum()), x_shift_px=dx, y_shift_px=dy,
                               shift_px=f"{math.hypot(dx, dy):.2f}", original_fraction=fraction(unshifted),
                               shifted_fraction=fraction(displaced)))
            if omitted is None:
                for i, row in enumerate(reference):
                    x, y = centers[i]
                    support.append(dict(mark=row["mark"], figure=panel, ink=color, strip=int(stripe[i]),
                                        original_x=x, original_y=y, shifted_x=x+dx, shifted_y=y+dy,
                                        disk_area_px=AREA, original_ink_px=int(unshifted[i]),
                                        shifted_ink_px=int(displaced[i])))
    return residuals, checks, support
