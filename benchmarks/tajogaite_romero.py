"""Register Romero et al. (2022) Fig. 6C independently of the tabulated stations.

A red component can include several squares or only part of a star. The
crosswalk records these components and likely correspondences. No component
or contour supplies a new point depth. Only the original 21 workbook rows
carry geolocated numeric layer sums.
"""
import argparse
from hashlib import sha256
import json

import numpy as np
from PIL import Image
from scipy import ndimage

from benchmarks.tajogaite_forest import AUDIT, GEOD, PROJECT, VENT, check, read, serial

FIG = AUDIT / "figures/romero-fig6.jpg"
PIN = "2df331609e68a0019a92f7933bd0e5cd6d736c5df86653a3cd5856dc78b841ad"
X, Y = 0, 1
# Native 2835 by 1851 JPEG. Upper left pixel centre (0,0). Scales and
# offsets refer to this complete image. Transparent to crop choice.
PANELS = {
    "G": dict(rect=(1974, 116, 2799, 891), seed=(2160, 465, 34.5), ticks=[
        (2360, 116, X, -17-50/60), (2341, 891, X, -17-50/60),
        (1974, 251.5, Y, 28+40/60), (2798, 271, Y, 28+40/60),
        (1974, 786, Y, 28+30/60), (2798, 806, Y, 28+30/60)]),
    "I": dict(rect=(1974, 960, 2799, 1473), seed=(2145, 1255, 12.3), ticks=[
        (2156, 960, X, -17.9), (2420, 960, X, -17-52/60), (2684, 960, X, -17-50/60),
        (2143, 1472, X, -17.9), (2408, 1472, X, -17-52/60), (2672, 1472, X, -17-50/60),
        (1974, 1247, Y, 28.6), (2798, 1266, Y, 28.6), (2798, 967, Y, 28+38/60)]),
}
# Each tuple describes a geographic neighbourhood shared across panels.
# Lists of possible workbook peers are deliberately many-to-many.
GROUPS = [
    ([12], [1], []), ([13], [2], []), ([14], [3], [20]), ([15], [4], [11]), ([16], [5], []),
    ([17, 18, 22, 24], [6, 7, 8, 9, 11, 14], [6, 7, 8, 9, 10, 19]),
    ([20], [10], [5]), ([21], [12], []), ([23], [13], [4]), ([25], [15], []),
    ([26], [18], [16]), ([27], [19], []), ([28], [16, 17, 20, 21, 22], [13]),
    ([30], [23, 24, 25, 26, 29], [12, 14, 18]), ([32], [27, 28], [17]),
    ([33], [30, 31], []), ([34], [32], []), ([35], [33], [21]), ([36], [34], [22]),
    ([37], [35, 37], [3, 23]), ([38], [36], [15]), ([39], [38, 39], []), ([40], [40], []),
]
# Check locations picked in both panels as putative singles or centres of
# squares overlapped by a star. The five entries in OVERPRINT remain ambiguous.
ASSOCIATIONS = {
     3: (37, 35), 4: (23, 13), 5: (20, 10), 6: (24, 7), 7: (24, 7), 8: (18, 8),
     9: (18, 8), 10: (17, 6), 11: (15, 4), 12: (30, 23), 13: (28, 21),
     14: (30, 24), 15: (38, 36), 16: (26, 18), 17: (32, 27), 18: (30, 25),
     19: (22, 14), 20: (14, 3), 21: (35, 33), 22: (36, 34), 23: (37, 37),
}
OVERPRINT = {6, 7, 8, 10, 13}
STARS = {"SN": ((2336, 1182), ("LP35", "R13")), "LJ": ((2536, 1093), ("R08", "R06", "R07", "R10"))}


def ground(fit, x, y):
    a, b, m, n = fit
    return a + m*x, b - n*y


def position(fit, x, y):
    return PROJECT.transform(*ground(fit, x, y), direction="INVERSE")


def residual(fit, ticks):
    return np.array([(position(fit, x, y)[axis] - value) * (98000, 111000)[axis]
                     for x, y, axis, value in ticks])


def tick_jacobian(fit, ticks, step):
    """Differentiate in ground metres before applying the pixel chain rule."""
    x, y, axis, _ = np.asarray(ticks).T
    e, n = ground(fit, x, y)
    scale = np.where(axis == X, 98000., 111000.)

    def field(de, dn):
        lon, lat = PROJECT.transform(e + de, n + dn, direction="INVERSE")
        return np.where(axis == X, lon, lat)

    def slope(de, dn):
        coarse = field(2*de, 2*dn) - field(-2*de, -2*dn)
        fine = field(de, dn) - field(-de, -dn)
        return scale * (8*fine - coarse) / (12*step)

    east, north = slope(step, 0.), slope(0., step)
    return np.column_stack((east, north, x*east, -y*north))


def coefficients(panel, *, step=100.):
    """Fit the horizontal and vertical UTM scales directly to the degree ticks."""
    e, n = PROJECT.transform(-17.9, 28.6)
    x, y, scale = panel["seed"]
    fit = np.array([e - x*scale, n + y*scale, scale, scale])
    ticks = panel["ticks"]
    # G has only two longitude ticks, on the same meridian. Differencing
    # individual UTM parameters at machine-scale steps makes its horizontal
    # intercept sensitive to roundoff in inverse projection.
    for _ in range(8):
        jac = tick_jacobian(fit, ticks, step)
        correction, _, rank, _ = np.linalg.lstsq(jac, -residual(fit, ticks), rcond=None)
        if rank != 4:
            raise ValueError("Rank-deficient degree ticks")
        fit += correction
        if np.max(np.abs(jac @ correction)) < 1e-7:
            break
    else:
        raise ValueError("Degree tick fit did not converge")
    # Reuse the published millimetre offsets and submillimetre panel scales
    # in all downstream tables. These digits specify a transform, not site accuracy.
    fit[:2] = fit[:2].round(3)
    fit[2:] = fit[2:].round(7)
    if np.max(np.abs(residual(fit, ticks))) > 12.:
        raise ValueError("Revisit the degree tick control")
    return fit


def components(image, panel):
    x0, y0, x1, y1 = PANELS[panel]["rect"]
    r, g, b = image[y0:y1, x0:x1].transpose(2, 0, 1)
    mask = (r > 177) & (g < 75) & (b < 75)
    ids, _ = ndimage.label(mask)
    for i, (rows, cols) in enumerate(ndimage.find_objects(ids), 1):
        y, x = np.where(ids[rows, cols] == i)
        if len(x) >= 5:
            yield (round(float(x.mean()) + x0 + cols.start, 1), round(float(y.mean()) + y0 + rows.start, 1),
                   len(x), cols.stop - cols.start, rows.stop - rows.start)


def labels():
    peers = {}
    for g, inset, reading in GROUPS:
        marks = [f"G{i:02}" for i in g] + [f"I{i:02}" for i in inset]
        rows = " ".join(f"R{i:02}" for i in reading)
        for key in marks:
            if key in peers:
                raise ValueError("Repeated marker")
            peers[key] = (" ".join(m for m in marks if m[0] != key[0]), rows)
    if {f"I{i:02}" for i in range(1, 41)} - peers.keys():
        raise ValueError("Unmatched inset component")
    return peers


def shape_note(key):
    if key == "G45":
        return "Legend sample"
    if key in ("I16", "I17", "I20", "I22"):
        return "SN star fragment"
    if key == "I21":
        return "SN star edge touching square"
    if key == "I09":
        return "LJ star fragment"
    if key in ("I06", "I07"):
        return "LJ star touching squares"
    if key in ("G17", "G18", "G22", "G24", "I08", "I11", "I14"):
        return "Crowded NE squares"
    if key in ("G30", "G32", "G33", "G34", "G37", "G39", "G47", "I32", "I39"):
        return "Merged or touching squares"
    return "Field square"


def inventory(image, transforms):
    records = {}
    peers = labels()
    for panel, params in transforms.items():
        marks = list(components(image, panel))
        if len(marks) != {"G": 51, "I": 40}[panel]:
            raise ValueError("Check red symbols")
        for i, (x, y, red, w, h) in enumerate(marks, 1):
            key = f"{panel}{i:02}"
            opposite, readings = peers.get(key, ("", ""))
            lon, lat = position(params, x, y)
            records[key] = dict(id=key, x_pixel=x, y_pixel=y, component_px=red, width=w, height=h,
                                appearance=shape_note(key), opposite_group=opposite,
                                nearby_worksheet=readings, longitude="" if key == "G45" else f"{lon:.6f}",
                                latitude="" if key == "G45" else f"{lat:.6f}")
    return records


def check_stations(records, transforms):
    stations = read(AUDIT / "romero-components.csv")
    rows = []
    for site in stations:
        code, row = site["id"], int(site["row"])
        point = PROJECT.transform(float(site["longitude"]), float(site["latitude"]))
        item = dict(id=code, inset_star_overprint=int(row in OVERPRINT))
        for panel, mark in zip(("G", "I"), ASSOCIATIONS[row], strict=True):
            key = f"{panel}{mark:02}"
            record = records[key]
            if code not in record["nearby_worksheet"].split():
                raise ValueError("Review the local match")
            a, b, m, n = transforms[panel]
            event = ground(transforms[panel], record["x_pixel"], record["y_pixel"])
            distance = np.linalg.norm(np.subtract(event, point))
            if distance > (290 if panel == "G" else 120 if row in OVERPRINT else 16):
                raise ValueError("Review symbol displacement")
            item.update({panel+"_component": key, panel+"_projected_x": f"{(point[0]-a)/m:.1f}",
                         panel+"_projected_y": f"{(b-point[1])/n:.1f}", panel+"_centroid_m": f"{distance:.1f}"})
        rows.append(item)
    return rows


def star_locations(params):
    ledger = {r["id"]: r for r in read(AUDIT / "localities.csv")}
    sites = []
    for code, (xy, nearby) in STARS.items():
        lon, lat = position(params, *xy)
        angle, _, distance = GEOD.inv(*VENT, lon, lat)
        separations = {}
        for key in nearby:
            r = ledger[key]
            separations[key] = round(GEOD.inv(lon, lat, float(r["longitude"]), float(r["latitude"]))[2], 1)
        sites.append(dict(id=code, pixel=xy, longitude=round(lon, 6), latitude=round(lat, 6),
                          azimuth_deg=round(angle % 360, 1), radius_m=round(distance, 1), to_sites_m=separations))
    return sites


def neighbours():
    """Screen for possible reuse or local reversals without changing any value."""
    ledger = read(AUDIT / "localities.csv")
    sites = [r for r in ledger if r["longitude"]]
    other = {
        "early": [r for r in sites if r["id"].startswith("R")],
        "lp": [r for r in sites if r["id"].startswith("LP")],
        "total": [r for r in sites if r["kind"] == "measurement"],
        "zero": [r for r in sites if r["reading"] == "inspected_no_bed"],
    }
    rows = []
    for row in other["early"]:
        def distance(rec):
            return GEOD.inv(float(row["longitude"]), float(row["latitude"]),
                            float(rec["longitude"]), float(rec["latitude"]))[2]
        depth = float(row["source_value_cm"])
        item = dict(id=row["id"], early_cm=row["source_value_cm"])
        for name, records in other.items():
            near = min((r for r in records if r is not row), key=distance)
            item.update({name+"_nearest_id": near["id"], name+"_nearest_m": f"{distance(near):.1f}",
                         name+"_nearest_cm": near["source_value_cm"]})
        for radius in (100, 250):
            selected = [r for r in other["total"] if distance(r) <= radius]
            item[f"totals_{radius}m"] = len(selected)
            item[f"lower_totals_{radius}m"] = " ".join(
                r["id"] for r in selected if float(r["value_cm"]) < depth)
        rows.append(item)
    return rows


def build():
    image = np.array(Image.open(check(FIG, PIN)))
    if image.shape != (1851, 2835, 3):
        raise ValueError("Unexpected figure")
    transforms = {name: coefficients(panel) for name, panel in PANELS.items()}
    records = inventory(image, transforms)
    stations = check_stations(records, transforms)
    metadata = dict(figure_sha256=sha256(FIG.read_bytes()).hexdigest(),
                    stars=star_locations(transforms["I"]))
    for key, fit in transforms.items():
        ticks = PANELS[key]["ticks"]
        metadata[key] = dict(utm_parameters=fit.tolist(), tick_x_y_axis_deg=ticks,
                             axis_residual_m=residual(fit, ticks).round(2).tolist())
    return {AUDIT / "romero-symbols.csv": serial(list(records.values())),
            AUDIT / "romero-matches.csv": serial(stations),
            AUDIT / "romero-neighbours.csv": serial(neighbours()),
            AUDIT / "romero-registration.json": (json.dumps(metadata, indent=2) + "\n").encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, raw in build().items():
        if args.verify:
            if path.read_bytes() != raw:
                raise ValueError(f"Check {path}")
        else:
            path.write_bytes(raw)
