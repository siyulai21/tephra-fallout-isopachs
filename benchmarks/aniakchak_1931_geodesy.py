"""Recover two missing locations and the 1931 Main Crater reference point.

Use the Appendix A station register wherever it survives. Tick calibration is
separate for each panel and uses no field sites, thicknesses or contours.
"""
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

import numpy as np
from pyproj import Geod
from scipy.spatial import ConvexHull

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.spurr_1992_geodesy import modern


SOURCE = ROOT / "data/sources/aniakchak-1931-t1"
AUDIT = ROOT / "data/audits/aniakchak-1931"
GEOD = Geod(ellps="WGS84")
PANELS = ("10", "11", "12", "A1", "A2")
# A2a and A2b are inset diagrams without independent graticule. No observation
# or position is inferred from the inset artwork.
NMARKS = {"10": 49, "11": 44, "12": 6, "A1": 19, "A2": 44, "A2a": 19, "A2b": 11}
# Bounds of the actual frames, ordered clockwise starting at the upper left.
FRAME = {
    "10": ((837, 1128), (3910, 1129), (3911, 4044), (827, 4039)),
    "11": ((715, 1032), (3989, 1039), (3987, 3638), (701, 3626)),
    "12": ((696, 1097), (3980, 1066), (4000, 3471), (716, 3501)),
    "A1": ((400, 1029), (3674, 1053), (3657, 3455), (375, 3430)),
    "A2": ((379, 1013), (3651, 1040), (3632, 3638), (351, 3610)),
}
CORRECTIONS = {
    "47": "One-degree latitude error. A1 and Fig. 10 place it immediately north of 57°.",
    "48": "One-degree latitude error. A1 and Fig. 11 put it north of 57°.",
    "49": "One-degree latitude error. A1 and Fig. 11 put it north of 57°.",
    "50": "One-degree longitude error. A1 puts the nonfind east of 158°W.",
    "52": "Longitude repeats 51. Use Fig. 10 longitude and retain the field latitude. A1 and PR126 confirm the eastward step.",
    "63": "Retain Appendix A despite MP164's discrepant latitude. A2 and Fig. 10 support the field position.",
    "64": "Elevation anomalous. Keep the two field angles corroborated by A2 and Figs. 10, 11 and 21.",
    "66": "Position and elevation duplicate 63. Use the eastern Fig. 10 marker. A1 identifies 66 and Fig. 11 agrees.",
    "36": "Longitude repeats 35 and disagrees slightly with RNANI-36A. No T1 section. Preserve literal position.",
    "41-BB": "Browne. PP1810 B1 coordinates support a separate NAD27 convention. No T1 section.",
}
AVO = (-158.209, 56.9058)
GVP = (-158.17, 56.88)


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def rounded(xy):
    return [round(float(v), 8) for v in xy]


def table(rows):
    data = list(rows)
    if not data or any(tuple(r) != tuple(data[0]) for r in data):
        raise ValueError("No rows or inconsistent columns")
    return csv_bytes(list(data[0]), data)


def sections():
    rows = read_csv(SOURCE / "sections.csv")
    d = {r["site"]: r for r in rows}
    expected = {str(i) for i in range(1, 86) if not 75 <= i <= 78}
    expected |= {"NA02-7", "NA02-8", "NA02-10", "41-BB"}
    expected |= {"NA02-10" + c for c in "ABCDE"} | {f"AC-0{i}" for i in range(1, 6)}
    if len(rows) != len(d) or set(d) != expected:
        raise ValueError("Appendix A must include 95 headings with 54 and 55 explicitly skipped")
    return d


def marks():
    rows = read_csv(SOURCE / "marks.csv")
    d = defaultdict(dict)
    for r in rows:
        f, k = r["panel"], r["site"]
        if k in d[f]:
            raise ValueError(f"Repeated {f}/{k}")
        d[f][k] = r
    if {f: len(v) for f, v in d.items()} != NMARKS:
        raise ValueError("Recheck field marks")
    station_ids = [k for f in ("A1", "A2", "A2a", "A2b") for k in d[f]]
    if len(set(station_ids)) != len(station_ids) or set(station_ids) != set(sections()) - {"54", "55"}:
        raise ValueError("Location maps and field register disagree")
    return dict(d)


def pixel(row):
    return (float(row["x_pixel"]), float(row["y_pixel"]))


@dataclass(frozen=True)
class Plate:
    name: str
    coefficients: np.ndarray
    controls: list

    def point(self, mark):
        x, y = pixel(mark)
        return tuple(float(v) for v in self.coefficients @ [x, y, 1.])

    def scale(self):
        x, y = np.mean(FRAME[self.name], axis=0)
        p = self.coefficients @ [x, y, 1.]
        return tuple(distance(p, p + vec) for vec in self.coefficients[:, :2].T)

    def tick_residuals(self):
        for tick in self.controls:
            j = int(tick["axis"] == "lat")
            true = float(tick["signed_arcmin"]) / 60.
            lonlat = self.point(tick)
            check = list(lonlat)
            check[j] = true
            yield dict(**tick, predicted_deg=f"{lonlat[j]:.8f}",
                       axis_error_m=f"{distance(lonlat, check):.2f}")

    def within_control_range(self, x, y):
        for axis, z in (("lon", x), ("lat", y)):
            values = [pixel(t)[int(axis == "lat")] for t in self.controls if t["axis"] == axis]
            if not min(values) <= z <= max(values):
                return False
        return True


def plates():
    ticks = read_csv(SOURCE / "ticks.csv")
    out = {}
    for name in PANELS:
        controls = [t for t in ticks if t["figure"] == name]
        coeffs = []
        for axis in ("lon", "lat"):
            group = [t for t in controls if t["axis"] == axis]
            points = np.asarray([pixel(t) for t in group])
            values = np.array([float(t["signed_arcmin"]) / 60 for t in group])
            centered = points - points.mean(axis=0)
            if len(group) < 4 or np.linalg.matrix_rank(centered) != 2:
                raise ValueError(f"Insufficient {name} {axis} controls")
            slopes = np.linalg.lstsq(centered, values - values.mean(), rcond=None)[0]
            coeffs.append([*slopes, values.mean() - slopes @ points.mean(axis=0)])
        out[name] = Plate(name, np.asarray(coeffs), controls)
    if sum(len(v.controls) for v in out.values()) != len(ticks):
        raise ValueError("Unexpected plate")
    return out


def raw(row):
    return float(row["longitude"]), float(row["latitude"])


FIELD_EXCLUSIONS = {"47", "52", "66", "41-BB", "23", "24", "25", "27", "38"}


def field_registration(survey, marks_by_panel, tick_plate, held=(), threshold=55., all_direct=False):
    """Affine map of Figure 10 from surviving direct register coordinates.

    The graticule transform exposes systematic offsets in this drawing. Test a
    field-anchored alternative, withholding degree corrections, missing positions
    and a separate datum throughout. Merged blank marks and the crater-wall
    dot are absent except in the documented exploratory run with all_direct.
    """
    excluded = (FIELD_EXCLUSIONS if not all_direct else {"47", "52", "66", "41-BB"}) | set(held)
    anchors = [r for k, r in marks_by_panel["10"].items() if k not in excluded]
    xy = np.array([pixel(r) for r in anchors])
    coords = np.array([raw(survey[r["site"]]) for r in anchors])
    ref = xy.mean(axis=0)
    y = coords.mean(axis=0)
    # Use local metres to weight two-dimensional residuals jointly.
    scale = np.array([61000., 111400.])
    response = (coords - y) * scale
    x = np.column_stack([xy - ref, np.ones(len(anchors))])
    if len(anchors) < 6 or np.linalg.matrix_rank(x) < 3 or tick_plate.name != "10":
        raise ValueError("Unusable field registration")
    weights = np.ones(len(anchors))
    for _ in range(100):
        w = np.sqrt(weights)[:, None]
        a = np.linalg.lstsq(w*x, w*response, rcond=None)[0]
        if threshold is None:
            break
        d = np.linalg.norm(response - x @ a, axis=1)
        update = np.minimum(1., threshold / np.maximum(d, 1e-12))
        if max(abs(update - weights)) < 1e-10:
            break
        weights = update
    else:
        raise ValueError("Huber registration failed to converge")
    coeff = a.T / scale[:, None]
    coeff[:, 2] += y - coeff[:, :2] @ ref
    return Plate("10-field", coeff, anchors)


def registration_splits(anchors):
    """Four disjoint geographic groups. Keep every hole within its group."""
    def divide(rows, depth):
        if not depth:
            return [[r["site"] for r in rows]]
        widest = np.argmax(np.ptp([pixel(r) for r in rows], axis=0))
        ordered = sorted(rows, key=lambda r: (pixel(r)[widest], r["site"]))
        cut = len(ordered)//2
        return divide(ordered[:cut], depth-1) + divide(ordered[cut:], depth-1)
    return divide(anchors, 2)


def assess_field_registration(survey, marks_by_panel, registered):
    ticks = registered["10"]
    standard = field_registration(survey, marks_by_panel, ticks)
    checks, predictions = [], []
    for extra in (False, True):
        prefix = "exploratory-45" if extra else "reconciled-40"
        sample = field_registration(survey, marks_by_panel, ticks, all_direct=extra)
        keys = [r["site"] for r in sample.controls]
        if len(keys) != (45 if extra else 40):
            raise ValueError("Review changes in Fig. 10 anchors")
        designs = [("in-sample", []), ("eastern-pair", ["51", "53"])]
        designs.extend((f"geographic-{i}", g) for i, g in enumerate(registration_splits(sample.controls), 1))
        designs.extend(("leave-one", [k]) for k in keys)
        for design, held in designs:
            ordinary = field_registration(survey, marks_by_panel, ticks, held, None, extra)
            robust = field_registration(survey, marks_by_panel, ticks, held, 55., extra)
            for k in held or keys:
                m, pos = marks_by_panel["10"][k], raw(survey[k])
                checks.append(dict(anchors=prefix, check=design, site=k, trained=len(keys)-len(held),
                                   tick_error_m=f"{distance(pos, ticks.point(m)):.2f}",
                                   affine_error_m=f"{distance(pos, ordinary.point(m)):.2f}",
                                   robust_error_m=f"{distance(pos, robust.point(m)):.2f}"))
            if extra:
                continue
            models = {"robust": robust}
            if not held:
                models.update(ticks=ticks, ordinary=ordinary,
                              robust_30=field_registration(survey, marks_by_panel, ticks, threshold=30.),
                              robust_110=field_registration(survey, marks_by_panel, ticks, threshold=110.))
            for method, fit in models.items():
                for k in ("47", "52", "66"):
                    m = marks_by_panel["10"][k]
                    position = fit.point(m)
                    delta = distance(standard.point(m), position)
                    predictions.append(dict(check=design, omitted=" ".join(held), method=method, site=k,
                                            longitude=f"{position[0]:.8f}", latitude=f"{position[1]:.8f}",
                                            displacement_from_full_robust_m=f"{delta:.2f}"))
    hull = ConvexHull(np.asarray([pixel(r) for r in standard.controls]))
    beyond = {}
    for k in ("47", "52", "66"):
        residuals = hull.equations @ [*pixel(marks_by_panel["10"][k]), 1.]
        beyond[k] = bool(max(residuals) > 0.)
    summary = dict(panel=standard.name, coefficients=np.round(standard.coefficients, 14).tolist(),
                   threshold_m=55., meters_per_degree=[61000., 111400.],
                   anchor_sites=[r["site"] for r in standard.controls], outside_hull=beyond)
    return summary, checks, predictions


def positions(survey, marks_by_panel, map_by_panel):
    points = {}
    field = field_registration(survey, marks_by_panel, map_by_panel["10"])
    for k, row in survey.items():
        if k in ("54", "55"):
            continue
        x, y = raw(row)
        if k in ("47", "48", "49"):
            y += 1
        elif k == "50":
            x += 1
        elif k in ("52", "66"):
            x, mapped_lat = field.point(marks_by_panel["10"][k])
            if k == "66":
                y = mapped_lat
        elif k == "41-BB":
            x, y = modern((x, y))
        if not (-159.1 < x < -157.2 and 56.72 < y < 57.5):
            raise ValueError(f"Review {k}: {(x, y)}")
        points[k] = (x, y)
    return points


def surveyor(k):
    if k.startswith("AC-"):
        return "Gardner"
    if k.startswith("NA02-"):
        return "Neal"
    if k in ("83", "84", "85", "41-BB"):
        return "Browne"
    return "Nicholson"


def coord_source(k):
    if k in ("47", "48", "49", "50"):
        return "field register, degree corrected"
    if k == "52":
        return "Fig. 10 field registration longitude, field latitude"
    if k == "66":
        return "Fig. 10 field registration"
    if k == "41-BB":
        return "field register, NAD27 to NAD83"
    return "field register"


def registration(plates_by_name, marks_by_panel, points):
    """Independent of graticule calibration. Map copies do share a field source."""
    details, summaries = [], []
    for f, plate in plates_by_name.items():
        errors, beyond = [], []
        for k, mark in marks_by_panel[f].items():
            pair = plate.point(mark)
            if k == "unresolved":
                role = "no register match"
            elif f == "12" and k == "53":
                role = "value and station conflict"
            elif k in ("52", "66"):
                role = "same mark as field registration" if f == "10" else "other map"
            elif k in ("47", "48", "49", "50"):
                role = "degree correction"
            elif k == "41-BB":
                role = "separate datum"
            else:
                role = "field check"
            dist = distance(pair, points[k]) if k in points else None
            inside = plate.within_control_range(*pixel(mark))
            if not inside:
                beyond.append(k)
            if role == "field check":
                errors.append((dist, k))
            details.append(dict(panel=f, site=k, label=mark["label"], symbol=mark["symbol"],
                                x_pixel=mark["x_pixel"], y_pixel=mark["y_pixel"],
                                map_longitude=f"{pair[0]:.8f}", map_latitude=f"{pair[1]:.8f}",
                                adopted_longitude=f"{points[k][0]:.8f}" if k in points else "",
                                adopted_latitude=f"{points[k][1]:.8f}" if k in points else "",
                                distance_m=f"{dist:.1f}" if dist is not None else "", check=role,
                                across_tick_ranges="yes" if inside else "no"))
        coef = {axis + "_" + term: f"{v:.14f}" for axis, row in zip(("lon", "lat"), plate.coefficients)
                for term, v in zip(("x", "y", "offset"), row)}
        sx, sy = plate.scale()
        ticks = list(plate.tick_residuals())
        summaries.append(dict(panel=f, **coef, x_m_per_pixel=f"{sx:.3f}", y_m_per_pixel=f"{sy:.3f}",
                              ticks=len(ticks), max_fitted_axis_error_m=f"{max(float(t['axis_error_m']) for t in ticks):.2f}",
                              n_field_checks=len(errors), median_error_m=f"{median(e for e, _ in errors):.1f}",
                              worst_field_site=max(errors)[1], max_error_m=f"{max(errors)[0]:.1f}",
                              beyond_tick_range=" ".join(beyond)))
    return summaries, details


def infer_center(station, bearing, dist_m):
    """Solve the WGS84 direct problem backwards with a known initial bearing."""
    candidate = GEOD.fwd(*station, bearing + 180., dist_m)[:2]
    for _ in range(4):
        reverse = GEOD.fwd(*candidate, bearing, dist_m)[2]
        candidate = GEOD.fwd(*station, reverse, dist_m)[:2]
    if distance(station, GEOD.fwd(*candidate, bearing, dist_m)[:2]) > 0.01:
        raise ValueError("Inverse ray reconstruction failed")
    return candidate


def vent_audit(points, registered):
    rays = read_csv(SOURCE / "vent-rays.csv")
    centers = {r["site"]: infer_center(points[r["site"]], float(r["bearing_deg"]), float(r["distance_km"])*1000)
               for r in rays}
    if set(centers) != {"16", "45", "64", "65"} or len(rays) != 4:
        raise ValueError("Check Fig. 21")
    center = tuple(median(axis) for axis in zip(*centers.values()))
    test = []
    for r in rays:
        k = r["site"]
        a, _, d = GEOD.inv(*center, *points[k])
        residual = (a - float(r["bearing_deg"]) + 180.) % 360. - 180.
        test.append(dict(site=k, printed_deg=int(r["bearing_deg"]), printed_km=float(r["distance_km"]),
                         inverse_lonlat=rounded(centers[k]), center_difference_m=round(distance(center, centers[k]), 1),
                         from_adopted_deg=round(a % 360., 2), bearing_residual_deg=round(residual, 2),
                         from_adopted_m=round(d, 1), distance_residual_m=round(d - 1000*float(r["distance_km"]), 1)))
    rim = defaultdict(list)
    for r in read_csv(SOURCE / "rim.csv"):
        rim[r["panel"]].append(registered[r["panel"]].point(r))
    rings = []
    for f, points_xy in rim.items():
        p = np.array(points_xy)
        # Midrange has no extra weight at closely spaced dots. These are
        # independent drawings of a reference area, not successive vent fixes.
        midpoint = (p.min(axis=0) + p.max(axis=0)) / 2.
        rings.append(dict(figure=f, dots=len(p), extent_center=rounded(midpoint),
                          center_difference_m=round(distance(center, midpoint), 1),
                          min_dot_radius_m=round(min(distance(center, q) for q in p), 1),
                          max_dot_radius_m=round(max(distance(center, q) for q in p), 1)))
    return dict(accepted_lonlat=rounded(center), method="Marginal medians of the four inverted Fig. 21 rays",
                rays=test, rim_checks=rings,
                avo_volcano_lonlat=list(AVO), avo_offset_m=round(distance(center, AVO), 1),
                gvp_volcano_lonlat=list(GVP), gvp_offset_m=round(distance(center, GVP), 1))


def neighbors(points, accepted):
    for k in sorted(accepted):
        d, j = min((distance(points[k], points[z]), z) for z in accepted if z != k)
        yield dict(site=k, nearest_site=j, separation_m=f"{d:.1f}", same_surveyor=surveyor(k) == surveyor(j))
