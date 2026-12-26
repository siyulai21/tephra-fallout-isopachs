"""Rebuild the May 18, 1980 Mount St. Helens survey with the USGS measured sections.

The marked locations are measurements of several different quantities. Only a
located column or a field account can supply a thickness. Do not sample contours.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
import shapely

from benchmarks import helens_airfall as original
from benchmarks import helens_chronology as chronology
from benchmarks import helens_observers as observers
from benchmarks.european_airfall import COLUMNS, ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.helens_reinspection_layers import displacements
from benchmarks.helens_ritzville import recover as ritzville
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes

SLUG = original.SLUG
STEM = SLUG + "-reinspection"
SOURCE = original.FOLDER / "reinspection"
AUDIT = original.AUDIT / "reinspection"
INPUT = ROOT / "data/replay"
REPORTED = INPUT / f"{STEM}-reported.csv"
FITTING = INPUT / f"{STEM}-fitting.csv"
GEOD = original.GEOD
# map figure, page of map, page of columns, map symbol radius in native pixels
PANELS = {247: (244, 423, 427, 5), 259: (261, 446, 442, 9), 359: (355, 604, 609, 6)}
MAPS = {info[0]: info for info in PANELS.values()}
DEFINITION = ("Mount St. Helens, 18 May 1980. Airborne fallout recorded in 1980, "
              "including fall from the blast cloud, vertical column and co-ignimbrite "
              "plumes. Excludes directly emplaced density-current deposits. Retained "
              "airborne components provide minima for the total.")
ACCEPTED = {"component", "paper_minimum", "graphical"}
SOURCE_PDF_SHA256 = "99be5e89f4e70ab532056f0cbacf536feda91379c4ddf3a74c690feb80789147"
PREVIOUS_SHA256 = "1ef2870a1110a0263d50587f681fba3b5b056bec16fd182a613bf0fbd6a0d445"


def table(rows):
    return csv_bytes(list(rows[0]), rows)


def indexed(rows, label):
    data = {row[label]: row for row in rows}
    if len(data) != len(rows):
        raise ValueError(f"Duplicate {label}")
    return data


def verify_scans():
    """The materialized scans, not the 262 MB report, are needed for offline replay."""
    scans = read_csv(SOURCE / "scans.csv")
    pages = indexed(scans, "printed_page")
    for info in scans:
        path = SOURCE / info["filename"]
        if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Altered USGS page at {path}")
        with Image.open(path) as source:
            if source.size != (int(info["width_px"]), int(info["height_px"])):
                raise ValueError(f"Unexpected scan dimensions at {path}")
    for _, map_page, section_page, _ in PANELS.values():
        for page in (map_page, section_page):
            if str(page) not in pages:
                raise ValueError(f"Missing source page {page}")
    for ref in read_csv(SOURCE / "survey-sources.csv"):
        if ref["doi"] == "10.3133/pp1250":
            if ref["sha256"] != SOURCE_PDF_SHA256:
                raise ValueError("Unexpected USGS source report")
        elif ref["archived"]:
            archived_path = SOURCE / ref["archived"]
            if archived_path.is_file():
                content = archived_path.read_bytes()
                if len(content) != int(ref["bytes"]) or sha256(content).hexdigest() != ref["sha256"]:
                    raise ValueError(f"Altered survey source {ref['archived']}")
            elif ref["archived"] == "usgs-pp1397.pdf":
                if int(ref["bytes"]) != 3748879 or ref["sha256"] != "b652318ab1085400686a339995e284df465a118b3a702877ffd85c3dc264be0b":
                    raise ValueError(f"Altered archived manifest entry {ref['archived']}")
                print("usgs-pp1397.pdf: absent locally (archived in v0-data-sources-archive); bytes not verified live.")
            else:
                raise FileNotFoundError(archived_path)


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def xy(row):
    return float(row["x_px"]), float(row["y_px"])


def position(row):
    return float(row["longitude"]), float(row["latitude"])


def register():
    """Fit edges in angular minutes. Each tick tests only its labeled axis."""
    rows = read_csv(SOURCE / "controls.csv")
    models, residuals = {}, []
    for panel in MAPS:
        coefficients = []
        for axis in ("longitude", "latitude"):
            controls = [r for r in rows if int(r["map"]) == panel and r["axis"] == axis]
            x, y = np.asarray([xy(r) for r in controls]).T
            angular = np.asarray([float(r["arcminutes"]) for r in controls])
            fit = np.asarray([r["role"] == "fit" for r in controls])
            # The separation of meridians changes with latitude. Parallels are
            # adequately represented as a set of straight, nearly horizontal lines.
            design = np.column_stack([np.ones(len(x)), x, y, x*y])
            matrix = design[:, :4 if axis == "longitude" else 3]
            beta = solve_ticks(matrix[fit], angular[fit])
            coefficients.append(np.pad(beta, (0, 4 - len(beta))))
        models[panel] = np.asarray(coefficients)
    for row in rows:
        lon, lat = transform(models, int(row["map"]), xy(row))
        expected = float(row["arcminutes"])/60
        check = (expected, lat) if row["axis"] == "longitude" else (lon, expected)
        residuals.append(dict(**row, fitted_longitude=f"{lon:.8f}", fitted_latitude=f"{lat:.8f}",
                              axis_error_m=f"{distance((lon, lat), check):.2f}"))
    return models, residuals


def solve_ticks(matrix, ticks):
    """Solve the three- or four-tick square system in rational arithmetic.

    Exact decimal source coordinates give stable published coefficients on
    machines with different BLAS implementations.
    """
    from fractions import Fraction

    n = len(ticks)
    if matrix.shape != (n, n):
        raise ValueError("Expected a square map control system")
    rows = [[Fraction(str(float(v))) for v in [*row, tick]]
            for row, tick in zip(matrix, ticks, strict=True)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda k: abs(rows[k][i]))
        if not rows[pivot][i]:
            raise ValueError("Singular map controls")
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for j in range(n):
            if i != j:
                rows[j] = [x - rows[j][i]*y for x, y in zip(rows[j], rows[i], strict=True)]
    return np.array([float(row[-1]) for row in rows])


def transform(models, panel, point):
    x, y = point
    lon, lat = models[panel] @ [1, x, y, x*y] / 60
    return float(lon), float(lat)


def nearest(point, rows):
    return min((distance(point, position(r)), r["id"]) for r in rows)


def inventory(models, legacy):
    """Record ordinary dots as evidence without assigning them contour values."""
    rows = read_csv(SOURCE / "markers.csv")
    accepted = [r for r in legacy if r["kind"]]
    for r in rows:
        panel = int(r["map"])
        x, y = xy(r)
        point = transform(models, panel, (x, y))
        scale = [distance(point, transform(models, panel, p)) for p in ((x+1, y), (x, y+1))]
        metres, key = nearest(point, accepted)
        r.update(longitude=f"{point[0]:.7f}", latitude=f"{point[1]:.7f}",
                 metres_per_px_x=f"{scale[0]:.2f}", metres_per_px_y=f"{scale[1]:.2f}",
                 dot_radius_m=f"{MAPS[panel][3] * max(scale):.1f}",
                 nearest_original=key, original_distance_m=f"{metres:.1f}")
    return indexed(rows, "mark")


def project(key, x, profiles):
    """Transfer the printed along-section distance onto the traced profile."""
    knots, path = profiles[key]
    # A to A' in Fig. 359 has a labeled bend at the B intersection.
    if len(knots) == 3:
        side = int(x >= knots[1])
        knots, path = knots[side:side+2], path[side:side+2]
    fraction = (x - knots[0]) / (knots[1] - knots[0])
    if not 0 <= fraction <= 1:
        raise ValueError(f"Column outside the printed span at {key}")
    polyline = np.asarray(path, dtype=float)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))]
    return tuple(float(np.interp(fraction * lengths[-1], lengths, a)) for a in polyline.T)


def profile_checks(models, profiles, scales):
    result = []
    for key, (knots, path) in profiles.items():
        panel = PANELS[int(key[:3])][0]
        vertices = [transform(models, panel, p) for p in path]
        mapped = sum(distance(a, b) for a, b in zip(vertices, vertices[1:])) / 1000
        s = scales[key if key.startswith("259") else "359-all"]
        per_km = (float(s["horizontal_end_px"])-float(s["horizontal_start_px"])) / float(s["span_km"])
        plotted = (knots[-1] - knots[0]) / per_km
        result.append(dict(profile=key, mapped_km=f"{mapped:.3f}", horizontal_bar_km=f"{plotted:.3f}",
                           difference_pct=f"{100*(mapped / plotted - 1):.2f}"))
    return result


def end_checks(columns, marks, models):
    """Challenge Fig. 359 associations using the horizontal bar from each end independently.

    Determine the nearest station at each predicted position, irrespective of
    whether the log was admitted to the survey. The bend is an endpoint shared
    by both sections of A–A′. Gaps are not truncated to the mapped length.
    """
    profiles = json.loads((SOURCE / "profiles.json").read_text())
    s = next(r for r in read_csv(SOURCE / "scales.csv") if r["figure"] == "359")
    metres_per_pixel = float(s["span_km"]) * 1000 / (float(s["horizontal_end_px"]) - float(s["horizontal_start_px"]))
    dots = {k: position(v) for k, v in marks.items() if v["map"] == "355"}
    results = []
    for log in columns:
        if log["figure"] != "359":
            continue
        x = float(log["x_px"])
        knots, vertices = profiles[log["section"][:5]]
        side = int(len(knots) == 3 and x >= knots[1])
        start, stop = (transform(models, 355, v) for v in vertices[side:side+2])
        forward, backward, span = GEOD.inv(*start, *stop)
        origin = float(log["projection_lon"]), float(log["projection_lat"])
        azimuth, _, gap = GEOD.inv(*origin, *dots[log["nearest_mark"]])
        angle = math.radians(azimuth - forward)
        result = dict(section=log["section"], status=log["status"], normalised_nearest=log["nearest_mark"],
                      along_profile_m=f"{gap * math.cos(angle):.1f}", across_profile_m=f"{gap * math.sin(angle):.1f}",
                      profile_m=f"{span:.1f}", bar_m=f"{(knots[side+1]-knots[side])*metres_per_pixel:.1f}")
        for label, point, az, px in [("start", start, forward, x-knots[side]),
                                     ("end", stop, backward, knots[side+1]-x)]:
            projected = GEOD.fwd(*point, az, px * metres_per_pixel)[:2]
            (d, k), (d2, k2) = sorted((distance(projected, p), key) for key, p in dots.items())[:2]
            result.update({f"{label}_nearest": k, f"{label}_gap_m": f"{d:.1f}",
                           f"{label}_second": k2, f"{label}_second_gap_m": f"{d2:.1f}"})
        results.append(result)
    return results


def ink_span(record):
    """Full pixels between the inner and outer edges of the two contact strokes."""
    first, last, start, end = [int(record[key]) for key in
                              ("top_first_px", "top_last_px", "base_first_px", "base_last_px")]
    if not first <= last < start <= end:
        raise ValueError(f"Invalid contact order {record}")
    return start - last - 1, end - first + 1


def calibrated_reading(contact, second, scale):
    """Bracket the drawing, including both readers and the calibrated bar ends.

    The stroke envelope is a reading bracket only. It cannot measure field
    error, stratigraphic completeness or uncertainty about the sampling date.
    """
    empty = dict(px_per_cm="", raw_centre_cm="", low_px="", high_px="",
                 reading_min_cm="", reading_max_cm="", centre_cm="")
    if not contact["top_first_px"]:
        if second["top_y_px"] or second["base_y_px"]:
            raise ValueError("Unreviewed alternative reading")
        return empty
    top, base = int(second["top_y_px"]), int(second["base_y_px"])
    combined = dict(contact)
    for edge, y in [("top", top), ("base", base)]:
        first, last = edge + "_first_px", edge + "_last_px"
        combined[first] = min(int(contact[first]), y)
        combined[last] = max(int(contact[last]), y)
        if abs((int(contact[first]) + int(contact[last])) / 2 - y) > 3:
            raise ValueError(f"Readers disagree on {contact}")
    floor_px, ceil_px = ink_span(combined)
    scale_low, scale_high = ink_span(scale)
    span = abs(int(scale["top_cm"]) - int(scale["base_cm"]))
    per_cm = (float(scale["base_y_px"])-float(scale["top_y_px"])) / span
    low, high = ink_span(contact)
    centre = (low + high) / (2 * per_cm)
    # Floor/ceil on the 1 mm display grid. Do not round a minimum upward.
    lower = (Decimal(floor_px * span) / scale_high).quantize(Decimal(".1"), rounding=ROUND_FLOOR)
    upper = (Decimal(ceil_px * span) / scale_low).quantize(Decimal(".1"), rounding=ROUND_CEILING)
    if not 0 < lower <= Decimal(str(centre)) <= upper:
        raise ValueError(f"Drawing does not identify a positive bracket {contact}")
    return dict(px_per_cm=f"{per_cm:.6f}", raw_centre_cm=f"{centre:.5f}", low_px=floor_px,
                high_px=ceil_px, reading_min_cm=str(lower), reading_max_cm=str(upper),
                centre_cm=f"{centre:.1f}")


def phase_slug(contact):
    return contact["figure"] + "-" + contact["column"]


def read_sections(models, marks, scales, profiles):
    decisions = indexed(read_csv(SOURCE / "decisions.csv"), "section")
    contacts = read_csv(SOURCE / "contacts.csv")
    readers = {r["fig"] + "-" + r["column"]: r
               for r in read_csv(SOURCE / "independent-contacts.csv")}
    linked = defaultdict(list)
    result = []
    for c in contacts:
        key = phase_slug(c)
        fig = int(c["figure"])
        panel, _, page, _ = PANELS[fig]
        decision = decisions.pop(key)
        seen = decision["marks"].split()
        review = readers.pop(key)
        if any(int(marks[m]["map"]) != panel for m in seen):
            raise ValueError(f"Map and section do not agree at {key}")
        for m in seen:
            linked[m].append(key)
        candidate = marks[seen[0]]
        if fig == 247:
            if candidate["section"] != c["column"]:
                raise ValueError(f"Incorrect numbered ring at {key}")
            projection = xy(candidate)
        else:
            projection = project(key[:5], int(c["x_px"]), profiles)
        model_point = transform(models, panel, projection)
        projected = sorted((distance(model_point, position(r)), m) for m, r in marks.items()
                           if int(r["map"]) == panel)
        if decision["status"] in ACCEPTED and (len(seen) > 1 or projected[0][1] != seen[0]):
            raise ValueError(f"Unresolved principal mark association at {key}")
        scale = scales[key[:5] if fig == 259 else f"{fig}-all"]
        reading = calibrated_reading(c, review, scale)
        if bool(reading["centre_cm"]) == (decision["status"] == "unresolved"):
            raise ValueError(f"Reading and decision disagree at {key}")
        result.append(dict(**decision, **c, page=page, **reading, map=panel,
                           projection_x_px=f"{projection[0]:.2f}", projection_y_px=f"{projection[1]:.2f}",
                           projection_lon=f"{model_point[0]:.7f}", projection_lat=f"{model_point[1]:.7f}",
                           first_mark_lon=candidate["longitude"], first_mark_lat=candidate["latitude"],
                           first_mark_offset_m=f"{distance(model_point, position(candidate)):.1f}",
                           nearest_mark=projected[0][1], next_mark=projected[1][1],
                           next_offset_m=f"{projected[1][0]:.1f}", independent_cm=review["cm_unrounded"]))
    if readers or decisions or len(result) != 59:
        raise ValueError("Missing section or surplus review")
    for m, r in marks.items():
        r["associated_columns"] = " ".join(linked[m])
        r["decision"] = ("See linked column decisions. Count no symbol separately." if linked[m]
                         else "No assigned reading. The dot alone gives no thickness or bound.")
    return result


def section_record(s):
    key, status = s["section"], s["status"]
    accepted = status in ACCEPTED
    name = "Randle" if key == "359-B6" else "USGS " + key
    text = (f"USGS PP 1250 (1981), Fig. {s['figure']} column {s['column']}, "
            f"Fig. {s['map']} {s['marks']}.")
    if status == "paper_minimum":
        text += " Waitt p. 446, dry A3 at Randle 15 h after fallout."
    elif status == "graphical":
        text += " Graphical reading bracket on the total illustrated airborne bed."
    elif status == "component":
        text += " Retained airborne component, conservative graphical minimum."
    raw = "" if not s["centre_cm"] else s["reading_min_cm"] + "–" + s["reading_max_cm"]
    if status == "paper_minimum":
        raw = "1.7"
    out = record("MSH-USGS-" + key, name, s["first_mark_lon"] if accepted else "",
                 s["first_mark_lat"] if accepted else "", raw, "PP1250-" + s["figure"],
                 text, "USGS PP 1250, p. " + str(s["page"]))
    if status == "graphical":
        accept(out, "interval", s["reading_min_cm"], s["reason"], s["reading_max_cm"])
    elif status in ("component", "paper_minimum"):
        accept(out, "lower_limit", "1.7" if status == "paper_minimum" else s["reading_min_cm"],
               s["reason"])
    else:
        hold(out, "", s["reason"])
    s.update(accepted_id=out["accepted_id"], kind=out["kind"],
             value_cm=out["value_cm"], upper_cm=out["upper_cm"])
    return out


def sections():
    models, residuals = register()
    vent, legacy = original.survey()
    marks = inventory(models, legacy)
    scales = {r["figure"] + "-" + r["section"]: r for r in read_csv(SOURCE / "scales.csv")}
    profiles = json.loads((SOURCE / "profiles.json").read_text())
    rows = read_sections(models, marks, scales, profiles)
    extra = [section_record(r) for r in rows]
    ids = {r["id"] for r in legacy} | {s["section"] for s in rows}
    if any(set(s["related"].split()) - ids for s in rows):
        raise ValueError("Broken station cross-reference")
    if len({s["marks"] for s in rows if s["accepted_id"]}) != sum(bool(r["kind"]) for r in extra):
        raise ValueError("Duplicate accepted mark")
    return vent, legacy, extra, rows, marks, models, residuals, profile_checks(models, profiles, scales)


def check_radii(residuals):
    """A screening distance, not a confidence interval or site precision."""
    return {panel: math.hypot(*(max(float(r["axis_error_m"]) for r in residuals
                                    if r["role"] == "check" and int(r["map"]) == panel and r["axis"] == axis)
                               for axis in ("longitude", "latitude"))) for panel in MAPS}


def site_overlaps(legacy, columns, marks, residuals):
    """Compare 1980 site candidates and subsequent visits without treating proximity as identity.

    For an accepted column, screen the center of its map mark, the segment to
    its profile projection and the disk spanning that offset in any direction.
    Allow the mark radius plus the held-out graticule check for all three.
    Positions in the compiler's table and resurvey are held at their recorded
    coordinates. The calculations cannot test transcription or survey errors.
    """
    check = check_radii(residuals)
    groups = defaultdict(dict)
    for r in legacy:
        label = "1980-accepted" if r["kind"] else "1980-excluded"
        groups[label][r["id"]] = (position(r), position(r), 0.0)
    for r in original.resurvey(legacy):
        if not r["same_record_id"]:
            groups["Cutler-" + r["year"]][r["site"]] = (position(r), position(r), 0.0)
    for c in columns:
        if c["accepted_id"]:
            dot = marks[c["marks"]]
            radius = float(dot["dot_radius_m"]) + check[int(c["map"])]
            projected = float(c["projection_lon"]), float(c["projection_lat"])
            groups["USGS-additions"][c["accepted_id"]] = (position(dot), projected, radius)
    result = []
    for key, (a, b, radius) in groups["USGS-additions"].items():
        def local(location):
            # Azimuthal equidistant plane about this mark, metres.
            az, _, metres = GEOD.inv(*a, *location)
            return metres * math.sin(math.radians(az)), metres * math.cos(math.radians(az))

        def segment(x, y):
            return shapely.Point(local(x)) if x == y else shapely.LineString([local(x), local(y)])

        origin = segment(a, b)
        for label, others in groups.items():
            centers, directed, broad = [], [], []
            for name, (p, q, other_radius) in others.items():
                if name == key:
                    continue
                clearance = distance(a, p) - radius - other_radius
                centers.append((clearance, name))
                directed.append((origin.distance(segment(p, q)) - radius - other_radius, name))
                broad.append((clearance - distance(a, b) - distance(p, q), name))
            tight, near = min(centers)
            along, second = min(directed)
            wide, third = min(broad)
            result.append(dict(id=key, comparison=label, candidates=len(centers),
                               screen_radius_m=f"{radius:.1f}", profile_offset_m=f"{distance(a, b):.1f}",
                               closest_mark=near, mark_distance_m=f"{distance(a, others[near][0]):.1f}",
                               mark_clearance_m=f"{tight:.1f}", closest_segment=second,
                               segment_clearance_m=f"{along:.1f}", closest_disk=third,
                               disk_clearance_m=f"{wide:.1f}",
                               possible_disk_overlap=" ".join(sorted(k for d, k in broad if d <= 0))))
    return result


def waitt_comparison(legacy, marks):
    """Can the RBW table cover C7 in a purely distance-based station assignment?"""
    stations = [r for r in legacy if r["source_class"] == "RBW"]
    dots = [r for r in marks.values() if r["map"] == "355"]
    matrix = np.asarray([[distance(position(r), position(dot)) for dot in dots] for r in stations])
    i, j = linear_sum_assignment(matrix)
    optimum = matrix[i, j].sum()
    target = next(k for k, dot in enumerate(dots) if "359-C7" in dot["associated_columns"].split())
    rows = []
    for row, col in zip(i, j, strict=True):
        remaining = np.delete(np.delete(matrix, row, axis=0), target, axis=1)
        forced_cost = matrix[row, target] + remaining[linear_sum_assignment(remaining)].sum()
        near, second = np.argsort(matrix[row])[:2]
        rows.append(dict(id=stations[row]["id"], mm=stations[row]["source_mm"], closest=dots[near]["mark"],
                         closest_m=f"{matrix[row, near]:.1f}", second=dots[second]["mark"],
                         second_m=f"{matrix[row, second]:.1f}", assigned=dots[col]["mark"],
                         assigned_m=f"{matrix[row, col]:.1f}", c7_m=f"{matrix[row, target]:.1f}",
                         extra_total_m_if_c7=f"{forced_cost-optimum:.1f}"))
    return rows


def aliquot_comparison(legacy, marks, residuals):
    """Locate leachate and chemical samples by surveyed section. They yield no bed depth."""
    transform = Transformer.from_crs(4326, 32610, always_xy=True)
    polygons = defaultdict(list)
    for feature in json.loads((SOURCE / "washington-sections.geojson").read_text())["features"]:
        polygon = shapely.geometry.shape(feature["geometry"])
        projected = shapely.transform(polygon, transform.transform, interleaved=False)
        polygons[feature["properties"]["FRSTDIVID"]].append(projected)
    sections_by_id = {key: shapely.union_all(items) for key, items in polygons.items()}
    stations = {r["id"]: shapely.Point(*transform.transform(*position(r))) for r in legacy if r["kind"]}
    symbols = {k: shapely.Point(*transform.transform(*position(r))) for k, r in marks.items() if r["map"] == "355"}
    tolerance = check_radii(residuals)[355]
    result = []
    for row in read_csv(SOURCE / "aliquots.csv"):
        if not row["FRSTDIVID"]:
            continue
        section = sections_by_id[row["FRSTDIVID"]]
        center = section.centroid

        def nearest_in_group(group):
            return min((section.distance(point), center.distance(point), k) for k, point in group.items())

        gap, offset, key = nearest_in_group(stations)
        mark_gap, mark_offset, symbol = nearest_in_group(symbols)
        radius = tolerance + float(marks[symbol]["dot_radius_m"])
        result.append(dict(sample=row["sample"], section=row["FRSTDIVID"], nearest_original=key,
                           original_gap_m=f"{gap:.1f}", original_to_center_m=f"{offset:.1f}",
                           nearest_symbol=symbol, symbol_gap_m=f"{mark_gap:.1f}",
                           symbol_to_center_m=f"{mark_offset:.1f}", symbol_screen_m=f"{radius:.1f}",
                           compatible_with_symbol=mark_gap <= radius))
    return result


def wood_comparison(legacy):
    """Test a milepost interpretation against present US-95 signs, retaining travel directions."""
    signs = []
    for feature in json.loads((SOURCE / "idaho-us95.geojson").read_text())["features"]:
        info = feature["properties"]
        if info["RouteName"] != "US-95" or info["LocError"] != "NO ERROR":
            raise ValueError("Unexpected road or failed linear reference")
        signs.append((int(info["MilePostSigns"]), info["TravelDirection"], tuple(feature["geometry"]["coordinates"])))
    result = []
    for r in legacy:
        if r["source_class"] != "SW":
            continue
        suffix = int(r["source_label"][2:])
        ranked = sorted((distance(position(r), loc), sign, direction, loc) for sign, direction, loc in signs)
        best, number, direction, _ = ranked[0]
        comparable = [entry for entry in ranked if entry[1] == suffix]
        metres, _, side, loc = comparable[0]
        result.append(dict(id=r["id"], source_mm=r["source_mm"], longitude=r["longitude"], latitude=r["latitude"],
                           closest_sign=number, travel_direction=direction, nearest_m=f"{best:.1f}",
                           suffix=suffix, sign_matches=len(comparable), suffix_direction=side,
                           suffix_lon=f"{loc[0]:.7f}", suffix_lat=f"{loc[1]:.7f}",
                           suffix_m=f"{metres:.1f}", sign_minus_suffix=number-suffix))
    return result


def sensitivity(rows=None, columns=None):
    """Declare the field alternatives before seeing model outputs.

    The Missoula sentinel sets the bearing, matching the first edition.
    Alternate positions keep the same marked station associations. They test
    whether the projection offset matters at profile scale. All graphics
    share the reading convention, including the symbols that encode minima.
    """
    if rows is None:
        rows = read_csv(AUDIT / "localities.csv")
    if columns is None:
        columns = read_csv(AUDIT / "columns.csv")
    accepted = [r for r in rows if r["kind"]]

    def group(*sources):
        return [r["id"] for r in accepted if r["source_class"] in sources]

    additions = [r for r in columns if r["accepted_id"]]
    centres, projections = {}, {}
    for col in additions:
        if col["status"] == "paper_minimum":  # dry Randle reading, independent of the drawing
            continue
        key = col["accepted_id"]
        kind = "measurement" if col["status"] == "graphical" else "lower_limit"
        centres[key] = (kind, col["centre_cm"], "")
        if col["figure"] != "247":  # Fig. 247 has numbered ring locations
            projections[key] = ("position", col["projection_lon"], col["projection_lat"])
    stations = ["MSH-CAREY1", "MSH-USGS-359-A1", "MSH-USGS-247-2", "MSH-USGS-259-A3",
                "MSH-USGS-359-C7", "MSH-USGS-359-B6", "MSH-MORTON", "MSH-JD1",
                "MSH-SW328", "MSH-SW344", "MSH-TBUNKNOWN"]
    return 1, stations, {
        "without-PP1250": ([r["accepted_id"] for r in additions], {}),
        "without-component-minima": ([r["id"] for r in accepted if r["kind"] == "lower_limit"], {}),
        "graphical-centres": ([], centres),
        "profile-positions": ([], projections),
        "without-C7": (["MSH-USGS-359-C7"], {}),
        "without-Wood": (group("SW"), {}),
        "without-Missoula-loading-equivalents": (group("TB"), {}),
        "without-contested-JD-readings": (["MSH-JD1", "MSH-JD21"], {}),
        "without-western-towns": (["MSH-MORTON", "MSH-MOSSYROCK"], {}),
        "without-June-ASW-transect": (group("ASW"), {}),
    }


def scenario_inputs(rows, columns, reported, fitting):
    """Hash both forms of every variant using the same serializer as the survey fits."""
    from benchmarks.wrapped_angular.toya_caulle_sensitivity import scenario_table

    _, stations, variations = sensitivity(rows, columns)
    ledger = indexed(rows, "id")
    recorded = list(csv.DictReader(StringIO(reported.decode())))
    principal = indexed(recorded, "EvidenceID")
    if set(stations) - principal.keys():
        raise ValueError("Missing sensitivity station")
    result = []
    with TemporaryDirectory() as folder:
        path = Path(folder) / "reported.csv"
        for name, (omitted, changes) in {"principal": ([], {}), **variations}.items():
            if (set(omitted) & changes.keys()) or ((set(omitted) | changes.keys()) - principal.keys()):
                raise ValueError(f"Invalid station list for {name}")
            scenario = scenario_table(recorded, ledger, omitted, changes)
            source = csv_bytes(COLUMNS, scenario)
            path.write_bytes(source)
            effective = fitting_bytes(path)
            if name == "principal" and (source != reported or effective != fitting):
                raise ValueError("Sensitivity principal does not reproduce both inputs")
            if name == "without-PP1250" and (source != effective or sha256(source).hexdigest() != PREVIOUS_SHA256):
                raise ValueError("Omitting the USGS additions does not recover the previous edition")
            events = Counter(r["Kind"] for r in scenario)
            result.append(dict(scenario=name, observations=len(scenario),
                               measurements=events["measurement"], minima=events["lower_limit"],
                               intervals=events["interval"], omitted=len(omitted), changed=len(changes),
                               reported_sha256=sha256(source).hexdigest(), input_sha256=sha256(effective).hexdigest()))
    indexed(result, "input_sha256")
    return result


def build():
    verify_scans()
    vent, legacy, extra, rows, marks, models, residuals, spans = sections()
    files = publication_files(SLUG, vent, DEFINITION, legacy + extra, REPORTED, FITTING, source_dir=SOURCE)
    files = {AUDIT / p.name if p.parent == original.AUDIT else p: b for p, b in files.items()}
    receipt = json.loads(files[AUDIT / "provenance.json"])
    receipt.update(parent_station_file=original.FIELD, parent_station_sha256=original.FIELD_HASH,
                   report_sha256=SOURCE_PDF_SHA256, marks_by_figure=dict(Counter(r["map"] for r in marks.values())),
                   columns_by_status=dict(Counter(r["status"] for r in rows)))
    files[AUDIT / "provenance.json"] = json_bytes(receipt)
    files[AUDIT / "columns.csv"] = table(rows)
    files[AUDIT / "map-marks.csv"] = table(list(marks.values()))
    files[AUDIT / "control-residuals.csv"] = table(residuals)
    files[AUDIT / "profile-checks.csv"] = table(spans)
    files[AUDIT / "profile-ends.csv"] = table(end_checks(rows, marks, models))
    files[AUDIT / "site-overlaps.csv"] = table(site_overlaps(legacy, rows, marks, residuals))
    files[AUDIT / "waitt-comparison.csv"] = table(waitt_comparison(legacy, marks))
    files[AUDIT / "aliquot-comparison.csv"] = table(aliquot_comparison(legacy, marks, residuals))
    files[AUDIT / "wood-comparison.csv"] = table(wood_comparison(legacy))
    controls, fields, geometry = ritzville(SOURCE, legacy + extra)
    files[AUDIT / "ritzville-registration.csv"] = table(controls)
    files[AUDIT / "ritzville-external.csv"] = table(fields)
    files[AUDIT / "ritzville-registration.json"] = json_bytes(geometry)
    controls, geometry, locations, depths = observers.inventory(SOURCE, vent, legacy + extra, marks)
    files[AUDIT / "observer-registration.csv"] = table(controls)
    files[AUDIT / "observer-registration.json"] = json_bytes(geometry)
    files[AUDIT / "observer-locations.csv"] = table(locations)
    files[AUDIT / "observer-depths.csv"] = table(depths)
    probes = observers.scenarios(SOURCE, locations, vent, legacy + extra)
    files[AUDIT / "observer-scenarios.csv"] = table([row for row, _, _ in probes])
    observations, aliquots = chronology.tables(SOURCE, vent, legacy + extra)
    files[AUDIT / "durant-chronology.csv"] = table(observations)
    files[AUDIT / "time-aliquots.csv"] = table(aliquots)
    frames, offsets, ink = displacements(SOURCE, marks.values())
    files[AUDIT / "phase-registration.csv"] = table(frames)
    files[AUDIT / "phase-offsets.csv"] = table(offsets)
    files[AUDIT / "phase-ink.csv"] = table(ink)
    files[AUDIT / "scenario-inputs.csv"] = table(scenario_inputs(
        legacy + extra, rows, files[REPORTED], files[FITTING]))
    files[AUDIT / "coefficients.json"] = json_bytes({
        "basis": ["1", "x_px", "y_px", "x_px*y_px"],
        "units": "arcminutes", "axes": ["longitude", "latitude"],
        "panels": {str(k): v.tolist() for k, v in models.items()},
    })
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--figures", action="store_true", help="Also replay the numbered plates and reading cards")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    if args.figures:
        from benchmarks.helens_reinspection_figures import figures

        figures(SOURCE, AUDIT, args.verify)


if __name__ == "__main__":
    main()
