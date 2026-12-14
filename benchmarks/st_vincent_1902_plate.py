"""Trace the 1903 St Vincent Plate 39 on its own marginal graduations only.

Coordinates on historical graticules are provisional. All distances in this
module treat labelled angles as if geodetic for local geometrical comparisons.
This first stage has no modern land data, location correction or fitting input.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from statistics import median

from pyproj import Geod

ROOT = Path(__file__).resolve().parents[1]
SLUG = "soufriere-st-vincent-1902"
SRC = ROOT / "data" / "sources" / SLUG / "plate39"
OUT = ROOT / "data" / "audits" / SLUG / "plate39"
PAGES = (220, 221, 222, 223)
GEOD = Geod(ellps="WGS84")
VERSIONS = ("primary", "aligned", "mercator", "alternate_a", "alternate_b",
            "intact", "broken_low", "broken_high")
DX, DY = 1869, 1614
OFFSETS = {220: (0, 0), 221: (DX, 0), 222: (0, DY), 223: (DX, DY)}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    with (SRC / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f, strict=True))
    check(data and all(None not in r and None not in r.values() for r in data), f"cells in {name}")
    return data


def csv_bytes(rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def as_json(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def distance(p, q):
    """Return east, north components and WGS84 geodesic length, metres."""
    az, _, d = GEOD.inv(*p, *q)
    return d * math.sin(math.radians(az)), d * math.cos(math.radians(az)), d


def pixel(row):
    x, y = float(row["x_px"]), float(row["y_px"])
    check(0 <= x < 2024 and 0 <= y < 2880, "point outside scan")
    return x, y


def line(points, inherit=None):
    """Ordinary least squares for second coordinate as a function of first."""
    points = list(points)
    xs, ys = zip(*points, strict=True)
    xm, ym = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
    if inherit is not None:
        check(len(points) == 1, "unexpected inheritance")
        a = inherit
    else:
        var = math.fsum((x - xm)**2 for x in xs)
        check(var > 0, "unidentified calibration")
        a = math.fsum((x - xm) * (y - ym) for x, y in points) / var
    return a, ym - a * xm


def merc(lat):
    return math.asinh(math.tan(math.radians(lat)))


def unmerc(z):
    return math.degrees(math.atan(math.sinh(z)))


class PageMapping:
    def tick_residual(self, row):
        lon, lat = self.ll(*pixel(row))
        is_lon = row["axis"] == "W"
        target = float(row.get("minute", row.get("value")))
        goal = (-61 - target / 60, lat) if is_lon else (lon, 13 + target / 60)
        delta = (lon - goal[0]) if is_lon else (lat - goal[1])
        return dict(page=self.page, version=self.version, axis=row["axis"],
                    minute=target, x_px=row["x_px"], y_px=row["y_px"], reading=row["reading"],
                    observed_minus_label_arcsec=f"{3600*delta:.4f}",
                    absolute_m=f"{distance((lon, lat), goal)[2]:.2f}")


@dataclass(frozen=True)
class Frame(PageMapping):
    # Inverse axes are affine in local angular coordinates. Longitude is
    # east-positive decimal degrees. Latitude is degrees or spherical Mercator.
    page: int
    version: str
    v: float
    h: float
    ax: float
    bx: float
    ay: float
    by: float

    def ll(self, x, y):
        lon = self.ax * (x - self.v*y) + self.bx
        north = self.ay * (y - self.h*x) + self.by
        return lon, unmerc(north) if self.version == "mercator" else north

    def xy(self, lon, lat):
        u = (lon - self.bx) / self.ax
        v = ((merc(lat) if self.version == "mercator" else lat) - self.by) / self.ay
        return ((u + self.v*v) / (1 - self.v*self.h), (v + self.h*u) / (1 - self.v*self.h))

    def summary(self):
        x, y = self.xy(-61.2, 13.3)
        x1, _ = self.xy(-61.2 + 1/60, 13.3)
        _, y1 = self.xy(-61.2, 13.3 + 1/60)
        return dict(page=self.page, version=self.version, dx_dy=f"{self.v:.8f}",
                    dy_dx=f"{self.h:.8f}", longitude_px_min=f"{x1-x:.4f}",
                    latitude_px_min=f"{y-y1:.4f}", latitude_slope_from=self.page-2
                    if self.page >= 222 else self.page)


def subset(rows, version):
    if version == "intact":
        return [r for r in rows if r["reading"] != "broken"]
    if version.startswith("alternate") and len(rows) >= 4:
        return rows[(0 if version == "alternate_a" else 1)::2]
    return rows


def calibrate(ticks=None, frame=None, version="primary"):
    check(version in VERSIONS, "unknown version")
    ticks = read("ticks") if ticks is None else ticks
    frame = read("frame") if frame is None else frame
    check({int(r["page"]) for r in ticks} == set(PAGES), "scan inventory")
    fits = {}
    for page in PAGES:
        slopes = {}
        axes = {}
        for axis in ("H", "V"):
            local = [r for r in frame if int(r["page"]) == page and r["frame"] == axis]
            points = []
            for r in local:
                if r["use"] == "fit":
                    check(float(r["half_span_px"]) <= 10, "corner contamination")
                    x, y = pixel(r)
                    points.append((x, y) if axis == "H" else (y, x))
                else:
                    check(r["use"] == "corner" and page == 222 and axis == "V", "exclusion")
            slopes[axis] = 0.0 if version == "aligned" else line(points)[0]
        for axis in ("W", "N"):
            local = [r for r in ticks if int(r["page"]) == page and r["axis"] == axis]
            labels = [int(r["minute"]) for r in local]
            if axis == "W":
                expected = list(range(17, 11, -1)) if page % 2 == 0 else list(range(12, 5, -1))
            else:
                expected = list(range(23, 14, -1)) if page < 222 else [15]
            check(labels == expected, "missing, repeated or reordered graduation")
            pts = []
            for r in subset(local, version):
                x, y = pixel(r)
                if r["reading"] == "broken" and version in ("broken_low", "broken_high"):
                    pos = float(r["other_" + version.split("_")[1] + "_px"])
                    x, y = (pos, y) if axis == "W" else (x, pos)
                t = float(r["minute"]) / 60
                if axis == "W":
                    pts.append((x - slopes["V"]*y, -61 - t))
                else:
                    lat = merc(13 + t) if version == "mercator" else 13 + t
                    pts.append((y - slopes["H"]*x, lat))
            slope = fits[page-2].ay if page >= 222 and axis == "N" else None
            axes[axis] = line(pts, slope)
        fits[page] = Frame(page, version, slopes["V"], slopes["H"], *axes["W"], *axes["N"])
    return fits


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


@dataclass(frozen=True)
class Joined(PageMapping):
    """One registration on the larger scan, blended between opposite margins."""
    page: int
    top: tuple
    bottom: tuple
    left: tuple
    right: tuple
    version: str = "joined"

    @staticmethod
    def blend(low, high, u, v):
        a, b, v0 = low
        c, d, v1 = high
        w = (v - v0) / (v1 - v0)
        return (1-w)*(a*u + b) + w*(c*u + d)

    def ll(self, x, y):
        dx, dy = OFFSETS[self.page]
        u, v = x + dx, y + dy
        return (self.blend(self.top, self.bottom, u, v),
                self.blend(self.left, self.right, v, u))


def joined(ticks):
    def edge(pages, axis):
        grouped = {}
        for r in ticks:
            page = int(r["page"])
            if page not in pages or r["axis"] != axis:
                continue
            dx, dy = OFFSETS[page]
            x, y = pixel(r)
            point = (x+dx, y+dy) if axis == "W" else (y+dy, x+dx)
            grouped.setdefault(int(r["minute"]), []).append(point)
        points, transverse = [], []
        overlap = 12 if axis == "W" else 15
        for minute, picks in grouped.items():
            check(len(picks) == 1 + (minute == overlap), "repeated graduation count")
            along, across = zip(*picks, strict=True)
            goal = -61-minute/60 if axis == "W" else 13+minute/60
            points.append((mean(along), goal))
            transverse.append(mean(across))
        return (*line(points), mean(transverse))

    top, bottom = edge((220, 221), "W"), edge((222, 223), "W")
    left, right = edge((220, 222), "N"), edge((221, 223), "N")
    return {p: Joined(p, top, bottom, left, right) for p in PAGES}


def plane(controls, axis, aligned):
    """Affine ordinary least squares with a separate set of controls per axis."""
    pts = [(float(r["x_px"]), float(r["y_px"]), float(r["minute"])) for r in controls
           if r["axis"] == axis and r["use"] == "fit"]
    xs, ys, minutes = zip(*pts, strict=True)
    zs = [(-61-k/60 if axis == "W" else merc(13+k/60)) for k in minutes]
    if aligned:
        if axis == "W":
            a, b = line(zip(xs, zs, strict=True))
            return a, 0.0, b
        a, b = line(zip(ys, zs, strict=True))
        return 0.0, a, b
    mx, my, mz = mean(xs), mean(ys), mean(zs)
    x, y, z = ([v-m for v in seq] for seq, m in ((xs, mx), (ys, my), (zs, mz)))

    def dot(s, t):
        return math.fsum(i*j for i, j in zip(s, t, strict=True))

    xx, xy, yy = dot(x, x), dot(x, y), dot(y, y)
    xz, yz = dot(x, z), dot(y, z)
    det = xx*yy - xy*xy
    check(det > 0, "rank deficient graticule")
    a, b = (yy*xz - xy*yz)/det, (xx*yz - xy*xz)/det
    return a, b, mz - a*mx - b*my


@dataclass(frozen=True)
class Admiralty:
    version: str
    lon: tuple
    north: tuple

    @classmethod
    def fit(cls, controls, aligned=False):
        out = cls("aligned" if aligned else "affine", plane(controls, "W", aligned),
                  plane(controls, "N", aligned))
        check(out.lon[0] > 0 and out.north[1] < 0, "degenerate or reversed chart axes")
        return out

    def ll(self, x, y):
        a, b, c = self.lon
        d, e, f = self.north
        return a*x + b*y + c, unmerc(d*x + e*y + f)

    def residuals(self, controls):
        for row in controls:
            x, y = float(row["x_px"]), float(row["y_px"])
            lon, lat = self.ll(x, y)
            k = float(row["minute"])
            goal = (-61-k/60, lat) if row["axis"] == "W" else (lon, 13+k/60)
            delta = lon - goal[0] if row["axis"] == "W" else lat - goal[1]
            yield dict(version=self.version, **row, residual_arcsec=f"{delta*3600:.4f}",
                       absolute_m=f"{distance((lon, lat), goal)[2]:.2f}")


def classify_control(r, fit, ticks):
    page = int(r["page"])
    if r.get("reading") == "water":
        return "check"
    if fit.version == "joined":
        return "fit_once"
    ordered = [q for q in ticks if q["axis"] == r["axis"] and int(q["page"]) == page]
    if r not in subset(ordered, fit.version):
        return "omitted"
    if r["reading"] == "broken" and fit.version.startswith("broken_"):
        return "compare_to_original"
    return "fit"


def scale_checks(fit):
    bar = [r for r in read("checks") if r["axis"] == "mile"]
    for a, b in [*zip(bar[:-1], bar[1:], strict=True), (bar[0], bar[-1])]:
        m = int(b["value"]) - int(a["value"])
        d = distance(fit.ll(*pixel(a)), fit.ll(*pixel(b)))[2]
        yield dict(version=fit.version, start=a["value"], end=b["value"],
                   metres=f"{d:.2f}", metres_per_mile=f"{d/m:.2f}",
                   percent_difference=f"{100*(d/m/1609.344 - 1):.3f}")


def repeated(fits):
    seen = set()
    for row in read("seams"):
        p, q = int(row["page"]), int(row["other"])
        x, y = pixel(row)
        key = (p, x, y, q)
        check(key not in seen, "duplicated seam sample")
        seen.add(key)
        if row["read"] == "blank":
            check(key == (221, 1298.0, 2792.0, 223), "unregistered omission")
            continue
        u, v = float(row["other_x_px"]), float(row["other_y_px"])
        dx, dy = OFFSETS[p]
        ex, ey = OFFSETS[q]
        check(x+dx == u+ex and y+dy == v+ey and float(row["best"]) > float(row["runner_up"]),
              "seam mismatch")
        e, n, d = distance(fits[p].ll(x, y), fits[q].ll(u, v))
        yield dict(version=fits[p].version, **row, other_minus_first_e_m=f"{e:.2f}",
                   other_minus_first_n_m=f"{n:.2f}", separation_m=f"{d:.2f}")
    check(len(seen) == 28, "seam design")


def geometry(variant="primary"):
    return joined(read("ticks")) if variant == "joined" else calibrate(version=variant)


def ll_bounds(fit, box):
    """Envelope and maximum centre-to-corner distance of a printed mark."""
    x, y, left, right, top, bottom = box
    check(left <= x <= right and top <= y <= bottom, "mark outside own box")
    p = fit.ll(x, y)
    corners = [fit.ll(u, v) for u in (left, right) for v in (top, bottom)]
    xs, ys = zip(*corners, strict=True)
    return p, (min(xs), max(xs), min(ys), max(ys)), max(distance(p, q)[2] for q in corners)


def mark_box(row):
    return tuple(float(row[s]) for s in ("x_px", "y_px", "left", "right", "top", "bottom"))


def overlaps(page, box):
    x, y, left, right, top, bottom = box
    dx, dy = OFFSETS[page]
    for other in PAGES:
        if other == page:
            continue
        ex, ey = OFFSETS[other]
        xi, yi = dx-ex, dy-ey
        xmax = 2012 if other % 2 == 0 else 2023
        ymin = 1121 if other >= 222 else 0
        if left+xi > xmax or right+xi < 0 or top+yi > 2879 or bottom+yi < ymin:
            continue
        # For a partially shared symbol project the complete box even if its
        # centre or a corner falls just outside the smaller crop.
        yield other, (x+xi, y+yi, left+xi, right+xi, top+yi, bottom+yi)


def crossings(fits):
    """Return the 15″ intersections in the original, primary pixel grid."""
    expected = {(s, k) for s in ("W", "E") for k in range(60, 85)}
    expected |= {("N", k) for k in range(28, 61)}
    for r in read("coast"):
        side, k = r["side"], int(r["quarter_min"])
        page = int(r["page"])
        check((side, k) in expected, "unexpected or duplicate transect")
        expected.remove((side, k))
        if not r["crossing_px"]:
            check(side == "N" and r["stroke"] == "absent" and r["note"], "empty transect")
            continue
        c, s = float(r["crossing_px"]), float(r["half_span_px"])
        f = fits[page]
        check(f.version == "primary" and s > 0, "primary pixels required")
        if side == "N":
            def point(t):
                return ((-61-k/240)-f.bx)/f.ax + f.v*t, t
            check(f.ll(*point(c))[1] >= 13+21/60, "outside the north section")
        else:
            def point(t):
                return t, ((13+k/240)-f.by)/f.ay + f.h*t
        x, y = point(c)
        x1, y1 = point(c-s)
        x2, y2 = point(c+s)
        box = (x, y, min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2))
        yield f"{side}{k}", page, box
    check(not expected, "missing planned transects")


def locations():
    marks = read("marks")
    controls = read("candidates")
    keys = {r["id"] for r in marks}
    check(len(keys) == len(marks) == 56, "landmark count")
    with (SRC.parent / "readings.csv").open(encoding="utf-8", newline="") as stream:
        candidates = {r["id"] for r in csv.DictReader(stream) if r["role"] == "candidate"}
    offshore = {"B01", "B07", "B15", "B16"}  # separate Barbados reports
    check(len(candidates) == len(controls) + len(offshore) and
          {r["reading"] for r in controls}.union(offshore) == candidates,
          "candidate scope drift")
    for r in controls:
        check(set(r["comparison"].split()) <= keys and r["state"] in
              ("absent", "out", "context", "group") and r["reason"], "candidate crosswalk")
    return {r["id"]: (int(r["page"]), mark_box(r)) for r in marks}


def angular_row(fit, page, key, box, ref, scope):
    p, (west, east, south, north), radius = ll_bounds(fit, box)
    e, n, d = distance(ref, p)
    if d < 0.0001:
        e = n = d = 0.0
    return dict(version=fit.version, id=key, page=page, scope=scope,
                x_px=f"{box[0]:.3f}", y_px=f"{box[1]:.3f}", lon=f"{p[0]:.8f}",
                lat=f"{p[1]:.8f}", west=f"{west:.8f}", east=f"{east:.8f}",
                south=f"{south:.8f}", north=f"{north:.8f}", far_corner_m=f"{radius:.2f}",
                from_primary_e_m=f"{e:.2f}", from_primary_n_m=f"{n:.2f}",
                from_primary_m=f"{d:.2f}")


def angular_positions(primary, fits, marks):
    for key, (page, box) in marks.items():
        ref = primary[page].ll(box[0], box[1])
        yield angular_row(fits[page], page, key, box, ref, "base_page")
        for other, moved in overlaps(page, box):
            yield angular_row(fits[other], other, key, moved, ref, "same_pixels")


# Comparisons fixed by names and reported roles, including possible mistaken
# substitutions. These do not test whether an eruption actually hit a symbol.
PAIRS = (
    ("C01", "C03"), ("W01", "W03"), ("W02", "W03"), ("W03", "W04"),
    ("W04", "W05"), ("W05", "W06"), ("W05", "W07"), ("W06", "W07"),
    ("W07", "W08"), ("W08", "W09"), ("W07", "W10"), ("W09", "W10"),
    ("W10", "W11"), ("W11", "W12"), ("W11", "W15"), ("W12", "W15"),
    ("W13", "W17"), ("W15", "W16"), ("W18", "W19"), ("W19", "W20"),
    ("W20", "W21"), ("W20", "W22"), ("W22", "W23"), ("W22", "W24"),
    ("E04", "E05"), ("E06", "E07"), ("E07", "E08"), ("E07", "E10"),
    ("E08", "E09"), ("E08", "E10"), ("E10", "E11"), ("E10", "E12"),
    ("E12", "E13"), ("E12", "E14"), ("E14", "E15"), ("E14", "E16"),
    ("E16", "E17"), ("E16", "E18"), ("E18", "E19"), ("E18", "E26"),
    ("E19", "E20"), ("E20", "E21"), ("E20", "E22"), ("E22", "E23"),
    ("E22", "E24"), ("E22", "E25"), ("E23", "E24"), ("E24", "E25"),
    ("E25", "E26"), ("E25", "E27"), ("E27", "E28"), ("E28", "E29"),
)


def separations(fits, marks):
    for i, j in PAIRS:
        pi, bi = marks[i]
        pj, bj = marks[j]
        p, _, ri = ll_bounds(fits[pi], bi)
        q, _, rj = ll_bounds(fits[pj], bj)
        e, n, d = distance(p, q)
        yield dict(version=fits[pi].version, first=i, second=j, east_m=f"{e:.2f}",
                   north_m=f"{n:.2f}", distance_m=f"{d:.2f}",
                   distance_minus_corner_radii_m=f"{d-ri-rj:.2f}")


def common_marks(fits, chart, marks):
    for obj in read("admiralty_objects"):
        state = obj["state"]
        if state == "absent":
            check(not obj["x_px"] and not obj["y_px"], "absent chart mark")
            continue
        key = obj["id"]
        page, box = marks[key]
        a, _, r = ll_bounds(fits[page], box)
        b, _, s = ll_bounds(chart, mark_box(obj))
        e, n, d = distance(a, b)
        yield dict(plate=fits[page].version, chart=chart.version, id=key,
                   side=key[0] if key != "E01" else "N", state=state,
                   chart_lon=f"{b[0]:.8f}", chart_lat=f"{b[1]:.8f}",
                   chart_corner_m=f"{s:.2f}", plate_corner_m=f"{r:.2f}",
                   east_m=e, north_m=n, separation_m=d)


def historical_screen(matches):
    """Predetermined screening criteria apply only to the all-main subset."""
    main = [m for m in matches if m["state"] == "main"]
    check(len(main) == 9, "unexpected match count")
    for group, subset_rows in (
        ("main", main),
        ("no_W", [m for m in main if m["side"] != "W"]),
        ("no_E", [m for m in main if m["side"] != "E"]),
        ("coasts", [m for m in main if m["side"] != "C"]),
        ("no_W13", [m for m in main if m["id"] != "W13"]),
        ("plus_uncertain", main + [m for m in matches if m["state"] == "uncertain"]),
    ):
        east, north, sep = [median(m[k] for m in subset_rows) for k in
                            ("east_m", "north_m", "separation_m")]
        spans = {"W", "E"} <= {m["side"] for m in subset_rows}
        agrees = len(subset_rows) >= 6 and spans and sep < 150 and max(abs(east), abs(north)) <= 200
        yield dict(plate=main[0]["plate"], chart=main[0]["chart"], subset=group,
                   n=len(subset_rows), spans_both=spans, median_east_m=f"{east:.2f}",
                   median_north_m=f"{north:.2f}", median_distance_m=f"{sep:.2f}",
                   maximum_m=f"{max(m['separation_m'] for m in subset_rows):.2f}",
                   meets_screen=agrees if group == "main" else "")


def waterloo():
    v = {r["measure"]: float(r["value"]) for r in read("waterloo")}
    # Modern equivalent of the stated chain for scale diagnostics.
    chain = 66 * 0.3048
    mx = v["scale"] * chain * v["width"] / 2.54 / (v["x_right"]-v["x_left"])
    my = v["scale"] * chain * v["height"] / 2.54 / (v["y_bottom"]-v["y_top"])
    tri = 0.5*(v["triangle_right"]-v["triangle_left"])*(v["triangle_bottom"]-v["triangle_top"])
    from_plot = math.sqrt(v["triangle_area"] * chain**2 * 10 / tri)
    dx = (v["a_left"]+v["a_right"]-v["b_left"]-v["b_right"]) / 2
    dy = (v["a_top"]+v["a_bottom"]-v["b_top"]-v["b_bottom"]) / 2
    farx = max(abs(v["a_right"]-v["b_left"]), abs(v["b_right"]-v["a_left"]))
    fary = v["b_bottom"]-v["a_top"]
    check(min(v["a_right"], v["b_right"]) >= max(v["a_left"], v["b_left"]) and
          v["b_top"] > v["a_bottom"], "building envelope order")
    for method, xscale, yscale in (("LOC_frame", mx, my), ("plot_1", from_plot, from_plot)):
        yield dict(method=method, hor_m_px=f"{xscale:.4f}", ver_m_px=f"{yscale:.4f}",
                   centre_m=f"{math.hypot(dx*xscale, dy*yscale):.2f}",
                   closest_boxes_m=f"{(v['b_top']-v['a_bottom'])*yscale:.2f}",
                   farthest_boxes_m=f"{math.hypot(farx*xscale, fary*yscale):.2f}",
                   implied_plot1_acres=f"{tri*xscale*yscale/(chain**2*10):.3f}")


def wallibu(fits, marks):
    """Exploratory distance on the chart alone, using the old foreshore trace."""
    page, box = marks["W09"]
    f = fits[page]
    p = f.ll(*box[:2])
    trace = [distance(p, f.ll(*pixel(r)))[:2] for r in read("wallibu")]
    near = []
    for i, ((x, y), (u, v)) in enumerate(zip(trace[:-1], trace[1:], strict=True)):
        dx, dy = u-x, v-y
        t = max(0.0, min(1.0, -(dx*x+dy*y)/(dx**2+dy**2)))
        near.append((math.hypot(x+t*dx, y+t*dy), i, t))
    d, i, t = min(near)
    return dict(version=f.version, distance_m=f"{d:.2f}", yards=f"{d/0.9144:.2f}",
                segment_index_0=i, segment_weight=f"{t:.4f}")


def footprints(fits, marks):
    for key in ("C01", "C02", "C03", "W20", "E25"):
        page, box = marks[key]
        f = fits[page]
        x, y, l, r, u, d = box
        w = distance(f.ll(l, y), f.ll(r, y))[2]
        h = distance(f.ll(x, u), f.ll(x, d))[2]
        yield dict(id=key, version=f.version, width_m=f"{w:.2f}", height_m=f"{h:.2f}",
                   width_miles=f"{w/1609.344:.3f}", height_miles=f"{h/1609.344:.3f}")


def inventory():
    upstream = read("upstream")
    check(len(upstream) == len({r["name"] for r in upstream}) == 12, "originals count")
    check(all(Path(r["name"]).name == r["name"] and r["url"].startswith("https://")
              for r in upstream), "bad source")
    return upstream


def verify_sources(folder):
    for row in inventory():
        path = folder / row["name"]
        check(path.stat().st_size == int(row["bytes"]) and
              sha256(path.read_bytes()).hexdigest() == row["sha256"], f"source differs {path.name}")


def verify_frames(images):
    import numpy as np

    windows = {(220, "V"): (230, 276), (221, "V"): (1754, 1796),
               (222, "V"): (232, 269), (223, "V"): (1758, 1794),
               (220, "H"): (318, 355), (221, "H"): (318, 355),
               (222, "H"): (1434, 1467), (223, "H"): (1438, 1468)}
    for row in read("frame"):
        page, orientation = int(row["page"]), row["frame"]
        x, y = pixel(row)
        lo, hi = windows[page, orientation]
        arr = images[page]
        if orientation == "H":
            x, y, arr = y, x, arr.T
        n = int(y)
        dark = np.flatnonzero(np.median(arr[n-6:n+7, lo:hi], axis=0) < 153)
        check(len(dark) and x == (dark[0]+dark[-1])/2 + lo and
              float(row["half_span_px"]) == (dark[-1]-dark[0])/2, "frame profile differs")


def verify_seams(images):
    import numpy as np

    def window(p, x, y):
        a = images[p][y-32:y+33, x-32:x+33]
        check(a.shape == (65, 65), "seam shape")
        return a.astype(float).ravel()

    for row in read("seams"):
        p, q = int(row["page"]), int(row["other"])
        x, y = map(int, pixel(row))
        ref = window(p, x, y)
        if ref.std() < 6:
            check(row["read"] == "blank", "missed blank patch")
            continue
        dx, dy = (1869, 0) if q-p == 1 else (0, 1615)
        options = []
        for u in range(x-dx-4, x-dx+5):
            for v in range(y-dy-4, y-dy+5):
                item = window(q, u, v)
                if item.std() >= 6:
                    options.append((float(np.corrcoef(ref, item)[0, 1]), u, v))
        options.sort(reverse=True)
        score, u, v = options[0]
        check((u, v) == (int(row["other_x_px"]), int(row["other_y_px"])) and
              round(score, 5) == float(row["best"]) and
              round(options[1][0], 5) == float(row["runner_up"]), "seam score differs")


def verify_images(folder):
    import numpy as np
    from PIL import Image

    images = {}
    for r in read("renderer"):
        page = int(r["page"])
        path = folder / f"p{page}.png"
        check(sha256(path.read_bytes()).hexdigest() == r["sha256"], f"render differs {page}")
        with Image.open(path) as im:
            check(im.size == (2024, 2880) and im.mode == "L", "unexpected rendering")
            images[page] = np.array(im)
    verify_frames(images)
    verify_seams(images)


def assess():
    ticks, frame = read("ticks"), read("frame")
    projections = {v: calibrate(ticks, frame, v) for v in VERSIONS}
    projections["joined"] = joined(ticks)
    primary = projections["primary"]
    marks = locations()
    coast = {i: (p, box) for i, p, box in crossings(primary)}
    check(len(coast) == 69, "coast count")
    controls = read("admiralty_graticule")
    charts = [Admiralty.fit(controls, b) for b in (False, True)]
    tables = {
        "frames": [f.summary() for v in VERSIONS for f in projections[v].values()],
        "admiralty_controls": [r for c in charts for r in c.residuals(controls)],
        "waterloo": list(waterloo()),
    }
    for key in ("residuals", "scale", "seams", "coast", "landmarks", "pairs", "wallibu", "spans",
                "chart_comparison", "chart_screen"):
        tables[key] = []
    checks = [r for r in read("checks") if r["axis"] != "mile"]
    for fits in projections.values():
        for r in ticks + checks:
            f = fits[int(r["page"])]
            tables["residuals"].append(dict(use=classify_control(r, f, ticks), **f.tick_residual(r)))
        tables["scale"].extend(scale_checks(fits[220]))
        tables["seams"].extend(repeated(fits))
        tables["coast"].extend(angular_positions(primary, fits, coast))
        tables["landmarks"].extend(angular_positions(primary, fits, marks))
        tables["pairs"].extend(separations(fits, marks))
        tables["wallibu"].append(wallibu(fits, marks))
        tables["spans"].extend(footprints(fits, marks))
        for chart in charts:
            common = list(common_marks(fits, chart, marks))
            tables["chart_screen"].extend(historical_screen(common))
            for record in common:
                for k in ("east_m", "north_m", "separation_m"):
                    record[k] = f"{record[k]:.2f}"
                tables["chart_comparison"].append(record)
    results = {f"{name}.csv": csv_bytes(rows) for name, rows in tables.items()}
    coefs = dict(joined={s: [float(f"{v:.13g}") for v in getattr(projections["joined"][220], s)]
                         for s in ("left", "right", "top", "bottom")},
                 admiralty={c.version: {s: [float(f"{v:.13g}") for v in getattr(c, s)]
                                        for s in ("lon", "north")} for c in charts})
    results["coefficients.json"] = as_json(coefs)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write generated historical tables")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--originals", type=Path, help="verify downloaded files in this directory")
    parser.add_argument("--images", type=Path, help="verify historical page renders, frames and joins")
    args = parser.parse_args()
    inventory()
    if args.originals:
        verify_sources(args.originals)
    if args.images:
        verify_images(args.images)
    results = assess()
    if args.write:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, data in results.items():
        path = args.output / name
        if args.write:
            path.write_bytes(data)
        else:
            check(path.read_bytes() == data, f"changed {path.name}")
    print(f"{'wrote' if args.write else 'verified'} {len(results)} tables and coefficient files")


if __name__ == "__main__":
    main()
