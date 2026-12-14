"""Graphical reproduction of Nicholson's 2003 published isopach calculation.

These are diagnostics on authored contours. There is no path from them into
the thickness register, contour construction, likelihood or prior.
"""
from math import exp, isclose, log, sqrt

import numpy as np

from benchmarks.aniakchak_1931_geodesy import AUDIT, SOURCE, table
from benchmarks.european_airfall import read_csv


def midpoint(r):
    return ((float(r["left"])+float(r["right"]))/2., (float(r["top"])+float(r["bottom"]))/2.)


def transform(frame):
    """Affine map of the four chart corners into x and log T coordinates."""
    coords = np.asarray([[*midpoint(r), 1.] for r in frame])
    values = np.asarray([[float(r["sqrt_area_km"]), log(float(r["cm"]))] for r in frame])
    coef = np.linalg.lstsq(coords, values, rcond=None)[0]
    if np.max(abs(coords @ coef - values)) > .03:
        raise ValueError("Recheck Figure 14 frame")
    return coef


def fitted_line(xy):
    points = np.asarray(xy)
    x, y = points.T
    slopes = np.linalg.lstsq(np.column_stack([np.ones(len(x)), -x]), y, rcond=None)[0]
    return tuple(float(a) for a in slopes)


def integrated(near, far, last):
    """Integrate 2x T(x) dx, with x in km, T in cm, returning km³."""
    a, k = near
    b, j = far
    split = (a-b)/(k-j)
    if not (0. < split < last and min(k, j) > 0. and isclose(a-k*split, b-j*split)):
        raise ValueError("Invalid piecewise exponential calculation")

    def tail(pair, x):
        c, s = pair
        return 2e-5 * exp(c-s*x)*(1+s*x)/s**2

    v1 = tail(near, 0.)-tail(near, split)
    v2 = tail(far, split)
    extra = tail(far, last)
    return dict(near_T0_cm=f"{exp(a):.3f}", near_k_per_km=f"{k:.6f}",
                far_T0_cm=f"{exp(b):.3f}", far_k_per_km=f"{j:.6f}",
                sqrt_area_break_km=f"{split:.5f}", last_sqrt_area_km=f"{last:.5f}",
                near_bulk_km3=f"{v1:.7f}", far_bulk_km3=f"{v2:.7f}",
                total_bulk_km3=f"{v1+v2:.7f}", beyond_last_km3=f"{extra:.7f}",
                fraction_beyond_last=f"{extra/(v1+v2):.4f}")


def line_trace(unit, coef, edge):
    lines = {}
    for kind in ("near", "far"):
        coords = []
        for r in read_csv(SOURCE / "fig14-lines.csv"):
            if (r["unit"], r["line"]) != (unit, kind):
                continue
            a, b = int(r["first_dark_index"]), int(r["last_dark_index"])
            index = {"upper": a, "center": (a+b)/2., "lower": b}[edge]
            coords.append([int(r["x_index"])+.5, index+.5, 1.] @ coef)
        lines[kind] = fitted_line(coords)
    return lines["near"], lines["far"]


def published():
    areas, volumes = [], []
    frames = read_csv(SOURCE / "fig14-marks.csv")
    polygons = read_csv(SOURCE / "checks/mp164-contours.csv")
    for unit, expected in (("T1", (150, 100, 50, 10)), ("T2", (300, 150, 50, 10))):
        chart = [r for r in frames if r["unit"] == unit]
        squares = [r for r in chart if r["mark"] == "square"]
        if tuple(int(s["cm"]) for s in squares) != expected:
            raise ValueError("Recheck Fig. 14")
        frame = [s for s in chart if s["mark"] == "corner"]
        coef = transform(frame)
        centers, other = [], []
        for s in squares:
            x, y = midpoint(s)
            u, z = [x, y, 1.] @ coef
            t = float(s["cm"])
            if not isclose(exp(z), t, rel_tol=.04):
                raise ValueError("Check Fig. 14 square")
            bounds = [float(([float(s[a]), y, 1.] @ coef)[0]) for a in ("left", "right")]
            poly, = [r for r in polygons if r["sub_unit"] == unit and r["isopach_cm"] == s["cm"]]
            area = float(poly["straight_closure_km2"])
            centers.append((u, log(t)))
            other.append((sqrt(area), log(t)))
            areas.append(dict(unit=unit, label_cm=s["cm"], inferred_y_cm=f"{exp(z):.4f}",
                              sqrt_area_km=f"{u:.4f}", area_km2=f"{u*u:.3f}",
                              symbol_left_km2=f"{bounds[0]**2:.3f}", symbol_right_km2=f"{bounds[1]**2:.3f}",
                              mp164_fid=poly["fid"], mp164_gap_m=poly["gaps_m"],
                              mp164_straight_closure_km2=f"{area:.3f}", closure_ratio=f"{area/u**2:.3f}"))
        for edge in ("center", "upper", "lower"):
            details = integrated(*line_trace(unit, coef, edge), centers[-1][0])
            volumes.append(dict(unit=unit, method=f"published-stroke-{edge}", **details))
        for name, pts in (("square", centers), ("mp164-closure", other)):
            for n in (2, 3):
                details = integrated(fitted_line(pts[:n]), fitted_line(pts[2:]), pts[-1][0])
                volumes.append(dict(unit=unit, method=f"{name}-{n}-2", **details))
    return {AUDIT/"published-areas.csv": table(areas),
            AUDIT/"published-volume.csv": table(volumes)}
