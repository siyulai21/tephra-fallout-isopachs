"""An external test from Gough et al., USGS PP 1250, Fig. 447 and Table 108.

Recover the six locations without any ash contour, station thickness, loading,
weather observation or model prediction in the registration. These measurements
of a rained-on agricultural surface remain separate from both fitted editions.
"""
import json

import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import least_squares

from benchmarks.european_airfall import read_csv

GEOD = Geod(ellps="WGS84")
# A local metric plane for the scan, not an assumption about the original map.
PLANE = Transformer.from_crs(4326, 32149, always_xy=True)
ORIGIN = PLANE.transform(-118, 47)


def locate(beta, x, y):
    dx, dy = np.reshape(beta, (2, 3)) @ [1, x-1303, y-822]
    return PLANE.transform(ORIGIN[0] + dx, ORIGIN[1] + dy, direction="INVERSE")


def xy(row):
    return int(row["x_px"]), int(row["y_px"])


def gap(a, b):
    return GEOD.inv(*a, *b)[2]


def errors(beta, controls):
    """A tick on just one axis constrains only that coordinate."""
    residuals = []
    for row in controls:
        lon, lat = locate(beta, *xy(row))
        if row["longitude"]:
            residuals.append((float(row["longitude"]) - lon) * 76000)
        if row["latitude"]:
            residuals.append((float(row["latitude"]) - lat) * 111000)
    return residuals


def solve(controls):
    fit = least_squares(errors, [0, 82, 0, 0, 0, -85], args=(controls,), jac="3-point", xtol=1e-13)
    if not fit.success or np.linalg.matrix_rank(fit.jac) != 6:
        raise ArithmeticError("Fig. 447 registration is underdetermined")
    return fit.x


def recover(source, survey):
    controls = read_csv(source / "ritzville-controls.csv")
    marks = read_csv(source / "ritzville-sites.csv")
    counties = json.loads((source / "washington-counties.geojson").read_text())["features"]
    nodes = {r["properties"]["NAME"]: r["geometry"]["coordinates"][0] for r in counties}
    train = [r for r in controls if r["role"] == "fit"]
    beta = solve(train)
    deleted = [solve(train[:i] + train[i+1:]) for i in range(len(train))]
    checks, fields = [], []
    for row in controls:
        lon, lat = point = locate(beta, *xy(row))
        target = [float(row["longitude"] or lon), float(row["latitude"] or lat)]
        if row["source"] != "graticule" and target not in nodes[row["source"]]:
            raise ValueError(f"County source does not support control {row['label']}")
        deleted_gap = ""
        if row in train:
            a, b = p = locate(deleted[train.index(row)], *xy(row))
            deleted_gap = f"{gap(p, (float(row['longitude'] or a), float(row['latitude'] or b))):.1f}"
        checks.append(dict(**row, predicted_lon=f"{lon:.7f}", predicted_lat=f"{lat:.7f}",
                           error_m=f"{gap(point, target):.1f}", left_out_error_m=deleted_gap))
    largest_error = max(float(c["error_m"]) for c in checks if c["role"] == "check")
    original = {r["id"]: (float(r["longitude"]), float(r["latitude"])) for r in survey if r["kind"]}
    for row in marks:
        mm = row["figure447_mm"]
        n = len(row["sites"].split())
        if row["table108_mm"].split() != [mm] * n:
            raise ValueError(f"Fig. 447 disagrees with Table 108 at {row['field']}")
        x, y = xy(row)
        lon, lat = point = locate(beta, x, y)
        radius = int(row["radius_px"])
        dot = max(gap(point, locate(beta, x+radius, y)), gap(point, locate(beta, x, y+radius)))
        motion = max(gap(point, locate(b, x, y)) for b in deleted)
        extent = dot + largest_error + (50 if n == 2 else 0)
        neighbours = sorted((gap(point, p), k) for k, p in original.items())
        fields.append(dict(field=row["field"], longitude=f"{lon:.7f}", latitude=f"{lat:.7f}",
                           observed_mm=mm, kind="upper_limit" if mm.startswith("<") else "measurement",
                           value_cm=f"{float(mm.lstrip('<'))/10:g}", dot_radius_m=f"{dot:.1f}",
                           max_omission_shift_m=f"{motion:.1f}", screen_m=f"{extent:.1f}",
                           nearest=neighbours[0][1], nearest_m=f"{neighbours[0][0]:.1f}",
                           inside_screen=" ".join(k for d, k in neighbours if d <= extent)))
    def map_point(row):
        return locate(beta, *xy(row))

    geometry = dict(projection="EPSG:32149", affine_pixel_origin=[1303, 822],
                    metric_origin_lonlat=[-118, 47], coefficients=np.round(beta.reshape(2, 3), 6).tolist(),
                    scale_endpoints=[[858, 2240], [1346, 2240]], scale_km=40,
                    measured_scale_km=round(gap(locate(beta, 858, 2240), locate(beta, 1346, 2240))/1000, 3),
                    endpoint_distance_km=round(gap(map_point(marks[0]), map_point(marks[-1]))/1000, 3),
                    stated_transect_km=75, role="External check only. No contribution to either fit.")
    return checks, fields, geometry
