"""An external test from Gough et al., USGS PP 1250, Fig. 447 and Table 108.

Recover the six locations without any ash contour, station thickness, loading,
weather observation or model prediction in the registration. These measurements
of a rained-on agricultural surface remain separate from both fitted editions.
"""
import json

import numpy as np
from pyproj import Geod, Transformer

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


def derivative_stencil(step_m):
    """Least-squares odd cubic on symmetric displacements, in metres.

    Constant and even terms cancel in the paired differences. Regress the
    differences on d and d^3, scaled to condition the two columns. The
    coefficient on d is twice the derivative. This avoids amplifying a
    single last-bit change in one projected longitude or latitude.
    """
    if not (np.isfinite(step_m) and step_m > 0):
        raise ValueError("Invalid derivative spacing")
    d = step_m * np.arange(1., 13.)
    design = np.column_stack((d, d * (d / d[-1])**2))
    return d, np.linalg.pinv(design)[0] / 2


def solve(controls, step_m=16.0):
    """Fit the same six affine terms on a metre-scaled Gauss–Newton grid.

    A relative numerical derivative in a near-zero translation can ask
    PROJ to resolve micrometres. Instead differentiate the inverse projection
    on a symmetric metric stencil. Chain rule gives all six columns.
    """
    beta = np.array([0., 82., 0., 0., 0., -85.])
    rows = np.array([[1., x - 1303, y - 822] for r in controls
                     for x, y in [xy(r)] for axis in ("longitude", "latitude") if r[axis]])
    if not len(rows) or not step_m > 0:
        raise ValueError("Missing Fig. 447 controls or invalid stencil")
    steps, weights = derivative_stencil(step_m)
    for _ in range(8):
        jac = []
        for offset in (0, 3):
            shift = np.zeros_like(beta)
            derivative = np.zeros(len(rows))
            for delta, weight in zip(steps, weights, strict=True):
                shift[offset] = delta
                plus = np.asarray(errors(beta + shift, controls))
                minus = np.asarray(errors(beta - shift, controls))
                derivative += weight * (plus - minus)
            jac.append(rows * derivative[:, None])
        correction, _, rank, _ = np.linalg.lstsq(np.hstack(jac), errors(beta, controls), rcond=None)
        if rank != 6:
            raise ArithmeticError("Fig. 447 registration is underdetermined")
        beta -= correction
    if np.max(np.abs(rows @ correction.reshape(2, 3).T)) > 1.e-5:
        raise ArithmeticError("Unresolved Fig. 447 correction at control points")
    return beta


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
