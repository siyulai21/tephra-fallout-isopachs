"""Build an event-specific source envelope from independent WGS84 mapping."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from shapely.geometry import shape, Polygon
from shapely import transform

from ..core.projection import make_laea_transform
from ..models.wrapped_angular.fitting import evidence_fingerprint, source_mask
from ..models.wrapped_angular.source import coordinates


def moments(polygon):
    """Uniform-area centroid and covariance, subtracting holes, in projected km."""
    from shapely.geometry.polygon import orient
    if not isinstance(polygon, Polygon) or not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Provide one valid source envelope with positive area")
    polygon = orient(polygon, sign=1.)
    centroid = np.asarray(polygon.centroid.coords[0])
    cov = np.zeros((2, 2))
    for ring in (polygon.exterior, *polygon.interiors):
        xy = np.asarray(ring.coords)[:, :2] - centroid
        a, b = xy[:-1], xy[1:]
        cross = a[:, 0]*b[:, 1] - b[:, 0]*a[:, 1]
        cov += ((a.T*cross)@a + (b.T*cross)@b) / 12.
        cov += ((a.T*cross)@b + (b.T*cross)@a) / 24.
    cov /= polygon.area
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("Degenerate mapped source envelope")
    return centroid.tolist(), cov.tolist()


def prepare(path, meta, data):
    """Require the documented extent and phase for the target before looking at site thicknesses."""
    path = Path(path)
    feature = json.loads(path.read_text())
    if feature.get("type") != "Feature":
        raise ValueError("Supply a WGS84 GeoJSON Feature")
    p = feature["properties"]
    for k in ("event", "target_phase", "source", "basis"):
        if not isinstance(p.get(k), str) or not p[k].strip():
            raise ValueError(f"Source geometry requires a documented {k}")
    if tuple(p.get("vent_lonlat", ())) != tuple(meta["vent_lonlat"]):
        raise ValueError("Source geometry and observation vent differ")
    if p.get("input_sha256") and p["input_sha256"] != meta["input_sha256"]:
        if p.get("numeric_evidence_sha256") != evidence_fingerprint(data):
            raise ValueError("Source geometry names a different observation edition")
    basis = p["basis"]
    fwd = make_laea_transform(*meta["vent_lonlat"])[0]
    result = dict(event=p["event"], target_phase=p["target_phase"], source=p["source"],
                  basis=basis, vent_lonlat=list(meta["vent_lonlat"]), input_sha256=meta["input_sha256"],
                  source_sha256=sha256(path.read_bytes()).hexdigest())
    if "source_role" in p:
        if p["source_role"] != "outlet-locations" or basis != "event-envelope":
            raise ValueError("outlet-locations requires an event-envelope enclosing mapped outlets")
        result["source_role"] = p["source_role"]
    if basis == "unresolved":
        if feature.get("geometry") is not None:
            raise ValueError("An unresolved source must have null geometry")
        return {**result, "area_km2": None}
    geo = shape(feature["geometry"])
    if not geo.is_valid or geo.is_empty or any(not np.isfinite(v) for v in geo.bounds):
        raise ValueError("Invalid geographical source geometry")
    w, s, e, n = geo.bounds
    if w < -180 or e > 180 or s < -90 or n > 90:
        raise ValueError("Use WGS84 longitude and latitude in degrees")
    g = transform(geo, fwd.transform, interleaved=False)
    if not g.is_valid or not np.all(np.isfinite(g.bounds)):
        raise ValueError("The mapped source must lie inside the finite source-centred chart")
    if basis == "active-ring":
        if g.geom_type != "LineString" or not g.is_ring:
            raise ValueError("An active ring needs a mapped closed trace for the target phase")
        g = Polygon(g.coords)
    elif basis == "active-fissure":
        if g.geom_type != "LineString" or g.is_ring or not p.get("width_source"):
            raise ValueError("An open fissure needs its mapped trace and an independent width source")
        width = float(p["corridor_half_width_km"])
        if not np.isfinite(width) or width <= 0:
            raise ValueError("The documented corridor half-width must be finite and positive")
        result.update(corridor_half_width_km=width, width_source=p["width_source"])
        g = g.buffer(width)
    elif basis == "event-dimensions":
        if g.geom_type != "Point":
            raise ValueError("Supply a source centre for mapped dimensions")
        diam = np.asarray(p["diameters_km"], dtype=float)
        if diam.shape != (2,) or not np.isfinite(diam).all() or min(diam) <= 0:
            raise ValueError("Two positive mapped diameters are required")
        major, minor = sorted(diam, reverse=True)
        radius = np.sqrt(major*minor)/2.
        cov = np.eye(2)*(radius/2.)**2
        if p.get("major_azimuth_deg") is not None:
            az = np.deg2rad(float(p["major_azimuth_deg"]))
            if not np.isfinite(az):
                raise ValueError("Invalid source azimuth")
            axes = np.array([[np.sin(az), np.cos(az)], [np.cos(az), -np.sin(az)]])
            cov = axes @ np.diag((np.array([major, minor])/4.)**2) @ axes.T
        return {**result, "area_km2": float(np.pi*radius**2), "centroid_km": list(g.coords[0]),
                "covariance_km2": cov.tolist(), "diameters_km": diam.tolist(),
                "major_azimuth_deg": p.get("major_azimuth_deg")}
    elif basis != "event-envelope" or g.geom_type != "Polygon":
        raise ValueError("Use an event envelope, mapped active ring or fissure, dimensions, or unresolved")
    centre, cov = moments(g)
    return {**result, "centroid_km": centre, "covariance_km2": cov, "area_km2": float(g.area)}


def station_partition(data, source):
    n = len(data.xy)
    rho = np.full(n, np.nan)
    if source and source.get("area_km2") is not None:
        rho = np.linalg.norm(coordinates(data.xy, source), axis=1)
    inner = source_mask(data.xy, source)
    return rho, inner
