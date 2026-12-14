"""Shared-process increments and conditional regression for a fixed surveyed site."""

import numpy as np
from pyproj import Geod

from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry

from . import calibration_borshchevo_geometry as geo
from .calibration_receipts import require

RADII = (0, 10, 100, 1000)
GEO_TOL = 1.e-8


def positions(vent, point):
    g = Geod(ellps="WGS84")
    sites = [dict(radius_m=0, azimuth_deg=None, lon=point[0], lat=point[1], checked_m=0., az_error_deg=0.)]
    for radius in RADII[1:]:
        for angle in range(0, 360, 45):
            lon, lat, _ = g.fwd(*point, angle, radius)
            azimuth, _, length = g.inv(*point, lon, lat)
            error = abs((azimuth-angle+180.) % 360.-180.)
            require(abs(length-radius) <= 1.e-5 and error <= 1.e-5, "Geodesic check failed")
            sites.append(dict(radius_m=radius, azimuth_deg=angle, lon=lon, lat=lat,
                              checked_m=length, az_error_deg=error))
    coords = np.array([[r["lon"], r["lat"]] for r in sites])
    xy = np.column_stack(make_laea_transform(*vent)[0].transform(*coords.T))
    axis = EarthDomain.wgs84(vent[1]).axis_scale
    disk = xy*[1./axis, axis]
    disagreement = np.linalg.norm(geo.direct(vent, coords)-disk, axis=1)
    shifts = np.linalg.norm(disk-disk[0], axis=1)
    require(len(sites) == 25 and np.max(disagreement) <= GEO_TOL and np.linalg.norm(disk[0]) < 2300.,
            "Position or origin mismatch")
    for i, row in enumerate(sites):
        require(shifts[i] <= geo.DISTANCE*row["radius_m"]/1000., "Shift exceeds chart disk")
        row.update(site=i, chart_km=float(shifts[i]), projection_error_km=float(disagreement[i]),
                   x_km=float(xy[i, 0]), y_km=float(xy[i, 1]))
    return xy, sites


def correlation_limit(distances, separation, length):
    current = geo.matern(distances, length)
    near = geo.matern(np.maximum(0., distances-separation), length)
    far = geo.matern(distances+separation, length)
    return np.maximum(near-current, current-far)


def joint(posterior, xy):
    """Direct block conditioning, retaining first column and diagonal of the conditional covariance."""
    n, m = len(posterior.data.xy), len(posterior.parts)
    points = np.vstack([posterior.data.xy, xy])
    physical = points*[1./posterior.axis, posterior.axis]
    origin = physical[n]
    radius = float(np.linalg.norm(origin))
    g, checked = geo.summaries(posterior, origin)
    lifted = geo.chord(physical[:n])
    distances = np.linalg.norm(lifted-geo.chord(origin[None, :])[0], axis=1)
    prior = geo.separation(radius)
    model = posterior.distribution(xy, True, 0.)
    np.testing.assert_array_equal(model.weights, posterior.weights)
    result = {name: np.empty((m, len(xy))) for name in ("direct_mean", "diagonal", "center")}
    result.update(g)
    result["xy"] = xy
    result["basis_residual"] = np.empty(m)
    result["distance_alpha"] = np.zeros((m, len(RADII)))
    result["distance_lambda"] = np.zeros_like(result["distance_alpha"])
    symmetry = 0.
    for gid, (ix, shape, _, alpha, _, _) in posterior.geometry.items():
        group = posterior.groups[gid]
        basis = geometry.basis(points, posterior.axis, group.scale, group.amplitude,
                               group.power, posterior.covariance, posterior.continuation)
        drift = geometry.transported_mean(points, posterior.axis, group.scale,
                                          posterior.continuation)[shape]
        y = np.array([posterior.parts[i][2] for i in ix])
        gram = basis @ basis.T
        if group.fraction:
            gram += group.fraction*group.noise**2*geometry.local_kernel(physical, physical, group.length)
        covariance = gram[:n, :n] + np.diag(group.independent**2+posterior.data.log_sd**2+1.e-9)
        cross = gram[:n, n:]
        weights = np.linalg.solve(covariance, cross)
        conditional = gram[n:, n:] - cross.T @ weights
        symmetry = max(symmetry, float(np.max(np.abs(conditional-conditional.T))))
        result["direct_mean"][ix] = drift[:, n:] + (y-drift[:, :n]) @ weights
        result["diagonal"][ix] = np.diag(conditional)
        result["center"][ix] = conditional[:, 0]
        reference = weights[:, 0]
        result["basis_residual"][ix] = np.linalg.norm(basis[n]-basis[:n].T @ reference)
        for j, size in enumerate(RADII[1:], 1):
            delta = correlation_limit(distances, prior*(size/1000.), group.length)
            result["distance_alpha"][ix, j] = np.abs(alpha) @ delta
            result["distance_lambda"][ix, j] = np.abs(reference) @ delta
    result["mean_errors"] = np.max(np.abs(model.means-result["direct_mean"]), axis=0)
    enlarged = result["diagonal"]+((1.-g["fraction"])*g["noise"]**2)[:, None]
    result["variance_errors"] = np.max(np.abs(model.variances-enlarged), axis=0)
    check_solver(result, symmetry)
    return result, dict(radius=radius, training=n, symmetry=symmetry, spectrum=checked)


def check_solver(vectors, symmetry):
    require(np.isfinite(symmetry) and symmetry <= GEO_TOL
            and all(np.isfinite(x).all() for x in vectors.values()), "Invalid joint covariance")
    require(max(float(np.max(vectors[k])) for k in ("mean_errors", "variance_errors")) <= GEO_TOL,
            "Disagreement with marginal solver")
    require(np.all(vectors["diagonal"] > 0.), "Nonpositive process variance")
    require(all(np.all(vectors[k] >= 0.) for k in
                ("distance_alpha", "distance_lambda", "basis_residual", "mean_errors", "variance_errors")),
            "Invalid increment summary")


def limits(vectors, radius, sd, size):
    require(size in RADII and np.all(sd > 0.), "Unsupported radius or variance")
    j = RADII.index(size)
    a = size/1000.
    f = vectors["fraction"]*vectors["noise"]**2
    step = a*geo.basis_change(radius)
    drift = a*geo.transport_change(radius, vectors["scale"], vectors["shape"])
    mean = drift+vectors["beta_norm"]*step + f*vectors["distance_alpha"][:, j]
    # For tiny arguments compute 1 - (1+h) exp(-h) without subtracting two numbers near one.
    h = np.sqrt(3.)*a*geo.separation(radius)/vectors["length"]
    decorrelation = -np.expm1(np.log1p(h)-h)
    d2 = step**2 + 2.*f*decorrelation
    e = (step*vectors["basis_residual"] + f*vectors["distance_lambda"][:, j])/sd
    delta = np.sqrt(d2)
    L = np.minimum(delta, e+f*decorrelation/sd)
    H = np.minimum(delta, e)
    result = dict(D=mean, d2=d2, L=L, H=H)
    require(all(np.isfinite(v).all() and np.all(v >= 0.) for v in result.values())
            and np.all(H <= L) and np.all(L <= delta), "Invalid directional bounds")
    require(np.all(sd > delta), "Conditional standard deviation guard failed")
    return result


def compile_bounds(vectors, law, meta):
    """Check every continuous limit and agreement with the previously tested full disk."""
    radius = meta["radius"]
    check_solver(vectors, meta["symmetry"])
    require(np.max(np.abs(law.mean-vectors["direct_mean"][:, 0])) <= GEO_TOL
            and np.max(np.abs(law.common_variance-vectors["diagonal"][:, 0])) <= GEO_TOL,
            "Changed shared field at nominal position")
    bounds = {r: limits(vectors, radius, law.sd, r) for r in RADII}
    for name in ("D", "d2", "L", "H"):
        require(not np.any(bounds[0][name]), "Zero-radius limit changed")
        require(all(np.all(bounds[b][name] >= bounds[a][name]-1.e-12) for a, b in zip(RADII, RADII[1:])),
                "Increment bound shrank on larger disk")
    base = geo.limits(vectors, radius, meta["training"], "bed")
    last = bounds[1000]
    agreement = dict(drift=float(np.max(np.abs(base["mean_limit"]-last["D"]))),
                     increment=float(np.max(np.abs(base["sd_second"]-np.sqrt(last["d2"])))))
    require(max(agreement.values()) <= 1.e-9, "Full-disk formula disagrees")
    return bounds, agreement


def probes(vectors, law, sites, disk):
    """A finite stress test of the inequalities, separate from their continuous proof."""
    checks = []
    for j, site in enumerate(sites):
        limits_at_j = disk[site["radius_m"]]
        diag = vectors["diagonal"][:, j]
        center = vectors["center"][:, j]
        nominal = vectors["diagonal"][:, 0]
        difference = diag+nominal-2.*center
        slope = (center-nominal)/np.sqrt(nominal)
        extra = difference-slope**2
        slack = dict(mean=limits_at_j["D"]-np.abs(vectors["direct_mean"][:, j]-law.mean),
                     slope_min=slope+limits_at_j["L"], slope_max=limits_at_j["H"]-slope,
                     increment=limits_at_j["d2"]-difference, extra_min=extra,
                     extra_max=limits_at_j["d2"]-extra)
        minima = {k+"_slack": float(np.min(v)) for k, v in slack.items()}
        require(min(minima.values()) >= -GEO_TOL, "A sampled site violates an increment bound")
        checks.append(dict(**site, **minima, max_abs_slope=float(np.max(np.abs(slope))),
                           max_mean_error=float(vectors["mean_errors"][j]),
                           max_variance_error=float(vectors["variance_errors"][j])))
    return checks
