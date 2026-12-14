"""Fixed training, gap and exterior probes and the actual packet marginal CDFs."""

import numpy as np
from scipy.special import ndtr, ndtri

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean
from .calibration_receipts import require

ROLES = ("near-measured", "far-measured", "vent", "angular-gap", "exterior-gap")
FIXED = (.5, 2., 8., 32.)
QUANTILES = (.025, .5, .975)
CUTS = tuple(f"{x:g}-cm" for x in FIXED)+tuple(f"q{p:g}" for p in QUANTILES)
SHAPE = (len(ROLES), len(CUTS))
MODEL_DISK = 2.*6371.007180918


def locations(data, latitude):
    """Use all station positions for the angular gap but only measured beds for the two controls."""
    earth = EarthDomain.wgs84(latitude)
    diameter = min(earth.rho_max, MODEL_DISK)
    scale = np.array([1./earth.axis_scale, earth.axis_scale])
    xy = data.xy*scale
    radius = np.linalg.norm(xy, axis=1)
    measured = np.flatnonzero(~data.censored & ~data.reported_minimum)
    require(len(measured) > 0 and 0. < radius.max() < diameter, "Bad measurement or radial coverage")
    near, far = (measured[np.lexsort((data.row_ids[measured], sign*radius[measured]))[0]]
                 for sign in (1., -1.))
    distinct = np.unique(xy[radius > 0.], axis=0)
    azimuth = np.unique(np.arctan2(*distinct.T) % (2.*np.pi))
    gaps = np.diff(np.r_[azimuth, azimuth[0]+2.*np.pi])
    index = int(np.argmax(gaps))
    middle = (azimuth[index]+gaps[index]/2.) % (2.*np.pi)
    ray = np.array([np.sin(middle), np.cos(middle)])
    inner = float(np.median(np.linalg.norm(distinct, axis=1)))
    outer = float(min(2.*radius.max(), (radius.max()+diameter)/2.))
    require(radius.max() < outer < diameter, "Exterior probe must be inside the disk")
    model = np.vstack([data.xy[near], data.xy[far], np.zeros(2), inner*ray/scale, outer*ray/scale])
    probed = model*scale
    distances = np.linalg.norm(probed[:, None]-xy, axis=2).min(axis=1)
    r = np.linalg.norm(probed, axis=1)
    bearing = np.rad2deg(np.arctan2(*probed.T)) % 360.
    sites = []
    rows = (int(data.row_ids[near]), int(data.row_ids[far]), None, None, None)
    for i, role in enumerate(ROLES):
        sites.append(dict(role=role, row=rows[i], east_km=float(probed[i, 0]), north_km=float(probed[i, 1]),
                          radius_km=float(r[i]), bearing_deg=float(bearing[i]) if r[i] else None,
                          nearest_km=float(distances[i]), largest_gap_deg=float(np.rad2deg(gaps[index])),
                          max_station_km=float(radius.max()), disk_km=float(diameter)))
    return model, sites


def probability(means, variances, cuts):
    """Component by probe by cutoff. Variance may be shared by every component in a group."""
    return ndtr((cuts-means[..., None])/np.sqrt(variances)[..., None])


def quantiles(weights, means, variances):
    sd = np.sqrt(variances)[..., None]
    component = means[..., None]+sd*ndtri(QUANTILES)
    lo, hi = component.min(axis=0), component.max(axis=0)
    for _ in range(72):
        x = (lo+hi)/2.
        mass = np.einsum("i,ijk->jk", weights, ndtr((x-means[..., None])/sd))
        lo = np.where(mass < QUANTILES, x, lo)
        hi = np.where(mass < QUANTILES, hi, x)
    return (lo+hi)/2.


def packet_cdf(field, xy):
    """Apply the historical mixture law, retaining duplicate entries and omitting only zeros."""
    require(xy.shape == (SHAPE[0], 2), "Wrong probe count")
    raw = field.weights
    require(np.isfinite(raw).all() and raw.min() >= 0. and abs(raw.sum()-1.) <= 1.e-10,
            "Invalid packet mixture")
    positions = np.concatenate([g.index for g in field.groups])
    np.testing.assert_array_equal(np.sort(positions), np.arange(len(raw)))
    means = np.empty((len(raw), len(xy)))
    variances = np.empty_like(means)
    mu, matrix = {}, {}
    for group in field.groups:
        s = group.design[0]
        if s not in mu:
            mu[s] = transported_mean(xy, field.axis, s, field.continuation)
        if group.design not in matrix:
            matrix[group.design] = basis(xy, field.axis, *group.design, field.covariance, field.continuation)
        b = matrix[group.design]
        means[group.index] = mu[s][group.shape]+group.beta@b.T
        variances[group.index] = np.sum((b@group.covariance)*b, axis=1)
    positive = raw > 0.
    w = raw[positive]/raw.sum()
    m, v = means[positive], variances[positive]
    require(np.isfinite(m).all() and np.isfinite(v).all(), "Invalid packet at probe")
    floor = int((v < 1.e-12).sum())
    v = np.maximum(1.e-12, v)
    q = quantiles(w, m, v)
    fixed = np.tile(np.log(FIXED), (len(xy), 1))
    cuts = np.column_stack([fixed, q])
    cdf = np.einsum("i,ijk->jk", w, probability(m, v, cuts))
    residual = float(np.max(np.abs(cdf[:, len(FIXED):]-QUANTILES)))
    require(np.isfinite(cuts).all() and np.all(np.diff(q, axis=1) > 0.) and residual < 1.e-9,
            "Packet quantile control failed")
    return cuts, cdf, dict(packet_variance_floors=floor, packet_cdf_error=residual,
                           packet_zero_weights=int((~positive).sum()))
