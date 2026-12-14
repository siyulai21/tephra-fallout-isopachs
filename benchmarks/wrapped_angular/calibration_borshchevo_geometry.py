"""One WGS84 disk and bounds for moving a test site in the frozen regional posterior."""

from math import sqrt
import numpy as np
from pyproj import Geod

from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES

from .calibration_borshchevo_source import support
from .calibration_receipts import require

DIAMETER = 2.*6371.007180918
DISTANCE = 1.10
METRES = (500, 1000)
SHAPES = np.asarray(geometry.SHAPES)
FIELDS = ("bed", "regional")


def direct(vent, lonlat):
    """Direct spherical LAEA after the WGS84 authalic latitude transformation."""
    ellipsoid = Geod(ellps="WGS84")
    e2 = ellipsoid.f*(2.-ellipsoid.f)
    e = sqrt(e2)

    def q(s):
        return (1.-e2)*(s/(1.-e2*s*s)+np.arctanh(e*s)/e)

    qp = q(1.)
    radius = (ellipsoid.a/1000.)*sqrt(qp/2.)
    require(e2 < .007 and radius > 6300., "Unsupported ellipsoid")
    longitude, latitude = np.deg2rad(np.vstack([vent, lonlat])).T
    beta = np.arcsin(q(np.sin(latitude))/qp)
    x = np.cos(beta[1:])*np.sin(longitude[1:]-longitude[0])
    y = np.cos(beta[0])*np.sin(beta[1:])
    z = np.sin(beta[0])*np.sin(beta[1:])
    c = np.cos(beta[1:])*np.cos(longitude[1:]-longitude[0])
    y -= np.sin(beta[0])*c
    z += np.cos(beta[0])*c
    return np.column_stack([x, y])*(radius*np.sqrt(2./(1.+z)))[:, None]


def positions(vent, origin):
    """Nominal location first, followed by each distance in clockwise bearing order."""
    geod = Geod(ellps="WGS84")
    sites = [dict(site="nominal", distance_m=0, bearing_deg=None, lon=origin[0], lat=origin[1],
                  checked_m=0., bearing_error_deg=0.)]
    for distance in METRES:
        for k in range(16):
            bearing = k*22.5
            lon, lat, _ = geod.fwd(*origin, bearing, distance)
            azimuth, _, length = geod.inv(*origin, lon, lat)
            error = abs((azimuth-bearing+180.) % 360.-180.)
            require(abs(length-distance) <= 1.e-5 and error <= 1.e-7, "Geodesic distance or bearing")
            sites.append(dict(site=f"{distance}m-{k:02d}", distance_m=distance, bearing_deg=bearing,
                              lon=lon, lat=lat, checked_m=length, bearing_error_deg=error))
    lonlat = np.array([(site["lon"], site["lat"]) for site in sites])
    xy = np.column_stack(make_laea_transform(*vent)[0].transform(*lonlat.T))
    domain = EarthDomain.wgs84(vent[1])
    disk = xy*[1./domain.axis_scale, domain.axis_scale]
    residual = np.linalg.norm(disk-direct(vent, lonlat), axis=1)
    shifts = np.linalg.norm(disk-disk[0], axis=1)
    require(len(sites) == 33 and np.max(residual) <= 1.e-7, "Wrong projection or site count")
    require(np.max(shifts) <= DISTANCE and np.linalg.norm(disk[0]) < 2300., "Unsupported location")
    for site, (x, y), (u, v), delta, error in zip(sites, xy, disk, shifts, residual, strict=True):
        site.update(x_km=float(x), y_km=float(y), east_km=float(u), north_km=float(v),
                    shift_km=float(delta), chart_error_km=float(error))
    return xy, sites


def check_layout(covariance, continuation, radius):
    require(covariance == "wrapped" and continuation.mode == "crosswind-polar"
            and support(continuation) == 0. and len(continuation.upwind_variance) == 16,
            "Unexpected continuation or support")
    require(continuation.inner_radius_km < radius-DISTANCE and radius < 2300.
            and radius+DISTANCE < DIAMETER/sqrt(2.), "Unsupported radial domain")
    require(len(geometry.BANDS) == 7 and len(SHAPES) == 294
            and np.all(np.array(geometry.SCALES) > 0.), "Unexpected feature geometry")
    diagnostics = {}
    for p in (1, 2):
        ref = np.r_[1., np.arange(1., 4.)**(-2.*p)]
        wrapped = geometry.heat_weights(float(p))**2
        require(len(wrapped) == 9 and ref.sum() <= 3., "Wrong feature norm or order")
        for key, weights in (("reference", ref), ("wrapped", wrapped)):
            moment = float(weights @ np.arange(len(weights))**2/weights.sum())
            require(np.all(weights > 0.) and moment < 2., "Unsupported angular second moment")
            diagnostics[f"{key}_{p}"] = moment
    return diagnostics


def basis_change(radius):
    return (2.*sqrt(7.)*DISTANCE/(radius-DISTANCE))*sqrt((.5+sqrt(2.))**2+2.)


def transport_change(radius, scale, shape):
    """Uniform modulus including the common cubic term on all three dilution branches."""
    require(np.min(scale) > 0., "Invalid scale")
    labels = np.asarray(shape)
    require(labels.dtype.kind in "iu" and np.all((labels >= 0) & (labels < 3*len(SHAPES))),
            "Invalid transport label")
    branch, index = divmod(labels, len(SHAPES))
    reach, e, _ = SHAPES[index].T
    lower, upper = radius-DISTANCE, radius+DISTANCE
    q = np.hypot(lower, scale)
    rim = sqrt(1.-(upper/DIAMETER)**2)
    along = (1.+upper**2/(DIAMETER**2*rim))*DISTANCE
    dc, dv, core = scale*DISTANCE/q**2, (along+DISTANCE)/q, scale/q
    alpha = 1./(reach*(1.-e))
    basic = (3./q+alpha)*DISTANCE+alpha*e*along
    cubic = dc+1.5*core*dv
    linear = np.select([branch == 1, branch == 2], [2.*dc+core*dv, 2.*dc+dv], default=0.)
    return basic+3.*e/(1.-e)*(cubic+linear)


def chord(points):
    squared = np.sum(points*points, axis=-1)
    radial = np.sqrt(1.-squared/DIAMETER**2)
    return np.column_stack([points*radial[:, None], -squared/DIAMETER])


def matern(distance, length):
    h = sqrt(3.)*distance/length
    return (1.+h)*np.exp(-h)


def separation(radius):
    return DISTANCE/sqrt(1.-((radius+DISTANCE)/DIAMETER)**2)


def local_limits(origin, sites, length):
    g = separation(np.linalg.norm(origin))
    distance = np.linalg.norm(chord(sites)-chord(origin[None, :]), axis=-1)
    initial = matern(distance, length)
    return np.maximum(matern(np.maximum(0., distance-g), length)-initial,
                      initial-matern(distance+g, length))


def summaries(posterior, origin):
    """Retain sufficient per-component constants for replay, without completed readings."""
    radius = float(np.linalg.norm(origin))
    checked = check_layout(posterior.covariance, posterior.continuation, radius)
    training = posterior.data.xy*[1./posterior.axis, posterior.axis]
    n, count = len(training), len(posterior.weights)
    vectors = {key: np.full(count, np.nan) for key in
               ("scale", "amplitude", "power", "noise", "fraction", "length", "beta_norm",
                "local_sum", "local_norm")}
    vectors["shape"] = np.full(count, -1, dtype=int)
    local = {}
    for gid, (ix, j, _, alpha, beta, _) in posterior.geometry.items():
        group = posterior.groups[gid]
        require(np.all(vectors["shape"][ix] == -1) and len(ix) == len(np.unique(ix)),
                "Duplicate mixture assignments")
        require((group.amplitude, group.power) in GEOMETRIES and group.scale in geometry.SCALES
                and group.noise in geometry.NOISES and (group.fraction, group.length, group.prior) in ARCHIVES
                and group.basis.shape == (n, 120) and beta.shape == (len(ix), 120), "Unsupported model group")
        for key in ("scale", "amplitude", "power", "noise", "fraction", "length"):
            vectors[key][ix] = getattr(group, key)
        vectors["shape"][ix] = j
        vectors["beta_norm"][ix] = np.linalg.norm(beta, axis=1)
        if group.length not in local:
            local[group.length] = local_limits(origin, training, group.length)
        ds = local[group.length]
        vectors["local_sum"][ix] = np.abs(alpha) @ ds
        vectors["local_norm"][ix] = np.linalg.norm(ds)
    require(np.all(vectors["shape"] >= 0) and all(np.isfinite(q).all() for q in vectors.values()),
            "Missing mixture assignment or invalid coefficient norm")
    return vectors, checked


def limits(vectors, radius, n, field):
    """Compute both conditional SD limits and a mean bound from retained summaries."""
    require(field in FIELDS and n > 0 and radius > DISTANCE, "Unknown law or domain")
    for key in ("local_sum", "local_norm", "beta_norm"):
        require(np.all(vectors[key] >= 0.), "Invalid norm")
    local = vectors["fraction"]*vectors["noise"]**2 if field == "bed" else 0.
    nu = vectors["noise"]*np.sqrt(1.-vectors["fraction"])
    require(np.all(nu > 0.) and np.all(nu**2 >= .045-1.e-15), "Incorrect independent variance")
    basis = basis_change(radius)
    drift = transport_change(radius, vectors["scale"], vectors["shape"])
    length = vectors["length"]
    m = drift+vectors["beta_norm"]*basis+local*vectors["local_sum"]
    s = basis+local*vectors["local_norm"]/nu
    t = np.sqrt(basis**2+2.*local*(1.-matern(separation(radius), length)))
    floor = nu if field == "bed" else 1./np.sqrt(1./16.+n/nu**2)
    require(np.all(floor > 1.e-6), "Variance floor activates the production numerical clamp")
    return dict(mean_limit=m, sd_first=s, sd_second=t, floor=floor)
