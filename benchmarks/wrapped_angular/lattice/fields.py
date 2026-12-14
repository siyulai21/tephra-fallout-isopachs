"""Stand-alone WGS84 and pulse calculations using the published analytical table."""
import math as m

import numpy as np

FIELDS = {
    "single": ((24, 2, 30, 0, 0, 6),),
    "fork": ((22, 2, 36, 0, 72, 10), (15, 2, 64, 0, -74, 9), (8, 2, 120, 0, 150, 1.3)),
    "secondary": ((11, 2, 19, 0, 0, 7), (10, 11, 22, 22, 0, 16)),
    "diffuse": ((25, 2, 28, 0, 0, 6), (25, 2, 1250, 52, 0, .8)),
}
SEEDS = [72437, 191411, 333667]
GRIDS = [75109, 91397]
ARMS = ["inspected", "detected", "count-control", "capped", "random", "sector", "truncated"]


def earth():
    a = 6378.137
    f = 1/298.257223563
    e = m.sqrt(f*(2-f))
    u = m.radians(47)
    s = m.sin(u)
    q1 = 1 + (1/e-e)*m.atanh(e)
    q = (1-e*e)*(s/(1-(e*s)**2) + m.atanh(e*s)/e)
    radius = a*m.sqrt(q1/2)
    scale = a*m.cos(u) / (radius*m.sqrt((1-(e*s)**2)*(1-(q/q1)**2)))
    return radius*2, scale


D, SCALE = earth()


def metric(xy):
    return xy * np.array([1/SCALE, SCALE])


def radius(xy):
    return np.hypot(*metric(xy).T)


def gamma_survival(p, x):
    """Exact finite expression at positive integer p, evaluated in binary64."""
    return m.exp(-x)*m.fsum(x**k/m.factorial(k) for k in range(p))


def rest(shape, beyond):
    """Remaining volume from projected radius beyond to finite disk edge."""
    assert 0 <= beyond <= D
    parts = []
    for v, p, h, *_ in FIELDS[shape]:
        end = gamma_survival(p, D/h)
        parts.append(v*(gamma_survival(p, beyond/h)-end)/(1-end))
    return m.fsum(parts)


def i0(k):
    """Positive Bessel series. At k<=16 neglected terms after 64 are <1e-60."""
    assert np.min(k) >= 0 and np.max(k) <= 16
    z = (k/2)**2
    term = total = np.ones_like(k)
    for j in range(1, 65):
        term = term*z/(j*j)
        total = total+term
    return total


def truth(shape, xy, bearing):
    """Compute cm first. Unit vector dot products give the angular term."""
    east, north = metric(xy).astype(np.longdouble).T
    r = np.hypot(east, north)
    assert np.all((r > 0) & (r < D))
    cm = np.zeros_like(r)
    for v, p, h, offset, turn, peak in FIELDS[shape]:
        limit = gamma_survival(p, D/h)
        x = r/h
        base = v*1e5/(2*m.pi*h**2*m.factorial(p-1)*(1-limit))
        a = bearing + np.deg2rad(offset + turn*(r/(r+50)))
        k = peak*(r/(r+15))*(D-r)*(D+r)/(D*D)
        dot = (east*np.sin(a) + north*np.cos(a))/r
        cm += base*np.power(x, p-2)*np.exp(k*dot-x)/i0(k)
    assert np.all(np.isfinite(cm) & (cm > 0))
    return np.asarray(np.log(cm), float)


def cloud(r, a):
    return np.stack((r*np.sin(a)*SCALE, r*np.cos(a)/SCALE), axis=-1)


def bear(seed):
    return np.random.Generator(np.random.PCG64(seed)).uniform(-m.pi, m.pi)


def design(seed, shape):
    rng = np.random.Generator(np.random.PCG64(seed))
    orientation = rng.uniform(-m.pi, m.pi)
    rings = 4*(2**np.arange(8))*np.exp(rng.uniform(-.18, .18, 8))
    sectors = np.tile(np.arange(12), 8)
    direction = orientation + m.pi/6*(sectors + rng.uniform(-.5, .5, 96))
    stations = cloud(np.repeat(rings, 12), direction).round(6)
    reading = np.round(truth(shape, stations, orientation)+rng.normal(0., .4, 96), 10)
    ids = np.arange(96)
    keep_random = np.ones((8, 12), bool)
    rng_order = np.argsort(rng.random((8, 12)), axis=1)
    np.put_along_axis(keep_random, rng_order[:, :3], False, axis=1)
    low = reading < m.log(.2)
    high = reading >= m.log(100)
    masks = [np.ones(96, bool), ~low, rng.permutation(96) >= np.count_nonzero(low),
             np.ones(96, bool), keep_random.ravel(), (sectors >= 2) & (sectors <= 10), ids < 72]
    for label, keep in zip(ARMS, masks, strict=True):
        i = ids[keep]
        i = i[np.lexsort((stations[i,1], stations[i,0]))]
        mark = (label == "capped") & high
        reported = np.where(low, m.log(.2), np.where(mark, m.log(100.), reading))
        yield label, {"xy": stations[i], "log_value": reported[i], "censored": low[i],
                      "log_sd": np.zeros(len(i)), "row_ids": i + 1,
                      "lower_censored": np.zeros(len(i), bool),
                      "interval_log_upper": np.full(len(i), np.nan),
                      "reported_minimum": mark[i]}


def grid_error(probes, weights):
    from scipy.stats import qmc
    assert probes.shape == (4096, 2) and weights.shape == (2, 2048)
    assert np.isfinite(weights).all() and np.min(weights)>0
    errors = []
    for i, seed in enumerate(GRIDS):
        u, v = qmc.Sobol(d=2, scramble=True, seed=seed).random(2048).T
        length = m.log((D+8)/8)
        r = 8*np.exp(u*length)-8
        xy = cloud(r, v*(2*m.pi)).round(8)
        w = (r*(8+r)*(m.pi*length/1024)).round(8)
        xy0 = probes.reshape(2, 2048, 2)[i]
        np.testing.assert_allclose(xy, xy0, rtol=2e-14, atol=2e-8)
        np.testing.assert_allclose(w, weights[i], rtol=2e-14, atol=2e-8)
        errors.append(dict(grid=seed, max_km=float(np.max(abs(xy-xy0))),
                           max_km2=float(np.max(abs(w-weights[i])))))
    return errors


def active(xy):
    """Directional support is positive iff determinant of centred 2D Gram exceeds four."""
    z = metric(xy)
    rr = np.sum(z*z, axis=1)
    w = np.maximum(0., 1-rr/144.)**2
    if np.sum(w>0) < 3:
        return False
    q = z/np.sqrt(9+rr[:, None])
    q -= (w @ q)/w.sum()
    g = q.T @ (q*w[:, None])
    det = np.linalg.det(g)
    assert abs(det-4) > 1e-9
    return bool(det > 4)
