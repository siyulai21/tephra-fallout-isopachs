"""Independent radial moments of the wrapped Gaussian residual before conditioning.

The regional log field is M + 4 Z + w beta. Exclude the global intercept
from w throughout. See comparisons/wrapped-angular-covariance/enco-radial-prior.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import ndtr, ndtri


SCALES = (3., 12., 48., 192.)
GEOMETRIES = ((1., 1.), (1., 2.), (2., 1.), (2., 2.))
REACHES = (30., 100., 300., 1000., 3000., 10000.)
ARCS = (0., 1., 3., 10., 30., 100., 300., 1000., 3000., 6000., 10000., 15000., 19000.)
RIM_DIAMETER = 2*6371.007180918
CAPS = (2., 10.)
Z975 = ndtri(.975)
TOLERANCE = 1.e-9


@dataclass(frozen=True)
class Variance:
    """Conditional on one geometry, excluding the shared intercept."""

    zero: np.ndarray
    angular: np.ndarray
    local: np.ndarray
    vent: float
    covariance: np.ndarray
    increment: np.ndarray

    @property
    def total(self):
        return self.zero+self.angular+self.local

    @property
    def delta(self):
        return .5*(self.total-self.vent)

    def shrink(self, factor):
        """Anchor a spatial contraction of coefficient vectors at the vent."""
        a = contraction(self.increment, factor)
        base = (1.-a)**2*self.vent+2.*a*(1.-a)*self.covariance+a*a*self.zero
        return Variance(base, a*a*self.angular, a*a*self.local, self.vent,
                        (1.-a)*self.vent+a*self.covariance, a*a*self.increment)


def contraction(increment, factor):
    """The cap applies to E[Y(x)/Y(0)] after dividing out the transport ratio."""
    if (not np.isfinite(factor) or factor <= 1. or not np.isfinite(increment).all()
            or np.any(np.asarray(increment) < 0.)):
        raise ValueError("Require a finite inflation factor >1 and nonnegative increment variance")
    return 1./np.sqrt(1.+np.asarray(increment)/(2.*np.log(factor)))


@lru_cache(maxsize=2)
def spectrum(power):
    """Solve independently for the normalized energy by bisection in decay rate."""
    if power not in (1., 2.):
        raise ValueError("Require one of the two wrapped powers")
    reference = np.r_[1., np.arange(1., 4.)**(-2.*power)]
    target = np.sum(reference*np.arange(4)**2)/reference.sum()
    order2 = np.arange(9)**2
    low, high = 0., 8.
    for _ in range(60):
        rate = (low+high)/2.
        energy = np.r_[1., 2.*np.exp(-rate*order2[1:])]
        if np.sum(energy*order2) > target*energy.sum():
            low = rate
        else:
            high = rate
    return tuple(energy/energy.sum())


def residual(radii, scale, amplitude, power, inner, support):
    """Exact radial decomposition, including the unsampled central disk."""
    r = np.asarray(radii, float)
    if (r.ndim != 1 or not np.isfinite(r).all() or (r < 0.).any()
            or scale not in SCALES or (amplitude, power) not in GEOMETRIES
            or not 0. <= support <= 1. or not np.isfinite(inner) or inner < 0.):
        raise ValueError("Invalid radius, scale, central disk or basis law")
    v = r**2
    length2 = (3.*4.**np.arange(7))**2
    transition = v[:, None]/(v[:, None]+length2)
    extra = (1.-transition)*(np.maximum(0., inner**2-v[:, None])/(inner**2+length2))**3
    rim = np.sqrt(np.maximum(0., 1.-v/RIM_DIAMETER**2))
    h = rim*r/np.sqrt(v+scale**2)
    weights = spectrum(power)
    reference = 1.+sum(h**(2*j)/j**(2*power) for j in range(1, 4))
    angular = sum(weights[j]*h**(2*j) for j in range(1, 9))
    match = (amplitude**2/3.)*reference/(weights[0]+angular)
    zero = (transition+extra)*np.sqrt(weights[0]*match[:, None])
    at_vent = (amplitude/np.sqrt(3.))*(inner**2/(inner**2+length2))**3
    # At the vent both rows are identically the same vector. Evaluating one
    # with sqrt(A²/3) and the other with A/sqrt(3) can leave a tiny artificial
    # positive increment variance that breaks the atom in the ratio law.
    zero[r == 0.] = at_vent
    vent = float(np.sum(at_vent**2))
    covariance = zero@at_vent
    covariance[r == 0.] = vent
    a = angular*match*np.sum(transition**2, axis=1)
    h_min = rim*r/np.sqrt(v+9.)
    local = support**2*sum(
        ((h_min**j-h**j)/j)**2*(length**2/(length**2+v))**j
        for j, length in enumerate((48., 12., 12.), 1))
    return Variance(np.sum(zero**2, axis=1), a, local, vent, covariance,
                    np.sum((zero-at_vent)**2, axis=1)+a+local)


def mixture_halfwidth(variance):
    """Exact two-cap mixture, symmetric log ratio relative to the transport median."""
    b = np.sqrt(variance.increment)
    a, c = [contraction(variance.increment, cap) for cap in CAPS]
    # Standardize by b before inversion to handle arbitrarily small positive b.
    # Multiplication by a zero b returns the deterministic median exactly.
    lo, hi = a*Z975, c*Z975
    for _ in range(50):
        mid = (lo+hi)/2.
        above = ndtr(mid/a)+ndtr(mid/c) > 1.95
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    return b*(lo+hi)/2.


def logmean_pair(a, b):
    """Logarithm of an equal prior average, stable for ratios close to one."""
    return np.log1p(.5*(np.expm1(a)+np.expm1(b)))


def profiles(variance):
    """Emit log inflation factors relative to the same component transport law."""
    v = variance
    out = dict(v_zero=v.zero, v_angular=v.angular, v_local=v.local, v_vent=v.vent,
               cov_vent=v.covariance, v_increment=v.increment,
               log_mean_over_median=v.total/2., log_ratio_of_means=v.delta,
               log_mean_of_ratio=v.increment/2., log_ratio_halfwidth95=Z975*np.sqrt(v.increment),
               log_median_shift_means=-v.delta, log_median_shift_ratio=-v.increment/2.)
    first, second = [v.shrink(cap) for cap in CAPS]
    for cap, x in zip(CAPS, (first, second), strict=True):
        fields = dict(v_zero=x.zero, v_angular=x.angular, v_local=x.local,
                      log_mean_over_median=x.total/2., log_ratio_of_means=x.delta,
                      log_mean_of_ratio=x.increment/2., log_ratio_halfwidth95=Z975*np.sqrt(x.increment))
        out.update({f"cap{int(cap)}_{key}": value for key, value in fields.items()})
    out.update(mix_log_mean_over_median=logmean_pair(first.total/2., second.total/2.),
               mix_log_ratio_of_means=logmean_pair(first.delta, second.delta),
               mix_log_mean_of_ratio=logmean_pair(first.increment/2., second.increment/2.),
               mix_log_ratio_halfwidth95=mixture_halfwidth(variance))
    return out


def still_air(r, scale, reach):
    """Log median ratio for the zero-eccentricity kernel at equal-area radius r."""
    q = np.hypot(r, scale)
    return np.log((reach+q)/(reach+scale))-3.*np.log(q/scale)-(q-scale)/reach


def wedge(radius):
    """Component-independent deterministic lower allowances in the selected shape."""
    if not np.isfinite(radius) or radius <= 450.:
        raise ValueError("Wedge outside disk")
    scale, reach, e = 192., 30., .98
    r0, r1 = 800., 900.
    half = np.pi/360.
    q0, q1 = np.hypot(scale, [r0, r1])
    rim = np.sqrt(1.-(r1/RIM_DIAMETER)**2)
    alpha, stretch = 1./(reach*(1.-e)), e/(1.-e)
    base = (np.log(100.)+np.log1p(alpha*q0)-np.log1p(alpha*scale)
            -3.*np.log(q1/scale)-alpha*(q1-scale-e*r0*rim*np.cos(half))
            -3.*np.log1p(stretch/32.)-3.*np.log1p(stretch))
    allowance = 1.+.25+1./9.
    vmax = (28./3.)*(1.+allowance)+allowance
    correction = (vmax+28./3.)/2.
    area = (r1-r0)*(r1+r0)*half
    earth = 4.*np.pi/3.*radius**3
    rows = []
    for mode, shift in (("archived", 0.),
                        ("normalized-transport", alpha*scale*(1.-np.sqrt(1.-e**2))),
                        ("tapered-advection", alpha*e*r1*scale/q0)):
        for label, cost in (("unchanged-or-contracted", 0.),
                            ("either-deterministic-shift", correction)):
            lower = base-shift
            logvolume = np.log(1.e-5*area)+lower-cost
            rows.append(dict(mode=mode, correction=label, area_km2=area, v_upper=vmax,
                             cost_upper=cost, log_trend_lower=lower, threshold_km3=earth,
                             sign_log_km3_lower=logvolume, log_excess=logvolume-np.log(earth)))
    return rows
