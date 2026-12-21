"""Vent-centred transport mean and wrapped angular covariance on an equal-area Earth."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.spatial.distance import cdist

from .flank import Flank
from .reach import AngularReach

SCALES = (3.0, 12.0, 48.0, 192.0)
NOISES = (0.3, 0.55, 0.9, 1.4)
BANDS = 3.0 * 4.0 ** np.arange(7)
REFERENCE_ORDERS = np.arange(1, 4)
SHAPES = [
    (reach, e, a)
    for reach in (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    for e in (0.0, 0.6, 0.9, 0.98)
    for a in (np.arange(16) * 2 * np.pi / 16 if e else [0.0])
]
PRIOR = np.array([1 / (16 if e else 1) for reach, e, a in SHAPES])
PRIOR /= PRIOR.sum()
LOGPRIOR = np.log(PRIOR)
MIXTURE_LOGPRIOR = np.tile(LOGPRIOR, 2) - np.log(2.0)
BEARING_INDEX = np.rint(np.asarray(SHAPES)[:, 2] * 16 / (2 * np.pi)).astype(int) % 16
TWO_REACH = "two-reach"
CROSSWIND_POLAR = "crosswind-polar"
LOCAL_DIRECTION = "local-direction"
NORMALIZED_TRANSPORT = "normalized-transport"
TAPERED_ADVECTION = "tapered-advection"
DISPERSED = "dispersed-transport"
LOCALIZED = "localized-transport"
NARROW = "narrow-transport"
LOCALIZED_MODES = (LOCALIZED, NARROW)
DISPERSED_MODES = (DISPERSED, *LOCALIZED_MODES)
INCREMENT_FACTOR = 10.0
LOCAL_MODES = (LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION, *DISPERSED_MODES)
# Integrate a uniform prior on the fraction of thickness contributed at the source.
_fraction_nodes, _fraction_weights = np.polynomial.legendre.leggauss(3)
SOURCE_FRACTIONS = (_fraction_nodes + 1.0) / 2.0
FRACTION_WEIGHTS = _fraction_weights / 2.0
POLAR = (CROSSWIND_POLAR, *LOCAL_MODES)
CROSSWIND = ("crosswind-continuation", "crosswind-scales", *POLAR)
ALL_BEARING = ("unweighted-dilution-mixture", "finite-angular-mixture", *CROSSWIND, TWO_REACH)
ANGULAR_SUPPORT = ("upwind-continuation", *CROSSWIND, TWO_REACH)
CONTINUATIONS = ("original", "sampling-gap", "upwind-continuation", *ALL_BEARING)
DEFAULT_CONTINUATION = LOCAL_DIRECTION


def directional_support(points):
    """Effective slope dimensions beyond a single transect, in physical kilometres."""
    # Coincident measurements do not add independent directions. Taper the
    # design continuously at the second band and centre out the local level.
    sites = np.unique(points, axis=0)
    radius = np.linalg.norm(sites, axis=1)
    weights = np.maximum(0., 1. - (radius / BANDS[1])**2)**2
    if np.count_nonzero(weights) < 3:
        return 0.0
    z = sites / np.hypot(BANDS[0], radius)[:, None]
    design = (z - np.average(z, axis=0, weights=weights)) * np.sqrt(weights[:, None])
    # Ridge reference information of two unit observations (an opposed
    # pair). The trace is monotone under adding sites, including after
    # centring. An inactive full survey has no active subsets.
    info = np.linalg.svd(design, compute_uv=False)**2
    return max(0.0, float(np.sum(info / (info + 2.0)) - 1.0))


def upwind_variances(points):
    """Angular interpolation variance at the sixteen possible opposing transport bearings."""
    points = points[np.any(points != 0.0, axis=1)]
    if not len(points):
        return (1.0,) * 16
    angles = np.unique(np.arctan2(points[:, 0], points[:, 1]) % (2.0 * np.pi))
    directions = np.column_stack((np.sin(angles), np.cos(angles)))
    opposed = np.arange(16) * (2.0 * np.pi / 16) + np.pi
    targets = np.column_stack((np.sin(opposed), np.cos(opposed)))
    orders = REFERENCE_ORDERS.astype(float)
    curvature = np.mean([np.sum(orders**(2-2*p)) / (1 + np.sum(orders**(-2*p))) for p in (1, 2)])

    def correlation(a, b):
        # Matérn-3/2 correlation of unit vectors in the bearing plane. Match
        # the directional derivative variance of the two existing angular priors.
        z = np.sqrt(curvature) * cdist(a, b)
        return (1.0 + z) * np.exp(-z)

    gram = correlation(directions, directions)
    chol = np.linalg.cholesky(gram + 1.e-12 * np.eye(len(gram)))
    projection = solve_triangular(chol, correlation(directions, targets), lower=True)
    return tuple(np.clip(1.0 - np.sum(projection**2, axis=0), 0.0, 1.0))


@dataclass(frozen=True)
class Continuation:
    """Regional continuation fitted on training coordinates and shared by every field draw."""

    mode: str = "original"
    inner_radius_km: float = 0.0
    upwind_variance: tuple = ()
    support: float = 0.0
    flank: Flank | None = None
    reach: AngularReach | None = None

    def __post_init__(self):
        compatible = (LOCAL_DIRECTION, CROSSWIND_POLAR, *LOCALIZED_MODES)
        if self.reach is not None and (self.flank is not None or self.mode not in compatible):
            raise ValueError("Angular reach requires a wrapped parent with compatible transport")
        if self.flank is not None and self.mode not in compatible:
            raise ValueError("Sparse flanks require a compatible wrapped geometry")
        if self.mode not in (*CONTINUATIONS, "finite-source"):
            raise ValueError(f"Unknown wrapped continuation {self.mode}")
        if not np.isfinite(self.inner_radius_km) or self.inner_radius_km < 0:
            raise ValueError("Invalid radius of the unsampled central disk")
        if self.mode == "original" and self.inner_radius_km != 0:
            raise ValueError("The original continuation has no sampling-radius parameter")
        if (not 0 <= self.support <= 1
                or (self.mode == LOCAL_DIRECTION and not self.support)
                or (self.mode not in LOCAL_MODES and self.support)):
            raise ValueError("Invalid local directional support")

        values = np.asarray(self.upwind_variance)
        if self.mode in ANGULAR_SUPPORT:
            if values.shape != (16,) or not np.all((values >= 0) & (values <= 1)):
                raise ValueError("This continuation requires sixteen angular variances")
        elif values.size:
            raise ValueError("This continuation has no angular variance parameter")

    @property
    def log_shape_prior(self):
        if self.mode == TWO_REACH:
            parent = Continuation("crosswind-polar", self.inner_radius_km, self.upwind_variance)
            return np.concatenate([parent.log_shape_prior + np.log(weight) for weight in FRACTION_WEIGHTS])
        if self.mode in CROSSWIND:
            # Allocate prior mass to the alternative geometry in proportion to
            # the unexplained fraction of angular variance on its opposing ray.
            unresolved = np.asarray(self.upwind_variance)[BEARING_INDEX]
            if self.mode in POLAR:
                # Equal prior odds at a wholly unresolved opposing bearing.
                # Resolved angular variance discounts the odds of extra dilution.
                unresolved = unresolved / (1.0 + unresolved)
            with np.errstate(divide="ignore"):
                ordinary = LOGPRIOR + np.log1p(-unresolved)
                alternate = LOGPRIOR + np.log(unresolved)
                if self.mode == "crosswind-scales" or self.mode in POLAR:
                    return np.concatenate((ordinary, alternate - np.log(2.0), alternate - np.log(2.0)))
                return np.concatenate((ordinary, alternate))
        if self.mode in ALL_BEARING:
            return MIXTURE_LOGPRIOR
        return LOGPRIOR

    @classmethod
    def from_training(cls, mode, xy, axis, exterior=None):
        if mode == "original":
            return cls()
        radius = np.linalg.norm(np.asarray(xy) * [1.0 / axis, axis], axis=1)
        variance = ()
        support = 0.0
        if mode in ANGULAR_SUPPORT:
            regional = np.asarray(xy if exterior is None else exterior) * [1.0 / axis, axis]
            variance = upwind_variances(regional)
            if mode in LOCAL_MODES:
                support = directional_support(regional)
                if not support and mode == LOCAL_DIRECTION:
                    mode = CROSSWIND_POLAR
        return cls(mode, float(radius.min()), variance, support)


def two_reach_mean(xy, axis, scale, continuation):
    """Add compact and advected thickness before applying the shared wrapped residual field."""
    parent = Continuation("crosswind-polar", continuation.inner_radius_km, continuation.upwind_variance)
    advected = transported_mean(xy, axis, scale, parent)
    radius = np.linalg.norm(np.asarray(xy) * [1 / axis, axis], axis=1)
    q = np.hypot(radius, scale)
    reach = np.asarray(SHAPES)[:, 0, None]
    # Use the midpoint in log distance between core and transport reach. When
    # the core exceeds the reach the compact population shares the latter.
    compact_length = np.minimum(reach, np.sqrt(scale * reach))
    compact = (np.log(100.0) + np.log1p(q / compact_length) - np.log1p(scale / compact_length)
               - 3.0 * np.log(q / scale) - (q - scale) / compact_length)
    compact = np.tile(compact, (len(advected) // len(reach), 1))
    return np.concatenate([np.logaddexp(advected + np.log1p(-f), compact + np.log(f))
                           for f in SOURCE_FRACTIONS])


def log_planar_amplification(scale, reach, eccentricity):
    """Log ratio of the advected and still-air kernel integrals at fixed alpha.

    Integrating s (1 + alpha*q) exp(-alpha*q + alpha*e*x) / q**3 on
    the tangent plane gives 2 pi exp(-alpha*s*sqrt(1-e**2)). The scale
    factor cancels when dividing by the integral at zero drift. Write
    1 - sqrt(1-e**2) as a quotient to avoid cancellation near e = 0.
    """
    e = np.asarray(eccentricity)
    return scale * e**2 / (reach * (1.0 - e) * (1.0 + np.sqrt(1.0 - e**2)))


def transported_mean(xy, axis, scale, continuation=Continuation()):
    if continuation.mode == TWO_REACH:
        return two_reach_mean(xy, axis, scale, continuation)
    p = np.asarray(xy) * [1 / axis, axis]
    if continuation.reach is not None:
        p = continuation.reach.transform(p)
    r2 = np.sum(p * p, axis=1)
    q = np.sqrt(scale * scale + r2)
    rim = np.sqrt(np.maximum(0, 1 - r2 / (2 * 6371.007180918) ** 2))
    reach, e, a = np.array(SHAPES).T
    alpha = 1 / (reach * (1 - e))
    along = (np.sin(a)[:, None] * p[:, 0] + np.cos(a)[:, None] * p[:, 1]) * rim
    if continuation.mode in DISPERSED_MODES:
        # Nonnegative path loss, with a unit-mean exponential distribution
        # of attenuation rates. Use r²/(q+s) to resolve q-s near the vent.
        depth = alpha[:, None] * (r2 / (q + scale)) * (1.0 - e[:, None] * along / q)
        mean = np.log(100.0) - 2.0 * np.log(q / scale) - np.log1p(depth)
    else:
        mean = (
            np.log(100.0)
            + np.log1p(alpha[:, None] * q)
            - np.log1p(alpha[:, None] * scale)
            - 3 * np.log(q / scale)
            - alpha[:, None] * ((q - scale) - e[:, None] * along)
        )
    if continuation.mode == NORMALIZED_TRANSPORT:
        # Change the amplitude prior, preserving all spatial derivatives.
        # The spherical and dilution corrections still act on each shape.
        mean -= log_planar_amplification(scale, reach, e)[:, None]
    elif continuation.mode == TAPERED_ADVECTION:
        # The advective term becomes alpha*e*along*(1 - scale/q).
        # This keeps the centre fixed but changes the near-source slope.
        mean -= (alpha * e)[:, None] * along * (scale / q)
    if continuation.flank is not None:
        mean -= np.log(4.) * continuation.flank.terms(p)
    if continuation.mode in ALL_BEARING:
        # The directional part of geometric dilution opens continuously around
        # the transport axis. Both angular dependence and extra dilution vanish
        # at the source. The spherical directional moment vanishes at its antipode.
        core = scale / q
        fraction = 1.0 - core
        deflection = 1.0 - along / q
        elongation = (e / (1.0 - e))[:, None]
        stretch = elongation * fraction * deflection
        if continuation.mode in POLAR:
            # Continue the opposing-ray cubic around both sides of the plume.
            # Its normalized angular factor is one upwind and zero downwind
            # in the far-field tangent plane. The radial coefficient vanishes
            # at the centre and at long range relative to the source scale.
            unresolved = np.asarray(continuation.upwind_variance)[BEARING_INDEX, None]
            spread = unresolved * elongation * core * fraction * (deflection / 2.0) ** 3
            mean = mean - 3.0 * np.log1p(spread)
        # Mixture entries are whole spatial means. Indices within each block
        # keep the same reach, eccentricity and azimuth in posterior packets.
        if continuation.mode == "unweighted-dilution-mixture":
            return np.concatenate((mean, mean - 3.0 * np.log1p(stretch)))
        finite = mean - 3.0 * np.log1p(stretch * (scale / q))
        if continuation.mode == "crosswind-scales" or continuation.mode in POLAR:
            return np.concatenate((mean, finite, mean - 3.0 * np.log1p(stretch)))
        return np.concatenate((mean, finite))
    if continuation.mode not in ("finite-source", "upwind-continuation"):
        return mean
    # Opposing transport can increase geometric dilution. The one-sided cubic
    # matches the value and first two derivatives across the crosswind axis.
    upstream = np.maximum(-along / q, 0.0)
    core_fraction = scale / q
    stretch = (e / (1.0 - e))[:, None] * core_fraction * (1.0 - core_fraction) * upstream**3
    if continuation.mode == "upwind-continuation":
        bearing = np.rint(a * (16.0 / (2.0 * np.pi))).astype(int) % 16
        stretch *= np.asarray(continuation.upwind_variance)[bearing, None]
    return mean - 3.0 * np.log1p(stretch)


def local_kernel(a, b, scale):
    def sphere(xy):
        r2 = np.sum(xy * xy, axis=1)
        R = 6371.007180918
        rim = np.sqrt(np.maximum(0.0, 1 - r2 / (2 * R) ** 2))
        return np.column_stack((xy * rim[:, None], -r2 / (2 * R)))

    d = cdist(sphere(a), sphere(b)) * np.sqrt(3.0) / scale
    return (1 + d) * np.exp(-d)


@lru_cache(maxsize=4)
def heat_weights(power):
    """Wrapped Gaussian with the reference variance and mean-square angular derivative."""
    orders = np.arange(9)
    original = np.r_[1.0, REFERENCE_ORDERS.astype(float) ** (-2.0 * power)]
    variance = original.sum()
    curvature = original @ np.arange(4.0) ** 2 / variance

    def spectrum(scale):
        return np.r_[1.0, 2.0 * np.exp(-0.5 * (scale * orders[1:]) ** 2)]

    def error(scale):
        v = spectrum(scale)
        return v @ orders**2 / v.sum() - curvature

    scale = brentq(error, 0.2, 4.0)
    v = spectrum(scale)
    return np.sqrt(variance * v / v.sum())


def _three_harmonics(angular):
    """Keep the first two modes and pool all higher pointwise variance in the third."""
    return np.column_stack((angular[:, :2], np.linalg.norm(angular[:, 2:], axis=1)))


def _localized_basis(points, radius, rim, amplitude, power, continuation, covariance):
    """Range-local deviations with the dispersed prior's vent-relative variance bound."""
    inner = continuation.inner_radius_km
    r2 = radius[:, None]**2
    step = r2 / (r2 + BANDS**2)
    # Continue the isotropic part smoothly inside the innermost observation.
    boundary = inner**2
    radial = step + (1. - step) * (np.maximum(0., boundary - r2) / (boundary + BANDS**2))**3
    origin = (boundary / (boundary + BANDS**2))**3 / np.sqrt(3.)
    # Overlapping windows, one per radial band. Normalize the sum of squares
    # so moving between two centres does not create a variance trough.
    q = np.hypot(radius, BANDS[0])
    windows = np.exp(-(np.log(q[:, None] / BANDS) / np.log(4.))**2)
    windows /= np.linalg.norm(windows, axis=1, keepdims=True)
    theta = np.arctan2(*points.T)
    taper = radius / np.hypot(q, inner) * rim
    orders = np.arange(9)
    spectrum = np.exp(-.5 * (orders * power / 2.)**2)
    spectrum[1:] *= 2.
    weights = amplitude * np.sqrt(spectrum / spectrum.sum())
    parts = [radial / np.sqrt(3.) - origin, windows * (weights[0] * taper**2)[:, None]]
    factors = np.column_stack([weight * taper**m for m, weight in enumerate(weights[1:], 1)])
    if covariance == "three-harmonic":
        factors = _three_harmonics(factors)
    for m, factor in enumerate(factors.T, 1):
        angular = windows * factor[:, None]
        parts.extend((angular * np.cos(m * theta)[:, None], angular * np.sin(m * theta)[:, None]))
    if continuation.mode == NARROW:
        # A crosswind feature can strengthen and decay on a shorter radial
        # scale than the regional plume. No preferred bearing is prescribed.
        centres = BANDS[2] * 2.**np.arange(1, 5)
        window = np.exp(-np.log2(q[:, None] / centres)**2)
        orders = np.arange(1, 33)
        spectrum = np.exp(-.5 * (orders / 10.)**2)
        taper = radius / np.hypot(radius, np.hypot(BANDS[1], inner)) * rim
        weights = 2. * np.sqrt(spectrum / spectrum.sum())
        factors = weights * taper[:, None]**orders
        if covariance == "three-harmonic":
            factors = _three_harmonics(factors)
            orders = REFERENCE_ORDERS
        angular = window[:, None, :] * factors[:, :, None]
        phase = theta[:, None] * orders
        for wave in (np.cos(phase), np.sin(phase)):
            parts.append((angular * wave[:, :, None]).reshape(len(radius), orders.size * centres.size))
    if continuation.flank is not None:
        amount, features = continuation.flank.terms(points, residual=True)
        # As in the original sparse-flank fit, leave radial increments intact.
        for i in range(2, len(parts)):
            parts[i] *= 1. - amount[:, None]
        parts.append(features)
    delta = np.column_stack(parts)
    delta /= np.sqrt(1. + np.sum(delta**2, axis=1, keepdims=True) / (2. * np.log(INCREMENT_FACTOR)))
    delta[:, :len(BANDS)] += origin
    return np.column_stack((np.full(len(radius), 4.), delta))


def basis(xy, axis, scale, amplitude, power, covariance="wrapped", continuation=Continuation()):
    """Seven cumulative radial transitions with a periodic angular covariance.

    The taper removes the bearing singularity at both poles of the equal-area disk.
    The reference spectrum is a fixed sensitivity with matching local variance.
    """
    points = np.asarray(xy) * [1.0 / axis, axis]
    if continuation.reach is not None:
        points = continuation.reach.transform(points)
    radius = np.linalg.norm(points, axis=1)
    rim = np.sqrt(np.maximum(0.0, 1.0 - (radius / (2.0 * 6371.007180918)) ** 2))
    if continuation.mode in LOCALIZED_MODES:
        if covariance not in ("wrapped", "three-harmonic"):
            raise ValueError(f"Unknown angular covariance {covariance}")
        return _localized_basis(points, radius, rim, amplitude, power, continuation, covariance)
    square = radius[:, None] ** 2
    step = square / (square + BANDS**2) * (amplitude / np.sqrt(3.0))
    h = radius / np.hypot(radius, scale) * rim
    theta = np.arctan2(points[:, 0], points[:, 1])
    if covariance == "wrapped":
        amplitudes = heat_weights(float(power))
        reference_variance = 1.0 + sum(h ** (2 * m) / m ** (2 * power) for m in REFERENCE_ORDERS)
        variance = sum(a * a * h ** (2 * m) for m, a in enumerate(amplitudes))
        match = np.sqrt(reference_variance / variance)
    elif covariance == "three-harmonic":
        amplitudes = np.r_[1.0, REFERENCE_ORDERS.astype(float) ** (-power)]
        match = np.ones_like(h)
    else:
        raise ValueError(f"Unknown angular covariance {covariance}")
    radial = step
    inside = radius < continuation.inner_radius_km
    if inside.any():
        # Quadratic continuation in squared radius matches value and two derivatives
        # at the first observed radius. The directional harmonics retain their taper.
        radial = step.copy()
        boundary = continuation.inner_radius_km**2
        u = square[inside]
        radial[inside] += (
            amplitude / np.sqrt(3.0) * BANDS**2 / (u + BANDS**2)
            * ((boundary - u) / (boundary + BANDS**2)) ** 3
        )
    columns = [np.full((len(points), 1), 4.0), radial * (match * amplitudes[0])[:, None]]
    for m, a in enumerate(amplitudes[1:], 1):
        angular = step * (match * a * h**m)[:, None]
        columns.extend((angular * np.cos(m * theta)[:, None], angular * np.sin(m * theta)[:, None]))
    if continuation.support:
        # Restore only the directional contrast lost by using a long
        # transport scale. The dipole fades over the next band. Higher
        # harmonics decay on the same band used to assess local support.
        local = radius / np.hypot(radius, BANDS[0]) * rim
        for m in REFERENCE_ORDERS:
            length = BANDS[2] if m == 1 else BANDS[1]
            envelope = (length / np.hypot(radius, length))**m
            weight = continuation.support * (local**m - h**m) * envelope / m
            columns.extend((weight * np.cos(m * theta), weight * np.sin(m * theta)))
    if continuation.flank is not None:
        # Preserve the intercept and radial increments. Suppress reflection
        # of the angular residual across the vent in poorly covered sectors.
        amount, features = continuation.flank.terms(points, residual=True)
        angular = np.column_stack(columns[2:]) * (1. - amount[:, None])
        return np.column_stack((*columns[:2], angular, features))
    design = np.column_stack(columns)
    if continuation.mode == DISPERSED:
        # Bound the prior lognormal multiplier of a within-field ratio.
        # In the unsampled central disk the radial terms can be nonzero at the vent.
        origin = np.zeros(design.shape[1])
        origin[0] = 4.0
        boundary = continuation.inner_radius_km**2
        origin[1:1 + len(BANDS)] = amplitude / np.sqrt(3.0) * (boundary / (boundary + BANDS**2))**3
        delta = design - origin
        squared = np.sum(delta**2, axis=1, keepdims=True)
        design = origin + delta / np.sqrt(1.0 + squared / (2.0 * np.log(INCREMENT_FACTOR)))
    return design
