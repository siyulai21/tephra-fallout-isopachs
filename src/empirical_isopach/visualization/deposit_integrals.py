"""Volume and superlevel area of the same median-thickness surface used to draw the maps."""
import numpy as np
from scipy.special import roots_legendre
from scipy.stats import qmc

from .deposit_field import PolarField


def within_cells(field, levels=(), order=4, angles=4):
    """Integrate the continuous bilinear log10 surface in equal-area polar coordinates.

    At angular quadrature nodes, all radial threshold crossings are linear in log thickness.
    Volume includes material thinner than the lowest drawn contour and all disconnected pieces.
    """
    r = field.radii
    z = getattr(field, "native", field).log10_cm
    levels = [field.native_cm(cm) for cm in levels]
    delta = np.roll(z, -1, axis=1) - z
    radii, weights = roots_legendre(order)
    offsets, bearings = roots_legendre(angles)
    volume = 0.
    areas = np.zeros(len(levels))
    dr = np.diff(r)[:, None]
    for offset, bw in zip((offsets+1)/2, bearings/2, strict=True):
        plane = z + offset*delta
        dz = np.diff(plane, axis=0)
        for pos, weight in zip((radii+1)/2, weights/2, strict=True):
            rho = r[:-1,None] + pos*dr
            logs = plane[:-1] + pos*dz
            if hasattr(field, "native"):
                logs = field.transform(logs)
            thickness = 10.**logs
            volume += bw*weight*np.sum(rho*dr*thickness)
        ray = PolarField(r, plane, field.axis)
        areas += bw*np.array([ray.area(cm) for cm in levels])
    return float(volume * (2*np.pi/z.shape[1]) * 1e-5), areas


def independent_integral(view, domain):
    """Two independent scrambled Sobol evaluations of the original saved field."""
    estimates = []
    for order in (12, 14, 16):
        trials = []
        halves = []
        for seed in (81173, 31991):
            u, v = qmc.Sobol(2, scramble=True, seed=seed).random_base2(order).T
            angle = 2*np.pi*u
            log_span = np.log1p(domain.rho_max/50.)
            radius = 50.*np.expm1(v*log_span)
            xy = np.column_stack((domain.axis_scale*radius*np.sin(angle),
                                  radius*np.cos(angle)/domain.axis_scale))
            weight = 2*np.pi*log_span*radius*(radius+50.)
            terms = 1e-5*weight*10.**view.central(xy)
            trials.append(float(terms.mean()))
            halves.append(float(terms[:len(terms)//2].mean()))
        mean = float(np.mean(trials))
        error = max(np.ptp(trials)/mean, abs(np.mean(halves)/mean-1.))
        estimates.append(dict(points_per_scramble=2**order, km3=trials, half_grid_km3=halves,
                              relative_change=float(error)))
        if error < .01:
            break
    return estimates


def largest_gap(field, sites, order=4):
    """Integrate the median field over the widest sector without a station bearing.

    Sites use physical equal-area east/north km. Distance along a sampled ray
    remains unconstrained outside the survey. An at-vent site has no azimuth.
    """
    points = np.asarray(sites, float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite east/north coordinates")
    off = points[np.any(points != 0., axis=1)]
    if not len(off):
        return None
    turn = 2*np.pi
    az = np.unique(np.arctan2(*off.T) % turn)
    widths = np.diff(np.r_[az, az[0] + turn])
    i = widths.argmax()  # smallest starting bearing on exact ties
    start, width = az[i], widths[i]
    # Split the periodic grid at both bounding rays, including across north.
    cuts = np.unique(np.r_[field.angles, start, az[(i+1) % len(az)], turn])
    span = np.diff(cuts)
    inside = (cuts[:-1] + span/2 - start) % turn < width
    index = cuts * (len(field.angles) / turn)
    j = np.floor(index).astype(int)
    t = index - j
    z = getattr(field, "native", field).log10_cm
    values = ((1-t)*z[:, j % z.shape[1]] + t*z[:, (j+1) % z.shape[1]]) * np.log(10.)
    dr = np.diff(field.radii)
    nodes, weights = roots_legendre(order)
    volume = np.zeros_like(span)
    for position, weight in zip((nodes+1)/2, weights/2, strict=True):
        r = field.radii[:-1] + position*dr
        # At fixed radius log thickness is linear in angle. Its exponential
        # integrates exactly via the logarithmic mean, including level arcs.
        log_cm = (1-position)*values[:-1] + position*values[1:]
        if not hasattr(field, "native"):
            delta = np.abs(np.diff(log_cm, axis=1))
            ratio = np.divide(-np.expm1(-delta), delta, out=np.ones_like(delta), where=delta > 0.)
            mean_cm = np.exp(np.maximum(log_cm[:, 1:], log_cm[:, :-1])) * ratio
        else:
            # The log mean is exact only before the thickness transformation.
            mean_cm = sum(.5*w * 10.**field.transform(
                (.5*(1-u)*log_cm[:, :-1] + .5*(1+u)*log_cm[:, 1:]) / np.log(10.))
                for u, w in zip(nodes, weights, strict=True))
        volume += weight * span * ((r * dr) @ mean_cm) * 1.e-5
    total = volume.sum()
    if not np.isfinite(total) or total <= 0.:
        raise ValueError("Invalid directional volume")
    gap = volume[inside].sum()
    return dict(start_deg=float(np.degrees(start)), width_deg=float(np.degrees(width)),
                gap_km3=float(gap), remainder_km3=float(volume[~inside].sum()), fraction=float(gap/total))
