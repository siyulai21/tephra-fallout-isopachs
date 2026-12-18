"""Equal-area diagnostics shared by median-field perturbation studies."""

import numpy as np

from src.empirical_isopach.core.earth import earth_cells


def footprint(radius, log_cm, level):
    """Area above a level, integrating all crossings in log thickness vs LAEA radius."""
    y = log_cm - np.log(level)
    if (len(radius) != len(y) or np.any(np.diff(radius) <= 0)
            or not np.isfinite(y).all() or np.any(y[-1] >= 0)):
        raise ValueError("Check radial samples and the outermost boundary")
    # Constant extension inward to the origin. Integrate each linear segment
    # including separated islands. Each angular sample carries 2π/n radians.
    r = np.r_[0., radius][:, None]
    a, b = np.vstack((y[:1], y[:-1])), y
    change = (a >= 0) != (b >= 0)
    t = np.divide(a, a - b, out=np.zeros_like(a), where=change)
    cross = r[:-1] + t * np.diff(r, axis=0)
    low = np.where(a >= 0, r[:-1], cross)
    high = np.where(b >= 0, r[1:], cross)
    return float(np.pi * np.mean(np.sum(high**2 - low**2, axis=0)))


def rings(deposit, domain, edges, rule, seed):
    """Yield lower edge, effective radii, angular log cm and integrated km³ for each band."""
    order, angles, phase = rule
    surface = 0.
    for low, (xy, area) in zip(edges[:-1], earth_cells(domain, edges, order, angles, 8., phase), strict=True):
        y = np.concatenate([deposit.quantiles(xy[i:i+96], [.5], prior_seed=seed)[0]
                            for i in range(0, len(xy), 96)])
        dv = float(np.exp(y) @ area * 1e-5)
        if not np.isfinite(dv):
            raise ArithmeticError("Invalid annular volume")
        surface += area.sum()
        yield low, domain.rho(xy[::angles]), y.reshape(order, angles), dv
    if not np.isclose(surface, np.pi*domain.rho_max**2, rtol=5e-6):
        raise ArithmeticError("Invalid Earth surface integral")
