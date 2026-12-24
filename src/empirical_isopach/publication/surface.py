"""Evaluate the same regional mixture for the map and independent Earth integrals."""

import numpy as np
from scipy.stats import qmc

from ..core.earth import EarthDomain
from ..core.numerics import current_backend
from ..models.review import Median
from ..models.wrapped_angular.crosswind import Crosswind
from ..models.wrapped_angular.gap_thinning import GapThinning, NAME as GAP_THINNING
from ..models.wrapped_angular.reach import ProtectedReach
from ..models.wrapped_angular.trend import TransportTrend
from ..visualization.deposit_field import sample_field
from . import MODEL, PROTOCOLS, predictor


def quantile_integrals(fit, domain, *, power=12, max_power=15):
    """Scrambled equal-area integration of three latent surfaces, in bulk km³."""
    span = np.log1p(domain.rho_max / 50.)
    # Each doubling extends both scrambled sequences without reusing a point.
    engines = [qmc.Sobol(2, scramble=True, seed=s) for s in (81173, 31991)]

    def evaluate(points):
        u, v = points.T
        angle = 2*np.pi*u
        radius = 50.*np.expm1(v*span)
        xy = np.column_stack((domain.axis_scale*radius*np.sin(angle), radius*np.cos(angle)/domain.axis_scale))
        log_cm = np.hstack([fit.distribution(xy[i:i+128]).quantiles([.25, .5, .75])
                            for i in range(0, len(xy), 128)])
        if not np.isfinite(log_cm).all() or np.any(np.diff(log_cm, axis=0) < 0):
            raise ArithmeticError("Unordered or nonfinite latent quantiles")
        terms = 1.e-5*2*np.pi*span*radius*(radius+50.)*np.exp(log_cm)
        return terms

    terms = np.asarray([evaluate(e.random_base2(power)) for e in engines])
    history = []
    while True:
        results = terms.mean(axis=2)
        halves = terms[:, :, :terms.shape[2]//2].mean(axis=2)
        centre = results.mean(axis=0)
        if not np.isfinite(centre).all() or not (centre > 0).all():
            raise ArithmeticError("Invalid volume integral")
        change = np.maximum(np.ptp(results, axis=0)/centre, abs(halves.mean(axis=0)/centre - 1.))
        trial = dict(points_per_scramble=terms.shape[2], km3=results.tolist(),
                     half_grid_km3=halves.tolist(), relative_change=change.tolist())
        if max(change) < .01 or power >= max_power:
            if history:
                trial["earlier_trials"] = history
            return trial
        history.append(trial)
        extra = np.asarray([evaluate(e.random_base2(power)) for e in engines])
        terms = np.concatenate([terms, extra], axis=2)
        power += 1


def product_surface(data, meta, *, path=None, archives=None, method=MODEL):
    """Return a full-mixture grid, fit identity and direct station predictions."""
    latitude = meta["vent_lonlat"][1]
    model = predictor(method)
    fit = model.fit(data, latitude)
    base = fit.base if isinstance(fit, Crosswind) else fit
    gap = base.gap if isinstance(base, GapThinning) else None
    parent = base.current if gap is not None else base
    crosswind = isinstance(parent, ProtectedReach)
    view = Median(fit)
    info = dict(model=method, protocol=PROTOCOLS[method], input_sha256=meta["input_sha256"],
                numerical_backend=current_backend().name, numerical_checks_passed=model.check(fit),
                branch="crosswind" if crosswind else "trend" if isinstance(parent, TransportTrend) else "original")
    if isinstance(fit, Crosswind):
        info["regional_flanks"] = fit.flanks.summary()
    if method in (MODEL, GAP_THINNING):
        info["gap_thinning"] = None if gap is None else {
            "centre_deg": float(np.degrees(gap.centre) % 360),
            "width_deg": float(np.degrees(gap.width)),
        }
    if isinstance(parent, (ProtectedReach, TransportTrend)):
        info["protected_arcs_deg"] = [dict(centre=float(np.degrees(a) % 360), width=float(np.degrees(w)))
                                      for a, w in parent.gaps]
    if crosswind:
        info.update(distal_centres=len(parent.support.far), inner_centres=len(parent.support.near))
    if isinstance(parent, TransportTrend):
        info.update(training_bearings=len(parent.rays), rings_km=parent.rings.tolist())
    field = sample_field(view, data, latitude, n_angles=720 if crosswind else 240)
    direct = view.central(data.xy)
    info["station_max_error_log10_cm"] = float(np.max(np.abs(field.at_xy(*data.xy.T)-direct)))
    if not crosswind and info["station_max_error_log10_cm"] > .002:
        # Check the coarse rays against the continuous predictor, never the observations.
        info["initial_station_error_log10_cm"] = info["station_max_error_log10_cm"]
        field = sample_field(view, data, latitude, n_angles=720)
        info["station_max_error_log10_cm"] = float(np.max(np.abs(field.at_xy(*data.xy.T)-direct)))
    info["quantile_integrals"] = quantile_integrals(fit, EarthDomain.wgs84(latitude))
    if path is not None:
        info["archive"] = probes(path, archives, data, meta, fit)
    return field, info, direct


def probes(path, archives, data, meta, fit):
    """Query the fitted marginals without treating inventory records as data."""
    from ..models.wrapped_angular.report import archive_predictions

    class Latent:
        def quantiles(self, xy, levels):
            return np.hstack([fit.distribution(xy[i:i+128]).quantiles(levels)
                              for i in range(0, len(xy), 128)])

    return archive_predictions(path, archives, data, meta, Latent(), fit)
