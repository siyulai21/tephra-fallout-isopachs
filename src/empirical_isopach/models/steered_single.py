"""A Steered Phase Shapes field, estimated directly from the accepted survey."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from ..core.distributions import Marginals
from ..core.validation import spatial_folds
from . import footprints, phase_budget

NAME = "steered-phase-shapes"


def supported(data):
    """Reported minima can establish geometry for the registered single survey."""
    return footprints.supported(data, minimum_support=True)


def _reconstruct(data, latitude):
    return phase_budget.fit_single(
        data, latitude, transport=True, core=True, minimum_support=not footprints.supported(data))


@dataclass(frozen=True)
class SingleField:
    reconstruction: phase_budget.Reconstruction
    replicates: tuple[phase_budget.Reconstruction, ...]
    minimum_support: bool
    locations: int
    bed_scatter: float

    def median(self, xy):
        return self.reconstruction.logs(xy)[:, 0]

    def distribution(self, xy, noise=False, log_sd=0.):
        """Marginal distribution from the fitted shape and training deletions."""
        centre = self.median(xy)
        means = np.vstack([centre, *(field.logs(xy)[:, 0] for field in self.replicates)])
        # Smooth the finite ensemble with sampling uncertainty in the common
        # thickness offset. The full-data shape has a majority of the weight.
        count = len(self.replicates)
        weights = np.r_[.6, np.full(count, .4/max(count, 1))] if count else np.ones(1)
        variance = np.full_like(means, footprints.LOG2**2/self.locations)
        law = Marginals(weights, means, variance)
        if count:
            law.means += centre - law.quantile(.5)
        if noise:
            law.variances += self.bed_scatter**2 + np.asarray(log_sd)**2
        return law

    def quartiles(self, xy):
        return self.distribution(xy).quantiles([.25, .5, .75])


def fit(data, latitude):
    """Estimate the shape and prediction scatter from training observations alone."""
    if not supported(data):
        raise ValueError("Insufficient spatial support for Steered Phase Shapes")
    reconstruction = _reconstruct(data, latitude)
    labels = spatial_folds(data.xy)
    exact = ~data.censored & ~data.reported_minimum
    replicates, location_errors = [], []
    for label in np.unique(labels):
        train = data.subset(labels != label)
        if not supported(train):
            continue
        replica = _reconstruct(train, latitude)
        replicates.append(replica)
        held = data.subset((labels == label) & exact)
        if len(held.xy):
            errors = np.abs(held.log_value - replica.logs(held.xy)[:, 0])
            inverse = np.unique(held.xy, return_inverse=True, axis=0)[1].ravel()
            location_errors.extend(np.median(errors[inverse == i]) for i in np.unique(inverse))
    scatter = footprints.LOG2
    if len(location_errors) >= 6:
        scatter = max(scatter, float(np.median(location_errors)/ndtri(.75)))
    return SingleField(reconstruction, tuple(replicates), not footprints.supported(data),
                       len(np.unique(data.xy[~data.censored | data.interval], axis=0)), scatter)


def checks(field):
    return (field.locations >= 8 and np.isfinite(field.bed_scatter)
            and all(np.isfinite(item.coefficients).all() and item.reference_km3 is None
                    for item in (field.reconstruction, *field.replicates)))
