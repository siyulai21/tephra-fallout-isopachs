"""Pluggable training and prediction on the shared observation contract."""

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from ..core.distributions import LogMixture
from ..core.observations import Observations


class FittedField(Protocol):
    """Return natural-log cm marginals on the source-centred WGS84 LAEA chart.

    noise=False requests latent thickness. With noise=True include bed scatter
    and the requested site's known log standard deviation exactly once.
    """

    def distribution(self, xy: np.ndarray, noise: bool = False, log_sd=0.) -> LogMixture: ...


@dataclass(frozen=True)
class Model:
    name: str
    description: str
    fit: Callable[[Observations, float], FittedField]  # training rows, vent latitude
    check: Callable[[FittedField], bool] | None = None


def wrapped_checks(fit):
    from .wrapped_angular.report import numerical_checks

    return numerical_checks(fit.detail)["passed"]


def registry(*additional: Model) -> dict[str, Model]:
    """Return a fresh registry. Callers can supply families without changing existing fitters."""
    from . import directional, log_radius, overlap, settling
    from .wrapped_angular import anchored, flank, reach
    from .wrapped_angular.fitting import condition
    from .wrapped_angular.packet import FAMILY

    families = (
        Model(FAMILY, "All-site wrapped angular covariance with all-bearing continuation", condition, wrapped_checks),
        Model(settling.FAMILY, "Experimental first-passage advection, diffusion and settling", settling.fit, settling.check),
        Model(flank.FAMILY, "Experimental wrapped thinning across sparsely observed flanks", flank.fit, wrapped_checks),
        Model(reach.FAMILY, "Experimental wrapped radial deformation across angular gaps", reach.fit, wrapped_checks),
        Model(anchored.FAMILY, "Experimental wrapped continuation beyond sampled sectors", anchored.fit, wrapped_checks),
        Model(log_radius.FAMILY, "Experimental Gaussian process on log radius and bearing", log_radius.fit, log_radius.check),
        Model(directional.FAMILY, "Directional thinning with local angular covariance and gap adjustment", directional.fit, directional.check),
        Model(overlap.FAMILY, "Experimental Gaussian process with widening spatial footprints", overlap.fit, overlap.check),
        *additional,
    )
    result = {model.name: model for model in families}
    if len(result) != len(families):
        raise ValueError("Model names must be unique")
    return result
