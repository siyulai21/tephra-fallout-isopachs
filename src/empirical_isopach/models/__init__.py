"""Pluggable training and prediction on the shared observation contract."""

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Protocol

import numpy as np

from ..core.distributions import LogMixture
from ..core.observations import Observations


SMOOTH_NARROW = "angular-reach+smooth-narrow"
REGIONAL_OVERLAP = "regional-overlap"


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
    from .wrapped_angular.reach import ProtectedReach
    from .wrapped_angular.trend import TransportTrend

    if isinstance(fit, (ProtectedReach, TransportTrend)):
        return wrapped_checks(fit.original) and wrapped_checks(fit.narrow)
    return numerical_checks(fit.detail)["passed"]


def with_transport(model: Model, transport: str) -> Model:
    """Pair an existing wrapped predictor with a named experimental transport prior."""
    from .wrapped_angular import flank, reach
    from .wrapped_angular.geometry import LOCALIZED_MODES
    from .wrapped_angular.packet import FAMILY

    supported = transport in LOCALIZED_MODES and model.name in (FAMILY, reach.FAMILY, flank.FAMILY)
    if not supported and (model.name, transport) != (reach.FAMILY, reach.TREND):
        raise ValueError(f"Unsupported transport {transport} for {model.name}")
    key = "continuation" if model.name == FAMILY else "transport"
    return replace(model, name=f"{model.name}+{transport}",
                   fit=partial(model.fit, **{key: transport}))


def registry(*additional: Model) -> dict[str, Model]:
    """Return a fresh registry. Callers can supply families without changing existing fitters."""
    from . import directional, log_radius, overlap, settling
    from .wrapped_angular import flank, reach
    from .wrapped_angular.fitting import condition
    from .wrapped_angular.packet import FAMILY

    from .wrapped_angular.geometry import NARROW

    families = (
        Model(f"{reach.FAMILY}+{reach.TREND}", "Primary Angular Reach with a protected distal transport trend",
              partial(reach.fit, transport=reach.TREND), wrapped_checks),
        Model(SMOOTH_NARROW, "Second candidate, Angular Reach with smooth narrow transport",
              partial(reach.fit, transport=NARROW), wrapped_checks),
        Model(FAMILY, "All-site wrapped angular covariance with all-bearing continuation", condition, wrapped_checks),
        Model(settling.FAMILY, "Experimental first-passage advection, diffusion and settling", settling.fit, settling.check),
        Model(flank.FAMILY, "Experimental wrapped thinning across sparsely observed flanks", flank.fit, wrapped_checks),
        Model(reach.FAMILY, "Experimental wrapped radial deformation across angular gaps", reach.fit, wrapped_checks),
        Model(log_radius.FAMILY, "Experimental Gaussian process on log radius and bearing", log_radius.fit, log_radius.check),
        Model(directional.FAMILY, "Directional thinning with local angular covariance and gap adjustment", directional.fit, directional.check),
        Model(overlap.FAMILY, "Experimental Gaussian process with widening spatial footprints", overlap.fit, overlap.check),
        *additional,
    )
    result = {model.name: model for model in families}
    if len(result) != len(families):
        raise ValueError("Model names must be unique")
    return result


def comparison_models() -> dict[str, Model]:
    """Include the two opt-in regional fits without changing the default suite."""
    from . import overlap

    regional = partial(overlap.fit, transverse=overlap.TRANSVERSE)
    return registry(
        Model(REGIONAL_OVERLAP, "Gaussian overlap with an anisotropic regional residual",
              regional, overlap.check),
        Model(REGIONAL_OVERLAP + "+angular-reach", "Angular Reach on the broad overlap process only",
              partial(regional, angular_reach=True), overlap.check),
    )
