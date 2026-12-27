"""Pluggable training and prediction on the shared observation contract."""

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Protocol

import numpy as np

from ..core.distributions import LogMixture
from ..core.observations import Observations


STEERED = "steered-phase-shapes"
SMOOTH_NARROW = "angular-reach+smooth-narrow"
TRANSPORT_TREND = "angular-reach+transport-trend"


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
    from .wrapped_angular.crosswind import Crosswind
    from .wrapped_angular.gap_thinning import GapThinning
    from .wrapped_angular.report import numerical_checks
    from .wrapped_angular.reach import ProtectedReach
    from .wrapped_angular.trend import TransportTrend

    if isinstance(fit, Crosswind):
        return wrapped_checks(fit.base)
    if isinstance(fit, GapThinning):
        return wrapped_checks(fit.current) and wrapped_checks(fit.control)
    if isinstance(fit, (ProtectedReach, TransportTrend)):
        return wrapped_checks(fit.original) and wrapped_checks(fit.narrow)
    return numerical_checks(fit.detail)["passed"]


def with_transport(model: Model, transport: str) -> Model:
    """Pair an existing wrapped predictor with a named experimental transport prior."""
    from .wrapped_angular import reach
    from .wrapped_angular.geometry import LOCALIZED_MODES
    from .wrapped_angular.packet import FAMILY

    supported = transport in LOCALIZED_MODES and model.name in (FAMILY, reach.FAMILY)
    if not supported and (model.name, transport) != (reach.FAMILY, reach.TREND):
        raise ValueError(f"Unsupported transport {transport} for {model.name}")
    key = "continuation" if model.name == FAMILY else "transport"
    return replace(model, name=f"{model.name}+{transport}",
                   fit=partial(model.fit, **{key: transport}))


def registry(*additional: Model) -> dict[str, Model]:
    """Return a fresh registry. Callers can supply families without changing existing fitters."""
    from . import steered_survey
    from .wrapped_angular import parsimonious, reach
    from .wrapped_angular.geometry import NARROW

    families = (
        Model(STEERED, "Primary single-field Steered Phase Shapes",
              steered_survey.fit, steered_survey.checks),
        Model(parsimonious.NAME, "Second candidate, Regional Reach with gap and flank thinning",
              parsimonious.fit, wrapped_checks),
        Model(SMOOTH_NARROW, "Angular Reach with smooth narrow transport",
              partial(reach.fit, transport=NARROW), wrapped_checks),
        *additional,
    )
    result = {model.name: model for model in families}
    if len(result) != len(families):
        raise ValueError("Model names must be unique")
    return result


def reference_models() -> tuple[Model, ...]:
    """Opt-in comparisons outside the two publication methods."""
    from .wrapped_angular import crosswind, gap_thinning, reach
    from .wrapped_angular.fitting import condition
    from .wrapped_angular.packet import FAMILY

    return (
        Model(crosswind.NAME, "Experimental gap thinning with range-dependent crosswind support",
              crosswind.fit, wrapped_checks),
        Model(gap_thinning.NAME, "Earlier Angular Reach with gap thinning alone",
              gap_thinning.fit, wrapped_checks),
        Model(TRANSPORT_TREND, "Earlier Angular Reach with a protected distal transport trend",
              partial(reach.fit, transport=reach.TREND), wrapped_checks),
        Model(FAMILY, "Historical wrapped angular covariance", condition, wrapped_checks),
        Model(reach.FAMILY, "Original Angular Reach without a transport variant", reach.fit, wrapped_checks),
    )
