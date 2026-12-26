"""Primary catalogue products and their reproducible field definition."""

from ..models import SMOOTH_NARROW, TRANSPORT_TREND, reference_models, registry
from ..models import steered_single
from ..models.wrapped_angular import gap_thinning, parsimonious

MODEL = steered_single.NAME
SECONDARY = parsimonious.NAME
PROTOCOL = "steered-phase-shapes-single-field-v1"
PROTOCOLS = {
    MODEL: PROTOCOL,
    parsimonious.NAME: "angular-reach-regional-flanks-v1",
    gap_thinning.NAME: "angular-reach-gap-thinning-v1",
    SMOOTH_NARROW: "angular-reach-smooth-narrow-v1",
    TRANSPORT_TREND: "angular-reach-transport-trend-v1",
}
LABELS = {
    MODEL: "Steered Phase Shapes",
    parsimonious.NAME: "Angular Reach + gap and flank thinning",
    gap_thinning.NAME: "Angular Reach + gap thinning",
    SMOOTH_NARROW: "Angular Reach + smooth narrow",
    TRANSPORT_TREND: "Angular Reach + transport trend",
}


def predictor(method=MODEL):
    if method not in PROTOCOLS:
        raise ValueError(f"No publication protocol for {method}")
    return registry(*reference_models())[method]
