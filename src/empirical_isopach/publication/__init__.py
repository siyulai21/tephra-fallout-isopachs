"""Primary catalogue products and their reproducible field definition."""

from ..models import SMOOTH_NARROW, registry
from ..models.wrapped_angular import reach

MODEL = f"{reach.FAMILY}+{reach.TREND}"
PROTOCOL = "angular-reach-transport-trend-v1"
PROTOCOLS = {MODEL: PROTOCOL, SMOOTH_NARROW: "angular-reach-smooth-narrow-v1"}
LABELS = {MODEL: "Angular Reach + transport trend", SMOOTH_NARROW: "Angular Reach + smooth narrow"}


def predictor(method=MODEL):
    if method not in PROTOCOLS:
        raise ValueError(f"No Angular Reach publication protocol for {method}")
    return registry()[method]
