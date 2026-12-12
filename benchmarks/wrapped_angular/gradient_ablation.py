"""Factorial full-data sensitivity for the three motivating deposits, outside the catalogue."""

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import regional
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import SOURCE_GRADIENT, TILT_ONLY, Continuation
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from .gradient_probes import CASES, distal_probe, probe


def ablate(slug):
    data, meta = audited_data(resolve_dataset(slug))
    lat = meta["vent_lonlat"][1]
    axis = EarthDomain.wgs84(lat).axis_scale
    geometry = Continuation.from_training(SOURCE_GRADIENT, data.xy, axis)
    # These are diagnostic interventions, never modes selected for an eruption.
    for name in ("gradient only", "scatter only"):
        mode = replace(geometry, mode=TILT_ONLY) if name == "gradient only" else replace(geometry, gradient=0.)
        fit = regional.Posterior.fit(data, lat, continuation=mode)
        field = RegionalField.from_fit(fit)
        dep = Deposit(field, None, field.coherent())
        yield dict(slug=slug, input_sha256=meta["input_sha256"], component=name,
                   passed=numerical_checks(fit.detail)["passed"], **probe(dep), **distal_probe(slug, dep))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for slug in reversed(CASES):
        for result in ablate(slug):
            print(slug, result["component"], result.get("rebound_cm"), flush=True)
            rows.append(result)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.10g")
