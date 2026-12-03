"""Training-only evidence for the two wrapped transport means on identical regional observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.conditioning import correction
from src.empirical_isopach.models.wrapped_angular.fitting import source_for, source_mask, regional_source
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, SCALES, NOISES
from src.empirical_isopach.models.wrapped_angular.regional import SourceField, GEOMETRIES
from src.empirical_isopach.models.wrapped_angular.validation import partitions


def regional_evidence(data, latitude, source, mode):
    outer = data.subset(~source_mask(data.xy, source))
    axis = EarthDomain.wgs84(latitude).axis_scale
    geometry = Continuation.from_training(mode, data.xy, axis, outer.xy)
    candidate = SourceField(outer, latitude, "wrapped", geometry)
    prior = geometry.log_shape_prior
    # The production screen retains 0.99999 of preliminary mass. Use its
    # correlated-bound evidence and the two public importance scrambles.
    terms = [
        state["logz"] + np.log(candidate.groups[gi].prior) + prior[j] for gi, j, state in candidate.parts
    ]
    seeds = (176989, 817849) if outer.censored.any() else (176989,)
    adjustments = [correction(candidate, 12, seed)[2] for seed in seeds]
    correction_values = [a["log_evidence_correction"] for a in adjustments]
    return float(
        logsumexp(terms)
        - np.log(len(SCALES) * len(NOISES) * len(GEOMETRIES))
        + logsumexp(correction_values)
        - np.log(len(seeds))
    )


def compare(record):
    data, meta = audited_data(record["path"])
    lat = meta["vent_lonlat"][1]
    source = regional_source(source_for(meta, data), "crosswind-polar")
    training = [("full", -1, data)]
    for design in ("geographic", "quadrants", "distal"):
        training.extend(
            (design, k, train)
            for k, train, test in partitions(data, meta, record["path"], design)
            if train is not None and len(train.xy) and len(test.xy)
        )
    rows = []
    for design, fold, train in training:
        a, b = (regional_evidence(train, lat, source, mode) for mode in ("crosswind-polar", "two-reach"))
        rows.append(
            dict(
                eruption=record["slug"],
                design=design,
                fold=fold,
                input_sha256=meta["input_sha256"],
                training_sites=len(train.xy),
                released_log_evidence=a,
                two_reach_log_evidence=b,
                two_reach_probability=np.exp(b - np.logaddexp(a, b)),
            )
        )
        print(record["slug"], design, fold, round(b - a, 3), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", choices=[d["slug"] for d in datasets()])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = next(d for d in datasets() if d["slug"] == args.slug)
    compare(record).to_csv(args.output, index=False)
