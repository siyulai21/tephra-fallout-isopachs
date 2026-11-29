"""Evaluate the four current volume rules on observation-only, frozen synthetic survey networks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.packet import MapView
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from src.empirical_isopach.models.wrapped_angular.report import digest
from src.empirical_isopach.thickness_area.contours import rank_table, select_ranks
from src.empirical_isopach.thickness_area.estimates import DIRECT, FAMILIES, fit_band
from src.empirical_isopach.visualization.deposit_field import sample_field


def trial(directory):
    identity = json.loads((directory / "identity.json").read_text())
    path = directory / "observations.npz"
    assert digest(path) == identity["frozen_input_npz_sha256"]
    with np.load(path) as f:
        data = Observations(**dict(f))
    # Synthetic networks contain no mapped source unit. Truth labels and volumes are
    # opened for comparison only after ranking, fitting and integrating all four methods.
    regional = RegionalField.from_fit(Posterior.fit(data, 0.0))
    field = sample_field(MapView(Deposit(regional, None, None), 0.0), data, 0.0)
    ranks, direct, _ = rank_table(field, data)
    ix = select_ranks(ranks, 0.5)
    screen = "survey-majority"
    if not len(ix):
        ix, screen = select_ranks(ranks, 0.0), "site-brackets-only"
    rows = [dict(method=DIRECT, volume_km3=direct)]
    if len(ix):
        laws, _, _ = fit_band(ranks.iloc[ix], np.sqrt(np.pi) * field.radii[-1], 0.0)
        rows.extend(dict(method=r["method"], volume_km3=r["volume_km3"]) for r in laws)
    else:
        screen = "no supported band"
        rows.extend(dict(method=name, volume_km3=np.nan) for name in FAMILIES)
    output = []
    for label, truth in zip(identity["truth_labels"], identity["truth_volume_km3"], strict=True):
        for r in rows:
            output.append(
                dict(
                    network=directory.name,
                    input_sha256=digest(path),
                    truth=label,
                    truth_km3=truth,
                    held_from_fit=True,
                    source_sites=0,
                    screen=screen,
                    eligible_ranks=len(ix),
                    **r,
                    ratio_to_truth=r["volume_km3"] / truth,
                )
            )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs", type=Path, default=Path("comparisons/wrapped-angular-covariance/known-inputs")
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for path in sorted(args.inputs.glob("*/identity.json")):
        rows.extend(trial(path.parent))
        print(path.parent.name, flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
