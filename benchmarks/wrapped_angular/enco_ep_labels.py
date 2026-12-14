"""Separate archived label changes from changes introduced by batching.

A zero-eccentricity shape has three identical conditional transport laws. The
two extra dilution labels also have the same prior weight. Track exchanges of
those labels explicitly, without altering the archived or fitted shape IDs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.field import RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import SHAPES, transported_mean
from .enco_ep import posterior, regional
from .enco_ep_benchmark import ARCHIVED, INCOMING, prepare


def equivalent(a, b):
    """Check analytically for the equal-mass, identical-law polar aliases."""
    n = len(SHAPES)
    return (a % n == b % n and SHAPES[a % n][1] == 0.
            and {a // n, b // n} == {1, 2})


def trace(reference, scalar, batch, xy):
    """Compare each changed index with the same-environment scalar control."""
    if len({field.continuation.mode for field in (reference, scalar, batch)}) != 1:
        raise ValueError("Mismatched continuation modes")
    for j, (old, s, b) in enumerate(zip(reference.groups, scalar.groups, batch.groups, strict=True)):
        if old.design != s.design or s.design != b.design:
            raise ValueError("Group design changed")
        np.testing.assert_array_equal(old.index, s.index)
        np.testing.assert_array_equal(s.index, b.index)
        selected = np.flatnonzero((s.shape != old.shape) | (b.shape != old.shape))
        if not len(selected):
            continue
        law = transported_mean(xy, scalar.axis, s.design[0], scalar.continuation)
        prior = scalar.continuation.log_shape_prior
        for i in selected:
            a_id, s_id, b_id = (int(g.shape[i]) for g in (old, s, b))
            reach, e, _ = SHAPES[a_id % len(SHAPES)]
            yield dict(group=j, draw=old.index[i], archived_shape=a_id, scalar_shape=s_id, batched_shape=b_id,
                       reach_km=reach, eccentricity=e,
                       equal_law=equivalent(a_id, b_id), equal_priors=prior[a_id] == prior[b_id],
                       log_field_error=np.max(np.abs(law[a_id]-law[b_id])),
                       beta_error_archive=np.max(np.abs(s.beta[i]-old.beta[i])),
                       beta_error_batch=np.max(np.abs(s.beta[i]-b.beta[i])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--incoming", type=Path, default=Path("data/inputs"))
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--case", action="append", choices=ARCHIVED+tuple(INCOMING))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for slug in args.case or ("hudson-1991",):
        identity, work, _, field, _, domain, coords = prepare(slug, args.root, args.incoming, args.packets)
        with using_numerics("reference"):
            current = regional.Posterior.fit(work.data, domain.vent_latitude, continuation=work.continuation)
        scalar = RegionalField.from_fit(current)
        batch = RegionalField.from_fit(posterior(work))
        changes = [dict(**identity, **row) for row in trace(field, scalar, batch, coords["mixed"])]
        print(slug, len(changes), flush=True)
        if changes:
            pd.DataFrame(changes).to_csv(args.output / (slug+"-labels.csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
