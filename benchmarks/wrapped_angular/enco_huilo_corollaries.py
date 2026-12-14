"""Interpret exact label restrictions using the completed continuous-volume receipts.

These post hoc implications concern only pairs of exact joint laws. A Gaussian
stored mixture is not the exact posterior restricted to its positive labels.
"""

import argparse
from math import exp, fsum, isfinite, pi
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.earth import EarthDomain
from .enco_huilo_study import EXCLUSION, HISTORY, LAWS


EXACT = LAWS[:-1]
THRESHOLDS = (100., 1.e4, 4.*pi/3.*EarthDomain.wgs84(0.).authalic_radius_km**3)


def inequalities(L, U, A, lo, hi, threshold):
    """Consequences for a parent law and a restriction removing label mass in [lo,hi].

    L bounds the parent mean below. U bounds the conditional survivor mean above.
    A bounds the parent's contribution E[V 1{removed}] below. All volumes are positive.
    """
    if (not all(isfinite(x) for x in (L, U, A, lo, hi, threshold))
            or not 0. < L or not 0. < U or not 0. <= A <= L*(1.+1.e-12)
            or not 0. <= lo <= hi <= 1. or not threshold > 0.):
        raise ValueError("Invalid expectation, probability or threshold")
    survivor = (1.-lo)*U
    removed = max(A, L-survivor, 0.)
    if removed and not hi:
        raise ArithmeticError("Positive contribution from a zero-probability exclusion")
    # Conditioning leaves exactly (1−p) times the survivor mean in the parent.
    # The comparison isolates a small exclusion even when the two marginal
    # expectation brackets overlap and the survivor ceiling is conservative.
    difference = max(L-U, removed-hi*U)
    ratio = max(L/U, 1.-hi+removed/U)
    # r / (r+s) and (r−t)/(r+s), for r>=t, increase with r and decrease with s.
    share = removed/(removed+survivor)
    above_share = max(0., removed-hi*threshold)/(removed+survivor)
    conditional = removed/hi if hi and (removed or lo) else np.nan
    event = hi+(1.-hi)*min(1., U/threshold)
    return dict(threshold_km3=threshold, omitted_mean_term_lower_km3=removed,
                difference_lower_km3=difference, ratio_lower=ratio, strictly_larger=difference > 0.,
                conditional_omitted_mean_lower_km3=conditional, omitted_share_lower=share,
                probability_above_upper=event, share_above_lower=max(0., 1.-threshold/L, above_share),
                share_above_and_omitted_lower=above_share)


def assemble(populations, categories):
    """Use disjoint contributions without subtracting tiny category probabilities."""
    for name, (digest, *_) in HISTORY.items():
        pop = populations[populations.slug == name].reset_index(drop=True)
        labels = categories[categories.slug == name].reset_index(drop=True)
        if (tuple(pop.population) != LAWS or tuple(labels.category) != EXCLUSION
                or set(pop.input_sha256) != {digest} or set(labels.input_sha256) != {digest}):
            raise ValueError("Unexpected exact population definitions")
        parent = pop.iloc[0]
        for i, earlier in enumerate(EXACT):
            g = pop.iloc[i]
            for j in range(i+1, len(EXACT)):
                h = pop.iloc[j]
                lost = labels.iloc[i:j]
                if g.components-h.components != lost.components.sum():
                    raise ValueError("Non-nested label sets")
                if i == 0:
                    lo, hi = h.lost_lower, h.lost_upper
                else:
                    # Posterior mass of the deleted categories relative to deletion plus survivors.
                    a, b = fsum(lost.mass_lower), fsum(lost.mass_upper)
                    lo = a/(a+(1.-h.lost_lower))
                    hi = b/(b+(1.-h.lost_upper))
                mid = fsum(lost.mass_order128)/fsum(labels.mass_order128.iloc[i:])
                if not lo-1.e-12 <= mid <= hi+1.e-12:
                    raise ArithmeticError("Conditional category mass disagrees")
                if not hi and lost.components.sum():
                    raise ArithmeticError("Investigate unrepresented omitted probability")
                term = fsum(lost.floor_km3)*exp(parent.log_evidence_upper-g.log_evidence_upper)
                left = h.lower_km3*exp(h.log_evidence_upper-g.log_evidence_upper)
                np.testing.assert_allclose(term+left, g.lower_km3, rtol=1.e-11, atol=0.)
                for threshold in THRESHOLDS:
                    values = inequalities(g.lower_km3, h.best_upper_km3, term, lo, hi, threshold)
                    yield dict(slug=name, input_sha256=digest, earlier=earlier, later=EXACT[j],
                               parent_floor_km3=g.lower_km3, survivor_ceiling_km3=h.best_upper_km3,
                               sector_contribution_lower_km3=term, omitted_lower=lo, omitted_order128=mid,
                               omitted_upper=hi, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frames = [pd.read_csv(args.input/(k+".csv")) for k in ("populations", "categories")]
    pd.DataFrame(assemble(*frames)).to_csv(args.output, index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
