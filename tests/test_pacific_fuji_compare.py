"""Unit checks for the numerical comparisons used in the Fuji replay."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import ndtri

from benchmarks.pacific_fuji_compare import KM, comparisons, integral_gaps, query
from src.empirical_isopach.core.distributions import Marginals


class SingleGaussian:
    source = None

    @property
    def regional(self):
        return self

    def quantiles(self, points, probabilities):
        return points[:, 0]+ndtri(probabilities[:, None])*points[:, 1]

    def distribution(self, points):
        return Marginals([1.], points[None, :, 0], points[None, :, 1]**2)


def test_raw_log_and_rays():
    labels = ["station", *[f"{k} km" for k in KM]]
    points = np.tile([-900., 1.], (len(labels), 1))
    reference, cdf = query(SingleGaussian(), points)
    assert np.exp(reference).max() == 0
    assert cdf < 1.e-12
    other = reference.copy()
    other[0, 0] += .001
    q = comparisons(reference, other, labels, 1)
    assert q["sites_maximum"] == pytest.approx(.001)
    assert q["worst_label"] == "station" and q["ray_threshold_changes"] == 0
    other[1:, 2] = .01
    q = comparisons(reference, other, labels, 1)
    assert q["ray_threshold_changes"] == 2
    assert q["worst_label"] == labels[2]
    with pytest.raises(ValueError, match="locations"):
        comparisons(reference, other[:, :-1], labels, 1)


def test_each_integration_rule():
    record = dict(radial_order=12, bearings=72, phase=.5, earth_area_km2=100.,
                  volumes_km3=[.2, .4, .6], annulus_quartile_volumes_km3=[[.2, .4, .6]],
                  draw_interval95_km3=[.1, .9], draw_population_medians_km3=[.4],
                  coherent_draws_km3=[[[.2], [.6]]])
    base = dict(probabilities=[.25, .5, .75], annulus_edges_km=[0., 10.],
                farthest_station_radius_km=5., rules=[record, deepcopy(record)],
                volumes_km3=[.2, .4, .6], passed=True, relative_refinement=[0., 0., 0.])
    other = deepcopy(base)
    other["rules"][0]["annulus_quartile_volumes_km3"][0][0] += .01
    other["rules"][1]["coherent_draws_km3"][0][0][0] += .02
    result = integral_gaps(base, other)
    assert result["relative_maps"] == pytest.approx(.05)
    assert result["relative_bank"] == pytest.approx(.1)
    assert result["relative_final"] == 0
    other["rules"][1]["phase"] = .25
    with pytest.raises(ValueError, match="Rule identity"):
        integral_gaps(base, other)
