"""Analytic controls on alternative normalizations, repeated designs and two-point claims."""

import numpy as np

from benchmarks.wrapped_angular.calibration_design import EARTH, FIELDS, SCATTER, SEEDS
from benchmarks.wrapped_angular.calibration_identifiability import (
    FACTORS, alternative, arms, consequences, limits, pair, radial_volume, sources,
)


def test_fixed_amplitude_and_disk_volume():
    sources()
    base = FIELDS["diffuse"][-1]
    for factor in FACTORS:
        new = alternative(factor)
        np.testing.assert_allclose(new.log_cm(0., 0.), base.log_cm(0., 0.), atol=1.e-12)
        np.testing.assert_allclose(radial_volume(new), new.volume, rtol=1.e-12)
        r = np.array([0., 14., 61., 1234., EARTH.rho_max])
        np.testing.assert_allclose(new.log_cm(r, .28)-base.log_cm(r, .28),
                                   r*(1.-1./factor)/base.scale, atol=1.e-12)


def test_detection_dependent_arms_inherit_the_full_information_bound():
    mu, nu, masks, _ = pair(2., SEEDS[0])
    observations = dict(arms(mu, nu, masks))
    for arm, (x, y, sd, low, high) in observations.items():
        assert sd == SCATTER and len(x) == len(y) == (72 if arm in masks else 96)
        assert bool(np.isfinite(low)) == (arm != "uncensored")
        assert bool(np.isfinite(high)) == (arm == "capped")
    original = [dict(factor=2., layout=SEEDS[0], arm="inspected", analytic_ceiling=.62, refined_ceiling=.44)]
    pairs = [dict(factor=2., absolute_log_ratio=.85)]
    examples = list(consequences(original, pairs, True))
    assert len(examples) == 8
    assert {r["arm"] for r in examples} == {"inspected", "count-control", "detected", "combined"}
    assert {r["information"] for r in examples} == {"inspected"}
    assert all(r["tv_ceiling"] == (.62 if r["method"] == "analytic" else .44) for r in examples)


def test_statistical_limits_at_either_extreme():
    for tv in (0., .4, .9, 1.):
        bounds = limits(np.log(4.), tv)
        assert bounds["threshold_factor"] == 2.
        assert bounds["worst_error_probability"] == (1.-tv)/2.
        assert bounds["both_covered_probability"] == max(0., .9-tv)
        assert bounds["expected_log_width"] == np.log(4.)*max(0., .9-tv)
