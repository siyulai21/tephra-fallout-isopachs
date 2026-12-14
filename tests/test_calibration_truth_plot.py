"""The illustration uses only fixed surveys and exact radial fractions."""

import numpy as np
from scipy.special import gammaincc

from benchmarks.wrapped_angular.calibration_design import EARTH, FIELDS, SEEDS, layout
from benchmarks.wrapped_angular.calibration_runs import STUDY
from benchmarks.wrapped_angular.calibration_truth_plot import fraction_outside, outer_radii, range_label


def test_outer_rings_are_actual_retained_station_boundaries():
    radii = outer_radii(STUDY / "synthetic/inputs.npz")
    for i, seed in enumerate(SEEDS):
        _, xy, _, _, _ = layout(seed)
        for j, count in enumerate((72, 96)):
            expected = EARTH.rho(xy[:count]).max()
            assert radii[j, i] == expected
    assert np.all(radii[0] < radii[1])


def test_radial_outside_share_against_upper_incomplete_gamma():
    r = outer_radii(STUDY / "synthetic/inputs.npz")
    for shape, pulses in FIELDS.items():
        expected = 0.
        for pulse in pulses:
            beyond_earth = gammaincc(pulse.shape, EARTH.rho_max/pulse.scale)
            tail = gammaincc(pulse.shape, r/pulse.scale)
            expected += pulse.volume * (tail-beyond_earth)/(1.-beyond_earth)
        expected /= sum(p.volume for p in pulses)
        np.testing.assert_allclose(fraction_outside(shape, r), expected, rtol=1.e-12, atol=1.e-15)
    assert range_label(fraction_outside("single", r[1])) == "<0.01%"
    assert min(fraction_outside("diffuse", r[1])) > .45
