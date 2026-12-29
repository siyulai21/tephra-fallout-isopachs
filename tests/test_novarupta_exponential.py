"""Controls for whole-column volume in the Novarupta exponential comparison."""
import csv
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks import novarupta_exponential as tails
from src.empirical_isopach.visualization.deposit_field import PolarField


@pytest.mark.parametrize("level", [2., 1., .1, .01])
def test_exponential_uses_finite_area_and_excludes_thick_bases(level):
    # T = 2 exp(-x+3), with x in [3, 6]. The 0.1 cm level nearly reaches the rim.
    x = min(6., 3. + log(2. / level))
    area, volume = tails.distal(3., 2., 1., 6., level)
    assert area == pytest.approx(x**2)
    assert volume == pytest.approx(quad(lambda u: 4.e-5 * u * exp(3. - u), x, 6.)[0], abs=1.e-14)


@pytest.mark.parametrize("level", [1., .1, .01])
def test_strict_cutoff_and_clipped_rays(level):
    r = np.array([0., 1., 2., 3.])
    plateau = np.full((4, 8), np.log10(level))
    assert tails.grid_below(PolarField(r, plateau, 1.), level, 4) == 0.
    # First and final half-kilometre below cutoff, with a thick plateau between.
    grid = PolarField(r, plateau + np.array([-1., 1., 1., -1.])[:, None], 1.)
    expected = 2.e-5 * pi * quad(lambda s: s * level * 10**(2*s-1), 0., .5)[0]
    expected += 2.e-5 * pi * quad(lambda s: s * level * 10**(5-2*s), 2.5, 3.)[0]
    assert tails.grid_below(grid, level, 4) == pytest.approx(expected, abs=1.e-14)
    low, high = tails.corner_limits(grid, level)
    assert low <= expected <= high


def test_anchor_below_one_keeps_an_extra_mapped_band():
    from benchmarks.wrapped_angular import wrapped_records
    from benchmarks.wrapped_angular.survey_extent import case_result
    from src.empirical_isopach.core.catalog import datasets

    record, = [r for r in wrapped_records(datasets()) if r["slug"] == "b-tm"]
    survey = case_result(record)
    row = next(r for r in tails.compare(survey) if r["principal"])
    assert row["anchor_cm"] < 1.
    folder = tails.packet("b-tm") / "volume-methods"
    with (folder / "contour-selection.csv").open() as f:
        core = {float(c["thickness_cm"]): float(c["enclosed_km3"]) for c in csv.DictReader(f)}
    with (folder / "volume-methods.csv").open() as f:
        tail = next(float(m["distal_km3"]) for m in csv.DictReader(f)
                    if m["principal"] == "True" and m["method"] == tails.METHOD)
    assert tail < row["direct_thin_km3"] < row["exponential_thin_km3"]
    retained = core[row["anchor_cm"]] - core[1.]
    assert row["exponential_thin_km3"] == pytest.approx(tail + retained)


def test_novarupta_volume_split_and_fixed_footprint():
    with (tails.HOME / "exponentials.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["principal"] == "True" and r["eruption"] == tails.CASE)
    with (tails.HOME / "thin-thresholds.csv").open() as f:
        one = next(csv.DictReader(f))
    x1 = sqrt(float(row["direct_area_km2"]))
    rate = float(row["rate_per_km"])
    # The area beyond Earth makes a negligible contribution at this decay rate.
    assert float(one["translated_km3"]) == pytest.approx(2.e-5 * (x1 + 1/rate) / rate, rel=1.e-9)
    assert float(one["direct_km3"]) == pytest.approx(float(row["direct_thin_km3"]))
    assert float(one["archived_slope_km3"]) == pytest.approx(float(row["exponential_thin_km3"]))
    assert float(one["secant_km3"]) < float(one["direct_lower_km3"])
