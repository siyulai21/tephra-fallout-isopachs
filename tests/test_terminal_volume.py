"""Field support and the boundary between mapped and extrapolated columns."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from src.empirical_isopach.thickness_area.terminal import (
    segmented_estimate, single_field_band, terminal_band, terminal_estimate,
)


def ranks(n=13):
    rank = np.arange(n)
    x = 100. - rank * 5.
    return pd.DataFrame(dict(rank=rank, area_km2=x**2, sqrt_area_km=x, thickness_cm=2.**(rank/4),
                             enclosed_km3=1., thicker_sites=3, thinner_sites=3,
                             area_refinement=.01, perimeter_in_hull=.3, reaches_earth_rim=False))


def test_anchor_replaces_the_tail_and_recovers_known_exponential_on_finite_earth():
    table = ranks()
    v = terminal_estimate(table, 500.)
    rate = np.log(2)/20
    expected = quad(lambda x: 2e-5*x*np.exp(-rate*(x-100.)), 100., 500.)[0]
    assert v["outer_cm"] == 1. and v["ranks"] == 9
    assert v["rate_per_km"] == pytest.approx(rate)
    assert v["volume_km3"] == pytest.approx(1.+expected)
    assert v["one_octave_km3"] == pytest.approx(v["volume_km3"])
    # No leverage from proximal points outside the terminal window.
    table.loc[9:, "thickness_cm"] *= 100
    assert terminal_estimate(table, 500.) == v


def test_terminal_prefers_first_qualified_run_and_cannot_cross_disconnected_ranks():
    table = ranks()
    table.loc[5, "reaches_earth_rim"] = True
    assert terminal_band(table)[1].tolist() == list(range(5))
    table.loc[2, "area_refinement"] = .051
    assert terminal_band(table)[1].tolist() == list(range(6, 13))
    table.loc[6:, "perimeter_in_hull"] = .12
    assert terminal_band(table)[0] == "limited-perimeter"
    table.loc[6:, "perimeter_in_hull"] = 0.
    assert terminal_band(table)[0] == "sparse-brackets"
    table.loc[9:, "thinner_sites"] = 0
    assert terminal_estimate(table, 500.)["screen"] == "short-brackets"
    table.loc[8, "thicker_sites"] = 0
    assert terminal_estimate(table, 500.) is None


def test_unbracketed_or_flat_areas_never_produce_a_volume():
    table = ranks()
    table["area_km2"] = 300.
    assert terminal_estimate(table, 500.) is None
    table = ranks()
    table["thinner_sites"] = 0
    assert terminal_estimate(table, 500.) is None


def test_long_survey_subtitle_stays_inside_volume_chart(tmp_path):
    from matplotlib.image import imread
    from src.empirical_isopach.thickness_area.plots import plate

    target = "Main pumice and overlying fine ash recorded across the peninsula and the distal marine cores"
    presentation = dict(title="A long survey", age="Late Pleistocene", target=target)
    table = ranks()
    profile = table.rename(columns={"area_km2": "direct_area_km2"})
    path = tmp_path / "volume.png"
    plate("test", table, None, [], 500., profile, pd.Series([1.]), path, presentation=presentation)
    pixels = imread(path)
    header = pixels[:pixels.shape[0] // 8, :, :3]
    assert header.min() < .5
    assert header[:, :8].min() > .95 and header[:, -8:].min() > .95


def test_single_field_can_extend_a_strong_band_but_only_contiguously():
    table = ranks()
    table["bounded_thinner_sites"] = 3
    table.loc[:3, "perimeter_in_hull"] = .05
    # Keep the original selection for joint components. The published single
    # survey has evidence to continue another octave.
    assert terminal_estimate(table, 500.)["outer_cm"] == 2.
    extended = segmented_estimate(table, 500.)
    assert extended["screen"] == "extended-perimeter"
    assert extended["outer_cm"] == 1.
    assert extended["bracketed_ranks"] == 13
    for key, value in (("bounded_thinner_sites", 2), ("thicker_sites", 2),
                       ("rank", 0), ("area_km2", 1.), ("perimeter_in_hull", .049),
                       ("area_refinement", .051), ("reaches_earth_rim", True)):
        broken = table.copy()
        broken.loc[2, key] = value
        assert single_field_band(broken)[1].tolist() == list(range(3, 13)), key
    table.loc[:, "perimeter_in_hull"] = .05
    assert single_field_band(table)[0] == "sparse-brackets"
    table.loc[:, "thicker_sites"] = 0
    assert segmented_estimate(table, 500.) is None
