"""Independent checks of repeated positions and aggregation across related surveys."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_overlap import components, group_scores, position_groups, repeated_sites
from benchmarks.wrapped_angular.calibration_runs import STUDY


def test_components_follow_indirect_links_and_preserve_singletons():
    result = components(["d", "b", "a", "c"], [{"b", "c"}, {"b", "a"}])
    assert result == dict(a="a", b="a", c="a", d="d")


def test_site_matching_rules_separate_serialization_and_geodesic_tolerance():
    raw = {}
    for i, lat in enumerate(("31.615681", "31.615680999999999", "31.615682", "31.6158")):
        key = Decimal("130.820019"), Decimal(lat)
        raw[key] = [dict(eruption=f"site-{i}", row_id=i, geographic_fold=i, longitude=str(key[0]),
                         latitude=str(key[1]))]
    grouped = position_groups(raw)
    assert [len(locations) for locations in grouped.values()] == [4, 3, 2]
    ties = list(repeated_sites(grouped))
    assert len(ties) == 3 and ties[0]["span_m"] == pytest.approx(.111, abs=.001)
    assert ties[0]["cases_decimal"] == 1 and ties[0]["cases_binary64"] == 2 and ties[0]["cases_metre"] == 3
    raw[next(iter(raw))].append(dict(eruption="site-0", row_id=14, geographic_fold=2))
    with pytest.raises(ValueError, match="crosses geographic folds"):
        list(repeated_sites(position_groups(raw)))


def test_shared_position_counts_and_paired_weighting():
    folder = STUDY / "overlap"
    groups = pd.read_csv(folder / "groups.csv")
    paired = pd.read_csv(STUDY / "field/outer-pairs.csv")
    positions = pd.read_csv(folder / "positions.csv")
    precision = pd.read_csv(folder / "precision.csv")
    assert sum(groups.shared_positions) == len(positions.loc[positions.cases_binary64 > 1])
    assert positions.loc[positions.cases_metre > 1].position.nunique() == precision.iloc[-1].repeated_across_cases
    data = groups.merge(paired, on=["eruption", "input_sha256"], validate="one_to_one")
    derived = pd.DataFrame(group_scores(data))
    expected = pd.read_csv(folder / "sensitivity.csv")
    pd.testing.assert_frame_equal(derived, expected, atol=1e-10, rtol=1e-10)
    row = expected.query("metric == 'nll' and weights == 'blocks' and grouping == 'coordinate_group'").iloc[0]
    assert row.groups == 21
    assert np.mean(data.groupby("coordinate_group").delta_nll.mean()) == pytest.approx(row.delta)
