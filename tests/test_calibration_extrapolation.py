"""Check geographic classification, paired weights and the fixed study's denominators."""
from math import log

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_extrapolation import (
    STUDY, aggregate, check_pairs, geometry, score,
)


def test_survey_edge_is_distinct_from_a_new_range_and_crosses_the_dateline():
    p = {0: (179., -1.), 1: (-179., -1.), 2: (-179., 1.), 3: (179., 1.),
         4: (180., 0.), 5: (180., 1.2), 6: (-178., 0.), 7: (179., -1.)}
    groups = geometry(p, (180., 0.), [0, 1, 2, 3], [4, 5, 6, 7])
    assert [r["stratum"] for r in groups.values()] == ["inside", "lateral", "radial", "inside"]
    assert groups[5]["to_hull_km"] == pytest.approx(22., abs=.5)
    assert groups[7]["radius_km"] == pytest.approx(groups[7]["farthest_train_km"])
    with pytest.raises(ValueError):
        geometry(p, (180., 0.), [0, 1, 2], [0, 3])


def test_log_ratio_orientation_and_both_interval_endpoints():
    def forecast(p):
        return score(dict(cdf=p, bed_median_cm=2, log_score=-1), 8.)
    assert forecast(.025)["coverage95"] == forecast(.975)["coverage95"] == 1
    assert forecast(1.)["above_upper"] == 1 and forecast(0.)["below_lower"] == 1
    assert forecast(1.)["log_ratio"] == pytest.approx(log(.25))
    with pytest.raises(ValueError):
        forecast(np.nan)
    with pytest.raises(ValueError, match="counts"):
        check_pairs("case", {}, {1: {}}, {"measured": 1})


def test_paired_comparisons_use_common_training_rows_only():
    rows = []
    for case, group, fold, stratum, nll in (
        ("a", "g", 0, "inside", 0.), ("a", "g", 0, "lateral", 2.),
        ("a", "g", 1, "lateral", 100.), ("b", "g", 1, "lateral", 6.),
        ("b", "g", 1, "inside", 0.), ("c", "h", 0, "inside", 2.),
        ("c", "h", 0, "lateral", 4.), ("c", "h", 0, "radial", 9.),
    ):
        rows.append(dict(eruption=case, coordinate_group=group, fold=fold, stratum=stratum,
                         **score(dict(log_score=-nll, bed_median_cm=3, cdf=.8), 1.)))
    _, changes = aggregate(pd.DataFrame(rows))
    out = changes.query("first == 'inside' and second == 'lateral' and metric == 'nll'").iloc[0]
    assert out.common_folds == out.eruptions == 3
    assert out.delta_case == pytest.approx(10./3.)
    assert out.delta_group == pytest.approx(3.)
    assert (out.min_drop_group, out.max_drop_group) == (2., 4.)


def test_followup_reconstructs_the_fold_census_and_all_signed_scores():
    folder = STUDY / "extrapolation"
    sites = pd.read_csv(folder / "sites.csv")
    assert not sites.duplicated(["eruption", "row_id"]).any()
    assert (sites[["below_lower", "above_upper", "coverage95"]].sum(axis=1) == 1).all()
    assert (sites.stratum.eq("radial") == (sites.radius_km > sites.farthest_train_km)).all()
    assert (sites.stratum.eq("inside") == (sites.to_hull_km <= 1e-9)).all()
    folds = pd.read_csv(STUDY / "field/folds.csv").query("design=='geographic'")
    idx = ["eruption", "fold"]
    observed = sites.assign(radial=sites.stratum.eq("radial")).groupby(idx)
    expected = folds.set_index(idx)
    assert (observed.size().reindex(expected.index, fill_value=0) == expected.measured).all()
    assert (observed.radial.sum().reindex(expected.index, fill_value=0) == expected.measured_beyond).all()
    for actual, name in zip(aggregate(sites), ["coverage", "changes"]):
        pd.testing.assert_frame_equal(actual, pd.read_csv(folder / f"{name}.csv"),
                                      rtol=1e-9, atol=1e-10)
