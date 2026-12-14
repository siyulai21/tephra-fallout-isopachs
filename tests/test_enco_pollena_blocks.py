"""Independent grouping and Gaussian conditioning checks at connected sites."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_pollena_blocks import (
    Removal, connected, membership, perturb, removals,
)
from benchmarks.wrapped_angular.enco_pollena_components import one_step
from benchmarks.wrapped_angular.enco_pollena_fraction_study import (
    INPUT, NAMES, digest, training, validate_block,
)
from src.empirical_isopach.core.observations import Observations


def test_distance_threshold_chains_and_unique_ids():
    data = pd.DataFrame(dict(source_id=[8, 7, 2, 12, 4], utm33n_e_m=[0., 100., 200., 300.1, 305.],
                             utm33n_n_m=[1.]*5))
    grouped, edges = connected(data)
    np.testing.assert_array_equal(grouped.cluster, [2, 2, 2, 4, 4])
    np.testing.assert_allclose(sorted(edges.distance_m), [4.9, 100., 100.])
    data.loc[1, "utm33n_e_m"] = 0.
    with pytest.raises(ValueError):
        connected(data)


def test_known_connected_sets_exclude_every_reading_and_share():
    rows = pd.read_csv(STUDIES/"enco-pollena-components"/"joins.csv")
    grouped, edges = membership(rows)
    assert edges.distance_m.max() <= 100. and edges.distance_m.min() > 0.
    sites = grouped[grouped.group == "complete"]
    for panel, counts in ((sites, [(8, 8)]), (grouped, [(1, 2), (8, 12), (1, 5)])):
        n = len(panel)
        ids = panel.fitting_row.to_numpy()[::-1]
        d = Observations(xy=np.zeros((n, 2)), log_value=np.zeros(n), log_sd=np.ones(n),
                         row_ids=ids, censored=np.zeros(n, bool), lower_censored=np.zeros(n, bool))
        targets, blocked = removals(d, panel, sites)
        assert [(len(x.complete), len(x.held)) for x in blocked] == counts
        np.testing.assert_array_equal(d.row_ids[targets], sites.fitting_row)
        assignment = panel.set_index("fitting_row").cluster
        for b in blocked:
            assert (assignment.loc[d.row_ids[b.held]] == b.cluster).all()
            assert not (assignment.loc[d.row_ids[b.known]] == b.cluster).any()
            assert np.intersect1d(targets[b.complete], b.known).size == 0


def test_grouped_forecast_matches_independent_single_site_inverse():
    rng = np.random.default_rng(472)
    x = rng.normal(size=(20, 7))
    cov = x@x.T+.07*np.eye(len(x))
    means = rng.normal(size=(20, 20))
    y = rng.normal(size=20)
    group = np.array([2, 7, 19])
    known = np.setdiff1d(np.arange(len(x)), group)
    item = Removal(1, np.array([2, 3]), group, known)
    targets = group[:2]
    score, mu, covariance = perturb(targets, item, y, means, cov)
    for j, t in enumerate(targets):
        subset = np.r_[known, t]
        value, m, var = one_step(len(subset)-1, y[subset], means[:, subset],
                                  cov[np.ix_(subset, subset)])
        np.testing.assert_allclose(score, value, rtol=1.e-11, atol=1.e-11)
        np.testing.assert_allclose(mu[:, j], m, rtol=1.e-11, atol=1.e-11)
        np.testing.assert_allclose(covariance[j, j], var, rtol=1.e-11, atol=1.e-11)


def test_each_resumed_block_requires_exact_forecast_and_diagnostic_ids(tmp_path):
    rows = pd.read_csv(STUDIES/"enco-pollena-components"/"joins.csv")
    groups, _ = membership(rows)
    complete = groups[groups.group == "complete"].reset_index(drop=True)
    mode = "test"
    for panel, sites in (("complete", complete), ("with_minima", groups)):
        for tag in ("site", "connected"):
            plan = pd.DataFrame([training(panel, sites, complete, tag, k)[2] for k in range(37)])
            plan["reuse"] = (tag == "connected") & (plan.omitted_ids == plan.evidence_id)
            altered = plan[~plan.reuse]
            assert len(altered) == (37 if tag == "site" else 8 if panel == "complete" else 10)
            for diagnostic in (False, True):
                chosen = altered
                if diagnostic:
                    chosen = plan.iloc[[0, 18, 36]] if tag == "site" else altered.drop_duplicates("cluster")
                frame = pd.DataFrame([
                    dict(panel=panel, mode=mode, withholding=tag, observed_part=arm,
                         evidence_id=target, law=law, input_sha256=INPUT)
                    for target in chosen.evidence_id for arm in ("main", "ash")
                    for law in ((None,) if diagnostic else NAMES)
                ])
                validate_block(frame, plan, panel, mode, tag, diagnostic)
                frame.loc[0, "evidence_id"] = "DV472-000"
                with pytest.raises(ValueError):
                    validate_block(frame, plan, panel, mode, tag, diagnostic)
    paths = [tmp_path/"forecasts", tmp_path/"checks"]
    for path in paths:
        path.write_text(path.name)
    old = digest(paths)
    paths[1].write_text("changed")
    assert digest(paths) != old
