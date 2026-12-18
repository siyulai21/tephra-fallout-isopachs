"""Identity, support and information controls for the early-unit comparison."""
from hashlib import sha256

import numpy as np
import pandas as pd

from benchmarks import st_vincent_phase_gaps as study
from benchmarks.st_vincent_crossed import crossed, effects


def test_every_group_member_defines_the_buffer():
    sites = study.survey()
    assert (len(sites), sites.pair.sum(), (sites.near & sites.pair).sum()) == (72, 58, 24)
    assert sites.loc[28, "u1"] == .4 and study.survey("printed28").loc[28, "u1"] == 4.
    seen = {1000: [], 4000: []}
    for group, gap, train, test in study.folds(sites):
        seen[gap].extend(test)
        d2 = ((study.points(sites)[:, None]-study.points(sites.loc[test]))**2).sum(axis=2)
        np.testing.assert_array_equal(train, sites.index[(d2 > gap**2).all(axis=1)])
        if group == 12 and gap == 4000:
            assert len(test) == 10 and sites.pair.loc[train].sum() == 29
            assert ((d2[:, 0] > gap**2) & sites.pair).sum() > 29
    for targets in seen.values():
        np.testing.assert_array_equal(sorted(targets), sites.index[sites.pair])
    assert len(list(study.folds(study.survey("omit28")))) == 36


def test_hidden_companions_do_not_enter():
    sites = study.survey()
    _, _, train, test = next(study.folds(sites))
    masked = sites.copy()
    masked.loc[masked.near, "u2"] = 200.
    # Swap distal components without changing their total.
    far = ~masked.near & masked.pair
    masked.loc[far, ["u1", "u2"]] = masked.loc[far, ["u2", "u1"]].to_numpy()
    for panel in ("u1", "omit", "literal1"):
        _, a = study.observations(sites, train, test, panel)
        _, b = study.observations(masked, train, test, panel)
        np.testing.assert_array_equal(a, b)
        assert np.isnan(a[:, -len(test):]).all()
        assert (np.isfinite(a[:, :-len(test)]).sum(axis=0) == 1).all()
    _, changed = study.observations(masked, train, test, "u2")
    _, original = study.observations(sites, train, test, "u2")
    assert not np.array_equal(changed, original, equal_nan=True)


def test_score_deletion_and_group_weighting(monkeypatch):
    monkeypatch.setattr(study, "CONTRASTS", [("new", "old")])
    rows = []
    for i, gain in enumerate((.2, .2, -.1, -.05)):
        for panel, value in [("old", 1.), ("new", 1.-gain)]:
            rows.append(dict(case="trial", gap_m=1000, group=max(i, 1), id=i, panel=panel,
                             sum_loss=value, ratio_loss=1.))
    result = study.compare(pd.DataFrame(rows))
    np.testing.assert_allclose(result.gain, [(.2-.1-.05)/3., 0.])
    np.testing.assert_allclose(result.by_site, [.0625, 0.])
    np.testing.assert_allclose(result.min_deleted, [-.075, 0.])
    assert not result.passes.any()


def test_independent_exclusion_and_order_effects():
    sites = study.survey()
    for _, p, s, train, test in crossed(sites):
        d2 = ((study.points(sites)[:, None]-study.points(sites.loc[test]))**2).sum(axis=2)
        np.testing.assert_array_equal(train, sites.index[d2.min(axis=1) > np.where(sites.near, p, s)**2])
    # At one group use gains D11=0, D41=1, D14=3, D44=9.
    rows = []
    for p, s, gain in [(1, 1, 0.), (4, 1, 1.), (1, 4, 3.), (4, 4, 9.)]:
        for panel in ["omit"]+[f"{m}_u{u}" for m in ("joint", "first", "fractions") for u in (1, 2)]:
            rows.append(dict(phase_gap_m=p*1000, sum_gap_m=s*1000, group=1, panel=panel,
                             sum_loss=10. if panel == "omit" else 10.-gain))
    result = effects(pd.DataFrame(rows))
    np.testing.assert_allclose(result.phase_mean, 3.5)
    np.testing.assert_allclose(result.sum_mean, 5.5)
    np.testing.assert_allclose(result.interaction, 5.)


def test_predictions_against_independent_midpoint_grid():
    grid = study.OUT/"grid.csv"
    assert sha256(grid.read_bytes()).hexdigest() == "06c44c4336dc8cbfa4ae5deb1bf631690fea44b2113985b7ee6946c24ea9f8bd"
    reference = pd.read_csv(grid).set_index(["gap_m", "near", "law", "S1"])
    assert reference.index.is_unique and len(reference) == 96
    sites = study.survey()
    for group, gap, train, test in study.folds(sites):
        if group != 58:
            continue
        for near, mask in [("U1", "u1"), ("U2", "u2"), ("both", "near_pairs")]:
            xy, depths = study.observations(sites, train, test, mask)
            for law in ("joint", "fractions"):
                result = study.predict(xy, *depths, law=law)
                expected = reference.reindex([(gap, near, law, i) for i in test])
                np.testing.assert_allclose([result.log_sum, result.log_ratio], expected.to_numpy().T,
                                           atol=1.e-7, rtol=0.)
