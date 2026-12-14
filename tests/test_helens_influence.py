"""Check the six logged sections against the unscreened Gaussian law."""
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from benchmarks.wrapped_angular.gaussian_box import box_bounds
from benchmarks.wrapped_angular.helens_influence import (
    Conditional, INPUT, LABELS, ROOT, conditional_law, odds_summary, shapley_bounds,
)
from benchmarks.wrapped_angular.helens_profile_fits import mask_for, profiles, scenarios
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, DEFAULT_CONTINUATION, basis, local_kernel, transported_mean,
)

STUDY = ROOT / "comparisons/wrapped-angular-covariance/field-identity/helens"


def test_joint_density_conditioning_and_positive_box_quadrature():
    """Independent evaluation on a real 186-row component including local covariance."""
    data, _, ids, lat = profiles(INPUT)
    point = data.subset(~data.interval & ~data.reported_minimum)
    assert len(point.xy) == 180
    events = data.subset(ids)
    coords = np.vstack([point.xy, events.xy])
    axis = EarthDomain.wgs84(lat).axis_scale
    continuation = Continuation.from_training(DEFAULT_CONTINUATION, coords, axis)
    features = basis(coords, axis, 12., 1., 2., "wrapped", continuation)
    mean = transported_mean(coords, axis, 12., continuation)
    physical = coords * [1./axis, axis]
    cov = features @ features.T + .5 * local_kernel(physical, physical, 30.)
    cov += np.eye(len(cov)) * (.5 + 1.e-9)
    evidence, conditional, s = conditional_law(point.log_value, mean, cov)
    k = int(np.argmax(evidence + continuation.log_shape_prior))
    mu = mean[k]
    direct = multivariate_normal.logpdf(point.log_value, mu[:-6], cov[:-6, :-6])
    assert evidence[k] == pytest.approx(direct, rel=0., abs=1.e-7)
    lo, hi = events.log_value, events.interval_log_upper
    # Factoring the multivariate density must recover the joint at all
    # 64 corners, including extreme readings. The reference uses an eigenbasis.
    grid = np.array(list(product(*zip(lo, hi))))
    joint = np.hstack((np.broadcast_to(point.log_value, (len(grid), 180)), grid))
    factored = evidence[k] + multivariate_normal.logpdf(grid, conditional[k], s)
    np.testing.assert_allclose(factored, multivariate_normal.logpdf(joint, mu, cov), atol=1.e-7, rtol=0.)
    lower, upper = box_bounds(lo, hi, conditional[None, k:k+1], s[None])
    previous = None
    for order in (3, 5):
        roots, weights = np.polynomial.legendre.leggauss(order)
        indices = np.indices((order,)*6).reshape(6, -1).T
        nodes = (lo+hi)/2. + roots[indices]*(hi-lo)/2.
        logw = np.log(weights[indices]*(hi-lo)/2.).sum(axis=1)
        total = logsumexp(logw + multivariate_normal.logpdf(nodes, conditional[k], s))
        assert lower.item() <= total <= upper.item()
        if previous is not None:
            assert total == pytest.approx(previous, rel=0., abs=1.e-7)
        previous = total


def test_conditional_bounds_include_every_mixture_corner():
    lo = -np.arange(1., 7.).reshape(3, 2)
    hi = lo + .8
    logp = np.array([-.1, -2.])
    base = np.log([[.3, .7], [.3, .7], [.2, .8]])
    groups = Conditional(base, None, None, np.array([12., 48., 48.]), np.array([0., 3., 0.]))
    bounds = odds_summary(groups, logp, lo, hi)
    for vertex in product((False, True), repeat=6):
        z = base + logp + np.where(np.reshape(vertex, lo.shape), lo, hi)
        groups_w = np.exp(z).sum(axis=1)
        p = groups_w / groups_w.sum()
        for field, value in [("scale_12km", p[0]), ("local_3km", p[1]),
                             ("log_odds_48_12", np.log(p[1:].sum()/p[0]))]:
            assert bounds[field+"_lo"] - 1.e-12 <= value <= bounds[field+"_hi"] + 1.e-12


def test_all_six_factorial_orders_and_subset_weights():
    rng = np.random.default_rng(9082)
    values = {i: rng.normal(size=2).cumsum() for i in range(64)}
    values = {i: tuple(sorted(x)) for i, x in values.items()}
    totals = np.zeros((6, 2))
    for order in permutations(range(6)):
        mask = 0
        for i in order:
            new = mask | (1 << i)
            totals[i] += np.array(values[new]) - np.array(values[mask])[::-1]
            mask = new
    np.testing.assert_allclose(shapley_bounds(values, 6), totals/720.)
    del values[0]
    with pytest.raises(ValueError, match="every profile subset"):
        shapley_bounds(values, 6)


def test_interval_subset_report_and_paired_fits():
    table = pd.read_csv(STUDY/"subsets.csv")
    effects = pd.read_csv(STUDY/"influence.csv")
    assert table.shape[0] == 384 and effects.shape[0] == 36
    assert set(table.bearing_prior) == {"subset", "fixed-prior", "fixed-both"}
    for (flag, strategy), group in table.groupby(["include_minima", "bearing_prior"]):
        assert sorted(group.subset) == list(range(64))
        values = {}
        for r in group.itertuples():
            labels = [l for i, l in enumerate(LABELS) if r.subset & (1 << i)]
            if labels:
                assert r.profiles == " ".join(labels)
            assert r.sites == 180 + 20 * flag + len(labels)
            values[r.subset] = (r.log_odds_48_12_lo, r.log_odds_48_12_hi)
        rows = effects[(effects.include_minima == flag) & (effects.bearing_prior == strategy)]
        assert rows.profile.tolist() == list(LABELS)
        np.testing.assert_allclose(shapley_bounds(values, 6), rows.iloc[:, -2:], atol=1.e-9)
        for field in ("scale", "local"):
            cols = [c[:-3] for c in group if c.startswith(field) and c.endswith("_lo")]
            lo = group[[c+"_lo" for c in cols]].to_numpy()
            hi = group[[c+"_hi" for c in cols]].to_numpy()
            assert ((0. <= lo) & (lo <= hi) & (hi <= 1.)).all()
            assert (lo.sum(axis=1) < 1.+1.e-9).all() and (hi.sum(axis=1) > 1.-1.e-9).all()

    data, names, ids, _ = profiles(INPUT)
    fits = pd.read_csv(STUDY/"profile-fits.csv").set_index("case")
    predictions = pd.read_csv(STUDY/"profile-predictions.csv")
    annuli = pd.read_csv(STUDY/"profile-annuli.csv")
    assert fits.index.tolist() == [s[0] for s in scenarios()]
    for case, include, mask in scenarios():
        row = fits.loc[case]
        keep = mask_for(data, ids, include, mask)
        assert row.n == keep.sum() and row.include_minima == include and row["mask"] == mask
        use = predictions[predictions.case == case]
        assert np.array_equal(use.fitted, keep) and np.array_equal(use.id, names)
        assert use.common.sum() == 180
        np.testing.assert_allclose(use.median_cm, np.exp(use.log_median), rtol=1.e-9)
        totals = annuli[annuli.case == case].groupby("order").volume_km3.sum()
        np.testing.assert_allclose(totals, [row.integral_0_km3, row.integral_1_km3], rtol=1.e-9)


def test_every_a1_pair_including_both_bearing_controls():
    from benchmarks.wrapped_angular.helens_profile_plot import increments

    table = pd.read_csv(STUDY / "subsets.csv")
    for scheme in ("subset", "fixed-prior", "fixed-both"):
        for flag in (False, True):
            sizes, limits = increments(table, flag, scheme)
            assert np.array_equal(np.bincount(sizes), [1, 5, 10, 10, 5, 1])
            assert (limits[:, 0] <= limits[:, 1]).all()
            if flag:
                assert (limits[:, 1] < -1.85).all()
            else:
                assert (limits[:, 0] > (5.99 if scheme == "subset" else 5.25)).all()
    with pytest.raises(ValueError, match="Missing"):
        increments(table.iloc[1:], False)

    fits = pd.read_csv(STUDY / "profile-fits.csv").set_index("case")
    assert fits.posterior_checks_passed.all() and fits.map_refinement_passed.all()
    # A small but detectable departure in the bounded-data approximation.
    full = table.query("include_minima and bearing_prior == 'subset' and subset == 63").iloc[0]
    assert fits.loc["revised", "core_12km"] > full.scale_12km_hi
    common = pd.read_csv(STUDY / "profile-predictions.csv").query("common")
    pair = common.pivot(index="id", columns="case", values="log_median")
    factor = np.exp(abs(pair.revised - pair["first"]))
    assert (factor >= 2).sum() == 66 and factor.idxmax() == "MSH-CAREY1"
    assert factor.median() == pytest.approx(1.824, abs=0.0005)
