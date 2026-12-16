"""Synthetic comparisons with multivariate conditioning and truncated draws."""

from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from benchmarks.wrapped_angular.bed_update import condition_on_bed
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import regional


def fixture(local=True, single=False):
    """A deliberately interleaved finite mixture with repeated locations."""
    data = Observations([[8, 3], [10, 5], [8, 3]], [2.2, 3.4, 2.1], [False] * 3, [0.1, 0.4, 0], [2, 5, 7])
    x = data.xy
    axis = 1.012
    scales = [(3.0, 2.0), (12.0, 1.0)]
    groups = {}
    for k, (scale, amplitude) in enumerate(scales):
        b = regional.basis(x, axis, scale, amplitude, 2.0)
        mean = regional.transported_mean(x, axis, scale)
        noise = 0.9
        frac = 0.5 if local and k == 0 else 0.0
        u = x * [1 / axis, axis]
        gram = b @ b.T + frac * noise**2 * regional.local_kernel(u, u, 30.0)
        groups[k] = regional.Group(
            scale, amplitude, 2.0, noise, frac, 30.0, mean, b, gram, 0.5, noise * math.sqrt(1 - frac)
        )
    parts = [(k, j, data.log_value.copy()) for k, j in [(0, 0), (1, 5), (0, 2)]]
    weights = np.array([0.31, 0.27, 0.42])
    post = regional.Posterior(
        axis, data, groups, parts[:1] if single else parts, np.ones(1) if single else weights, {}, "wrapped"
    )
    post._prepare()
    return post, Observations([[8, 3]], [2.95], [False], [0.25], [8])


@pytest.mark.parametrize("local", [False, True])
def test_measurement_vs_conditioning_all_sites_at_once(local):
    post, obs = fixture(local)
    alt = condition_on_bed(post, obs)
    result = alt.point_field()
    # One augmented system per component, including the observation
    # nugget and local covariance. Ridge on training sites only.
    x = np.vstack([post.data.xy, obs.xy])
    y = np.r_[post.data.log_value, obs.log_value]
    tau2 = np.r_[post.data.log_sd**2 + 1.0e-9, obs.log_sd**2]
    weights = []
    for i, (key, j, _) in enumerate(post.parts):
        g = post.groups[key]
        h = regional.basis(x, post.axis, g.scale, g.amplitude, g.power)
        offset = regional.transported_mean(x, post.axis, g.scale)[j]
        u = x * [1 / post.axis, post.axis]
        gram = h @ h.T + g.fraction * g.noise**2 * regional.local_kernel(u, u, g.length)
        k = gram + np.diag(tau2 + g.independent**2)
        residual = y - offset
        gain = np.linalg.solve(k, h).T
        mean = gain @ residual
        covariance = np.eye(h.shape[1]) - gain @ h
        (one,) = [b for b in result.groups if i in b.index]
        np.testing.assert_allclose(one.beta[one.index == i][0], mean, rtol=0, atol=1e-11)
        np.testing.assert_allclose(one.covariance, covariance, rtol=0, atol=1e-11)
        numerator = multivariate_normal.logpdf(residual, cov=k)
        denominator = multivariate_normal.logpdf(residual[:-1], cov=k[:-1, :-1])
        weights.append(post.weights[i] * math.exp(numerator - denominator))
    np.testing.assert_allclose(result.weights, np.array(weights) / sum(weights), rtol=1e-11, atol=0)
    assert alt.log_score == pytest.approx(math.log(sum(weights)), abs=1e-11)
    # The local term changes the cross-covariance even with a common site.
    if local:
        g = post.groups[0]
        b = regional.basis(obs.xy, post.axis, g.scale, g.amplitude, g.power)[0]
        simple = post.geometry[0][-1] @ b
        new = alt._blocks[0][1] * np.sqrt(post.distribution(obs.xy, True, obs.log_sd).variances[0, 0])
        assert np.linalg.norm(simple - new) > 0.01


def by_z(post, obs, a, b):
    dist = post.distribution(obs.xy, True, obs.log_sd)
    mean, s = dist.means[0, 0], math.sqrt(dist.variances[0, 0])
    if a == -np.inf:
        return replace(obs, log_value=[mean + s * b], censored=[True])
    upper = None if b == np.inf else [mean + s * b]
    return replace(
        obs, log_value=[mean + s * a], censored=[True], lower_censored=[True], interval_log_upper=upper
    )


@pytest.mark.parametrize("a,b", [(-np.inf, -1.0), (1.0, np.inf), (-0.5, 1.0), (2.0, 3.0)])
def test_projected_sample_moments(a, b):
    post, obs = fixture(single=True)
    report = by_z(post, obs, a, b)
    alt = condition_on_bed(post, report)
    with pytest.raises(ValueError, match="truncated"):
        alt.point_field()

    def density(z):
        return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    def product(z):
        return z * density(z) if np.isfinite(z) else 0.0

    prob = ndtr(b) - ndtr(a)
    m = (density(a) - density(b)) / prob
    v = 1 + (product(a) - product(b)) / prob - m**2
    assert alt.log_score == pytest.approx(math.log(prob), abs=2e-13)
    g, change = alt._blocks[0]
    unit = change / np.linalg.norm(change)
    expected = g.beta[0] @ unit + np.linalg.norm(change) * m
    variance = unit @ g.covariance @ unit + np.linalg.norm(change) ** 2 * v
    sample = alt.draw(16384, 60743)
    projection = sample.beta @ unit
    assert math.fsum(sample.weights) == 1.0
    assert np.all(sample.shape == 0)
    assert np.all(sample.design == g.design)
    assert abs(projection.mean() - expected) < 0.045 * np.sqrt(variance)
    assert abs(projection.var() / variance - 1) < 0.06


def test_limits_partition_and_point_semantics():
    post, obs = fixture()
    marker = replace(obs, reported_minimum=[True])
    point = condition_on_bed(post, obs)
    threshold = condition_on_bed(post, marker)
    np.testing.assert_array_equal(point.weights, threshold.weights)
    up = condition_on_bed(post, replace(obs, censored=[True]))
    down = condition_on_bed(post, marker.reported_bounds())
    np.testing.assert_allclose(
        math.exp(up.log_score) * up.weights + math.exp(down.log_score) * down.weights,
        post.weights,
        rtol=1e-13,
        atol=0,
    )
    assert abs(math.exp(up.log_score) + math.exp(down.log_score) - 1) < 1e-14
    assert not np.allclose(point.weights, down.weights)
    sample = threshold.draw(5000, 65)
    np.testing.assert_array_equal(point.draw(5000, 65).beta, sample.beta)
    # Shapes are unique in this artificial bank.
    labels = [j for _, j, _ in post.parts]
    counts = np.array([(sample.shape == j).sum() for j in labels])
    assert np.max(abs(counts - 5000 * point.weights)) <= 2
    assert set(sample.shape) == set(labels)
    for i, label in enumerate(labels):
        assert np.all(sample.design[sample.shape == label, 0] == post.groups[post.parts[i][0]].scale)


def test_both_tails_and_rare_intervals():
    post, obs = fixture(single=True)

    def get(a, b):
        return condition_on_bed(post, by_z(post, obs, a, b))

    tiny = math.erfc(9 / math.sqrt(2)) / 2
    for lo, hi, prob in [(-np.inf, 9, tiny), (-9, np.inf, tiny), (-9, 9, 2 * tiny)]:
        update = get(lo, hi)
        assert math.isclose(update.log_score, math.log1p(-prob), rel_tol=1e-12)
    for lo, hi in [(-np.inf, -40.0), (40.0, np.inf), (40.0, 40.5), (-40.5, -40.0)]:
        update = get(lo, hi)
        assert -805 < update.log_score < -804
        assert np.isfinite(update.draw(20, 1).beta).all()


def test_reject_reuse_underflow_and_invalid_draws():
    post, obs = fixture()
    for test in [post.data, post.data.subset([1]), obs.subset([0, 0]), obs.subset([])]:
        with pytest.raises(ValueError, match="one row"):
            condition_on_bed(post, test)
    for n in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="positive"):
            condition_on_bed(post, obs).draw(n, 0)
    rare = condition_on_bed(post, replace(obs, log_value=[1e4]))
    assert np.isfinite(rare.log_weights).all()
    with pytest.raises(ArithmeticError, match="component weight"):
        rare.point_field()
    assert np.isfinite(rare.draw(12, 7).beta).all()


def test_fitted_with_censored_training(monkeypatch):
    for key in ("GEOMETRIES", "NOISES", "SCALES"):
        monkeypatch.setattr(regional, key, getattr(regional, key)[:1])
    post, obs = fixture()
    train = replace(post.data, censored=[False, True, False])
    fit = regional.Posterior.fit(train, 40, power=6)
    dist = fit.distribution(obs.xy, True, obs.log_sd)
    saved = fit.weights.copy()
    for x in [
        obs,
        replace(obs, censored=[True]),
        replace(obs, censored=[True], lower_censored=[True], interval_log_upper=[3.25]),
    ]:
        r = condition_on_bed(fit, x)
        assert r.log_score == pytest.approx(dist.score(x)[0], abs=1e-11)
        assert r.draw(32, 8).beta.shape[0] == 32
    np.testing.assert_array_equal(saved, fit.weights)


def integrated_mean(post, report, cells):
    """Integrate point-conditioned means by Gauss-Legendre under the predictive density."""
    pred = post.distribution(report.xy, True, report.log_sd)
    x = np.vstack([post.data.xy, report.xy])
    tau2 = np.r_[post.data.log_sd**2 + 1e-9, report.log_sd**2]
    nodes, weights = np.polynomial.legendre.leggauss(72)
    moment = np.zeros(len(cells))
    prob = 0.0
    for i, (key, shape, completed) in enumerate(post.parts):
        g = post.groups[key]
        b = regional.basis(x, post.axis, g.scale, g.amplitude, g.power)
        offset = regional.transported_mean(x, post.axis, g.scale)[shape]
        u = x * [1 / post.axis, post.axis]
        gram = b @ b.T + g.fraction * g.noise**2 * regional.local_kernel(u, u, g.length)
        k = gram + np.diag(tau2 + g.independent**2)
        target = regional.basis(cells, post.axis, g.scale, g.amplitude, g.power)
        base = regional.transported_mean(cells, post.axis, g.scale)[shape]
        gain = np.linalg.solve(k, b @ target.T).T
        var = np.diag(target @ target.T - gain @ b @ target.T)
        mu, sd = pred.means[i, 0], math.sqrt(pred.variances[i, 0])
        z = (report.log_value[0] - mu) / sd
        if not report.censored[0]:
            zs, w = np.array([z]), np.array([1 / sd])
        else:
            if report.interval[0]:
                a, h = z, (report.interval_log_upper[0] - mu) / sd
            elif report.lower_censored[0]:
                a, h = z, 14.0
            else:
                a, h = -14.0, z
            zs = (a + h) / 2 + (h - a) / 2 * nodes
            w = weights * ((h - a) / 2)
        w = w * (post.weights[i] * np.exp(-0.5 * zs**2) / math.sqrt(2 * math.pi))
        residual = np.tile(np.r_[completed, mu] - offset, (len(zs), 1))
        residual[:, -1] += sd * zs
        moment += w @ np.exp(base + residual @ gain.T + 0.5 * var)
        prob += w.sum()
    return np.log(moment / prob), math.log(prob)


@pytest.mark.parametrize("local", [False, True])
def test_log_expected_thickness(local):
    post, obs = fixture(local)
    cells = np.array([[6, 2], [8, 3], [-40, 5], [0, 0], [5, 11]], float)
    for row in (
        obs,
        replace(obs, censored=[True]),
        replace(obs, censored=[True], lower_censored=[True]),
        replace(obs, censored=[True], lower_censored=[True], interval_log_upper=[3.15]),
    ):
        update = condition_on_bed(post, row)
        target, score = integrated_mean(post, row, cells)
        np.testing.assert_allclose(update.log_expected_cm(cells), target, atol=2e-11, rtol=0)
        np.testing.assert_allclose(update.log_expected_cm(cells[:1]), target[:1], atol=2e-11, rtol=0)
        assert math.isclose(update.log_score, score, rel_tol=0, abs_tol=1e-12)
    lo = condition_on_bed(post, replace(obs, censored=[True]))
    hi = condition_on_bed(post, replace(obs, censored=[True], lower_censored=[True]))
    before = post.distribution(cells)
    expected = post.weights @ np.exp(before.means + before.variances / 2)
    recover = sum(np.exp(u.log_score + u.log_expected_cm(cells)) for u in (lo, hi))
    np.testing.assert_allclose(recover, expected, rtol=2e-12, atol=0)
    with pytest.raises(ValueError, match="coordinates"):
        hi.log_expected_cm(np.zeros(3))


def test_tiny_component_still_contributes_to_expected_value(monkeypatch):
    # Both report components have unit variance. The second log density
    # is lower by 800. At a different site its log thickness is higher by
    # 800. Neither the small weight nor the large value fits binary64.
    post, obs = fixture(local=False)
    obs = replace(obs, log_value=[0.0], log_sd=[0.0])
    post.weights[:] = [0.25, 0.5, 0.25]
    q = post.groups[0].basis.shape[1]

    def zero(xy, *args):
        return np.zeros((len(xy), q))

    def offset(xy, *args):
        y = np.zeros((6, len(xy)))
        y[5] = np.where(xy[:, 0] == 8, 40.0, 800.0)
        return y

    for k, g in post.groups.items():
        post.groups[k] = g._replace(
            noise=1.0,
            independent=1.0,
            basis=zero(post.data.xy),
            mean=offset(post.data.xy),
            gram=np.zeros_like(g.gram),
        )
    post._prepare()
    for module in [regional.__name__, condition_on_bed.__module__]:
        monkeypatch.setattr(module + ".basis", zero)
        monkeypatch.setattr(module + ".transported_mean", offset)
    with np.errstate(all="raise"):
        alt = condition_on_bed(post, obs)
        assert math.isclose(alt.log_weights[1], -800, rel_tol=0.0, abs_tol=1e-12)
        with pytest.raises(ArithmeticError, match="component weight"):
            alt.point_field()
        # Stratified simulation is possible but cannot see the rare law.
        assert set(alt.draw(256, seed=35).shape.tolist()) == {0, 2}
        np.testing.assert_allclose(
            alt.log_expected_cm([[8, 3], [0, 1]]), [0, math.log(2)], rtol=0, atol=1e-13
        )


@pytest.mark.parametrize("a,b", [(-np.inf, -40), (40, np.inf), (40, 40.25), (-40.5, -40), (40, 40.00000001)])
def test_rare_truncated_log_moments(a, b):
    from benchmarks.wrapped_angular.bed_update import _truncated_tilt

    c = np.array([-1.6, -0.1, 0.0, 1.1])
    h = _truncated_tilt(np.array([[a]]), np.array([[b]]), c)[0]
    # Integrate near the closest endpoint to avoid absolute underflow.
    x, w = np.polynomial.legendre.leggauss(64)
    z = 40.0 + (1 + x) * min(2.0, b - a) / 2
    p = w * np.exp((40 - z) * (40 + z) / 2)
    target = np.log(p @ np.exp(np.sign(b) * np.outer(z, c)) / p.sum())
    np.testing.assert_allclose(h, target, atol=2e-12, rtol=0)


def test_log_tilt_tight_far_interval():
    from benchmarks.wrapped_angular.bed_update import _truncated_tilt

    # A positive conditional average of exp(c Z) cannot leave its
    # endpoint range. A subtraction of two O(1e14) logs can miss by >0.5.
    a = 1e7
    b = a + 2 * math.ulp(a)
    c = np.array([-1e-7, 0.03, 1.0])
    actual = _truncated_tilt(np.array([[a]]), np.array([[b]]), c)[0]
    np.testing.assert_allclose(actual, c * a, rtol=2e-15, atol=2e-14)


@pytest.mark.parametrize("limit", [False, True])
def test_each_stratum_keeps_its_residual_draw(limit):
    post, obs = fixture()
    update = condition_on_bed(post, replace(obs, censored=[limit]))
    n, seed, j = 64, 10461, 11
    # Move one component boundary across exactly one sampled uniform.
    u = (j + np.random.default_rng(seed).random(n)[j]) / n

    def draw(p):
        w = np.log([p, 0.6 - p, 0.4])
        return replace(update, log_weights=w).draw(n, seed)

    low, high = draw(u - 1e-10), draw(u + 1e-10)
    np.testing.assert_array_equal(np.flatnonzero(low.shape != high.shape), [j])
    assert (low.shape[j], high.shape[j]) == (5, 0)
    keep = np.arange(n) != j
    np.testing.assert_array_equal(low.design[keep], high.design[keep])
    np.testing.assert_allclose(low.beta[keep], high.beta[keep], atol=2e-13, rtol=0)


def test_distant_queries_and_projection_limits():
    from src.empirical_isopach.core.earth import EarthDomain

    trained, obs = fixture()
    # Rebuild the training covariance for a short local range.
    g = trained.groups[0]
    u = trained.data.xy * [1 / trained.axis, trained.axis]
    gram = g.basis @ g.basis.T + g.fraction * g.noise**2 * regional.local_kernel(u, u, 3.0)
    trained.groups[0] = g._replace(length=3.0, gram=gram)
    trained._prepare()
    with np.errstate(under="raise"):
        result = condition_on_bed(trained, replace(obs, xy=[[2000, 0]]))
        assert np.isfinite(result.log_expected_cm([[0, 0], [2000, 0]])).all()
    rho = EarthDomain.wgs84(0).rho_max
    inside = np.array([[rho * trained.axis, 0.0], [0.0, rho / trained.axis]])
    assert np.isfinite(result.log_expected_cm(inside)).all()
    for xy in inside[:, None, :] * 1.001:
        with pytest.raises(ValueError, match="outside Earth"):
            condition_on_bed(trained, replace(obs, xy=xy))
        with pytest.raises(ValueError, match="outside Earth"):
            result.log_expected_cm(xy)
