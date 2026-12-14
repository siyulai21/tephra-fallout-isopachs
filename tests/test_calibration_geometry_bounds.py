"""Controls for geometry perturbations, paired-state events and CDF margins."""

from itertools import product
from math import exp, log, pi, sqrt, tanh

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from benchmarks.wrapped_angular import calibration_geometry_bounds as audit
from src.empirical_isopach.models.wrapped_angular import geometry as g


def example(radius=5., support=.7, maximum=.8):
    return g.Continuation(g.LOCAL_DIRECTION if support else g.CROSSWIND_POLAR,
                          radius, tuple(np.linspace(0., maximum, 16)), support)


def test_identical_variances_directional_log_weights_and_lost_support():
    audit.check_constants()
    original, changed = example(), example(maximum=.80001)
    check = audit.ratios(original, original)
    assert check["log_prior_min"] == check["log_prior_max"] == 0.
    new = audit.ratios(original, changed)
    backward = audit.ratios(changed, original)
    assert new["log_prior_min"] < 0. < new["log_prior_max"]
    assert new["log_prior_min"] == -backward["log_prior_max"]
    assert new["log_prior_max"] == -backward["log_prior_min"]
    assert not new["changed_support"]
    assert audit.ratios(original, example(maximum=0.))["changed_support"] > 0
    no_change = audit.bounds(2, 1, -20., 0., 0., 0., 0., 0., 0., 0.)
    assert no_change["state_tv"] == no_change["cdf_upper"] == 0.
    with pytest.raises(ValueError, match="outside"):
        audit.training_constants(2, audit.RIM, 0., 0., 0., 0.)


def calculate(xy, pair):
    (axis, left), (other, right) = pair
    info = audit.extent(xy, axis, other)
    delta = abs(axis-other)*info["coordinate_factor"]
    shifts = (abs(left.inner_radius_km-right.inner_radius_km), abs(left.support-right.support),
              max(abs(a-b) for a, b in zip(left.upwind_variance, right.upwind_variance, strict=True)))
    return (audit.training_constants(len(xy), info["r_max"], delta, *shifts),
            audit.field_constants(*shifts))


def row_changes(points, pair, limits, *, field=False):
    """Different original chart positions for the field comparison, shared ones for data."""
    prefix = "field_" if field else ""
    for scale in g.SCALES:
        means = [g.transported_mean(x, a, scale, c) for x, (a, c) in zip(points, pair, strict=True)]
        assert np.max(np.abs(means[1]-means[0])) <= limits[prefix+"mean"]+1.e-9
        for amplitude, power in product((1., 2.), repeat=2):
            features = [g.basis(x, a, scale, amplitude, power, continuation=c)
                        for x, (a, c) in zip(points, pair, strict=True)]
            assert features[0].shape[1] in (120, 126)
            assert np.max(np.linalg.norm(features[1]-features[0], axis=1)) <= limits[prefix+"basis"]+1.e-9


@pytest.mark.parametrize("local", (True, False))
@pytest.mark.parametrize("axis_change", (0., 2.e-8))
def test_geometry_at_transitions_repeats_and_common_disk(local, axis_change):
    pair = ((1., example(support=.7*local)), (1.+axis_change, example(5.001, .699*local, .800002)))
    points = np.array([[0., 0.], [0., 0.], [4.999, 0.], [3., 4.], [0., -5.0005],
                       [0., 5.001], [12., 3.], [20., -7.], [300., 500.], [10000., -3000.]])
    constants, field = calculate(points, pair)
    row_changes([points, points], pair, constants)
    locations = np.vstack((points, [audit.RIM, 0.], [0., -audit.RIM], [0., audit.RIM+1.e-9]))
    scaled = [locations*[a, 1./a] for a, _ in pair]
    # The taper has a square-root singularity exactly at the rim. The common
    # physical points must be passed directly to avoid a second chart rounding.
    levels = [(1., c) for _, c in pair]
    row_changes([locations, locations], levels, field, field=True)
    row_changes([xy[:-3] for xy in scaled], pair, field, field=True)
    physical = [points*[1./a, a] for a, _ in pair]
    for length in (3., 30., 300.):
        old, new = (g.local_kernel(x, x, length) for x in physical)
        assert np.linalg.norm(old-new, 2) <= constants["eta"]+1.e-9
        for noise in (.3, 1.4):
            n = noise**2/2.
            a, b = (n*k+np.eye(len(k))*(n+1.e-9) for k in (old, new))
            c = np.linalg.inv(np.linalg.cholesky(b))
            spectrum = np.linalg.eigvalsh(c @ a @ c.T)
            assert spectrum[0] >= 1./(1.+constants["eta"])-1.e-9
            assert spectrum[-1] <= 1.+constants["eta"]+1.e-9


def test_normalized_angular_features_and_inner_boundary_derivative():
    # A common evaluation coordinate with only a central-boundary change.
    left, right = example(), example(5.0001)
    radii = np.geomspace(.00001, 10000., 23)
    xy = np.column_stack((.6*radii, .8*radii))
    limits = audit.field_constants(.0001, 0., 0.)
    row_changes([xy, xy], [(1., left), (1., right)], limits, field=True)


def test_odds_inversion_with_distinct_good_sets_and_sharp_two_point_example():
    # Take equal-prior three-atom laws with varying likelihoods.
    rows = np.array([[i, j, 15-i-j] for i in range(1, 14) for j in range(1, 15-i)]) / 15.
    for u in rows[::6]:
        for v in rows:
            ratio = np.log(v/u)
            for eps in (0., .2, .3):
                # Exempt one low-probability atom, potentially different in each direction.
                a, b = np.ones(3, bool), np.ones(3, bool)
                if u[ratio.argmin()] <= eps:
                    a[ratio.argmin()] = False
                if v[ratio.argmax()] <= eps:
                    b[ratio.argmax()] = False
                lo, hi = min(ratio[a]), max(ratio[b])
                assert lo <= hi
                limit = eps+(1.-eps)*tanh((hi-lo)/4.)
                assert .5*np.abs(v-u).sum() <= limit+1.e-12
    for c in np.arange(0., 10., .25):
        odds = exp(c)
        u = np.array([1., odds])/(1.+odds)
        assert .5*np.abs(u-u[::-1]).sum() == pytest.approx(tanh(c/2.), abs=1.e-12)


def scalar(rho, means):
    """An intercept with prior variance 16, one exact report and one interval."""
    covariance = .25*np.array([[1., rho], [rho, 1.]])
    conditional = sqrt(.25*(1.-rho**2))
    scale = 1./sqrt(2.*pi*audit.MINIMUM)
    x, lo, hi = 1., -.5, .7
    mean = means[1]+(16.+covariance[0, 1])/(16.+.25)*(x-means[0])
    sd = sqrt(16.+.25-(16.+covariance[0, 1])**2/(16.+.25))
    event = norm.cdf((hi-mean)/sd)-norm.cdf((lo-mean)/sd)
    mass = event*norm.pdf(x, means[0], sqrt(16.+.25))/scale

    def density(t):
        residual = x-(means[0]+t)
        shifted = means[1]+t+rho*residual
        interval = norm.cdf((hi-shifted)/conditional)-norm.cdf((lo-shifted)/conditional)
        return norm.pdf(t, 0., 4.)*norm.pdf(residual, 0., .5)*interval/(scale*mass)

    value, _ = quad(density, -np.inf, np.inf, epsabs=1.e-12)
    assert value == pytest.approx(1., abs=1.e-9)
    probability, _ = quad(density, -np.inf, .2, epsabs=1.e-12)
    return mass, covariance, probability, density


def test_integrated_gaussian_control_and_readout_margin():
    a = np.array([.1, -.2])
    b = np.array([.10001, -.2])
    p, s, z, f = scalar(.3, a)
    q, t, w, g2 = scalar(.300001, b)
    change = audit.bounds(2, 1, log(min(p, q)), 0., 0., max(abs(a-b)), 0.,
                          np.linalg.norm(t-s, 2)/audit.MINIMUM, .1, 0.)
    assert abs(z-w) <= change["state_tv"] < 1.
    assert max(f(.2), g2(.2)) <= change["density_upper"]
    movement = quad(g2, .1, .2, epsabs=1.e-12)[0]
    assert abs(z-w+movement) <= change["cdf_upper"]+1.e-9
    # Identical state laws but different threshold observables.
    only_field = audit.bounds(2, 1, log(q), 0., 0., 0., 0., 0., .1, 0.)
    assert only_field["state_tv"] < movement <= only_field["cdf_upper"]


def test_level_changes_in_both_geometry_inputs_preserve_previous_status():
    old, new = example(), example(5.0001)
    box = dict(diagonal=[20.], residual=[1.], width=[0.])
    record = dict(survey="toy", saved=audit.original.summary(1., old),
                  recomputed=audit.original.summary(1.00000000001, new), box=box)
    extra = dict(saved_box=box, r_max=2., coordinate_factor=2.)
    changed = audit.compare(record, extra)
    assert changed["previous"] == "different-geometry" and changed["status"] == "complete"
    assert changed["state_tv"] <= changed["cdf_upper"] <= 1.
    assert changed["previous_state_tv"] is None
    record["recomputed"] = audit.original.summary(1., example(support=0.))
    assert audit.compare(record, extra)["status"] == "different-mode"
    record["recomputed"] = audit.original.summary(1., example(maximum=0.))
    assert audit.compare(record, extra)["status"] == "different-support"
    record["recomputed"] = record["saved"].copy()
    assert audit.compare(record, extra)["cdf_upper"] == 0.
