"""Artificial spatial and repeated-location checks with no archival survey fit."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular import geometry as engine, regional
from benchmarks.wrapped_angular import calibration_kostenki_bounds as nominal
from benchmarks.wrapped_angular import calibration_kostenki_spacing_archive as archive
from benchmarks.wrapped_angular import calibration_kostenki_spacing_geometry as g


def fixture():
    vent, site = (15., 40.), (33., 48.)
    xy, sites = g.positions(vent, site)
    axis = g.EarthDomain.wgs84(vent[1]).axis_scale
    train = xy[0]+np.array([[.15, .2], [.15, .2], [2., 1.], [-5., 4.]])
    data = SimpleNamespace(xy=train, log_sd=np.array([0., .1, 0., .01]))
    cont = engine.Continuation("crosswind-polar", 9., (.5,)*16)
    drift = engine.transported_mean(train, axis, 48., cont)
    basis = engine.basis(train, axis, 48., 2., 1., "wrapped", cont)
    physical = train*[1./axis, axis]
    groups = {}
    # Both a shared local process and pure independent error are represented.
    for gid, (fraction, length, prior) in enumerate(regional.ARCHIVES):
        gram = basis @ basis.T + fraction*.9**2*engine.local_kernel(physical, physical, length)
        groups[gid] = regional.Group(48., 2., 1., .9, fraction, length, drift, basis, gram,
                                     prior, .9*np.sqrt(1.-fraction))
    entries = [(0, 3), (1, 75), (2, 302), (3, 820), (3, 820)]
    parts = [(gid, j, np.array([.3, .2, .1, .25])+.1*i) for i, (gid, j) in enumerate(entries)]
    obj = regional.Posterior(axis, data, groups, parts, np.repeat(.2, 5), {}, "wrapped", cont)
    obj._prepare()
    return xy, sites, obj


def example():
    xy, sites, model = fixture()
    vectors, meta = g.joint(model, xy)
    law = nominal.Law(model.weights, vectors["direct_mean"][:, 0], vectors["diagonal"][:, 0],
                      (1.-vectors["fraction"])*vectors["noise"]**2)
    return xy, sites, model, vectors, meta, law


def test_all_sampled_inequalities_under_spatial_and_independent_laws():
    _, sites, _, v, meta, law = example()
    disk, discrepancy = g.compile_bounds(v, law, meta)
    checked = g.probes(v, law, sites, disk)
    assert len(checked) == 25 and max(discrepancy.values()) < 1.e-12
    assert max(x["max_mean_error"] for x in checked) < 1.e-11
    assert all(np.all(d["L"] >= d["H"]) for d in disk.values())
    assert (disk[1000]["L"] > disk[1000]["H"]).any()
    assert v["direct_mean"][3, 0] != v["direct_mean"][4, 0]
    assert np.array_equal(v["center"][3], v["center"][4])


def test_covariance_slope_expansion_with_nonzero_local_kernel():
    xy, _, model, v, _, _ = example()
    all_xy = np.vstack([model.data.xy, xy])
    scaled = all_xy*[1./model.axis, model.axis]
    B = engine.basis(all_xy, model.axis, 48., 2., 1., "wrapped", model.continuation)
    n = len(model.data.xy)
    for i in (0, 1, 2, 3):
        group = model.groups[i]
        f = group.noise**2*group.fraction
        corr = engine.local_kernel(scaled, scaled, group.length)
        K = group.gram+np.diag(group.independent**2+model.data.log_sd**2+1.e-9)
        h = B[:n] @ B[n]+f*corr[:n, n]
        x = np.linalg.solve(K, h)
        b_change = (B[n:]-B[n]) @ (B[n]-B[:n].T @ x)
        ell = corr[n:, n]-1.-(corr[n:, :n]-corr[n, :n]) @ x
        np.testing.assert_allclose(b_change+f*ell, v["center"][i]-v["center"][i, 0], atol=1.e-12)


@pytest.mark.parametrize("vent,point", [((171., -42.), (-179., -46.)), ((62., 75.), (90., 81.))])
def test_checked_chart_near_dateline_and_pole(vent, point):
    xy, sites = g.positions(vent, point)
    assert xy.shape == (25, 2)
    assert [row["radius_m"] for row in sites] == [0]+[10]*8+[100]*8+[1000]*8
    assert max(abs(row["checked_m"]-row["radius_m"]) for row in sites) <= 1.e-5
    assert max(row["projection_error_km"] for row in sites) <= 1.e-8


def test_guards_on_variance_and_geometry():
    _, sites, _, v, meta, law = example()
    disk, _ = g.compile_bounds(v, law, meta)
    with pytest.raises(ValueError, match="standard deviation"):
        g.limits(v, meta["radius"], np.full(5, 1.e-5), 1000)
    with pytest.raises(ValueError, match="radius"):
        g.limits(v, meta["radius"], law.sd, 500)
    v["center"][0, -1] += 5.
    with pytest.raises(ValueError, match="sampled site"):
        g.probes(v, law, sites, disk)
    v["mean_errors"][0] = .1
    with pytest.raises(ValueError, match="marginal solver"):
        g.check_solver(v, meta["symmetry"])


def test_frozen_primary_and_spacing_identities():
    assert archive.protocol()["nominal"] == archive.RECEIPT
