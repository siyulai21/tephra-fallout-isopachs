"""Synthetic displacement checks, independent dense posterior and rejection paths."""

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_borshchevo_geometry as g
from src.empirical_isopach.models.wrapped_angular import geometry as engine


def geometry(mode="crosswind-polar", radius=7., support=0.):
    if support:
        from types import SimpleNamespace
        return SimpleNamespace(mode=mode, support=support, upwind_variance=(.5,)*16)
    return engine.Continuation(mode, radius, tuple(np.linspace(0., 1., 16)))


@pytest.mark.parametrize("vent,site", [((14., 40.), (39., 51.)), ((178., 0.), (-179., 1.)),
                                      ((50., -79.), (58., -77.))])
def test_authalic_projection_across_meridian_and_at_high_latitude(vent, site):
    xy, rows = g.positions(vent, site)
    assert xy.shape == (33, 2) and len(set(r["site"] for r in rows)) == 33
    assert rows[0]["shift_km"] == 0.
    assert rows[17]["distance_m"] == 1000 and rows[18]["bearing_deg"] == 22.5
    assert max(r["chart_error_km"] for r in rows) < 1.e-7
    assert max(r["shift_km"] for r in rows) < g.DISTANCE


def test_interior_or_active_support_rejected():
    with pytest.raises(ValueError, match="Unexpected continuation"):
        g.check_layout("three-harmonic", geometry(), 845.)
    with pytest.raises(ValueError, match="Unexpected continuation"):
        g.check_layout("wrapped", geometry("local-direction", support=.1), 845.)
    with pytest.raises(ValueError, match="domain"):
        g.check_layout("wrapped", geometry(), 8.)
    with pytest.raises(ValueError, match="domain"):
        g.check_layout("wrapped", geometry(), 2320.)
    with pytest.raises(ValueError, match="label"):
        g.transport_change(55., 12., np.array([882]))


def probes():
    bearing = np.arange(64)*np.pi/32.
    origin = np.array([[528., 1480.]])
    return np.vstack([origin, origin+g.DISTANCE*np.column_stack([np.cos(bearing), np.sin(bearing)])])


@pytest.mark.parametrize("radius", [9., 75., 500., 2199.])
def test_all_branches_and_two_powers(radius):
    cont = geometry()
    points = probes()
    points += points[0]*(radius/np.linalg.norm(points[0])-1.)
    axis = 1.0011
    xy = points*[axis, 1./axis]
    moments = g.check_layout("wrapped", cont, radius)
    assert len(moments) == 4 and all(v < 2. for v in moments.values())
    for scale in engine.SCALES:
        means = engine.transported_mean(xy, axis, scale, cont)
        bound = g.transport_change(radius, scale, np.arange(882))
        assert np.all(np.abs(means-means[:, :1]).max(axis=1) <= bound)
        for amplitude, power in g.GEOMETRIES:
            b = engine.basis(xy, axis, scale, amplitude, power, "wrapped", cont)
            assert b.shape == (65, 120)
            assert np.max(np.linalg.norm(b-b[0], axis=1)) <= g.basis_change(radius)


@pytest.mark.parametrize("fraction,length", [(0., 1.), (.5, 3.), (.5, 30.), (.5, 300.)])
@pytest.mark.parametrize("field", g.FIELDS)
def test_bed_and_latent_changes_against_direct_dense_solve(fraction, length, field):
    points = probes()
    radius = np.linalg.norm(points[0])
    train = np.vstack([points[0], points[0]+[.2, -.4], points[0]+[1.8, 2.],
                       points[0]+[-47., -36.], [80., 320.], [0., 8.]])
    shape, scale, sigma = 757, 48., .55
    b = engine.basis(points, 1., scale, 2., 2., continuation=geometry())
    B = engine.basis(train, 1., scale, 2., 2., continuation=geometry())
    drift = engine.transported_mean(points, 1., scale, geometry())[shape]
    k = engine.local_kernel(points, train, length)
    norm = g.local_limits(points[0], train, length)
    assert np.all(np.abs(k-k[0]) <= norm+1.e-14)
    assert np.max(np.linalg.norm(g.chord(points)-g.chord(points)[0], axis=1)) <= g.separation(radius)
    local = sigma**2*fraction
    K = B@B.T + local*engine.local_kernel(train, train, length)
    K += np.diag(np.linspace(.0, .01, len(train)) + sigma**2*(1.-fraction)+1.e-9)
    y = np.linspace(-1., 1., len(train))
    alpha = np.linalg.solve(K, y)
    cross = b@B.T + local*(field == "bed")*k
    mean = drift+cross@alpha
    sd = np.sqrt(np.sum(b*b, axis=1)+sigma**2*(field == "bed")
                 - np.diag(cross@np.linalg.solve(K, cross.T)))
    v = dict(beta_norm=np.array([np.linalg.norm(B.T@alpha)]), noise=np.array([sigma]),
             fraction=np.array([fraction]), length=np.array([length]), scale=np.array([scale]),
             shape=np.array([shape]), local_sum=np.array([np.abs(alpha)@norm]),
             local_norm=np.array([np.linalg.norm(norm)]))
    limits = g.limits(v, radius, len(train), field)
    assert np.max(np.abs(mean-mean[0])) <= limits["mean_limit"][0]
    for key in ("sd_first", "sd_second"):
        assert np.max(np.abs(sd-sd[0])) <= limits[key][0]
    assert np.min(sd) >= limits["floor"][0]
