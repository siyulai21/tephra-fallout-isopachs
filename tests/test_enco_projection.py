"""Tests of the Enco single-Gaussian projection bound without historical data."""
from itertools import product

import numpy as np
import pytest
from scipy.special import ndtr, logsumexp

from benchmarks.wrapped_angular.enco_projection import Boxes, Group, GUARD, TOL, radial_limit
from benchmarks.wrapped_angular.enco_projection_bins import STEPS, RADIUS, upper, bins, nodes, chords
from benchmarks.wrapped_angular.enco_projection_checks import affine, sample_boxes, chord_controls, patches
from benchmarks.wrapped_angular.enco_projection_search import calculate, translated


def test_affine_sharpness_and_duality():
    records = affine()
    assert len(records) == 36
    assert max(r["error"] for r in records) < TOL
    assert all(r["ceiling"] >= r["exact"]-TOL for r in records)
    assert max(abs(r["analytic"]-r["dual"]) for r in records) < TOL


def test_symmetric_lobes_and_box_checks():
    rows = patches()
    assert len(rows) == 32
    for row in rows:
        assert row["log_margin"] >= -TOL
        assert row["nominal"]+TOL >= row["probability"]
        assert row["adverse"]+TOL >= row["nominal"]
        if not row["inflated"] and row["weight"] == .5:
            assert not row["gradient_active"]
            if row["d"] == 8.:
                assert row["projection"] < .10 < row["shift"]


@pytest.mark.parametrize("step",STEPS)
def test_bins_and_chord_directions(step):
    mass,fraction,ok,outside = bins(step)
    assert ok.all()
    np.testing.assert_allclose(mass.sum()+outside,1.,rtol=0.,atol=1.e-14)
    for c in (-7.,-2.,0.,1.,12.):
        result = upper(np.full_like(nodes(step),c),step)
        np.testing.assert_allclose(result,outside+ndtr(-c)*(1.-outside),atol=1.e-14)
    for a,b,w in product((-20.,-1.,0.,1.,20.),(-.3,0.,1.,8.),(.01,.5,.98)):
        bound = float(chords(a,b,w))
        assert max(float(ndtr(-((1.-w)*a+w*b))),
                   (1.-w)*float(ndtr(-a))+w*float(ndtr(-b))) <= bound+1.e-13
    assert outside == 2.*ndtr(-RADIUS)


def test_direct_scalar_chords():
    records = chord_controls()
    assert len(records) == 16
    for r in records:
        assert -TOL <= r["slack"] and r["error"] < TOL


def test_fixed_slope_extremes():
    x=np.array([-70.,-2.,-.1,0.,12.,200.])
    result=radial_limit(x,.2,2.)
    assert np.all(np.diff(result)<0.)
    np.testing.assert_allclose(result[:2],1.-x[:2]/2.)
    np.testing.assert_allclose(result[-3:],.1-x[-3:]/.2)
    np.testing.assert_allclose(result[2],np.sqrt(.2))
    for s,B in ((1.,-.1),(0.,1.),(1.1,1.)):
        with pytest.raises(ValueError):
            radial_limit(x,s,B)


def test_subgradients_and_optimization_ceilings():
    group,_,_ = sample_boxes(.45,1.5,.75,.13,True)
    result = translated(group)
    box=group.boxes
    for h in (np.array([[.1,.3]]),np.array([[-.8,.45]]),np.array([[0.,0.]])):
        x = group.evaluate(h)
        z = radial_limit(x.bound,box.s,box.B)-np.linalg.norm(h)
        assert z <= result.labels["z_dual"]+TOL
        for direction in (np.array([[.3,1.9]]),np.array([[-2.,-8.]])):
            other=group.evaluate(h+direction)
            assert other.bound >= x.bound+np.sum(x.gradient*direction)-TOL
            eps=1.e-6
            diff=(group.evaluate(h+eps*direction).bound-group.evaluate(h-eps*direction).bound)/(2.*eps)
            np.testing.assert_allclose(diff,np.sum(x.gradient*direction),rtol=0.,atol=1.e-7)


def test_conditioning_uses_the_full_whitened_geometry():
    c = np.array([[4.,-3.,1.],[4.,2.,.5],[4.,.35,-1.5]])
    L = np.array([[.3,0.,0.],[.11,.4,0.],[.19,-.07,.6]])
    C=L@L.T
    box=Boxes(c,np.zeros_like(c),C)
    np.testing.assert_allclose(box.s,4./np.sqrt(np.linalg.inv(C)[0,0]))
    m = np.array([[-1.,-2.,.2],[-3.,.1,-1.]])
    b = np.array([[-.4,.5,-1.],[.1,.25,.5]])
    g=Group(box,m,b)
    h=np.zeros_like(b)
    v,use=box.project(np.array([[.2,.3,-.4],[1.,.6,.7]]))
    assert use.all()
    t=nodes(.25)
    logs,maximum=g.projected(g.evaluate(h).terms,v,t)
    for i in range(2):
        p=L@v[i]
        conditional=C-np.outer(p,p)
        var=np.einsum("ij,jk,ik->i",c,conditional,c)
        eta=m[i]+(b[i]+t[:,None]*p)@c.T
        np.testing.assert_allclose(logs[i],logsumexp(eta+.5*var,axis=1),atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(maximum[i],np.sqrt(var.max()),atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(v[i]@box.w,0.,rtol=0.,atol=1.e-12)
    together,_=calculate(g)
    for i in range(2):
        separate,_=calculate(Group(box,m[i:i+1],b[i:i+1]))
        for key in ("nominal_shift","adverse_new","nominal_projection"):
            np.testing.assert_allclose(separate[key][0],together[key][i],rtol=0.,atol=TOL)


def test_unusable_projection_keeps_translation_only():
    box=Boxes([[4.]],[[0.]],[[.25]])
    group=Group(box,[[0.]],[[0.]])
    result,_=calculate(group)
    assert not result["vertex_active"][0] and not result["gradient_active"][0]
    assert result["nominal_projection"][0] == 1.
    assert result["nominal_shift"][0] == result["nominal_new"][0]
    assert result["nominal_shift"][0] == pytest.approx(ndtr(GUARD))


def test_rejects_invalid_boxes_and_projection_geometry():
    c=np.array([[4.,0.]])
    d=np.zeros_like(c)
    for C in (np.eye(2)*2.,np.zeros((2,2)),np.array([[1.,.01],[0.,1.]])):
        with pytest.raises((ValueError,ArithmeticError)):
            Boxes(c,d,C)
    for a,e in ((c-1.,d),(c,d-.1),(c,d+.1)):
        with pytest.raises(ValueError):
            Boxes(a,e,np.eye(2))
    box=Boxes(c,d,np.eye(2))
    group=Group(box,[[0.]],[[0.,0.]])
    for v in (np.array([[1.,0.]]),np.array([[0.,.001]])):
        with pytest.raises(ArithmeticError):
            group.projected(group.base,v,nodes(.125))
    with pytest.raises(ValueError):
        chords(.5,.75,1.1)
    with pytest.raises(ValueError):
        upper(np.zeros(3),.25)
    with pytest.raises(ValueError):
        nodes(1.)

