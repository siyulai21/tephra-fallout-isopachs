"""Native order, clipping, inherited floors and the posterior-mean identity."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_overlap_data import SHAPES, POINT, geo
from benchmarks.wrapped_angular.enco_projection import Boxes, Group, TOL
from benchmarks.wrapped_angular.enco_projection_data import SIZE, selection
from benchmarks.wrapped_angular.enco_projection_spatial import (
    compare_groups, priorities, verify_proposals, locations,
)
from benchmarks.wrapped_angular.enco_projection_study import (
    improved, METHODS, TARGETS, data_key,
)


def test_selection_is_prior_weight_times_gap_then_first_native_entry():
    x,y = np.log([.4,.2,.2,.2]),np.log([.3,.5,.5,.8])
    floor = np.array([np.log(.3),-np.inf,-np.inf,np.log(.4)])
    rank,priority,ties = selection(x,y,floor,1)
    np.testing.assert_array_equal(rank,[4,1,2,3])
    np.testing.assert_allclose(np.exp(priority),[0.,.1,.1,.08],atol=1.e-13)
    assert ties == 2
    with pytest.raises(ArithmeticError):
        selection(x,y,floor,4)
    floor[0] += 1.e-4
    with pytest.raises(ArithmeticError):
        selection(x,y,floor,2)
    floor[0] = np.nan
    with pytest.raises(ValueError):
        selection(x,y,floor,2)


def test_controls_cover_only_represented_scales():
    positions = np.arange(1,SIZE+1)
    assert priorities(positions)=={geo.SCALES[0]:0}
    positions[3],positions[-1] = positions[-1],positions[3]
    assert priorities(positions)=={geo.SCALES[0]:0,geo.SCALES[-1]:SIZE-1}
    positions[2]=positions[3]
    with pytest.raises(ValueError):
        priorities(positions)


def test_isolated_bound_cannot_cross_floor():
    table = {data_key(tag,key):np.array([.75,.98]) for tag in TARGETS for key in METHODS}
    np.testing.assert_allclose(verify_proposals(table,np.array([np.log(.7),-np.inf])),[.05,.98])
    table["gradient_adverse_coarse"][0]=.69
    with pytest.raises(ArithmeticError):
        verify_proposals(table,np.array([np.log(.7),-np.inf]))


def test_no_component_reweighting_or_unchecked_zero():
    old = np.log([.9,.6,.8,.4])
    weight = np.log([.3,.5,.2,1.])-np.log(2.)
    idx = np.array([1,0,2])
    record = improved(weight,old,idx,[.15,1.,0.],2.e-291)
    untouched = .4*.5
    expected = .15*.25+.9*.15+untouched
    assert record["upper"] == pytest.approx(expected,abs=1.e-12)
    assert record["untouched"] == pytest.approx(untouched,abs=1.e-12)
    assert record["improved"] == 2 and record["tiny"] == 1
    assert record["protected"]==2.e-291
    for order in ([0,1,1],[0,1,4],[0,1,-1],[0.,1.,2.],[0,1]):
        with pytest.raises(ValueError):
            improved(weight,old,order,[.9,.1,.2],0.)
    with pytest.raises(ValueError):
        improved(weight,old,idx,[np.nan,.1,.2],0.)


def test_all_underflow_reserve():
    result = improved(np.array([0.,-750.]),np.array([-760.,-2.]),[1],[.1],0.)
    assert result["upper"]>0. and result["upper"]>=result["protected"]
    assert result["extended"]==0.


def test_mean_shift_is_covariance_times_intercept():
    # A non-diagonal test catches reversing L and its transpose in h.
    L = np.array([[.44,0.],[-.24,.43]])
    C = L@L.T
    c = np.array([[4.,-1.],[4.,2.]])
    d = np.array([[0.,.1],[0.,.2]])
    box = Boxes(c,d,C)
    b = np.tile([.4,-.25],(SHAPES,1))
    u = np.linspace(0.,3.,SHAPES)
    normalized = b-u[:,None]*C[:,0]
    normalized[:,0] += u
    common = dict(C=C,T=[],design=(12.,1.,1.),loga=np.zeros(SHAPES))
    p = SimpleNamespace(b=b,**common)
    q = SimpleNamespace(b=normalized,**common)
    checks = dict(group=0,labels=SHAPES,coefficient=box.s**2,observation=box.s**2)
    base = SimpleNamespace(sigma=np.array([[box.s]]),u=u[None,:],groups=[checks],
                           logs=np.zeros((2,1,SHAPES,POINT+1)))
    measured,audit = compare_groups(p,q,0,base,p.design,c,d)
    assert audit["mean_error"]<=TOL
    masses = np.tile([-1.,-.4],(len(u),1))
    P = Group(measured,masses+4.*u[:,None],p.b)
    Q = Group(box,masses,q.b)
    target=Q.evaluate(np.zeros_like(b)).bound
    np.testing.assert_allclose(P.evaluate(-u[:,None]*L[0]).bound,target,atol=TOL,rtol=0.)
    # At the largest displacement both second means are positive.
    # The incorrect column shifts that mean by exactly .24*.43*u.
    wrong=P.evaluate(-u[:,None]*L[:,0]).bound-target
    end=Q.evaluate(np.zeros_like(b)).terms[-1]
    change=.24*.43*u[-1]*(c[:,1]+d[:,1])
    expected=np.logaddexp.reduce(end+change)-np.logaddexp.reduce(end)
    assert expected>TOL
    np.testing.assert_allclose(wrong[-1],expected,atol=1.e-12,rtol=0.)
    q.b=np.copy(b)
    with pytest.raises(ArithmeticError):
        compare_groups(p,q,0,base,p.design,c,d)


def test_rim_is_a_single_coordinate():
    g = SimpleNamespace(edges=np.linspace(0.,2.*6371.007180918,33),count=64,
                        half=np.pi/64.,area=np.ones(2048))
    xy=locations(g)
    assert np.all(xy[-64:]==[0.,g.edges[-1]])
    assert np.all(xy[:64]==0.)
    np.testing.assert_allclose(xy[64+16],[g.edges[1],0.],atol=1.e-10)
    g.area[0]=0.
    with pytest.raises(ValueError):
        locations(g)
