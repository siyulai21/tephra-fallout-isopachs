"""Analytical controls for translating and conditioning a regional log integral.

Every test below uses manufactured coefficients and known spatial rows.
No field archive, likelihood implementation or posterior sample enters.
"""

from itertools import product
from math import exp, erfc, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp, ndtr

from .enco_projection import Boxes, Group, GUARD, TOL, discrepancy
from .enco_projection_bins import STEPS, direct, nodes
from .enco_projection_search import calculate, translated


def constant(log_ratio):
    """Strict survival in the degenerate case outside the slope calculation."""
    if not np.isfinite(log_ratio):
        raise ValueError("Invalid constant")
    return int(log_ratio > 0.)


def affine():
    """One spatial loading. The shifted result is exact before the guard."""
    rows = []
    for s,d in product((.05,.7,2.),(0.,.3,2.5)):
        L = np.diag([s/4.,.5])
        C = L@L.T
        c = np.array([[4.,2.*d]])
        D = np.hypot(s,d)
        box = Boxes(c,np.zeros_like(c),C)
        mus = np.array([-D*D-1., -D*D, -D*D+.63, .15])
        means = np.broadcast_to([.12,-.34],(len(mus),2))
        values = Group(box,mus[:,None]-means@c.T,means)
        result = translated(values)
        z = result.labels["nominal_z_shift"]+GUARD
        true = -mus/D
        observed = discrepancy(z,true)
        discrepancy(result.labels["z_dual"],true)
        # Compute the exact affine answer at the analytical translation,
        # independently of the search path.
        g = (c@L).ravel()
        h = -np.maximum(0.,1.+mus[:,None]/D**2)*g
        shifted = mus+.5*D**2+h@g
        t = np.clip(np.sqrt(np.maximum(0.,-2.*shifted)),s,D)
        direct_z = t/2.-shifted/t-np.linalg.norm(h,axis=1)
        discrepancy(direct_z,true)
        for i,m in enumerate(mus):
            rows.append(dict(s=s,d=d,mean=m,true_z=true[i],shifted_z=z[i],analytic=direct_z[i],
                             dual=result.labels["z_dual"][i],ceiling=result.labels["nominal_shift"][i],
                             exact=ndtr(-true[i]),error=abs(z[i]-true[i]),batch_error=observed))
    if [constant(x) for x in (-1.,0.,1.)] != [0,0,1]:
        raise ArithmeticError("Constant tie lost")
    return rows


def conditional_integral(base, signed, amplitude):
    """Condition only on the single nonintercept normal of a small example."""
    if len(base) != 2 or len(signed) != 2 or amplitude <= 0.:
        raise ValueError("A two-location problem with positive amplitude is required")

    def integrand(y):
        x = np.logaddexp(base[0]+y*signed[0],base[1]+y*signed[1])
        return .5*erfc(-x/(sqrt(2.)*amplitude))*exp(-.5*y*y)/sqrt(2.*pi)

    result = quad(integrand,-12.,12.,points=np.arange(-11.,12.),epsabs=1.e-13,
                  epsrel=1.e-11,limit=300,full_output=1)
    if len(result) != 3:
        raise ArithmeticError("Unresolved synthetic quadrature")
    value,error = result[:2]
    error += erfc(12./sqrt(2.))
    if not (0. <= error <= TOL and 0. <= value <= 1.+TOL):
        raise ArithmeticError("Invalid Gaussian integral control")
    return value,error


def sample_boxes(s,d,weight,correlation,inflated):
    """Two centres with true loadings and one independent common amplitude."""
    # The law is defined in a rotated system to exercise whitening.
    L = np.array([[s/4.,0.],[correlation,.65]])
    C = L@L.T
    w = np.linalg.solve(L,[1.,0.])
    w /= np.linalg.norm(w)
    v = np.array([-w[1],w[0]])
    p = L@v
    if p[1] <= 0.:
        raise ArithmeticError("Unexpected manufactured orientation")
    c = np.column_stack((np.full(2,4.),(np.array([d,-d])-4.*p[0])/p[1]))
    allowance = np.zeros_like(c)
    if inflated:
        allowance[:,1] = [.07,.13]
    box = Boxes(c,allowance,C)
    discrepancy(w,box.w)
    means = np.array([[.12,-.21]])
    center = np.log([weight,1.-weight])[None,:]-2.*d
    masses = center-means@c.T
    group = Group(box,masses,means)
    return group,v,masses


def patches():
    rows = []
    for s,d,weight,corr,inflated in product((.2,.75),(1.5,8.),(.5,.78),(0.,.13),(False,True)):
        group,v,masses = sample_boxes(s,d,weight,corr,inflated)
        box = group.boxes
        C = box.L@box.L.T
        p = box.L@v
        x = box.center+box.allowance*np.array([[0.,-.9],[0.,.7]])
        loading = x@box.L
        known = x@group.mean[0]+masses[0]
        discrepancy(loading@box.w,box.s)
        exact,error = conditional_integral(known,x@p,box.s)
        data,controls = calculate(group,0)
        if len(controls) != 8:
            raise ArithmeticError("Missing scalar projection controls")
        for name in ("nominal","adverse"):
            if data[name+"_new"][0]+error+TOL < exact:
                raise ArithmeticError("A constructive ceiling fell below the integral")
        margin = np.inf
        for vector in (np.zeros(2),np.array([2.,-1.]),np.array([-.34,1.6])):
            evaluated = group.evaluate(vector[None,:])
            expected = logsumexp(known+loading@vector+.5*np.sum(loading**2,axis=1))
            margin = min(margin,evaluated.bound[0]-expected)
        t = nodes(STEPS[1])
        start = group.evaluate(np.zeros_like(group.mean))
        conditional,B = group.projected(start.terms,v[None,:],t)
        residual = np.sum((x@(C-np.outer(p,p)))*x,axis=1)
        reference = logsumexp(known+t[:,None]*(x@p)+.5*residual,axis=1)
        margin = min(margin,(conditional[0]-reference).min())
        if margin < -TOL or B[0] < np.sqrt(residual.max())-TOL:
            raise ArithmeticError("Signed boxes miss an integrated moment")
        exchange,exchange_error = conditional_integral(known,-(x@p),box.s)
        discrepancy(exchange,exact)
        symmetric = weight == .5 and not inflated
        if symmetric:
            if data["gradient_active"][0] or not data["vertex_active"][0]:
                raise ArithmeticError("Expected a vanished transverse gradient")
            if d == 8. and not (data["nominal_shift"][0] > .99 and
                                 data["nominal_projection"][0] < .10):
                raise ArithmeticError("Lost the symmetric-patch separation")
        rows.append(dict(s=s,d=d,weight=weight,correlation=corr,inflated=inflated,
                         amplitude=box.s,probability=exact,error=error,
                         reflected=exchange,reflection_error=exchange_error,
                         log_margin=margin,shift=data["nominal_shift"][0],
                         projection=data["nominal_projection"][0],
                         nominal=data["nominal_new"][0],adverse=data["adverse_new"][0],
                         gradient_active=bool(data["gradient_active"][0]),
                         scalar_error=max(r["error"] for r in controls),
                         smallest_slack=min(r["slack"] for r in controls)))
    return rows


def chord_controls():
    rows = []
    for step in STEPS:
        u = nodes(step)
        for name,z in (("positive",5.-.10*u*u),("negative",-1.-.08*u*u),
                       ("mixed",.31+1.32*u-.2*u*u),("opposite",-.99*u),
                       ("steep",800.*(u-.031)),("zero",0.*u),
                       ("low",np.full_like(u,-62.)),("high",np.full_like(u,64.))):
            rows.append(dict(step=step,case=name,**direct(z,step)))
    return rows


def controls():
    return {"affine":affine(),"patches":patches(),"chords":chord_controls()}

