"""Independent repeated-risk reconstruction from only public geometry and priors.

Use dense ambient Gaussian likelihoods and solve their affine crossings in
an orthonormal residual direction, then integrate over an independent
standard-normal direction. Reads no layouts, packets, forecasts or scores.
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
from time import process_time
import csv
import math
import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.linalg import solve_triangular
from scipy.special import ndtr

OUT = Path(__file__).resolve().parent
S = .40
SHIFTS = np.log([.01, 1., 100.])
MASKS = ("inner", "full", "random", "sector")
SIGMA2 = 16.
F = 1./298.257223563
e = np.sqrt(F*(2.-F))
def q(s):
    return (1-e**2)*(s/(1-e**2*s**2)+np.log((1+e*s)/(1-e*s))/(2*e))

D = 2.*6378.137*np.sqrt(q(1.)/2.)
phi = np.deg2rad(47.)
K = 2.*6378.137*np.cos(phi)/(D*np.sqrt((1.-e**2*np.sin(phi)**2)*(1.-(q(np.sin(phi))/q(1.))**2)))


def points(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    origin = rng.uniform(-np.pi, np.pi)
    radii = np.exp(rng.uniform(-.18, .18, 8))*(4.*2.**np.arange(8))
    r = np.repeat(radii, 12)
    sector = np.arange(96) % 12
    theta = origin+(sector+rng.uniform(-.5, .5, 96))*np.pi/6.
    east = np.round(K*r*np.sin(theta), 6)/K
    north = np.round(r*np.cos(theta)/K, 6)*K
    # Skip the variates used in the original ordering. Never store or inspect them.
    rng.normal(0., S, 96)
    u = rng.random((8, 12))
    rng.permutation(96)
    random = (u > np.partition(u, 2, axis=1)[:, 2:3]).ravel()
    keep = (np.arange(96)<72, np.ones(96, bool), random, (sector > 1) & (sector < 11))
    return np.hypot(east, north), np.arctan2(east, north)-origin, keep


def prior():
    """Integrate the still-air thickness directly using log slant distance."""
    refs = []
    for s, reach in product((3., 12., 48., 192.), (30., 100., 300., 1000., 3000., 10000.)):
        def integrand(u):
            v = s*np.exp(u)
            return 2.*np.pi*1.e-3*v*v*(s/v)**3*(reach+v)/(reach+s)*np.exp((s-v)/reach)
        value, err = quad(integrand, 0., np.log(np.hypot(s, D)/s), epsabs=1.e-14, epsrel=1.e-13)
        assert err/value < 1.e-11
        refs.append(np.log(value))
    return np.array(refs)


def shapes(seed, scale):
    r, theta, masks = points(seed)
    def area(length):
        u = D/length
        return 2.*np.pi*length**2*(1.-(1.+u)*np.exp(-u))
    def angular(strength, turn):
        k = strength*r/(r+15.)*(1.-(r/D)**2)
        return np.exp(k*np.cos(theta-np.deg2rad(turn)))/np.i0(k)
    core = 25.e5/area(28.)*np.exp(-r/28.)*angular(6., 0.)
    broad = 25.e5/area(1250.)*angular(.8, 52.)
    mu = np.array([np.log(core+broad*np.exp(-r/h)) for h in (1250., scale)])
    volume = np.array([50., 25.+25.*area(scale)/area(1250.)])
    return mu, volume, masks


def evaluate(mu, volume, prior):
    """True shape, centre shift, fitted rule, fitted shape, residual coordinate, prior anchor, reading."""
    n = mu.shape[1]
    L = np.linalg.cholesky(S*S*np.eye(n)+SIGMA2*np.ones((n,n)))
    axis = np.ones(n)/np.sqrt(n)
    d = mu[1]-mu[0]
    u = d-axis*(axis@d)
    u /= np.linalg.norm(u)
    assert abs(u@axis) < 2.e-13
    anchor = np.log([[volume[0], volume[0]], [volume[0], volume[1]]])
    fitted = (mu[None,None,:,None,:] + SHIFTS[:,None,None,None,None]
              + prior[None,None,None,:,None]-anchor[None,:,:,None,None])
    observed = mu[:,None,:]+S*np.array([-1., 0., 1.])[None,:,None]*u[None,None,:]
    residual = observed[:,None,None,None,:,None,:]-fitted[None,:,:,:,None,:,:]
    a = solve_triangular(L, residual.reshape(-1,n).T, lower=True).T.reshape(residual.shape)
    c = solve_triangular(L, S*axis, lower=True)
    base = -.5*np.sum(a*a, axis=-1)
    linear = -(a@c)
    # The common quadratic term -z² cᵀc/2, determinant and weight 1/24 cancel.
    def odds(z):
        x = base+linear*z
        v = x.max(axis=-1)
        ln = v+np.log(np.exp(x-v[...,None]).sum(axis=-1))
        return ln[:,:,:,1]-ln[:,:,:,0]
    curvature = max(np.max(abs(np.diff(odds(z),n=2,axis=-1))) for z in (-10.,0.,10.))
    assert curvature < 1.e-10
    def kernel(z):
        log = odds(z)
        slope = .5*(log[...,2]-log[...,0])
        assert np.all(slope>0.)
        cut = -log[...,1]/slope
        p = ndtr(-cut)
        extra = p[:,:,1]-p[:,:,0]
        both = np.concatenate((log[...,1], p, np.maximum(extra,0.)[:,:,None],
                               np.maximum(-extra,0.)[:,:,None]),axis=-1)
        return np.exp(-.5*z*z)*both/np.sqrt(2.*np.pi)
    values, err = quad_vec(kernel, -12., 12., epsabs=1.e-12, epsrel=1.e-12, norm="max", points=[0.])
    assert err < 1.e-9
    for truth in (0,1):
        for ix,name in enumerate(("small","reference","large")):
            log_s,log_i,p_s,p_i,up,down = values[truth,ix]
            b = 1.-p_s if truth else p_s
            a1 = 1.-p_i if truth else p_i
            yield dict(truth=truth, shift=name, shared=b, independent=a1, change=a1-b,
                       p_shared=p_s, p_independent=p_i, independent_only=up, shared_only=down,
                       log_shared=log_s, log_independent=log_i, oracle=ndtr(-np.linalg.norm(d)/(2.*S)),
                       curvature=curvature, numerical_error=err)


def main():
    start = process_time()
    rows = []
    centres = prior()
    np.savetxt(OUT/"prior.csv", centres, delimiter=",")
    for scale, seed in product((2500, 625, 1875), (72437, 191411, 333667)):
        mu, volume, masks = shapes(seed, scale)
        for mode, keep in zip(MASKS,masks,strict=True):
            assert keep.sum() == (96 if mode == "full" else 72)
            for item in evaluate(mu[:,keep], volume, centres):
                row = dict(scale=scale, seed=seed, mask=mode, volume=volume[1], **item)
                rows.append(row)
                if scale == 2500 and mode in MASKS[:2] and item["shift"]=="reference":
                    print(seed,mode,item["truth"],item["change"], flush=True)
    assert len(rows)==216
    path = OUT/"reconstructed.csv"
    with path.open("x") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("CPU s",process_time()-start)
    print("data sha256",sha256(path.read_bytes()).hexdigest())
    print("code sha256",sha256(Path(__file__).read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
