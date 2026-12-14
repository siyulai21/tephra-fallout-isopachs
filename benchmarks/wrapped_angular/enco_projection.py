"""Translation and conditional first-moment bounds in one point-conditioned group.

Coefficient vectors, whitened translations and log vertex masses each
have one row per mean shape. The spatial boxes and coefficient covariance
are shared within each group. See enco-projection/design.md.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

TOL = 1.e-8
LOG_TOL = 1.e-7
GUARD = 1.e-7


def finite(*args):
    if any(not np.isfinite(a).all() for a in args):
        raise ValueError("Expected finite arrays")


def size(a):
    return np.linalg.norm(a, axis=-1)


def discrepancy(a, b, tol=TOL):
    value = float(np.max(abs(np.asarray(a)-b), initial=0.))
    if not value <= tol:
        raise ArithmeticError("Error exceeds tolerance", value, tol)
    return value


def radial_limit(x, low, high):
    """inf_{low <= t <= high} t/2 - x/t with a positive lower slope."""
    x, s, b = np.broadcast_arrays(*[np.asarray(a, float) for a in (x,low,high)])
    finite(x,s,b)
    if np.any(s <= 0.) or np.any(b < s):
        raise ValueError("Require a positive independent amplitude and ordered slopes")
    t = np.clip(np.sqrt(np.maximum(0., -2.*x)), s, b)
    value = .5*t - x/t
    finite(value)
    return value


def floors(x, low, high, radius, *, translated):
    """True Gaussian quantile floor by label, with both numerical guards."""
    penalty = radius if translated else 0.
    nominal = radial_limit(x, low, high)-penalty-GUARD
    adverse = radial_limit(x+LOG_TOL*(1.+radius), low-TOL, high+TOL)
    if translated:
        adverse -= radius+TOL*(1.+radius)
    adverse -= GUARD
    if np.any(adverse > nominal+TOL):
        raise ArithmeticError("Adverse perturbation sharpened the probit bound")
    return nominal, adverse


def normalized(logs):
    """Column-wise components within a row, including the log normalizer."""
    peak = np.max(logs, axis=-1, keepdims=True)
    exp = np.exp(logs-peak)
    total = exp.sum(axis=-1, keepdims=True)
    log_sum = (peak+np.log(total))[..., 0]
    finite(log_sum)
    return log_sum, exp/total


@dataclass(frozen=True)
class Evaluation:
    bound: np.ndarray
    gradient: np.ndarray
    terms: np.ndarray


class Boxes:
    """A finite cover of spatial rows for one Gaussian covariance group."""

    def __init__(self, center, allowance, covariance):
        c,d,C = [np.asarray(a,float) for a in (center,allowance,covariance)]
        finite(c,d,C)
        if (c.ndim != 2 or c.shape != d.shape or not c.size or C.shape != (c.shape[1],)*2 or
                np.any(d < 0.) or not np.all(c[:,0] == 4.) or np.any(d[:,0] != 0.)):
            raise ValueError("Incompatible spatial boxes, covariance or intercept")
        self.symmetry = discrepancy(C.T,C,1.e-12)
        C = .5*(C+C.T)
        eig = np.linalg.eigvalsh(C)
        if eig[0] <= 0. or eig[-1] > 1.+1.e-12:
            raise ValueError("Require a positive definite Gaussian contraction")
        self.low, self.high = eig[0],eig[-1]
        self.center, self.allowance = c,d
        self.L = L = np.linalg.cholesky(C)
        self.cholesky = discrepancy(L@L.T,C)
        e = np.zeros(len(C))
        e[0] = 1.
        w = solve_triangular(L, e, lower=True)
        self.s = 4./size(w)
        self.w = w/size(w)
        self.intercept = discrepancy(L@self.w, .25*self.s*e)
        projected = c@C
        var = np.sum(c*projected+2.*d*np.abs(projected)+d*d,axis=1)
        finite(var)
        if self.s <= TOL or np.min(var) < self.s**2-TOL:
            raise ArithmeticError("Invalid independent amplitude or variance box")
        self.var = np.maximum(self.s**2,var)
        self.B = float(np.sqrt(self.var.max()))
        discrepancy(size(self.w),1.)

    def project(self, direction):
        """Remove only the component along the independent amplitude."""
        a = np.asarray(direction, float)
        finite(a)
        if a.ndim != 2 or a.shape[1] != len(self.w):
            raise ValueError("Invalid projection dimension")
        orth = a-(a@self.w)[:,None]*self.w
        length = size(orth)
        use = length >= 1.e-10
        v = np.divide(orth, length[:,None], out=np.zeros_like(orth), where=use[:,None])
        norm_error = discrepancy(size(v[use]),1.)
        orth_error = discrepancy(v@self.w,0.)
        if norm_error > TOL or orth_error > TOL:
            raise ArithmeticError("Inaccurate projection")
        return v, use


class Group:
    """Log threshold-scaled masses and posterior means for a batch of labels."""

    def __init__(self, boxes, log_mass, mean):
        m,b = np.asarray(log_mass,float), np.asarray(mean,float)
        finite(m,b)
        c = boxes.center
        if b.ndim != 2 or not b.size or b.shape[1] != c.shape[1] or m.shape != (len(b),len(c)):
            raise ValueError("Expected matching nonempty label batches")
        self.boxes = boxes
        self.mean = b
        self.base = m+.5*boxes.var

    def evaluate(self, h):
        h = np.asarray(h, float)
        finite(h)
        if h.shape != self.mean.shape:
            raise ValueError("One translation per mean shape required")
        c,d,L = self.boxes.center,self.boxes.allowance,self.boxes.L
        x = self.mean+h@L.T
        terms = self.base+x@c.T+abs(x)@d.T
        bound, weight = normalized(terms)
        grad = (weight@c+np.sign(x)*(weight@d))@L
        finite(grad)
        return Evaluation(bound,grad,terms)

    def projected(self, terms, v, nodes):
        """Conditional log-moment upper at all nodes. A zero v means skipped."""
        box = self.boxes
        y = np.asarray(nodes, float)
        finite(terms,v,y)
        if v.shape != self.mean.shape or terms.shape != self.base.shape or y.ndim != 1 or not y.size:
            raise ValueError("Projection or vertex mismatch")
        vnorm = size(v)
        discrepancy(vnorm[vnorm!=0.],1.)
        discrepancy(v@box.w,0.)
        p = v@box.L.T
        signed = p@box.center.T
        allowance = abs(p)@box.allowance.T
        gain = np.maximum(0.,abs(signed)-allowance)**2
        variance = box.var-gain
        if np.any(variance < box.s**2-TOL):
            raise ArithmeticError("Conditional variance ceiling below the intercept")
        B = np.sqrt(np.maximum(box.s**2, np.max(variance,axis=1)))
        if np.any(B > box.B+TOL):
            raise ArithmeticError("Projecting increased the slope ceiling")
        # Evaluate the same fixed projection on all nodes. The absolute
        # mean box uses a triangle bound and so has a kink at y = 0.
        base = terms-.5*np.minimum(gain,box.var-box.s**2)
        stack = base[:,None,:]+y[None,:,None]*signed[:,None,:]
        stack += abs(y)[None,:,None]*allowance[:,None,:]
        peak = np.max(stack,axis=-1,keepdims=True)
        stack -= peak
        np.exp(stack,out=stack)
        value = peak[...,0]+np.log(stack.sum(axis=-1))
        finite(B,value)
        return value,B

