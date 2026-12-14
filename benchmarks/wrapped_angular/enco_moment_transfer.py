"""Conditional lognormal caps and a constrained Gaussian event comparison.

The majorant bounds the probability of a volume threshold within one label
of the normalized posterior. A separate likelihood-ratio comparison bounds
the corresponding original probability. See enco-moment-transfer/design.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import erf, log_ndtr, logsumexp, ndtr, ndtri_exp

from .enco_overlap import MIN_LOG, TOL, logarithms

LOG_SQRT_2PI = .5*np.log(2.*np.pi)
TINY = np.exp(MIN_LOG)


def log_density(x):
    return -.5*x*x-LOG_SQRT_2PI


@dataclass(frozen=True)
class Join:
    """Enclose the contact point in standard Gaussian coordinates."""

    sigma: np.ndarray
    left: np.ndarray
    right: np.ndarray
    log_slope_upper: np.ndarray
    log_x_upper: np.ndarray


def tangency(sigma):
    """Enclose phi(y)/Phi(y) = sigma, retaining the zero-variance limit."""
    s = np.asarray(sigma, dtype=float)
    if not np.isfinite(s).all() or np.any((s < 0.) | (s > 4.+TOL)):
        raise ValueError("Expected nonnegative log-intercept SD at most four")
    active = s > 0.
    sd = s[active]
    low = -sd
    high = np.ones_like(sd)
    target = np.log(sd)

    def score(y):
        return log_density(y)-log_ndtr(y)-target

    for _ in range(8):
        need = score(high) > 0.
        if not need.any():
            break
        high[need] *= 2.
    for _ in range(64):
        mid = .5*(low+high)
        positive = score(mid) > 0.
        low, high = np.where(positive, mid, low), np.where(positive, high, mid)
    low = np.maximum(low-1.e-10, -sd)
    high += 1.e-10
    if not ((score(low) > 0.).all() and (score(high) < 0.).all()
            and ((high > low) & (high-low < 1.e-8)).all()):
        raise ArithmeticError("Tangency root is not bracketed")
    left = np.full_like(s, np.inf)
    right = left.copy()
    slope = np.zeros_like(s)
    join = slope.copy()
    left[active], right[active] = low, high
    slope[active] = log_density(low+sd)-target
    join[active] = sd*(high+.5*sd)
    return Join(s, left, right, slope, join)


def log_caps(log_ratio, join):
    """Bound E[g_sigma(W/T)] given only E[W]/T ≤ exp(log_ratio).

    Zero means are permitted. Infinite upper bounds leave the event unrestricted.
    The enlargement is applied to the slope and the switch point separately.
    """
    u, sd, slope, cut = np.broadcast_arrays(
        np.asarray(log_ratio, dtype=float), join.sigma, join.log_slope_upper, join.log_x_upper)
    if np.isnan(u).any():
        raise ValueError("Unknown moment ratio")
    markov = np.minimum(0., u)
    line = u+slope
    curved = (sd > 0.) & (u >= cut)
    with np.errstate(over="ignore"):
        z = u[curved]/sd[curved]-.5*sd[curved]
    line = np.array(line, copy=True)
    line[curved] = log_ndtr(z)
    bound = np.minimum(line, markov)
    if np.isnan(bound).any() or np.any(np.isneginf(bound) & np.isfinite(u)):
        raise ArithmeticError("Invalid conditional probability cap")
    return markov, bound


def power(log_cap, d):
    """Log of the Gaussian comparison curve for any probability in [0,1]."""
    x, shift = logarithms(log_cap, d)
    if not ((x <= 0.).all() and (shift >= 0.).all() and np.isfinite(shift).all()):
        raise ValueError("Invalid Gaussian input")
    z = ndtri_exp(x)
    # Preserve exact endpoints and the zero-displacement identity.
    y = np.where(shift == 0., x, log_ndtr(z+shift))
    if np.isnan(y).any() or np.any(y > 0.) or np.any(y < x-1.e-8):
        raise ArithmeticError("Inconsistent probit transformation")
    return z, np.maximum(x, y)


def direct(log_weights, log_cap, d):
    """Compute a direct sum of weighted, possibly shifted, event ceilings."""
    a, x = logarithms(log_weights, log_cap)
    if (a > 0.).any():
        raise ValueError("Invalid posterior masses")
    z, y = power(x, d)
    terms = a+y
    active = terms >= MIN_LOG
    reserve = int((~active & np.isfinite(a) & np.isfinite(x)).sum())*TINY
    value = float(np.exp(logsumexp(terms[active])))
    alternate = float(np.exp(a)@ndtr(z+d))
    err = abs(value-alternate)
    if err > TOL or not np.isfinite(err):
        raise ArithmeticError("Different direct probability evaluations disagree")
    return dict(raw=value, alternate=alternate, error=err,
                reserve=reserve, upper=min(1., max(value+reserve, alternate)))


@dataclass
class Budget:
    """Retain the live terms of a capped price search under two probability laws."""

    p: np.ndarray
    q: np.ndarray
    d: np.ndarray
    cap: np.ndarray
    ceiling: np.ndarray
    omitted: int

    @classmethod
    def prepare(cls, log_p_high, log_q_low, d, cap):
        p, q, d, h = logarithms(log_p_high, log_q_low, d, cap)
        if ((p > 0.).any() or (q > 0.).any()
                or (d < 0.).any() or not np.isfinite(d).all() or (h > 0.).any()):
            raise ValueError("Invalid budget inputs")
        # Every excess is at most p. One exp(-700) allowance per omitted
        # positive term is independent of the price or the optimizer.
        possible = np.isfinite(h) & np.isfinite(p)
        keep = possible & (p >= MIN_LOG)
        return cls(p[keep], q[keep], d[keep], h[keep], ndtri_exp(h[keep]),
                   int((possible & ~keep).sum()))

    def proposals(self, r):
        """Choose multipliers only. No precision claim relies on this search."""
        mass = np.exp(self.q)
        gap = self.p-self.q
        positive = self.d > 0.
        flat = (~positive) & np.isfinite(self.q)
        flat_mass = mass[flat]*np.exp(self.cap[flat])
        flat_gap = gap[flat]
        scale, shift, m, cut = [x[positive] for x in (self.d, gap, mass, self.ceiling)]

        def spend(price):
            with np.errstate(over="ignore"):
                z = np.minimum(cut, (shift-price)/scale-.5*scale)
            return float(m@ndtr(z)+flat_mass[flat_gap > price].sum())

        left, right = -32., 32.
        bracketed = spend(left) >= r >= spend(right)
        for _ in range(28):
            centre = .5*(left+right)
            if spend(centre) > r:
                left = centre
            else:
                right = centre
        return (("unit", 0.), ("left", left), ("right", right)), bracketed

    def price(self, log_price, r):
        """Recompute the constrained objective at a fixed positive multiplier."""
        if not np.isfinite(log_price) or abs(log_price) > 32. or not 0. <= r <= 1.:
            raise ValueError("Invalid price or budget")
        p, q, d = self.p, self.q, self.d
        a = q+log_price
        # At zero displacement either endpoint is optimal at a tie.
        # If q=0 the whole cap is optimal even for a positive price.
        flat = d == 0.
        live = (~flat) | (p > a)
        z = self.ceiling.copy()
        with np.errstate(over="ignore"):
            z[~flat] = np.minimum(z[~flat], ((p[~flat]-q[~flat])-log_price)/d[~flat]-.5*d[~flat])
        z[~live] = -np.inf
        capped = (z == self.ceiling) & live
        log_size = np.where(capped, self.cap, log_ndtr(z))
        log_weighted = p+np.where(flat, log_size, np.maximum(log_size, log_ndtr(z+d)))
        log_charged = a+log_size
        # The optimizer always has nonnegative excess. Its upper bound
        # can use the entire first term if a difference is ill-conditioned.
        tiny = live & (log_weighted < MIN_LOG)
        use = live & ~tiny
        basis = log_weighted[use]
        charge = log_charged[use]
        diff = charge-basis
        eps = 64.*np.finfo(float).eps*(1.+np.abs(basis)+np.abs(charge))
        fallback = np.isfinite(charge) & (diff >= -np.maximum(1.e-12, eps))
        raw = np.exp(basis)
        terms = raw.copy()
        stable = ~fallback
        terms[stable] *= -np.expm1(diff[stable])
        # Preserve the full-term fallback and also bound the ambiguity
        # by a Gaussian CDF difference. The latter handles tiny positive
        # shifts at a likelihood-ratio tie. For 0 <= x <= h use
        # (p-a)x+p(G_d(x)-x) <= (p-a)_+ h + p erf(d/sqrt(8)).
        if fallback.any():
            j = np.flatnonzero(use)[fallback]
            gain = -np.expm1(np.minimum(0., a[j]-p[j]))
            upper = np.exp(p[j])*(gain*np.exp(self.cap[j])+erf(d[j]/np.sqrt(8.)))
            terms[fallback] = np.minimum(raw[fallback], upper)
        if not np.isfinite(terms).all() or (terms < 0.).any():
            raise ArithmeticError("Invalid constrained price term")
        # A possible subnormal difference receives its own allowance.
        tiny_count = self.omitted+int(tiny.sum())+int((terms < TINY).sum())
        reserve = tiny_count*TINY
        excess = float(terms.sum())
        ambiguous = float(terms[fallback].sum())
        first_term = float(raw[fallback].sum())
        check = np.maximum(0., np.exp(p)*ndtr(z+d)-np.exp(a)*ndtr(z))
        alternate = float(check.sum())
        deviation = max(0., alternate-excess-reserve, excess-ambiguous-alternate)
        if not np.isfinite(deviation) or deviation > TOL:
            raise ArithmeticError("Different dual evaluations disagree")
        high = max(excess+reserve, alternate)
        legacy = np.where(fallback, raw, terms)
        unrefined_reserve = (self.omitted+int(tiny.sum())+int((legacy < TINY).sum()))*TINY
        unrefined = max(float(legacy.sum())+unrefined_reserve, alternate)
        budget_term = float(np.exp(log_price)*r)
        return dict(log_lambda=log_price, raw=excess, alternate=alternate, error=deviation,
                    fallback=int(fallback.sum()), ambiguous=ambiguous, first_term=first_term,
                    tiny=tiny_count, reserve=reserve, live=len(d), capped=int(capped.sum()),
                    ties=int(((p == a) & flat).sum()),
                    active_cost=float(np.exp(q)@ndtr(z)), budget_term=budget_term,
                    objective=high+budget_term, unrefined=unrefined+budget_term)


def compare(p, q, d, cap, previous_q, markov_q):
    """Compute separate direct bounds before applying a common event budget."""
    if not 0. <= previous_q <= 1. or not 0. <= markov_q <= 1.:
        raise ValueError("Invalid aggregate upper bound")
    original = direct(p.high, cap, d)
    normalized = direct(q.high, cap, np.zeros_like(d))
    r = min(previous_q, markov_q, normalized["upper"])
    budget = Budget.prepare(p.high, q.low, d, cap)
    prices, bracketed = budget.proposals(r)
    zero = dict(proposal="zero", log_lambda=-np.inf, objective=original["upper"], unrefined=original["upper"],
                **{key: original[key] for key in ("raw", "alternate", "error", "reserve")})
    details = [zero]+[dict(proposal=label, **budget.price(t, r)) for label, t in prices]
    if any(not np.isfinite(x["objective"]) for x in details):
        raise ArithmeticError("Nonfinite price")
    chosen = min(details, key=lambda x: x["objective"])
    out = dict(r=r, p_direct=original["upper"], q_direct=normalized["upper"],
               q_error=normalized["error"], q_reserve=normalized["reserve"],
               p_upper=chosen["objective"], choice=chosen["proposal"],
               p_unrefined=min(x["unrefined"] for x in details),
               bracketed=bracketed, unrestricted=int((cap == 0.).sum()),
               tiny_caps=int((np.isfinite(cap) & (cap < MIN_LOG)).sum()),
               q_tiny=int(((q.low < MIN_LOG) & np.isfinite(q.low)).sum()),
               q_underflows=int(((np.exp(q.low) == 0.) & np.isfinite(q.low)).sum()),
               p_omitted=budget.omitted)
    return out, details
