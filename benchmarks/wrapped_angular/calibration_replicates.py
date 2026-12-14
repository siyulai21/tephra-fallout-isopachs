"""Upper information limits for allocating extra Gaussian readings at visited locations."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

from .calibration_receipts import require


def gaussian_tv(information, sigma):
    require(information >= 0. and sigma > 0., "Expected nonnegative information and positive scatter")
    return 2.*ndtr(.5*np.sqrt(information)/sigma)-1.


def state(delta, shared, independent, counts, inverse=False):
    """Site averages retain all information in a fixed complete Gaussian repeat sequence."""
    covariance = shared+np.diag(independent/(1.+counts))
    factor = cho_factor(covariance, lower=True)
    x = cho_solve(factor, delta)
    q = delta @ x
    g = independent*(x/(1.+counts))**2
    if not inverse:
        return q, g
    diagonal = np.diag(cho_solve(factor, np.eye(len(delta))))
    return q, g, x, diagonal


def full_information(delta, shared, independent, extra):
    """Independent cross-check on the unreduced sequence including every extra visit."""
    sequence = np.r_[np.arange(len(delta)), np.asarray(extra, int)]
    covariance = shared[np.ix_(sequence, sequence)]+independent*np.eye(len(sequence))
    shift = solve_triangular(np.linalg.cholesky(covariance), delta[sequence], lower=True)
    return shift @ shift


def gains(x, diagonal, independent, counts, extra=1):
    """Sherman–Morrison information increments for visits all placed at any one site."""
    d = independent*extra/((1.+counts)*(1.+counts+extra))
    down = 1.-d*diagonal
    require((down > 0.).all(), "Singular visit covariance")
    return d*x*x/down


def tangent(q, gradient, counts, budget):
    """Each such plane bounds information over all nonnegative allocations of the budget."""
    return q+budget*np.max(gradient)-gradient @ counts


def relaxed(delta, shared, independent, greedy, budget, base):
    """Continuous optimization sharpens a bound. Its optimality is unnecessary."""
    def objective(counts):
        q, gradient = state(delta, shared, independent, counts)
        return -q/base, -gradient/base

    constraints = dict(type="eq", fun=lambda counts: counts.sum()-budget,
                       jac=lambda counts: np.ones_like(counts))
    result = minimize(objective, greedy, jac=True, bounds=[(0., budget)]*len(greedy), constraints=constraints,
                      method="SLSQP", options=dict(ftol=1.e-12, maxiter=500))
    value = np.clip(result.x, 0., budget)
    valid = np.isfinite(result.x).all() and value.sum() > 0.
    allocation = value*(budget/value.sum()) if valid else greedy.copy()
    report = dict(optimizer_success=bool(valid and result.success), optimizer_status=int(result.status),
                  optimizer_message=str(result.message), optimizer_iterations=int(result.nit))
    return allocation, report


def allocation(delta, kernel, fraction, budget):
    """Allow any policy for extra readings. The bound uses conditional Gaussian innovations."""
    n = len(delta)
    require(kernel.shape == (n, n) and 0. <= fraction < 1. and budget > 0 and np.any(delta),
            "Invalid spatial kernel, nugget, contrast or budget")
    shared, independent = fraction*kernel, 1.-fraction
    counts = np.zeros(n)
    path = []
    upper = np.inf
    integer = []
    for step in range(budget+1):
        q, g, x, diagonal = state(delta, shared, independent, counts, inverse=True)
        if step == 0:
            base = q
            one = base+gains(x, diagonal, independent, counts, budget)
            best = int(one.argmax())
        integer.append(q)
        upper = min(upper, tangent(q, g, counts, budget))
        if step == budget:
            break
        gain = gains(x, diagonal, independent, counts)
        selected = int(gain.argmax())
        counts[selected] += 1
        path.append(selected)
    greedy = integer[-1]
    if fraction:
        fractional, report = relaxed(delta, shared, independent, counts, budget, base)
    else:
        fractional = counts.copy()
        report = dict(optimizer_success=True, optimizer_status=0,
                      optimizer_message="Closed form for independence", optimizer_iterations=0)
    solution, gradient = state(delta, shared, independent, fractional)
    upper = min(upper, tangent(solution, gradient, fractional, budget))
    if fraction == 0.:
        exact = delta @ delta + budget*max(delta*delta)
        np.testing.assert_allclose([upper, greedy, one[best], solution], exact, atol=0., rtol=1.e-9)
        upper = exact
    feasible = max(solution, one[best], *integer)
    require(np.isfinite(upper) and 0. < feasible <= upper*(1.+1.e-9), "Repeat information exceeds a tangent")
    upper = max(upper, feasible)
    full = np.array([full_information(delta, shared, independent, path),
                     full_information(delta, shared, independent, [best]*budget)])
    check = np.array([greedy, one[best]])
    np.testing.assert_allclose(full, check, rtol=1.e-9, atol=0.)
    summary = dict(base_q=base, single_q=one[best], greedy_q=greedy, continuous_q=solution,
                   upper_q=upper, single_row=best+1, greedy_distinct=int(np.count_nonzero(counts)),
                   upper_minus_greedy=upper-greedy, upper_minus_continuous=upper-solution,
                   max_sequence_relative_error=max(abs(full/check-1.)), **report)
    ledger = dict(single=one, greedy=counts.astype(int), continuous=fractional)
    return summary, ledger
