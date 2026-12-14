"""Conditional Gaussian ray pairs and spanning-tree bounds on strict exceedance.

Both members of every probability/complement pair are kept in natural logs.
The arithmetic allowances are diagnostics, not directed-rounding intervals.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, log_ndtr, logsumexp, owens_t


N = 16
LEFT = np.r_[np.arange(N), np.arange(N//2)]
RIGHT = np.r_[np.roll(np.arange(N), -1), np.arange(N//2)+N//2]
EPS = 1.e-12
TOL = 1.e-8
LOG_HALF = np.log(.5)
LABELS = ("marginal_lower", "marginal_upper", "adjacent_lower", "cycle_upper", "pair_lower", "tree_upper")


def difference(a, b):
    """Log positive part of exp(a) − exp(b), including either endpoint at zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.minimum(0., b-a)
        small = np.where(delta < LOG_HALF, np.log1p(-np.exp(delta)), np.log(-np.expm1(delta)))
        return np.where(a > b, a+small, -np.inf)


def close_interval(result, high, low, enabled=True):
    """Repair Φ(high)−Φ(low) for tiny widths, including sub-ULP CDF gaps.

    Two positive Gauss–Legendre nodes integrate the normal density on the
    interval. Only use this when width × (1+max absolute cutoff) < 1e−4.
    Then the fourth-derivative remainder relative to the midpoint density
    is bounded by 10 exp(1e−4) (1e−4)^4 / 4320.
    """
    with np.errstate(invalid="ignore"):
        width = high-low
        use = enabled & (width > 0.) & (width*(1.+np.maximum(np.abs(high), np.abs(low))) < 1.e-4)
    if use.any():
        step = width[use]
        mid = high[use]-.5*step
        h = step/np.sqrt(12.)
        result[use] = np.log(step)-.5*(np.log(2.*np.pi)+mid*mid+h*h)+np.log(np.cosh(mid*h))
    return result


def complements(p, q):
    """Keep the smaller tail as calculated and reconstruct the larger tail."""
    if not np.all(np.abs(np.logaddexp(p, q)) <= TOL):
        raise ArithmeticError("Event and complement probabilities do not sum to one")
    return np.stack((np.where(p <= q, p, difference(0., q)),
                     np.where(q <= p, q, difference(0., p))), axis=-1)


def directions(rows):
    """Standard deviations and both correlation gaps of the 24 checked edges."""
    if rows.ndim != 2 or len(rows) != N or not rows.shape[1] or not np.isfinite(rows).all():
        raise ValueError("Expected 16 finite coefficient rows")
    sd = np.linalg.norm(rows, axis=1)
    if not np.isfinite(sd).all() or np.any((sd == 0.) & np.any(rows != 0., axis=1)):
        raise ArithmeticError("Unresolved marginal standard deviation")
    unit = rows/np.where(sd > 0., sd, 1.)[:, None]
    a, b = unit[LEFT], unit[RIGHT]
    minus, plus = [.5*np.sum(x*x, axis=1) for x in (a-b, a+b)]
    absent = (sd[LEFT] == 0.) | (sd[RIGHT] == 0.)
    # A deterministic ray uses a strict scalar comparison and needs no correlation.
    minus[absent] = plus[absent] = 1.
    np.testing.assert_allclose(minus+plus, 2., atol=EPS, rtol=0.)
    return sd, minus, plus


def standardize(mu, sd):
    if (mu.ndim != 2 or mu.shape[1] != N or sd.shape != (N,)
            or not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd < 0.)):
        raise ValueError("Expected finite conditional means and nonnegative deviations")
    z = np.divide(mu, sd, out=np.where(mu > 0., np.inf, -np.inf), where=sd > 0.)
    if not np.isfinite(z[:, sd > 0.]).all():
        raise ArithmeticError("Unresolved nondegenerate Gaussian argument")
    return z


def owen(a, b, minus, plus):
    """Same-sign bivariate CDF at nonpositive finite thresholds with |rho|<1."""
    if (np.any(a > 0.) or np.any(b > 0.) or np.any(minus <= 0.) or np.any(plus <= 0.)
            or not np.isfinite([a, b, minus, plus]).all()):
        raise ValueError("Expected nonpositive cutoffs and two positive correlation gaps")
    s = np.sqrt(minus*plus)
    rho = .5*(plus-minus)
    answer = np.empty_like(s, dtype=float)
    both = (a == 0.) & (b == 0.)
    answer[both] = .25+np.arctan2(rho[both], s[both])/(2.*np.pi)
    single = (a == 0.) ^ (b == 0.)
    t = (a+b)[single]
    answer[single] = .5*np.exp(log_ndtr(t))+owens_t(t, rho[single]/s[single])
    regular = ~(both | single)
    x, y, gap, norm = (z[regular] for z in (a, b, minus, s))
    # Rearrangement preserves a tiny residual when cutoffs coincide and rho≈1.
    with np.errstate(over="ignore"):
        tx = ((y-x)/x+gap)/norm
        ty = ((x-y)/y+gap)/norm
    answer[regular] = .5*(np.exp(log_ndtr(x))+np.exp(log_ndtr(y)))-owens_t(x, tx)-owens_t(y, ty)
    if not np.isfinite(answer).all():
        raise ArithmeticError("Nonfinite bivariate probability")
    return answer


def rare(a, b, minus, plus):
    """Log bounds on the intersection of two rare outcomes. Exact for rank one."""
    cap = log_ndtr(np.minimum(a, b))
    lo = np.full_like(cap, -np.inf)
    hi = cap.copy()
    aligned, opposed = minus == 0., plus == 0.
    lo[aligned] = cap[aligned]
    hi[opposed] = -np.inf
    regular = ~(aligned | opposed)
    tail = regular & (cap < np.log(EPS))
    use = regular & ~tail
    error = 0.
    if use.any():
        v = owen(a[use], b[use], minus[use], plus[use])
        ceiling = np.exp(cap[use])
        error = float(max(0., -v.min(), (v-ceiling).max()))
        if error > EPS:
            raise ArithmeticError(f"Owen probability exceeds a pair constraint by {error:.12g}")
        v = np.clip(v, 0., ceiling)
        with np.errstate(divide="ignore"):
            lo[use] = np.log(np.maximum(0., v-EPS))
        hi[use] = np.minimum(cap[use], np.log(v+EPS))
    if np.any(lo > hi):
        raise ArithmeticError("Pair endpoints reversed")
    return lo, hi, tail.sum(axis=1), error


@dataclass
class Pairs:
    log_odds_lower: np.ndarray
    union_lower: np.ndarray
    left_extra: np.ndarray
    right_extra: np.ndarray
    substitutions: np.ndarray
    max_clip: float


def pair_bounds(z, minus, plus):
    """Recover signed 2×2 cells from one rare intersection per pair."""
    x, y = z[:, LEFT], z[:, RIGHT]
    left_rare, right_rare = x <= 0., y <= 0.
    flip = left_rare ^ right_rare
    a, b = -np.abs(x), -np.abs(y)
    u, v = log_ndtr(a), log_ndtr(b)
    lo, hi, replaced, discrepancy = rare(a, b, np.where(flip, plus, minus), np.where(flip, minus, plus))
    # The four cells are R, u−R, v−R, 1−u−v+R in probability units.
    total = np.logaddexp(u, v)
    base = difference(0., total)
    near = total > -.1
    if near.any():
        # Tiny opposed cutoffs can both have Φ rounded to 1/2 even though
        # the probability of neither event is positive.
        with np.errstate(divide="ignore"):
            base[near] = LOG_HALF+np.log(erf(-a[near]/np.sqrt(2.))+erf(-b[near]/np.sqrt(2.)))
    u_lo, u_hi = difference(u, hi), difference(u, lo)
    v_lo, v_hi = difference(v, hi), difference(v, lo)
    cap = np.minimum(u, v)
    if (hi == cap).any():
        close_interval(u_lo, a, b, hi == cap)
        close_interval(v_lo, b, a, hi == cap)
    if (lo == cap).any():
        close_interval(u_hi, a, b, lo == cap)
        close_interval(v_hi, b, a, lo == cap)
    common_lo, common_hi = np.logaddexp(base, lo), np.logaddexp(base, hi)

    def choose(rr, rc, cr, cc):
        return np.where(left_rare, np.where(right_rare, rr, rc), np.where(right_rare, cr, cc))

    intersection = choose(lo, u_lo, v_lo, common_lo)
    left_extra = choose(u_hi, hi, common_hi, v_hi)
    right_extra = choose(v_hi, common_hi, hi, u_hi)
    neither = choose(common_hi, v_hi, u_hi, hi)
    # For two rare events evaluate p_left + P(right only) without subtracting
    # from one. The other three orientations have union probability >= 1/2.
    union = np.where(left_rare & right_rare, np.logaddexp(u, v_lo), difference(0., neither))
    no_intersection = np.logaddexp(log_ndtr(-x), left_extra)
    if not np.all(np.abs(np.logaddexp(intersection, no_intersection)) <= TOL):
        raise ArithmeticError("Inconsistent pair endpoint and discordance")
    return Pairs(intersection-no_intersection, complements(union, neither), left_extra, right_extra,
                 replaced, discrepancy)


def centered_upper(p, q, extra):
    """Tree upper min(1, p_root + extra), and max(0, q_root − extra)."""
    value = np.minimum(0., np.logaddexp(p, extra))
    rest = difference(q, extra)
    return complements(value, rest)


def cycle_upper(p, q, pairs, root):
    """Delete the last smallest cycle edge and orient both paths from root."""
    cols = np.arange(N)
    cut = N-1-pairs.log_odds_lower[:, :N][:, ::-1].argmin(axis=1)
    clockwise = ((cols-root[:, None]) % N) < ((cut-root) % N)[:, None]
    extra = np.where(clockwise, pairs.right_extra[:, :N], pairs.left_extra[:, :N])
    extra = logsumexp(np.where(cols == cut[:, None], -np.inf, extra), axis=1)
    r = np.arange(len(p))
    return centered_upper(p[r, root], q[r, root], extra)


def spanning_upper(z, p, q, pairs):
    """Batched Kruskal on the checked graph with stable small-tail arithmetic.

    Name each growing tree by its highest-probability vertex. Merging two
    trees pays an extra p_losing_root − I_edge above the remaining root.
    This is the sum of a nonnegative marginal difference and one discordance
    upper. The selected edge costs telescope to the usual sum-minus-tree form.
    """
    rank = z
    order = np.argsort(-pairs.log_odds_lower, axis=1, kind="stable")
    roots = np.broadcast_to(np.arange(N), p.shape).copy()
    r = np.arange(len(p))
    selected = np.zeros(len(p), dtype=np.uint32)
    used = np.zeros(len(p), dtype=int)
    costs = np.empty((len(p), N-1))
    for edge in order.T:
        i, j = LEFT[edge], RIGHT[edge]
        a, b = roots[r, i], roots[r, j]
        use = a != b
        if not use.any():
            continue
        loses = (rank[r, a] < rank[r, b]) | ((rank[r, a] == rank[r, b]) & (a > b))
        weak, strong = np.where(loses, a, b), np.where(loses, b, a)
        tip = np.where(loses, i, j)
        gap = np.where(p[r, weak] <= LOG_HALF,
                       difference(p[r, weak], p[r, tip]), difference(q[r, tip], q[r, weak]))
        close_interval(gap, z[r, weak], z[r, tip])
        extra = np.where(loses, pairs.left_extra[r, edge], pairs.right_extra[r, edge])
        # Sum once at a common scale. Repeated logaddexp on nearly equal
        # values near −5e9 can accumulate several ulps in log units.
        costs[r[use], used[use]] = np.logaddexp(gap[use], extra[use])
        selected |= np.where(use, 1 << edge, 0).astype(np.uint32)
        roots = np.where(roots == weak[:, None], strong[:, None], roots)
        used += use
        if (used == N-1).all():
            break
    if not ((used == N-1).all() and (roots == roots[:, :1]).all()):
        raise ArithmeticError("A spanning tree was not constructed")
    return centered_upper(p[r, roots[:, 0]], q[r, roots[:, 0]], logsumexp(costs, axis=1)), selected


def check(values):
    """Natural logs ordered as marginal, adjacent and all-edge (lower, upper)."""
    if (values.shape[-2:] != (len(LABELS), 2) or np.isnan(values).any()
            or not np.all(np.abs(np.logaddexp(values[..., 0], values[..., 1])) <= TOL)):
        raise ArithmeticError("Invalid ray union or complement")
    order = [0, 2, 4, 5, 3, 1]
    for col, indices in ((0, order), (1, order[::-1])):
        x = values[..., indices, col]
        if np.any(x[..., :-1] > x[..., 1:]+TOL):
            raise ArithmeticError("A tree or pair endpoint lies outside its parent bounds")
    return values


def probabilities(z, minus, plus):
    """All component bounds for a common set of 16 Gaussian loading rows."""
    if (z.ndim != 2 or not len(z) or z.shape[1] != N or np.isnan(z).any()
            or minus.shape != LEFT.shape or plus.shape != LEFT.shape or np.any(minus < 0.) or np.any(plus < 0.)):
        raise ValueError("Invalid standardized ray arguments")
    p, q = log_ndtr(z), log_ndtr(-z)
    r = np.arange(len(z))
    root = z.argmax(axis=1)
    lower = np.column_stack((p[r, root], q[r, root]))
    rest = logsumexp(np.where(np.arange(N) == root[:, None], -np.inf, p), axis=1)
    upper = centered_upper(lower[:, 0], lower[:, 1], rest)
    pairs = pair_bounds(z, minus, plus)
    adjacent = cycle_upper(p, q, pairs, root)
    tree, chosen = spanning_upper(z, p, q, pairs)

    def best(count):
        block = pairs.union_lower[:, :count]
        k = (block[..., 0]-block[..., 1]).argmax(axis=1)
        candidate = block[r, k]
        use = (candidate[:, 0]-candidate[:, 1]) > (lower[:, 0]-lower[:, 1])
        return np.where(use[:, None], candidate, lower)

    results = check(np.stack((lower, upper, best(N), adjacent, best(len(LEFT)), tree), axis=1))
    return results, chosen, pairs.substitutions, pairs.max_clip
