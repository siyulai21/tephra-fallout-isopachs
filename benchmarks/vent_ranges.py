"""Screen station distances to a common source without choosing its coordinates.

Use one record per evidential unit. Keep source identifiers independent of
location, repeated sampling and survey aliases. No record is changed or removed.
For allowed distances [a_i,b_i] widened by position error, i > j when
a_i - b_j > d(i,j) + margin. Any common vent would contradict the reverse
triangle inequality. The relation is transitive by the triangle inequality
and a_j <= b_j. A conflict-free subset is an antichain. Equivalently,
the greatest of zero and all cones a_i - margin/2 - d(i,x) interpolates
that subset within its intervals expanded another half margin on each side.
Such a 1-Lipschitz function need not be distance to a single point.

A maximum matching between left and right copies of this order links the
records into disjoint chains. At most one member of each chain can pass
together. Alternating reachability yields a subset that attains the bound.
We check both the partition and the subset. A different maximum subset may
exist. The independent sum test d(i,j) > b_i + b_j + margin can also reject
a pair. Its conflicts need not be transitive and are not counted in the bound.

See docs/NEW_ERUPTION.md. Pairwise comparisons require quadratic space.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from pyproj import Geod
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


@dataclass(frozen=True)
class Station:
    """Closed horizontal range in km, WGS84 degrees, radial location allowance."""

    key: str
    lat: float
    lon: float
    low_km: float
    high_km: float
    radius_km: float = 0.0


@dataclass(frozen=True)
class Conflict:
    first: str
    second: str
    separation_km: float
    excess_km: float


@dataclass(frozen=True)
class Audit:
    """The partition and maximum subset certify only the range-difference test."""

    differences: tuple[Conflict, ...]  # first is farther
    separations: tuple[Conflict, ...]  # sites too far apart even at their maxima
    chains: tuple[tuple[str, ...], ...]
    compatible_differences: tuple[str, ...]

    @property
    def difference_lower_bound(self):
        """Minimum number of records meeting every difference conflict."""
        return sum(len(c) - 1 for c in self.chains)


def _certificate(keys, order):
    """Dilworth's theorem via two copies of each vertex and alternating paths.

    Return one partition into chains and an equally large antichain. Checking
    both objects certifies optimality even if the numeric graph is imperfect.
    """
    edges = csr_matrix(order)
    after = maximum_bipartite_matching(edges, perm_type="column")
    before = np.full(len(keys), -1, dtype=int)
    used = after >= 0
    before[after[used]] = np.flatnonzero(used)
    chains = []
    for start in np.flatnonzero(before < 0):
        chain = []
        j = start
        while j >= 0:
            if not order[chain, j].all():
                raise ArithmeticError("Non-transitive chain. Check distances and numerical margin.")
            chain.append(j)
            j = after[j]
        chains.append(tuple(keys[v] for v in chain))

    # Walk from unmatched left copies through edges, back via matched edges.
    left = set(np.flatnonzero(~used))
    right = set()
    todo = list(left)
    while todo:
        i = todo.pop()
        for j in edges.indices[edges.indptr[i] : edges.indptr[i + 1]]:
            if j not in right:
                right.add(j)
                if before[j] < 0:
                    raise ArithmeticError("Incomplete matching")
                left.add(before[j])
                todo.append(before[j])
    antichain = sorted(left - right)
    if (
        sum(map(len, chains)) != len(keys)
        or len(antichain) != len(chains)
        or order[np.ix_(antichain, antichain)].any()
    ):
        raise ArithmeticError("Cannot certify range conflicts")
    return tuple(chains), tuple(keys[v] for v in antichain)


def audit(records, *, margin_km=1.0e-6):
    """Flag pair contradictions at excess strictly greater than the margin.

    Each radius widens both ends of that station's interval. The default
    one-millimetre arithmetic guard is separate from field uncertainty.
    Neither test uses a published vent. Passing does not prove one exists.
    """
    rows = list(records)

    def number(v):
        return isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)

    if not number(margin_km) or margin_km < 0:
        raise ValueError("Need a finite nonnegative margin in km")
    if not rows or any(not isinstance(s, Station) for s in rows):
        raise ValueError("Need at least one station")
    for s in rows:
        if (
            not isinstance(s.key, str)
            or not s.key.strip()
            or not all(map(number, (s.lon, s.lat, s.low_km, s.high_km, s.radius_km)))
            or abs(s.lon) > 180
            or abs(s.lat) > 90
            or not 0 <= s.low_km <= s.high_km
            or s.radius_km < 0
        ):
            raise ValueError(f"Invalid station {s.key!r}")
    rows.sort(key=lambda s: s.key)
    keys = [s.key for s in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Use distinct station keys")
    lat, lon, low, high, radius = np.array(
        [(s.lat, s.lon, s.low_km, s.high_km, s.radius_km) for s in rows], float
    ).T
    lo = np.maximum(0, low - radius)
    with np.errstate(over="ignore"):
        hi = high + radius
    if not np.all(np.isfinite(hi)):
        raise ValueError("Range exceeds numeric limits")
    n = len(rows)
    i, j = np.triu_indices(n, 1)
    # Lists also handle the single-pair case in older pyproj releases.
    distance = Geod(ellps="WGS84").inv(lon[i].tolist(), lat[i].tolist(), lon[j].tolist(), lat[j].tolist())[2]
    km = np.asarray(distance) / 1000
    if not np.isfinite(km).all():
        raise ArithmeticError("Unresolved geodesic")
    order = np.zeros((n, n), bool)

    def failures(a, b, excess):
        return tuple(
            Conflict(keys[a[t]], keys[b[t]], float(km[t]), float(excess[t]))
            for t in np.flatnonzero(excess > margin_km)
        )

    reverse = lo[j] > lo[i]
    far, near = np.where(reverse, j, i), np.where(reverse, i, j)
    delta = lo[far] - hi[near] - km
    order[far, near] = delta > margin_km
    chains, subset = _certificate(keys, order)
    return Audit(failures(far, near, delta), failures(i, j, km - hi[i] - hi[j]), chains, subset)
