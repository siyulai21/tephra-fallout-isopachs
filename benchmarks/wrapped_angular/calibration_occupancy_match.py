"""Recover full component identities from the compressed regional posterior.

Covariance groups with indistinguishable packet covariances are matched by
enumerating all order-preserving assignments, never by a nearest neighbour.
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import prod

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.spatial.distance import cdist, pdist
from scipy.stats import qmc

from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES, SCALES, SHAPES, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from .calibration_receipts import require

DESIGNS = [(s, a, p) for s in SCALES for a, p in GEOMETRIES]
SHAPE_COUNT = 3*len(SHAPES)
VARIANTS = len(NOISES)*len(ARCHIVES)
GROUPS = len(DESIGNS)*VARIANTS
TOTAL = GROUPS*SHAPE_COUNT
MATCH = 1.e-9
POPULATION = 4096


@dataclass
class Assignments:
    certain: np.ndarray
    possible: np.ndarray
    counts: np.ndarray
    number: int
    first: tuple


def assignments(compatible, positive_shapes):
    """Exact intersection and union over all increasing assignments within one design."""
    k, n = compatible.shape
    require(k <= n and positive_shapes.shape[0] == k, "Inconsistent packet design")
    # For any candidate, at most one packet group can occupy it in an
    # assignment. Counts add exactly even when groups share observed shapes.
    possible = [x for x in combinations(range(n), k) if all(compatible[i, j] for i, j in enumerate(x))]
    require(bool(possible), "No compatible increasing assignment")
    kept = np.zeros((k, n), dtype=np.int64)
    if k:
        rows = np.asarray(possible)
        for i in range(k):
            kept[i] = np.bincount(rows[:, i], minlength=n)
    totals = kept.T @ positive_shapes.astype(np.int64)
    return Assignments(totals == len(possible), totals > 0, kept, len(possible), possible[0])


def reduced_shape(index):
    """The three angular dilution means coincide for each isotropic reach."""
    index = np.asarray(index)
    core = index % len(SHAPES)
    isotropic = np.asarray(SHAPES)[:, 1] == 0.
    return np.where(isotropic[core], core, index)


def coarse_labels(group, shape):
    """Design and scale are known even if a packet noise group is ambiguous."""
    regional = np.asarray(group)//VARIANTS
    j = reduced_shape(shape)
    return regional*SHAPE_COUNT+j, (regional//len(GEOMETRIES))*SHAPE_COUNT+j


def category(screen, certain, possible, occupied):
    """The five nested categories, crossed with the first selection indicator."""
    require(screen.shape == certain.shape == possible.shape == occupied.shape == (TOTAL,),
            "Missing full prior indices")
    require((certain <= occupied).all() and (occupied <= possible).all() and (possible <= screen).all(),
            "Incompatible assignments or first selection")
    all_labels = coarse_labels(*divmod(np.arange(TOTAL), SHAPE_COUNT))
    regional, transport = [np.isin(labels, labels[occupied]) for labels in all_labels]
    require((possible <= regional).all() and (regional <= transport).all(), "Non-nested labels")
    levels = np.select([certain, possible, regional, transport], [0, 1, 2, 3], default=4)
    return (levels+5*(~screen)).astype(np.uint8)


def operators(matrix, covariance):
    """Return the archived coefficient covariance and the completed-reading gain H."""
    chol = np.linalg.cholesky(covariance)
    projected = solve_triangular(chol, matrix, lower=True)
    eye = np.eye(matrix.shape[1])
    raw = eye-projected.T @ projected
    c = .5*(raw+raw.T)
    h = cho_solve((chol, True), matrix).T
    error = float(np.abs(c-(eye-h @ matrix)).max())
    return c, h, error


def candidates(data, field):
    """Covariance selection uses the packet's numerical geometry and original training order."""
    xy = data.xy*[1./field.axis, field.axis]
    local = {r: local_kernel(xy, xy, r) for f, r, _ in ARCHIVES if f}
    for design in DESIGNS:
        if design[1:] == GEOMETRIES[0]:
            mu = transported_mean(data.xy, field.axis, design[0], field.continuation)
            require(np.array_equal(mu, mu[reduced_shape(np.arange(SHAPE_COUNT))]),
                    "Isotropic dilution indices are no longer equivalent")
        b = basis(data.xy, field.axis, *design, "wrapped", field.continuation)
        signal = b @ b.T
        covariances, gains, discrepancies = [], [], []
        for noise in NOISES:
            for f, length, _ in ARCHIVES:
                gram = signal+f*noise*noise*local[length] if f else signal
                independent = noise*np.sqrt(1.-f)
                k = gram+np.diag(independent**2+data.log_sd**2+1.e-9)
                c, h, error = operators(b, k)
                covariances.append(c.ravel())
                gains.append(h.ravel())
                discrepancies.append(error)
        c = np.stack(covariances)
        same_c = pdist(c, metric="chebyshev") <= MATCH
        same_h = pdist(np.stack(gains), metric="chebyshev") <= MATCH
        yield c, int(same_c.sum()), int((same_c & same_h).sum()), max(discrepancies)


def occupancy(groups, shapes, positive, screen, distances):
    """Use a representative assignment only to count labels or decode unambiguous geometry."""
    order = groups["design"]
    index = groups["packet"]
    require(np.all(np.diff(order) >= 0) and order.min() >= 0 and order.max() < len(DESIGNS)
            and index.min() >= 0 and index.max() < len(order), "Invalid packet ordering")
    require(index.shape == positive.shape == shapes.shape and shapes.min() >= 0 and shapes.max() < SHAPE_COUNT
            and distances.shape == (len(order), VARIANTS) and np.isfinite(distances).all(),
            "Invalid shape or covariance records")
    selected = screen.reshape(GROUPS, SHAPE_COUNT)
    certain = np.zeros_like(selected)
    possible = np.zeros_like(selected)
    all_shapes = np.zeros((len(order), SHAPE_COUNT), dtype=bool)
    all_shapes[index, shapes] = True
    active = np.zeros_like(all_shapes)
    active[index[positive], shapes[positive]] = True
    representative = np.full(len(order), -1, dtype=int)
    feasible = np.zeros_like(distances, dtype=bool)
    numbers = []
    for design in range(len(DESIGNS)):
        ids = np.flatnonzero(order == design)
        start = design*VARIANTS
        block = slice(start, start+VARIANTS)
        eligible = np.all(~all_shapes[ids, None, :] | selected[None, block, :], axis=2)
        compatible = (distances[ids] <= MATCH) & eligible
        match = assignments(compatible, active[ids])
        representative[ids] = start+np.asarray(match.first, dtype=int)
        feasible[ids] = match.counts > 0
        certain[block] = match.certain
        possible[block] = match.possible
        numbers.append(match.number)
    require((representative >= 0).all(), "Unassigned packet group")
    full = representative[index]*SHAPE_COUNT+shapes
    chosen = np.zeros(TOTAL, dtype=bool)
    chosen[full[positive]] = True
    classes = category(screen, certain.ravel(), possible.ravel(), chosen)
    sizes = [int(np.unique(k).size) for k in coarse_labels(*divmod(np.flatnonzero(chosen), SHAPE_COUNT))]
    summary = dict(assignment_counts=numbers, assignment_product=str(prod(numbers)),
                   unique=prod(numbers) == 1, full_labels=int(chosen.sum()), regional_labels=sizes[0],
                   transport_labels=sizes[1], certain=int(certain.sum()), possible=int(possible.sum()),
                   positive_slots=int(positive.sum()), packet_groups=len(order),
                   ambiguous_groups=int((feasible.sum(axis=1) > 1).sum()),
                   max_best_match=float(distances.min(axis=1).max()))
    return classes, full, feasible, summary


def packet_rows(field, report, bounded):
    weights = field.weights
    require(np.isfinite(weights).all() and (weights >= 0.).all() and abs(weights.sum()-1.) <= 1.e-10,
            "Invalid stored probabilities")
    if bounded:
        require(len(weights) == 2*POPULATION, "Unexpected stored completion count")
    else:
        require(len(weights) == report["fit"]["retained"], "Unexpected point component count")
    design = np.array([DESIGNS.index(g.design) for g in field.groups], dtype=np.int16)
    positions = np.concatenate([g.index for g in field.groups])
    np.testing.assert_array_equal(np.sort(positions), np.arange(len(weights)))
    packet = np.empty(len(weights), dtype=np.int16)
    shape = np.empty_like(packet)
    for i, group in enumerate(field.groups):
        require(len(group.index) > 0 and group.shape.shape == group.index.shape
                and group.shape.min() >= 0 and group.shape.max() < SHAPE_COUNT,
                "Invalid packet labels")
        packet[group.index] = i
        shape[group.index] = group.shape
    return dict(design=design, packet=packet, shape=shape, positive=weights > 0.)


def match(data, field, report, screen, scores):
    """Match covariance groups and audit the Sobol or deterministic packet sequence."""
    count = int(data.censored.sum())
    arrays = packet_rows(field, report, bool(count))
    distances = np.empty((len(field.groups), VARIANTS))
    same_covariance, same_gains, discrepancies = [], [], []
    for i, (c, same, both, error) in enumerate(candidates(data, field)):
        pick = np.flatnonzero(arrays["design"] == i)
        if len(pick):
            raw = np.stack([field.groups[j].covariance.ravel() for j in pick])
            distances[pick] = cdist(raw, c, metric="chebyshev")
        same_covariance.append(same)
        same_gains.append(both)
        discrepancies.append(error)
    arrays.update(distances=distances, selected=screen)
    classes, full, feasible, result = occupancy(arrays, arrays["shape"], arrays["positive"], screen, distances)
    arrays.update(category=classes, compatible=feasible)
    result.update(
        covariance_pairs=sum(same_covariance), covariance_gain_pairs=sum(same_gains),
        covariance_check=max(discrepancies), effective=field.continuation.mode,
        retained=int(report["fit"]["retained"]), first_count=int(screen.sum()),
        slots=len(full), positive_each=[], occupied_each=[], order_excess=[], assignment_sha256=None,
    )
    require(result["full_labels"] <= result["retained"] <= result["first_count"],
            "Final packet exceeded an earlier selection count")
    if result["unique"]:
        ids = np.column_stack(divmod(full, SHAPE_COUNT)).astype("<i8")
        result["assignment_sha256"] = sha256(ids.tobytes()).hexdigest()
    cuts = report["fit"]["corrections"]
    require([c["seed"] for c in cuts] == ([176989, 817849] if count else [176989]), "Changed proposal seeds")
    for p, part in enumerate(cuts):
        if count:
            require(part["power"] == 12, "Changed completion budget")
            mask = slice(p*POPULATION, (p+1)*POPULATION)
            sobol = qmc.Sobol(1+2*count, scramble=True, seed=part["seed"]).random_base2(part["power"])
            order = np.argsort(np.clip(sobol[:, 0], 1.e-14, 1.-1.e-14))
        else:
            mask, order = slice(None), np.arange(len(full))
        positive = arrays["positive"][mask]
        result["positive_each"].append(int(positive.sum()))
        result["occupied_each"].append(int(np.unique(full[mask][positive]).size))
        if result["unique"]:
            series = scores[full[mask][order]]
            result["order_excess"].append(float(max(0., np.diff(series).max(initial=0.))))
    return arrays, result
