"""Deterministic trial translations and one-coordinate Gaussian projection ceilings."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .enco_projection import TOL, GUARD, floors, radial_limit, size, finite
from .enco_projection_bins import STEPS, nodes, direct, upper


TRIALS = 25
TARGETS = ("nominal","adverse")


@dataclass
class Translation:
    labels: dict
    terms: np.ndarray
    first: np.ndarray
    second: np.ndarray


def translated(group):
    """Try shifts, retaining an affine-minorant optimization limit.

    Selection never assumes that a trial is optimal. A subgradient of
    the log-sum at each trial gives an independently valid upper bound
    on every achievable translation-only probit floor.
    """
    box = group.boxes
    n = len(group.mean)
    h = np.zeros_like(group.mean)
    best = np.full((2,n),-np.inf)
    trial = np.full((2,n),-1,int)
    ties = np.zeros((2,n),int)
    norm = np.zeros((2,n))
    gradient = np.zeros_like(h)
    dual = np.full(n,np.inf)
    dual_index = np.zeros(n,int)
    dual_ties = np.zeros(n,int)
    minimum = np.full(n,np.inf)
    maximum = np.zeros(n)
    for k in range(TRIALS):
        result = group.evaluate(h)
        values, g = result.bound, result.gradient
        radius = size(h)
        score = np.stack(floors(values, box.s, box.B, radius, translated=True))
        if k == 0:
            initial = score.copy()
            terms = result.terms
            winner = terms.argmax(axis=1)
            vertex_ties = (terms == terms.max(axis=1,keepdims=True)).sum(axis=1)
            first = box.center[winner]@box.L
            baseline = values.copy()
        better = score > best
        ties = np.where(better, 1, ties+(score == best))
        trial = np.where(better, k, trial)
        norm = np.where(better, radius, norm)
        best = np.maximum(best,score)
        gradient[better[0]] = g[better[0]]
        # This diagnostic concerns the nominal analytical bound. Include
        # the same upward allowance for every trial comparison below.
        D = size(g)
        if np.any(D < box.s-TOL) or np.any(D > box.B+TOL) or np.any(D <= 0.):
            raise ArithmeticError("Subgradient norm outside the slope interval")
        minimum = np.minimum(minimum,D)
        maximum = np.maximum(maximum,D)
        A = values-np.sum(g*h,axis=1)
        candidate = radial_limit(A,np.clip(D,box.s,box.B),box.B)
        dual_ties = np.where(candidate < dual,1,dual_ties+(candidate == dual))
        dual_index = np.where(candidate < dual,k,dual_index)
        dual = np.minimum(dual,candidate)
        if np.any(best[0]+GUARD > dual+TOL):
            raise ArithmeticError("A constructive floor exceeded an optimization ceiling")
        if k+1 < TRIALS:
            proposed = -np.maximum(0., .5+A/D**2)[:,None]*g
            h = h+(2./(k+2))*(proposed-h)
    finite(best,dual)
    if np.any(trial < 0) or np.any(ties < 1) or np.any(best < initial):
        raise ArithmeticError("Missing translation or invalid selection")
    labels = dict(log_zero=baseline, vertex=winner, vertex_ties=vertex_ties,
                  min_norm=minimum, max_norm=maximum, z_dual=dual,
                  dual_trial=dual_index, dual_ties=dual_ties,
                  gap=dual-(best[0]+GUARD), method_floor=ndtr(-dual))
    for j, target in enumerate(TARGETS):
        labels.update({target+"_"+name:array[j] for name,array in
                       (("zero",ndtr(-initial)),("z_shift",best),("shift",ndtr(-best)),
                        ("trial",trial),("ties",ties),("length",norm))})
    return Translation(labels,terms,first,gradient)


def projected(group, terms, direction, control=None):
    """Two spacings for a single fixed direction at each mean shape."""
    box = group.boxes
    v, use = box.project(direction)
    nodes_fine = nodes(STEPS[1])
    logs, high = group.projected(terms,v,nodes_fine)
    raw = radial_limit(logs,box.s,high[:,None])
    nominal,adverse = floors(logs,box.s,high[:,None],abs(nodes_fine),translated=False)
    min_difference = (raw[:,1:-1]-.5*(raw[:,:-2]+raw[:,2:])).min(axis=1)
    if min_difference.min() < -TOL:
        raise ArithmeticError("The fixed-envelope node floors violate concavity")
    labels = dict(active=use, norm_error=abs(size(v)-use.astype(float)),
                  orth_error=abs(v@box.w), max_slope=high, min_chord_margin=min_difference)
    controls = []
    for name,z in zip(TARGETS,(nominal,adverse),strict=True):
        for title,step,stride in (("coarse",STEPS[0],2),("fine",STEPS[1],1)):
            values = z[:,::stride]
            prob = upper(values,step)
            if control is not None:
                active = bool(use[control])
                reference = direct(values[control],step)
                controls.append(dict(target=name,active=active,step=step,**reference))
            # No direction was evaluated for a skipped component. One
            # cannot use its placeholder zero-vector calculation as data.
            labels[name+"_"+title] = np.where(use,prob,1.)
    return labels,controls


def calculate(group, control=None):
    """Collect label limits. The best projection is chosen after integration."""
    if control is not None and not 0 <= control < len(group.mean):
        raise ValueError("Independent check index outside this batch")
    shift = translated(group)
    labels = shift.labels.copy()
    controls = []
    for source,vector in (("vertex",shift.first),("gradient",shift.second)):
        result, check = projected(group,shift.terms,vector,control)
        labels.update({source+"_"+k:v for k,v in result.items()})
        controls.extend(dict(direction=source,**row) for row in check)
    for target in TARGETS:
        keys = [name+"_"+target+"_"+level for name in ("vertex","gradient")
                for level in ("coarse","fine")]
        candidates = np.stack([labels[name] for name in keys])
        minimum = candidates.min(axis=0)
        choice = candidates.argmin(axis=0)
        labels[target+"_projection"] = minimum
        labels[target+"_projection_code"] = choice
        labels[target+"_projection_ties"] = (candidates == minimum).sum(axis=0)
        best = np.minimum(minimum,labels[target+"_shift"])
        labels[target+"_new"] = best
        labels[target+"_tie"] = minimum == labels[target+"_shift"]
        if np.any(best < 0.) or np.any(best > labels[target+"_zero"]+TOL):
            raise ArithmeticError("Unshifted ceiling lost in selection")
    return labels,controls

