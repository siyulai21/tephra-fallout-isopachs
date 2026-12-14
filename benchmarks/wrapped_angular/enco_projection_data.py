"""Reconstruct the original unscreened posterior and retain the prior tail limits.

Selection affects the computational budget, not normalization. Both the
previous direct bound and the signed sector floors use this same law.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from . import enco_convex_volume_study as previous
from . import enco_moment_transfer as amplitude
from . import enco_projection as kernel
from . import enco_projection_bins as bins
from . import enco_projection_checks as checks
from . import enco_projection_search as search
from .enco_filters import STUDIES
from .enco_overlap_data import GROUPS, SHAPES, SLUG, POINT, geo
from .enco_projection import TOL, LOG_TOL, discrepancy, finite
from .enco_projection_search import TARGETS
from .enco_residual_study import read_table, digest


THRESHOLD = 10_000.
LIMIT = 4096
SIZE = GROUPS*SHAPES
REGISTERED = {
    "enco-projection/design.md": "3f912de918afd3f1f224c33a051c83488636d3165b0ff5b9ab20d754549e9458",
    "enco-convex-volume/decisions.csv": "79b63bf3b4f8fb12c6ec4aa47175cc2989fb425abecb2e9af52acb367ef8c131",
    "enco-convex-volume/sources.csv": "0671edd3ddc008bd60dff2ec431ce98a6344ff12e181d92860a53317c6087718",
    "enco-sector-sums/labels.csv.gz": "0344ddef74aeb9aecd1a50c8eaab2edcc3c392dafd6b99e5d66a5c50f7a108d2",
}


def inventory(*new_modules):
    """Preserve every prior numerical source and additional reference."""
    records, version, tables = previous.inventory()
    root = Path(__file__).resolve().parents[2]
    earlier = STUDIES/"enco-convex-volume"
    if read_table(earlier/"sources.csv").to_dict("records") != records:
        raise ValueError("Earlier numerical source roster changed")
    for path, checksum in REGISTERED.items():
        if sha256((STUDIES/path).read_bytes()).hexdigest() != checksum:
            raise ValueError("Registered evidence changed "+path)
    sources = [STUDIES/name for name in REGISTERED]
    for name in ("decisions","surveys","groups"):
        path = earlier/(name+".csv")
        tables["baseline_"+name] = read_table(path)
        if path not in sources:
            sources.append(path)
    sources += [Path(m.__file__) for m in (kernel,bins,search,checks)]
    sources += [Path(__file__),*(Path(file) for file in new_modules)]
    for path in sources:
        records.append(dict(path=path.resolve().relative_to(root).as_posix(),
                            sha256=sha256(path.read_bytes()).hexdigest()))
    if len({r["path"] for r in records}) != len(records):
        raise ValueError("Repeated source")
    return records, version, tables


def direct_limits(logs,top,sigma,distance,u,adverse,saved):
    """Previous two per-label upper bounds and their direct minimum."""
    prior = previous.prior
    geometry = previous.geometry
    transfer = previous.transfer
    p,q,log_moment,join,d,_ = prior.parameters(logs, top, sigma, distance, POINT, POINT, adverse)
    shape = u.shape
    if shape != (GROUPS, SHAPES):
        raise ValueError("Changed prior grid")
    projection, other, _ = transfer.displacement(u,join.sigma,d.reshape(shape))
    event = transfer.probabilities(logs, POINT, POINT, adverse)
    point = top-logs[1,:,:,POINT]+(2.*LOG_TOL if adverse else 0.)
    discrepancy(point,log_moment,LOG_TOL)
    x = point-np.log(THRESHOLD)
    lp, audit_p = geometry.bound(x,join.sigma,event[0],event[1],projection,other,
                                 p.high.reshape(shape),points=True)
    lq, audit_q = geometry.bound(x,join.sigma,event[0],event[2],0.,0.,
                                 q.high.reshape(shape),points=True)
    _,old_q = amplitude.log_caps(log_moment-np.log(THRESHOLD),join)
    q_limit = np.minimum(lq,old_q).ravel()
    _,shifted = amplitude.power(q_limit,d)
    limit = np.minimum(lp.ravel(),shifted)
    finite(limit,p.high)
    if (np.any(limit>0.) or max(audit_p["closed_probability_error"],
                                audit_q["closed_probability_error"])>TOL):
        raise ArithmeticError("Inconsistent previous upper caps")
    p_direct = amplitude.direct(p.high,limit,np.zeros_like(d))
    q_direct = amplitude.direct(q.high,q_limit,np.zeros_like(d))
    audit = dict(p_error=discrepancy(p_direct["upper"],saved.p_direct),
                 q_error=discrepancy(q_direct["upper"],saved.q_direct),
                 reserve_error=discrepancy(p_direct["reserve"],saved.p_reserve),
                 p_direct=p_direct["upper"],q_direct=q_direct["upper"],
                 p_reserve=p_direct["reserve"],p_previous=saved.p_upper,
                 p_floor=saved.p_floor,weight_sha256=digest(p.high),cap_sha256=digest(limit))
    return p.high,limit,audit


def signed_floors(log_weight):
    table = read_table(STUDIES/"enco-sector-sums/labels.csv.gz")
    subset = table[(table["mode"] == geo.CROSSWIND_POLAR) & (table.threshold_km3 == THRESHOLD)]
    i,j = subset["group"].to_numpy(),subset["shape"].to_numpy()
    if (len(subset)!=8445 or i.dtype.kind not in "iu" or j.dtype.kind not in "iu"
            or i.min()<0 or i.max()>=GROUPS or j.min()<0 or j.max()>=SHAPES):
        raise ValueError("Missing or malformed earlier sector labels")
    indices = i*SHAPES+j
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicated earlier sector labels")
    out = np.full(SIZE,-np.inf)
    present = np.zeros(SIZE,bool)
    out[indices] = subset.updated_log.to_numpy()
    present[indices] = True
    if np.isnan(out).any() or np.any(out>TOL):
        raise ValueError("Invalid sector floor")
    error = discrepancy(log_weight[indices],subset.log_weight.to_numpy(),LOG_TOL)
    return out,present,error


def selection(weight,cap,floor,budget):
    """Rank by nominal posterior weight times the previous conditional gap."""
    weight,cap,floor = [np.asarray(x,float) for x in (weight,cap,floor)]
    finite(weight,cap)
    if (weight.ndim!=1 or weight.shape!=cap.shape or cap.shape!=floor.shape or
            np.isnan(floor).any() or np.any(weight>TOL) or np.any(cap>0.) or np.any(floor>TOL)
            or not 0 < budget <= len(weight)):
        raise ValueError("Invalid priority inputs")
    if np.max(np.exp(floor)-np.exp(cap)) > TOL:
        raise ArithmeticError("Prior floor exceeds the previous upper bound")
    gap = -np.expm1(np.minimum(0.,floor-cap))
    with np.errstate(divide="ignore"):
        priority = weight+cap+np.log(gap)
    order = np.lexsort((np.arange(len(weight)),-priority))
    rank = np.zeros(len(order),dtype=np.int32)
    rank[order] = 1+np.arange(len(order))
    edge = priority[order[budget-1]]
    if not np.isfinite(edge):
        raise ArithmeticError("Positive priority budget exhausted")
    ties = int((priority == edge).sum())
    return rank,priority,ties


@dataclass
class Baseline:
    logs: np.ndarray
    top: np.ndarray
    u: np.ndarray
    sigma: np.ndarray
    survey: dict
    groups: list
    audits: dict
    population: dict


def baseline(directory,record,version,tables):
    """Recompute all label ceilings before constructing new spatial bounds."""
    if record["slug"] != SLUG:
        raise ValueError("Only the point-conditioned original Enco model is registered")
    logs,distance,top,saved,receipt = previous.history.load(directory,record,version,tables)
    groups,sigma,u,survey = previous.scales(record,logs,distance,saved,tables,receipt)
    reference = tables["baseline_surveys"].set_index("slug").loc[SLUG]
    for k in ("input_sha256","posterior_sha256","earth_integrals_sha256","checkpoint",
              "sigma_sha256","u_sha256","log_mass_sha256","log_moment_sha256","upper_shift_sha256"):
        if survey[k] != reference[k]:
            raise ValueError("Mismatched previous "+k)
    if sigma.shape!=(GROUPS,1) or np.any(sigma<=TOL):
        raise ValueError("Invalid previous amplitude")
    population,audits = {},{}
    original = tables["baseline_decisions"]
    matched = original[(original.slug==SLUG)&(original.threshold_km3==THRESHOLD)]
    if matched.adverse.tolist()!=[False,True] or not (matched.subdivisions==0).all():
        raise ValueError("Changed previous threshold")
    for tag,old in zip(TARGETS,matched.itertuples(),strict=True):
        weight,cap,report = direct_limits(logs,top,sigma,distance,u,bool(old.adverse),old)
        population[tag+"_weight"] = weight
        population[tag+"_cap"] = cap
        audits[tag] = report
    weight,cap = population["nominal_weight"],population["nominal_cap"]
    discrepancy(logsumexp(weight),0.)
    floor,present,error = signed_floors(weight)
    ranks,priority,ties = selection(weight,cap,floor,LIMIT)
    for tag in TARGETS:
        if np.any(np.exp(floor)>np.exp(population[tag+"_cap"])+TOL):
            raise ArithmeticError("Earlier floor disagreement")
    survey.update(priority_ties=ties,cutoff_log_priority=priority[ranks==LIMIT].item(),
                  prior_weight_error=error,labels=SIZE,selected=LIMIT,
                  selection_sha256=sha256(np.ascontiguousarray(ranks,dtype="<i4").tobytes()).hexdigest())
    population.update(rank=ranks,priority=priority,sector_log=floor,sector_present=present)
    return Baseline(logs,top,u,sigma,survey,groups,audits,population)

