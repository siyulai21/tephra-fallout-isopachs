"""Visit the original Enco covariance groups at registered spatial resolution.

The Gaussian translation used as an equality check moves the *posterior*
mean. Applied to the pre-integrated weights alone, the original mean
transport shift would instead be +4u at every vertex.
"""

from itertools import product
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .enco_overlap_data import (
    survey, grouped, mesh, weights, vertices, geo, GEOMETRIES, ARCHIVES,
    GROUPS, SHAPES, POINT,
)
from .enco_projection import Boxes, Group, TOL, LOG_TOL, discrepancy, finite
from .enco_projection_data import THRESHOLD, SIZE, LIMIT
from .enco_projection_search import calculate, TARGETS


BATCH = 12
VERTICES = 2112


def locations(grid):
    """Physical equal-area east and north coordinates of every vertex.

    The rim is one physical point. Use exactly (0, D) on every copy so
    Cartesian rounding of D*sin(theta), D*cos(theta) cannot turn an
    exact zero into a spurious positive square-root taper there.
    """
    radius = np.repeat(grid.edges,grid.count)
    angle = np.tile(2.*grid.half*np.arange(grid.count),len(grid.edges))
    points = radius[:,None]*np.column_stack((np.sin(angle),np.cos(angle)))
    points[-grid.count:] = [0.,grid.edges[-1]]
    if points.shape != (VERTICES,2) or not np.all(grid.area>0.):
        raise ValueError("Changed spatial resolution")
    return points


def transport(grid, xy, data, axis, laws, scale, u):
    """Check all log transport offsets and restore the original log masses."""
    errors = {}
    for name,sites,stretch in (("training",data.xy,axis),("vertices",xy,1.)):
        p,q = (geo.transported_mean(sites,stretch,scale,target) for target in laws)
        if p.shape != (SHAPES,len(sites)) or q.shape != p.shape:
            raise ArithmeticError("Unexpected transport shape order")
        errors[name+"_error"] = discrepancy(p-q,4.*u[:,None],LOG_TOL)
    mass, direct, err, _ = weights(grid,scale,laws[1],4)
    if mass.shape != (VERTICES,SHAPES):
        raise ValueError("Incomplete spatial weight array")
    finite(mass,u,err)
    if err > TOL:
        raise ArithmeticError("Failed spatial mass reconstruction")
    errors.update(weight_error=err, integrated_error=discrepancy(logsumexp(mass,axis=0),direct))
    return mass.T+4.*u[:,None]-np.log(THRESHOLD),errors


def spatial_boxes(grid,xy,laws,design):
    """Compare the basis itself and the signed vertex enclosures."""
    first,second = (vertices(grid,design,law,64) for law in laws)
    error = max(discrepancy(x,y) for x,y in zip(first,second,strict=True))
    c,d,actual = first
    values = [geo.basis(xy,1.,*design,"wrapped",law) for law in laws]
    basis_error = max(discrepancy(a,actual) for a in values)
    if np.any(abs(actual-c)>d+TOL):
        raise ArithmeticError("A nominal vertex escaped its spatial box")
    return c,d,dict(box_error=error,basis_error=basis_error)


def compare_groups(p,q,gid,base,design,c,d):
    """Check the common-coefficient translation and the two amplitude calculations."""
    if (p.design != design or q.design != design or len(p.T) or len(q.T)
            or p.b.shape != (SHAPES,c.shape[1]) or p.b.shape != q.b.shape):
        raise ValueError("Different group order or non-point conditioning")
    u = base.u[gid]
    row = base.groups[gid]
    if row["group"] != gid or row["labels"] != SHAPES:
        raise ValueError("Misaligned covariance checks")
    target = q.b.copy()
    target[:,0] -= u
    box = Boxes(c,d,p.C)
    audit = dict(
        covariance_error=discrepancy(p.C,q.C),min_eigen=box.low,max_eigen=box.high,
        asymmetry=box.symmetry,cholesky_error=box.cholesky,amplitude_error=box.intercept,
        independent_sd=box.s,max_sd=box.B,sd_error=discrepancy(box.s,base.sigma[gid,0]),
        precision_error=discrepancy(box.s**2,row["coefficient"]),
        observation_error=discrepancy(box.s**2,row["observation"]),
        mean_error=discrepancy(p.b-u[:,None]*p.C[:,0],target),
        log_p_error=discrepancy(p.loga,base.logs[0,gid,:,POINT],LOG_TOL),
        log_q_error=discrepancy(q.loga,base.logs[1,gid,:,POINT],LOG_TOL),
    )
    return box,audit


def proposals(labels):
    """All individual survival ceilings subject to the sector-floor check."""
    for name in TARGETS:
        for suffix in ("zero","shift","projection","new"):
            yield labels[name+"_"+suffix]
        for kind in ("vertex","gradient"):
            for density in ("coarse","fine"):
                yield labels[kind+"_"+name+"_"+density]


def verify_proposals(labels,floor):
    all_limits = np.stack(list(proposals(labels)))
    finite(all_limits)
    if (all_limits.shape[1:] != floor.shape or np.any(all_limits<0.) or np.any(all_limits>1.)
            or np.any(np.isnan(floor)) or np.any(floor>0.)):
        raise ArithmeticError("Invalid conditional probability or sector log floor")
    gap = all_limits.min(axis=0)-np.exp(floor)
    if np.any(gap < -TOL):
        raise ArithmeticError("Conditional projection crossed a signed sector floor")
    return gap


def batch(box,gid,scale,chosen,priority,p,mass,base):
    """Run one native batch, keeping both grids and directions."""
    index = SHAPES*gid+chosen
    selected = np.flatnonzero(index==priority)
    control = selected.item() if len(selected) else None
    original = Group(box,mass[chosen],p.b[chosen])
    # h=-u Lᵀe₀ sends the mean to b-u C e₀. The corresponding field
    # has the planar-normalized law in the common spatial coordinates.
    h = -base.u[gid,chosen,None]*box.L[0]
    target = base.top[gid,chosen]-base.logs[1,gid,chosen,POINT]-np.log(THRESHOLD)
    error = abs(original.evaluate(h).bound-target)
    discrepancy(error,0.,LOG_TOL)
    labels,controls = calculate(original,control=control)
    common = {k:v[index] for k,v in base.population.items()}
    gap = verify_proposals(labels,common["sector_log"])
    rows = pd.DataFrame(dict(index=index,group=gid,shape=chosen,scale_km=scale,
                             moment_error=error,prior_clearance=gap,**common,**labels))
    for row in controls:
        row.update(index=priority,group=gid,shape=chosen[control],scale_km=scale)
    return rows,controls


def priorities(rank):
    """Highest registered selection on each represented scale."""
    if (rank.shape != (SIZE,) or rank.dtype.kind not in "iu"
            or not np.array_equal(np.sort(rank),np.arange(1,SIZE+1))):
        raise ValueError("Expected a permutation of native label ranks")
    lookup = {}
    by_scale = rank.reshape(len(geo.SCALES),-1)
    for j,(scale,values) in enumerate(zip(geo.SCALES,by_scale,strict=True)):
        if values.min() <= LIMIT:
            lookup[scale] = j*len(values)+int(values.argmin())
    return lookup


def evaluate(record,base):
    """Spatial calculation in original group-major and shape-minor order."""
    start = process_time()
    data,domain,field,normalized,head = survey(record)
    if (head["input_sha256"] != base.survey["input_sha256"] or head["bounded"] or
            head["posterior_sha256"] != base.survey["posterior_sha256"]):
        raise ValueError("Different historical survey")
    laws = field.continuation, normalized
    grid = mesh(domain,normalized.inner_radius_km,1)
    discrepancy(grid.area.sum()/(np.pi*domain.rho_max**2),1.)
    xy = locations(grid)
    streams = [grouped(data,domain,law) for law in laws]
    settings = product(geo.SCALES,GEOMETRIES,geo.NOISES,ARCHIVES)
    ranks = base.population["rank"]
    selected = ranks.reshape(GROUPS,SHAPES) <= LIMIT
    priority = priorities(ranks)
    blocks,controls,groups = [],[],[]
    prior = ()
    for gid,(p,q,setting) in enumerate(zip(*streams,settings,strict=True)):
        scale,geometry,noise,(fraction,length,weight) = setting
        design = (scale,*geometry)
        if not prior or prior[0] != scale:
            u = base.u[gid]
            mass,means = transport(grid,xy,data,domain.axis_scale,laws,scale,u)
        if prior != design:
            c,d,geometry_checks = spatial_boxes(grid,xy,laws,design)
            prior = design
        discrepancy(u,base.u[gid],LOG_TOL)
        box,check = compare_groups(p,q,gid,base,design,c,d)
        chosen = np.flatnonzero(selected[gid])
        rows = {**base.groups[gid],**means,**geometry_checks,**check}
        rows.update(scale_km=scale,amplitude=geometry[0],power=geometry[1],noise=noise,
                    fraction=fraction,length=length,prior=weight,selected=len(chosen))
        groups.append(rows)
        for i in range(0,len(chosen),BATCH):
            values,tests = batch(box,gid,scale,chosen[i:i+BATCH],priority[scale],p,mass,base)
            blocks.append(values)
            controls.extend(tests)
        if (gid+1) % 64 == 0:
            print("verified groups",gid+1,"CPU s",process_time()-start,flush=True)
    table = pd.concat(blocks,ignore_index=True)
    expected = np.flatnonzero(ranks<=LIMIT)
    if (len(groups)!=GROUPS or not np.array_equal(table["index"].to_numpy(),expected)
            or len(controls)!=8*len(priority) or {r["index"] for r in controls}!=set(priority.values())):
        raise ArithmeticError("Incomplete label coverage or independent spatial controls")
    return dict(groups=groups,labels=table,controls=controls)
