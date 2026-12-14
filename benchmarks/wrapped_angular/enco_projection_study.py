"""Check one Enco tail threshold using all labels and 4096 deterministic refinements."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import enco_projection_checks as checks
from . import enco_projection_data as data
from . import enco_projection_spatial as spatial
from .enco_moment_transfer import direct, TINY
from .enco_overlap_study import fingerprint
from .enco_projection import TOL, finite, discrepancy
from .enco_projection_data import SIZE, LIMIT, THRESHOLD, SLUG, TARGETS
from .enco_tail import cases


CUTOFF = .025
METHODS = ("zero","shift","vertex_coarse","vertex_fine","gradient_coarse","gradient_fine",
           "projection","new")


def data_key(target,method):
    if method not in METHODS or target not in TARGETS:
        raise ValueError("Unknown method or sensitivity calculation")
    a,*b = method.split("_")
    return "_".join((a,target,*b)) if b else target+"_"+a


def improved(weight,prior,idx,proposal,reserve):
    """Cap a subset without removing, duplicating or reweighting any label."""
    a,c,limit = [np.asarray(x,float) for x in (weight,prior,proposal)]
    i = np.asarray(idx)
    finite(a,c,limit,reserve)
    if (a.ndim!=1 or c.shape!=a.shape or i.shape!=limit.shape or i.ndim!=1 or not len(i)
            or i.dtype.kind not in "ui" or len(np.unique(i))!=len(i) or i.min()<0 or i.max()>=len(a)
            or np.any(a>0.) or np.any(c>0.) or np.any(limit<0.) or np.any(limit>1.) or reserve<0.):
        raise ValueError("Need unique native labels and finite, nonnegative probabilities")
    log_cap = c.copy()
    # Round any newly proposed sub-exp(-700) ceiling *up* before
    # combining it with the earlier complete log ceiling.
    log_cap[i] = np.minimum(log_cap[i],np.log(np.maximum(TINY,limit)))
    aggregate = direct(a,log_cap,np.zeros_like(a))
    protected = max(reserve,aggregate["reserve"])
    result = min(1.,max(aggregate["raw"]+protected,aggregate["alternate"]))
    extended = np.longdouble
    alt = np.sum(np.exp(a.astype(extended)+log_cap.astype(extended)),dtype=extended)
    check = discrepancy(result,min(extended(1.),alt))
    unattempted = np.ones(len(a),bool)
    unattempted[i] = False
    if not np.array_equal(log_cap[unattempted],c[unattempted]):
        raise AssertionError("Lost old limits outside the selected sample")
    change = log_cap[i]-c[i]
    gain = np.exp(a[i]+c[i])*(-np.expm1(change))
    return dict(raw=aggregate["raw"], alternate=aggregate["alternate"],
                extended=float(alt),difference=check,protected=protected,
                tiny=int((limit<TINY).sum()),improved=int((change<0.).sum()),
                gain=float(gain.sum()),untouched=float(np.exp(logsumexp(a[unattempted]+c[unattempted]))),
                upper=result)


def summarize(base,table):
    """Apply the registered threshold rule only after the spatial checks."""
    idx = np.asarray(table["index"])
    if (idx.shape!=(LIMIT,) or idx.dtype.kind not in "ui"
            or not np.array_equal(idx,np.flatnonzero(base.population["rank"]<=LIMIT))):
        raise ValueError("A refinement is missing, duplicated or substituted")
    for name,values in base.population.items():
        np.testing.assert_array_equal(table[name].to_numpy(),values[idx])
    spatial.verify_proposals(table,table.sector_log.to_numpy())
    methods,decisions = [],[]
    for tag in TARGETS:
        original = base.audits[tag]
        a,c = [base.population[tag+"_"+x] for x in ("weight","cap")]
        guard = TOL if tag=="adverse" else 0.
        group = {}
        for mode in METHODS:
            report = improved(a,c,idx,table[data_key(tag,mode)],original["p_reserve"])
            delta = original["p_direct"]-report["upper"]
            error = discrepancy(report["gain"],delta)
            if delta < -TOL:
                raise ArithmeticError("Original ceiling lost")
            group[mode] = report["upper"]
            methods.append(dict(target=tag,method=mode,gain_error=error,**report))
        if group["new"] > min(group.values())+TOL or group["shift"]>group["zero"]+TOL:
            raise ArithmeticError("Combined upper exceeds one of its ingredients")
        omitted = base.population["rank"]>LIMIT
        old = original["p_previous"]
        revised = min(1.,old,group["new"]+guard)
        if revised+TOL < original["p_floor"]:
            raise ArithmeticError("Crossed previous whole-model floor")
        clearance = CUTOFF-revised
        decisions.append(dict(slug=SLUG,threshold_km3=THRESHOLD,target=tag,**original,
                              labels=SIZE,selected=LIMIT,unattempted=int(omitted.sum()),
                              unattempted_weight=float(np.exp(logsumexp(a[omitted]))),
                              total_weight=float(np.exp(logsumexp(a))),
                              unattempted_upper=methods[-1]["untouched"],
                              zero=group["zero"],shift=group["shift"],projection=group["projection"],
                              combined=group["new"],allowance=guard,upper=revised,
                              change=old-revised,clearance=clearance,passes=clearance>=TOL))
    for result in decisions:
        result["decision"] = ("at_most" if all(r["passes"] for r in decisions) else "unresolved")
    return dict(methods=methods,decisions=decisions)


def run(root,previous):
    sources,version,tables = data.inventory(__file__,spatial.__file__)
    outputs = dict(sources=sources,**checks.controls())
    print("manufactured controls complete",flush=True)
    record = cases(root)[SLUG]
    base = data.baseline(previous,record,version,tables)
    print("earlier ceilings verified",flush=True)
    outputs.update(spatial.evaluate(record,base))
    outputs.update(summarize(base,outputs["labels"]))
    outputs["surveys"] = [base.survey]
    if fingerprint(record,version) != base.survey["checkpoint"]:
        raise ValueError("Survey changed during calculation")
    if data.inventory(__file__,spatial.__file__)[0] != sources:
        raise ValueError("Source changed during calculation")
    return outputs,base.population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","previous","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if any(args.output.iterdir()):
        raise ValueError("Use a fresh output folder")
    start = process_time()
    results,population = run(args.root,args.previous)
    with (args.output/"population.npz").open("xb") as stream:
        np.savez_compressed(stream,**population)
    for key,values in results.items():
        if key == "labels":
            data_file = args.output/"labels.csv.gz"
            pd.DataFrame(values).to_csv(data_file,index=False,compression=dict(method="gzip",mtime=0))
        else:
            data_file = args.output/(key+".csv")
            pd.DataFrame(values).to_csv(data_file,index=False)
        print(data_file.name,len(values),sha256(data_file.read_bytes()).hexdigest())
    print("CPU s",process_time()-start,flush=True)


if __name__ == "__main__":
    main()
