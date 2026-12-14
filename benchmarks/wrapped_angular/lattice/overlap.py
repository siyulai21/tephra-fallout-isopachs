"""Area, overlap and cellwise disagreement at fixed log levels. Fitted outcomes only after the roster gate."""
import math
import numpy as np

TOL=1.e-9
LEVELS=(.5,1.,8.,32.)
SECTORS=("down","clockwise","up","counterclockwise")
RINGS=("0–12","12–30","30–100","100–300","300–max","beyond")


def positive_area(weight,mask):
    return math.fsum(weight[mask])


def close(a,b):
    assert math.isclose(a,b,rel_tol=2.e-12,abs_tol=1.e-12), (a,b)


def evaluate(log_truth,cdf,w,cell,level):
    """Frequency and coupled areas of one intersection and its outer error sets."""
    assert (log_truth.shape==cdf.shape==w.shape==cell.shape) and w.ndim==1
    assert np.isfinite(log_truth).all() and np.isfinite(cdf).all()
    assert np.isfinite(w).all() and np.min(w)>0
    assert np.min(cell)>=0 and np.max(cell)<24
    log_level=math.log(level)
    real=log_truth>=log_level
    pred=cdf<=.5
    areas=np.vstack([np.bincount(cell[subset],weights=w[subset],minlength=24)
                     for subset in (real & pred,~real & pred,real & ~pred)]).T
    true_positive,false_positive,false_negative=map(math.fsum,areas.T)
    total=positive_area(w,real|pred)
    intersection=positive_area(w,real&pred)
    if not (total>0):
        raise ValueError("Unresolved empty union")
    t,p=positive_area(w,real),positive_area(w,pred)
    close(true_positive+false_positive,p)
    close(true_positive+false_negative,t)
    close(true_positive,intersection)
    close(math.fsum(areas.flat),total)
    nominal=intersection/total
    truth_lo,truth_hi=(log_truth>=log_level+TOL),(log_truth>=log_level-TOL)
    pred_lo,pred_hi=(cdf<=.5-TOL),(cdf<=.5+TOL)
    lower=positive_area(w,truth_lo&pred_lo)/positive_area(w,truth_hi|pred_hi)
    smallest=positive_area(w,truth_lo|pred_lo)
    upper=min(1.,positive_area(w,truth_hi&pred_hi)/smallest) if smallest>0 else 1.
    assert 0<=lower<=nominal<=upper<=1
    metrics=dict(truth_km2=t,predicted_km2=p,intersection_km2=intersection,
                 union_km2=total,false_positive_km2=false_positive,false_negative_km2=false_negative,
                 iou=nominal,lower=lower,upper=upper,
                 truth_near=int(np.count_nonzero(abs(log_truth-log_level)<=TOL)),
                 cdf_near=int(np.count_nonzero(abs(cdf-.5)<=TOL)),
                 truth_margin=float(np.min(abs(log_truth-log_level))),
                 cdf_margin=float(np.min(abs(cdf-.5))))
    return metrics,areas


def delta(a,b):
    """Censored minus comparator, using separate whole-footprint union denominators."""
    v,left=a
    u,right=b
    diff=right[:,1:]/u["union_km2"]-left[:,1:]/v["union_km2"]
    result=dict(change=v["iou"]-u["iou"],floor=v["lower"]-u["upper"],ceiling=v["upper"]-u["lower"],
                fp_term=math.fsum(diff[:,0]),fn_term=math.fsum(diff[:,1]))
    assert result["floor"]<=result["change"]<=result["ceiling"]
    close(math.fsum(diff.flat),result["change"])
    return result,diff


def ordinary(x):
    return 1 if x>0 else (-1 if x<0 else 0)


def direction(low,high):
    assert low<=high
    return "up" if low>0 else "down" if high<0 else "zero" if low==high==0 else "ambiguous"


def average(rows,fields):
    assert rows
    return {key:math.fsum(r[key] for r in rows)/len(rows) for key in fields}


def direction_counts(rows):
    d=[direction(row["floor"],row["ceiling"]) for row in rows]
    s=[ordinary(row["change"]) for row in rows]
    return dict(n=len(rows),positive=s.count(1),negative=s.count(-1),zero=s.count(0),
                up=d.count("up"),down=d.count("down"),ambiguous=d.count("ambiguous"),
                exact_zero=d.count("zero"),both_signs=int("up" in d and "down" in d),
                both_nominal=int(1 in s and -1 in s))


def claims(pairs,resolutions,level):
    assert level in (1.,32.)
    wanted="down" if level==1. else "up"
    opposite="up" if wanted=="down" else "down"
    signs=[direction(row["floor"],row["ceiling"]) for row in resolutions]
    nested=[direction(row["floor"],row["ceiling"]) for row in pairs]
    assert len(signs)==2 and len(nested) in (4,8)
    if opposite in signs:
        return "opposite at a resolution"
    if not all(s==wanted for s in signs):
        return "unresolved"
    return "stable across pairs" if all(s==wanted for s in nested) else "mean only"


def manufactured():
    w=np.array([1.,3.,5.,7.,9.])
    truth=np.log(np.array([1.,2.,.75,.8,1.1]))
    cell=np.array([0,10,11,11,23])
    x=evaluate(truth,np.array([.5,.4,.3,.8,.9]),w,cell,1.)
    y=evaluate(truth,np.array([.5,.3,.8,.8,.3]),w,cell,1.)
    close(x[0]["iou"],4/18)
    close(y[0]["iou"],1.)
    assert x[0]["truth_near"]==x[0]["cdf_near"]==1
    d,_=delta(x,y)
    close(d["change"],-14/18)
    close(d["fp_term"],-5/18)
    close(d["fn_term"],-9/18)
    extreme=dict(floor=-1.,ceiling=-.3,change=-.5)
    vague=dict(floor=-.01,ceiling=.01,change=0.)
    assert claims([extreme]*8,[extreme]*2,1.)=="stable across pairs"
    assert claims([extreme]*8,[extreme]*2,32.)=="opposite at a resolution"
    assert claims([extreme]*7+[vague],[extreme]*2,1.)=="mean only"
    assert claims([extreme]*7+[vague],[extreme,vague],1.)=="unresolved"
    try:
        evaluate(truth,np.ones(5),w,cell,32.)
    except ValueError:
        return
    raise AssertionError("Empty union not rejected")
