"""Threshold CDF capture for one law with a strict old-probe bridge."""
import math
import time

from environment import (np,run,instrument,design,receipts,digest)
from networks import LEVELS, TOL, locations

BATCH=192


def fingerprint(x):
    return digest(np.asarray(x,dtype="<f8").tobytes(order="C"))


def fit(data,arm):
    """Use the two frozen drivers' fit calls and no ancillary volume calculation."""
    lat,mode=design.LATITUDE,instrument.MODE
    if arm=="censored":
        assert data.lower_censored.any() and not data.reported_minimum.any()
        out=run.fitting._fit_regional(data,lat,data,data.xy,"wrapped",12,mode)
    else:
        assert arm in ("capped","inspected") and not data.lower_censored.any()
        out=run.fitting.fit(data,lat,continuation=mode)
        assert out[3]["training_rows"]==data.row_ids.tolist()
    deposit,post,_,detail=out
    assert deposit.source is None and not deposit.prior_only and deposit.params is None
    assert detail["continuation"]==mode and detail["covariance"]=="wrapped"
    assert post.covariance=="wrapped" and post.continuation.mode==mode
    assert np.array_equal(post.data.xy,data.xy) and np.array_equal(post.data.row_ids,data.row_ids)
    assert receipts.effective_transport(mode,data.xy,lat)==mode
    assert np.array_equal(deposit.regional.weights,post.weights)
    assert len(post.weights)==8192 and np.min(post.weights)>0
    assert abs(math.fsum(post.weights)-1.)<=1.e-10
    audit=instrument.completion(data,post)
    assert len(detail["corrections"])==2
    for i,seed in enumerate((176989,817849)):
        r=detail["corrections"][i]
        assert r["seed"]==seed and r["power"]==12
    return deposit,dict(checks=run.numerical_checks(detail),completion=audit,
                        weight_sha256=fingerprint(post.weights),retained=int(detail["retained"]),
                        support=float(detail["directional_support"]),weight_sum=math.fsum(post.weights),
                        proposed=int(detail["proposed"]),refined=int(detail["refined"]),
                        covariance=detail["covariance"],mode=detail["continuation"],
                        radius=float(detail["inner_radius_km"]),corrections=detail["corrections"])


def quality(info,reference):
    assert reference["mode"]==info["mode"]==instrument.MODE
    assert info["covariance"]=="wrapped" and info["support"]>0 and info["radius"]>0
    assert info["proposed"]==225792 and 0<info["retained"]<=info["refined"]<=info["proposed"]
    assert abs(info["weight_sum"]-1.)<=1.e-10
    current=info["checks"]
    expected=reference["fit_checks"]
    assert current.keys()==expected.keys()
    for k in current:
        if k=="passed":
            assert current[k] is expected[k] is True
        else:
            assert math.isclose(current[k],expected[k],rel_tol=1.e-10,abs_tol=1.e-11),k
    if "retained" in reference:
        assert info["retained"]==reference["retained"]
    c=info["completion"]
    assert c["count"]==8192 and -1.e-11<=c["min_upper_margin"]<math.inf
    if "completion" in reference:
        assert reference["lower"]>0
        assert -1.e-11<=c["min_lower_margin"]<math.inf
        for key in c:
            assert math.isclose(c[key],reference["completion"][key],rel_tol=1e-10,abs_tol=1.e-11)
    else:
        assert c["min_lower_margin"] is None


def check_cdf(p):
    assert p.ndim==2 and p.shape[0]==4 and p.dtype==np.float64
    assert np.isfinite(p).all() and p.min()>=-1.e-12 and p.max()<=1.+1.e-12
    assert np.diff(p,axis=0).min()>=-1.e-12


def cdfs(regional,xy):
    p=np.empty((4,len(xy)),float)
    for j in range(0,len(xy),BATCH):
        sl=slice(j,j+BATCH)
        law=regional.distribution(xy[sl])
        assert law.variances.min()>0 and np.isfinite(law.variances).all()
        assert np.isfinite(law.means).all()
        for k,level in enumerate(LEVELS):
            p[k,sl]=law.cdf(level)
        del law
    check_cdf(p)
    return p


def independently(regional,xy,p):
    ii=np.argmin(np.abs(p-.5),axis=1)
    law=regional.distribution(xy[ii])
    d=[]
    for j,level in enumerate(LEVELS):
        mu,variance=law.means[:,j],law.variances[:,j]
        d.append(.5*math.fsum(float(w)*math.erfc(float(m-level)/math.sqrt(2.*float(v)))
                              for w,m,v in zip(law.weights,mu,variance,strict=True)))
    x=law.quantile(.5)
    return np.vstack((ii,d,x,law.cdf(x)))


def check_selected(p,test):
    assert test.shape==(4,4) and np.isfinite(test).all()
    ii=np.argmin(abs(p-.5),axis=1)
    values=p[np.arange(4),ii]
    assert np.array_equal(ii,test[0])
    assert np.max(abs(test[1]-values))<=1.e-10
    assert np.max(abs(test[3]-.5))<=1.e-8
    agree=(values<=.5)==(test[2]>=LEVELS)
    assert np.all(agree | (abs(values-.5)<=TOL))


def bridge(x,p,previous):
    assert x.shape==previous.shape==(3,4096)
    assert np.isfinite(x).all() and np.min(np.diff(x,axis=0))>=0
    distance=float(np.max(abs(x-previous)))
    assert distance<1.e-6
    assert p.shape==(4,4096)
    check_cdf(p)
    archived=previous[1]>=LEVELS[:,None]
    assert np.array_equal(x[1]>=LEVELS[:,None],archived)
    assert np.array_equal(p<=.5,archived)
    return distance


def evaluate(data,arm,reference,xy,shifts,progress):
    before=time.monotonic()
    progress("posterior")
    deposit,meta=fit(data,arm)
    after_fit=time.monotonic()
    quality(meta,reference[0])
    progress("old_probes")
    old_xy=xy[:4096].copy()
    assert fingerprint(old_xy)==reference[0]["identity"]["probe_sha256"]
    replay=deposit.quantiles(old_xy,(.025,.5,.975))
    total=4096+shifts*(2048+8192)
    results=np.empty((4,total),float)
    tests=np.empty((2+2*shifts,4,4),float)
    seconds=[]
    for j,(item,source,dest) in enumerate(locations(shifts)):
        if j==2:
            mismatch=bridge(replay,results[:,:4096],reference[1])
            progress("bridge_pass")
            after_bridge=time.monotonic()
        if j>=2:
            progress("shift_"+str(j-1))
        tick=time.monotonic()
        coords=xy[source].copy()
        p=cdfs(deposit.regional,coords)
        check=independently(deposit.regional,coords,p)
        check_selected(p,check)
        results[:,dest]=p
        tests[j]=check
        seconds.append(time.monotonic()-tick)
    meta.update(bridge_log_max=mismatch,
                profile=dict(fit_sec=after_fit-before,bridge_sec=after_bridge-after_fit,
                             fresh_sec=time.monotonic()-after_bridge,cdf_by_grid_sec=seconds))
    return dict(cdf=results,checks=tests,old_log_cm=replay),meta


def verify(saved,metadata,reference,shifts):
    assert set(saved)=={"cdf","checks","old_log_cm"}
    p=saved["cdf"]
    checks=saved["checks"]
    assert p.shape==(4,4096+shifts*(2048+8192))
    assert checks.shape==(2+2*shifts,4,4)
    check_cdf(p)
    quality(metadata,reference[0])
    delta=bridge(saved["old_log_cm"],p[:,:4096],reference[1])
    assert delta==metadata["bridge_log_max"]
    for j,(_,_,dest) in enumerate(locations(shifts)):
        check_selected(p[:,dest],checks[j])
