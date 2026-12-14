"""Replay the probability bounds from the released arrays with no historical fit."""
from functools import lru_cache
from hashlib import sha256
from math import exp, fsum
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erfc


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/"comparisons/wrapped-angular-covariance/enco-projection"
PREVIOUS = HERE.parent/"enco-convex-volume"
TARGET = "mocho-enco"
TOL = 1.e-8
N = 225792
BUDGET = 4096


@lru_cache(None)
def read(name,folder=HERE):
    path = folder/(name+".csv")
    if not path.is_file():
        path = path.with_name(path.name+".gz")
    if tuple(map(int,pd.__version__.split(".")[:2]))>=(3,1):
        return pd.read_csv(path)
    return pd.read_csv(path,float_precision="round_trip")


@lru_cache(None)
def arrays():
    with np.load(HERE/"population.npz",allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def digest(values,fmt="<f8"):
    return sha256(np.ascontiguousarray(values,dtype=fmt).tobytes()).hexdigest()


def close(a,b,tol=1.e-12):
    np.testing.assert_allclose(a,b,rtol=0.,atol=tol)


def test_inherited_evidence_and_manufactured_controls():
    files,old=read("sources"),read("sources",PREVIOUS)
    assert files.iloc[:len(old)].equals(old)
    assert files.path.is_unique
    inventory=files.set_index("path").sha256.to_dict()
    for path in (HERE/"design.md", PREVIOUS/"sources.csv", PREVIOUS/"decisions.csv",
                 PREVIOUS/"surveys.csv", PREVIOUS/"groups.csv", HERE.parent/"enco-sector-sums/labels.csv.gz"):
        assert sha256(path.read_bytes()).hexdigest()==inventory[path.relative_to(ROOT).as_posix()]
    assert inventory[(HERE/"design.md").relative_to(ROOT).as_posix()]==(
        "3f912de918afd3f1f224c33a051c83488636d3165b0ff5b9ab20d754549e9458")
    now=read("surveys").set_index("slug").loc[TARGET]
    then=read("surveys",PREVIOUS).set_index("slug").loc[TARGET]
    for col in ("input_sha256","posterior_sha256","earth_integrals_sha256","checkpoint","sigma_sha256",
                "log_moment_sha256","log_mass_sha256","upper_shift_sha256","u_sha256"):
        assert now[col]==then[col]
    assert now.labels==N and now.selected==BUDGET
    a,b,c=read("affine"),read("patches"),read("chords")
    assert (len(a),len(b),len(c))==(36,32,16)
    # Exactness refers to the unguarded z. The separate probability
    # ceiling deliberately subtracts 1e-7 before inversion, in all runs.
    close(a.shifted_z,a.true_z,TOL)
    close(a.exact,.5*erfc(a.true_z/np.sqrt(2.)))
    close(a.ceiling,.5*erfc((a.shifted_z-1.e-7)/np.sqrt(2.)))
    assert (a.ceiling>=a.exact-TOL).all()
    close(a.dual,a.analytic,TOL)
    assert (b.log_margin>=-TOL).all() and (b.nominal>=b.probability-TOL).all()
    assert (b.reflection_error<=TOL).all() and (b.adverse>=b.nominal-TOL).all()
    assert (c.upper+c.error+TOL>=c.integral).all() and (c.error<=TOL).all()


def test_first_stage_all_labels_and_rank_controls():
    x=arrays()
    assert set(x)=={"rank","priority","nominal_weight","adverse_weight","nominal_cap",
                    "adverse_cap","sector_log","sector_present"}
    rank=x["rank"]
    assert all(v.shape==(N,) for v in x.values())
    np.testing.assert_array_equal(np.sort(rank),1+np.arange(N))
    assert digest(rank,"<i4")==read("surveys").selection_sha256.item()
    for r in read("decisions").itertuples():
        assert digest(x[r.target+"_weight"])==r.weight_sha256
        assert digest(x[r.target+"_cap"])==r.cap_sha256
    sector=read("labels",HERE.parent/"enco-sector-sums")
    s=sector[(sector["mode"]=="crosswind-polar")&(sector.threshold_km3==10000)]
    native=(s["group"]*882+s["shape"]).to_numpy()
    assert len(native)==8445
    np.testing.assert_array_equal(np.flatnonzero(x["sector_present"]),np.sort(native))
    close(x["nominal_weight"][native],s.log_weight,1.e-7)
    np.testing.assert_array_equal(x["sector_log"][native],s.updated_log)
    assert np.isneginf(x["sector_log"][~x["sector_present"]]).all()
    floor=np.exp(x["sector_log"])
    for tag in ("nominal","adverse"):
        assert np.all(floor<=np.exp(x[tag+"_cap"])+TOL)
    take=rank<=BUDGET
    idx=np.flatnonzero(take)
    priorities=np.exp(x["nominal_weight"])*np.maximum(0.,np.exp(x["nominal_cap"])-floor)
    assert 0.<priorities[idx].min() and priorities[idx].min()>=priorities[~take].max()*(1.-1.e-12)
    ordered=np.argsort(rank)
    p=x["priority"][ordered]
    assert np.all(p[:-1]>=p[1:]) and np.all((p[1:]!=p[:-1])|(ordered[1:]>ordered[:-1]))
    table=read("labels")
    np.testing.assert_array_equal(table["index"],idx)
    np.testing.assert_array_equal(table["group"]*882+table["shape"],idx)
    for name,values in x.items():
        np.testing.assert_array_equal(values[idx],table[name].to_numpy())


def test_spatial_and_optimization_guards():
    g=read("groups")
    assert len(g)==256 and (g["group"]==np.arange(256)).all()
    for k in ("training_error","vertices_error","log_p_error","log_q_error"):
        assert (g[k]<=1.e-7).all()
    for k in ("weight_error","integrated_error","basis_error","box_error","amplitude_error",
              "mean_error","cholesky_error","covariance_error","observation_error","precision_error"):
        assert (g[k]<=TOL).all()
    assert (g.min_eigen>0.).all() and (g.max_eigen<=1.+1.e-12).all()
    t=read("labels")
    np.testing.assert_array_equal(np.bincount(t["group"],minlength=256),g.selected)
    assert (t.moment_error<=1.e-7).all() and (t.prior_clearance>=-TOL).all()
    assert (t.min_norm>=g.independent_sd.to_numpy()[t["group"]]-TOL).all()
    assert (t.max_norm<=g.max_sd.to_numpy()[t["group"]]+TOL).all()
    close(t.method_floor,.5*erfc(t.z_dual/np.sqrt(2.)))
    close(t.gap,t.z_dual-t.nominal_z_shift-1.e-7,1.e-9)
    assert (t.gap>=-TOL).all()
    for k in ("vertex","gradient"):
        assert (t[k+"_norm_error"]<=TOL).all() and (t[k+"_orth_error"]<=TOL).all()
        assert (t[k+"_min_chord_margin"]>=-TOL).all()
    for tag in ("nominal","adverse"):
        shift=t[tag+"_shift"]
        close(shift,.5*erfc(t[tag+"_z_shift"]/np.sqrt(2.)))
        assert (t[tag+"_zero"]>=shift-TOL).all()
        assert t[tag+"_trial"].between(0,24).all()
        options=[k+"_"+tag+"_"+density for k in ("vertex","gradient") for density in ("coarse","fine")]
        values=t[options].to_numpy()
        close(t[tag+"_projection"],values.min(axis=1))
        np.testing.assert_array_equal(values.argmin(axis=1),t[tag+"_projection_code"])
        close(t[tag+"_new"],np.minimum(shift,values.min(axis=1)))
        assert (t[tag+"_new"]>=np.exp(t.sector_log)-TOL).all()


def test_independent_integration_and_highest_priority_per_scale():
    t=read("labels").set_index("index")
    indices=set(t.groupby("scale_km")["rank"].idxmin())
    controls=read("controls")
    assert set(controls["index"])==indices and len(controls)==8*len(indices)
    assert not controls.duplicated(["index","target","direction","step"]).any()
    for c in controls.to_dict("records"):
        r=t.loc[c["index"]]
        assert 0.<=c["error"]<=TOL and c["integral"]<=c["upper"]+c["error"]+TOL
        close(c["slack"],c["upper"]-c["integral"])
        name=c["direction"]
        assert c["active"]==r[name+"_active"]
        if c["active"]:
            step={.125:"fine",.25:"coarse"}[c["step"]]
            close(c["upper"],r[name+"_"+c["target"]+"_"+step])


def test_recompute_positive_sums_and_joint_decision():
    labels=read("labels")
    x=arrays()
    take=x["rank"]<=BUDGET
    old=read("decisions",PREVIOUS)
    before=old[(old.slug==TARGET)&(old.threshold_km3==10000)].set_index("adverse")
    results=read("decisions")
    assert list(results.target)==["nominal","adverse"]
    for r in results.itertuples():
        label=r.target
        adverse=label=="adverse"
        earlier=before.loc[adverse]
        assert r.slug==TARGET and r.threshold_km3==10000 and r.p_previous==earlier.p_upper
        w,c=x[label+"_weight"],x[label+"_cap"]
        close(r.p_direct,earlier.p_direct)
        close(r.p_direct,fsum(map(exp,w+c)))
        close(r.unattempted_weight,fsum(map(exp,w[~take])))
        fixed=fsum(map(exp,(w+c)[~take]))
        close(r.unattempted_upper,fixed)
        values={}
        for m in read("methods").itertuples():
            if m.target!=label:
                continue
            key=(m.method.replace("_","_"+label+"_") if "_" in m.method else label+"_"+m.method)
            values[m.method]=fixed+fsum(np.exp(w[take])*np.minimum(np.exp(c[take]),labels[key]))
            close(m.upper,values[m.method])
            close(m.gain,r.p_direct-m.upper)
            assert m.protected>=r.p_reserve
        assert len(values)==8
        close(r.combined,min(values.values()))
        close(r.combined,values["new"])
        close(r.upper,min(r.p_previous,r.combined+(TOL if adverse else 0.)))
        close(r.clearance,.025-r.upper)
        assert r.upper+TOL>=r.p_floor and r.passes==(r.clearance>=TOL)
    decision="at_most" if results.passes.all() else "unresolved"
    assert (results.decision==decision).all()
