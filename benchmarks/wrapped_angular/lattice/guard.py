"""Exact directional checks on stored classes and authenticated minimum margins."""

import collections
import csv
import gzip
import io
import itertools
import json

import numpy as np

import arithmetic as A
import inputs
import packet as p

HISTORICAL = "c30a80823ec7416de229d5ed469c82cf2d9d43b9d0e561dad2b6ce0897d97506"
ARM=("censored","capped","inspected")
BUDGET={"sobol2048":2,"lattice2048":8,"lattice8192":8}
SEEDS={"sobol2048":[75109,91397],"lattice2048":list(range(389017991,389017999)),
       "lattice8192":list(range(389018001,389018009))}
COLUMNS=("change","floor","ceiling")
SLOTS=("shape","layout","comparator","level_cm","scheme","stage","index")
BLOCKS=[(s,z) for s in ("single","fork","secondary","diffuse") for z in ("72437","191411","333667")]

def rows(root, name):
    path=root/"tables"/name
    if path.exists():
        with path.open(newline="",encoding="utf-8") as fp:
            yield from csv.DictReader(fp)
    else:
        with gzip.open(str(path)+".gz","rt",encoding="utf-8",newline="") as fp:
            yield from csv.DictReader(fp)


def write_rows(directory,name,records,when_empty=None):
    cols=tuple(records[0]) if records else when_empty
    assert cols
    mem=io.StringIO()
    stream=csv.DictWriter(mem,fieldnames=cols,lineterminator="\n")
    stream.writeheader()
    for r in records:
        assert r.keys()==set(cols)
        stream.writerow(r)
    blob=mem.getvalue().encode()
    if name.endswith(".gz"):
        blob=gzip.compress(blob,mtime=0)
    with (directory/name).open("xb") as fp:
        fp.write(blob)


def gridkey(r):
    assert int(r["grid_seed"])==SEEDS[r["scheme"]][int(r["shift"])]
    assert int(r["pair"])==int(r["shift"])//2
    return (r["shape"],r["layout"],r["treatment"],float(r["level_cm"]),r["scheme"],int(r["shift"]))


def reference(root):
    by={}
    for n,tag in (("shift_changes","shift"),("pair_changes","pair"),
                  ("mean_changes","mean"),("cohort_changes",None)):
        for r in rows(root, n+".csv"):
            stage=tag or r["stage"]
            assert stage in ("shift","pair","mean")
            k=(r["shape"],r["layout"],r["comparator"],float(r["level_cm"]),r["scheme"],stage,
               int(r[stage]) if stage!="mean" else -1)
            assert k not in by
            by[k]=tuple(float(r[c]) for c in COLUMNS)
    assert len(by)==4800
    roster={}
    for r in rows(root, "shifts.csv"):
        k=gridkey(r)
        assert k not in roster
        roster[k]=(int(r["truth_near"]),int(r["cdf_near"]))
    assert len(roster)==2592
    exposed={}
    for r in rows(root, "boundary.csv"):
        k=gridkey(r)+(int(r["index"]),)
        assert k not in exposed
        exposed[k]=tuple(float(r[c]) for c in ("cdf","log_true","area_km2"))
    return by,roster,exposed


def attach(groups,shape,layout,other,level,scheme,j,entry):
    for a,b in ((shape,layout),("all",layout),(shape,"all"),("all","all")):
        for stage,ix in (("shift",j),("pair",j//2),("mean",-1)):
            groups[(a,b,other,level,scheme,stage,ix)].append(entry)


def signed(signs):
    x,y,z=signs
    assert y<=x<=z
    if y>0: return "up"
    if z<0: return "down"
    if y==z==0: return "zero"
    return "ambiguous"


def decision(s,level):
    def choice(phase):
        return [signed(y) for k,y in s.items()
                if k[0]==k[1]=="all" and k[2]=="capped" and k[3]==level
                and k[4]!="sobol2048" and k[5]==phase]
    means=choice("mean")
    pair=choice("pair")
    assert len(means)==2 and len(pair)==8
    wanted,wrong=("up","down") if level==32 else ("down","up")
    if wrong in means:
        return "opposite at a resolution"
    if any(m!=wanted for m in means):
        return "unresolved"
    return "stable across pairs" if all(m==wanted for m in pair) else "mean only"


def grouped(groups,published):
    assert groups.keys()==published.keys()
    totals={}
    for key,items in groups.items():
        a,b,_,_,scheme,stage,_=key
        blocks=(4 if a=="all" else 1)*(3 if b=="all" else 1)
        assert len(items)==blocks*({"shift":1,"pair":2,"mean":BUDGET[scheme]}[stage])
    native={k:tuple(A.sign(q) for q in row) for k,row in published.items()}
    checked={"native":native}
    detailed=[]
    for route in A.SCENARIOS:
        exact=checked[route]={}
        n=0
        disagreements=collections.Counter()
        maximum=0.
        for k,items in sorted(groups.items()):
            signs=[]
            result=dict(zip(SLOTS,k))
            result.update(method=route,n=len(items))
            for j,col in enumerate(COLUMNS):
                s,v,escape=A.exact_mean([r[route][j] for r in items])
                x=published[k][j]
                result[col+"_signed"]=x
                result[col+"_check"]=v
                result[col+"_native_sign"]=native[k][j]
                result[col+"_exact_sign"]=s
                result[col+"_fallback"]=int(escape)
                maximum=max(maximum,abs(v-x))
                if s!=native[k][j]:
                    disagreements[col]+=1
                signs.append(s)
            exact[k]=tuple(signs)
            result["native_status"]=signed(native[k])
            result["exact_status"]=signed(exact[k])
            result["within_1e_minus_12"]=int(abs(published[k][0])<=1e-12)
            result["any_direction_changed"]=int(exact[k]!=native[k])
            n+=result["within_1e_minus_12"]
            detailed.append(result)
        totals[route]=dict(maximum_difference=maximum,sign_disagreements=dict(disagreements),
            changed_status=sum(signed(native[k])!=signed(exact[k]) for k in exact),near_zero_count=n)
    return detailed,totals,checked


def fixtures():
    control=A.controls()
    fake=collections.defaultdict(list)
    reference={}
    levels=(1.,32.)
    for (a,b),threshold,scheme in itertools.product(BLOCKS,levels,BUDGET):
        for j in range(BUDGET[scheme]):
            amount=A.Q(-1,10) if j%2==0 else A.Q(1,10)
            if threshold==32.: amount=A.Q(1,10)
            item={method:(amount,amount,amount) for method in A.SCENARIOS}
            attach(fake,a,b,"capped",threshold,scheme,j,item)
    for k,x in fake.items():
        if k[3]==1. and k[5]!="shift":
            value=control["binary_signed_change"]
        else:
            value=float(x[0]["rounded"][0])
        reference[k]=(value,)*3
    _,s,states=grouped(fake,reference)
    assert decision(states["native"],1.)=="stable across pairs"
    assert decision(states["rounded"],1.)=="unresolved"
    assert all(decision(z,32.)=="stable across pairs" for z in states.values())
    assert all(r["changed_status"]>0 for r in s.values())
    return dict(arithmetic=control,changed_one_cm_status=s["rounded"]["changed_status"])



def forecast(ordinal, level, least_distance):
    """The original nearest-point check excludes all three perturbation bands."""
    max_delta = max(abs(t-.5) for route in A.SCENARIOS for t in A.CUTS[level, route, False])
    p.check(least_distance > max_delta and least_distance > A.EPS)
    native = ordinal > level
    return {route:(native, native, native) for route in A.SCENARIOS}


def count_exclusions(k, truth, masks):
    result = dict(zip("shape layout treatment level_cm scheme shift".split(), k))
    # All truth values are archived. Only the minimum CDF distance per contour
    # is needed since no prediction can change at either perturbation endpoint.
    real, near, flip, any_support = truth
    p.check(not any_support.any() and not near.any() and not any(x.any() for x in flip.values()))
    for kind, values in (("truth", real), ("cdf", masks)):
        result[kind+"_ledger"] = result[kind+"_ledger_only"] = result[kind+"_xor_only"] = 0
        for method in A.SCENARIOS:
            nominal, lower, upper = values[method]
            xor = int((lower != upper).sum())
            changed = int((nominal != values["rounded"][0]).sum())
            p.check(xor == changed == 0)
            result[kind+"_"+method+"_xor"] = xor
            result[kind+"_"+method+"_nominal_changed"] = changed
            result[kind+"_"+method+"_uncertainty_changed"] = xor
    return result


def verify(root, meta, arrays):
    guard = fixtures()
    native, roster, ledger = reference(root)
    p.check(not ledger)
    counts = []
    groups = collections.defaultdict(list)
    grids = [(j, g["geometry"]+str(g["size"]), g["shift"], sl,
              A.Weights(arrays["nodes.f64"][sl, 4])) for j,g,sl in p.grids(meta)]
    for i, (shape, layout) in enumerate(BLOCKS):
        for j, scheme, shift, sl, price in grids:
            for idx, level in enumerate(A.LEVELS):
                truth = A.predicates(arrays["truth.f64"][i, sl], idx, True)
                scores = {}
                for ai, arm in enumerate(ARM):
                    key = shape, layout, arm, level, scheme, shift
                    margin = abs(arrays["controls.f64"][i, ai, j, idx, 1]-.5)
                    pred = forecast(arrays["bands.u8"][i, ai, sl], idx, margin)
                    counts.append(count_exclusions(key, truth, pred))
                    p.check(roster.pop(key) == (0, 0))
                    scores[arm] = A.overlaps(price, truth[0], pred)
                for other in ARM[1:]:
                    entry = {s:A.difference(scores["censored"][s], scores[other][s]) for s in A.SCENARIOS}
                    attach(groups, shape, layout, other, level, scheme, shift, entry)
    p.check(not roster)
    comparisons, summary, states = grouped(groups, native)
    published = {float(r["level_cm"]):r["primary"] for r in rows(root,"persistence.csv")
                 if r["comparator"] == "capped" and r["primary"] != "secondary"}
    verdict = {m:{lev:decision(s, lev) for lev in (1., 32.)} for m,s in states.items()}
    p.check(published == verdict["native"])
    aggregate = {k:sum(r[k] for r in counts) for k in counts[0] if k.startswith(("truth_", "cdf_"))}
    data = dict(summary=summary, labels=verdict, boundary_counts=aggregate,
                comparisons=len(groups), unit_contours=len(counts), special_locations=0,
                implementation=HISTORICAL, signed_inventory=p.INVENTORY, signed_scores=p.SCORES,
                manufactured=guard)
    out = root/"guard"
    out.mkdir(mode=0o700)
    write_rows(out, "comparisons.csv.gz", comparisons)
    write_rows(out, "ledger.csv.gz", counts)
    write_rows(out, "locations.csv", [], when_empty=["shape","layout","treatment","level_cm","scheme",
            "shift","index","weight","logtruth","cdf","truth_ledger","cdf_ledger"]+
            [w+"_"+r+"_nominal_definite_possible" for w in ("truth","cdf") for r in A.SCENARIOS])
    (out/"summary.json").write_bytes(p.encode(data))
    files = "".join(p.file_hash(f)+"  "+f.name+"\n" for f in sorted(out.iterdir()))
    (out/"SHA256SUMS").write_text(files)
