"""Summarize predeclared shift pairs without pooling intersection and union areas."""
from itertools import product
import math
from statistics import stdev

from overlap import LEVELS, average, claims, close, direction, direction_counts, ordinary

IOU=("iou","lower","upper","truth_km2","predicted_km2","intersection_km2","union_km2",
     "false_positive_km2","false_negative_km2")
CHANGE=("change","floor","ceiling","fp_term","fn_term")
SCHEMES=("sobol2048","lattice2048","lattice8192")
OTHER=("capped","inspected")


def grid_name(item):
    return item["geometry"]+str(item["size"])


def estimate(group,fields):
    result=average(group,fields)
    if fields==CHANGE:
        assert result["floor"]<=result["change"]<=result["ceiling"]
        close(result["change"],result["fp_term"]+result["fn_term"])
    else:
        assert result["lower"]<=result["iou"]<=result["upper"]
    return result


def pairs_and_means(rows,fields):
    part="comparator" if fields==CHANGE else "treatment"
    measures={}
    for row in rows:
        identity=(row["shape"],row["layout"],row[part],row["level_cm"],row["scheme"])
        group=measures.setdefault(identity,{})
        assert row["shift"] not in group
        group[row["shift"]]=row
    pair_rows=[]
    means=[]
    for (shape,layout,name,level,scheme),group in measures.items():
        identity={"shape":shape,"layout":layout,part:name,"level_cm":level,"scheme":scheme}
        n=2 if scheme=="sobol2048" else 8
        assert sorted(group)==list(range(n))
        averages=[]
        for selected in range(0,n,2):
            first=group[selected]
            second=group[selected+1]
            assert first["pair"]==second["pair"]==selected//2
            pair=estimate([first,second],fields)
            averages.append(pair)
            pair_rows.append(dict(identity,pair=selected//2,seed_a=first["grid_seed"],
                                  seed_b=second["grid_seed"],**pair))
        together=estimate(averages,fields)
        direct=estimate(list(group.values()),fields)
        for k in fields:
            close(together[k],direct[k])
        target=fields[0]
        x=[item[target] for item in group.values()]
        y=[item[target] for item in averages]
        result=dict(identity,**together,shifts=n,minimum_shift=min(x),maximum_shift=max(x),
                    shift_sd=stdev(x),minimum_pair=min(y),maximum_pair=max(y),
                    pair_sd=stdev(y) if len(y)>1 else "")
        if fields==CHANGE:
            for unit,items in (("shift",list(group.values())),("pair",averages)):
                result.update({unit+"_"+k:v for k,v in direction_counts(items).items()})
        means.append(result)
    return pair_rows,means


def cohorts(rows,fields,stage):
    part="comparator" if fields==CHANGE else "treatment"
    by={}
    for r in rows:
        for f,z in (("all","all"),(r["shape"],"all"),("all",r["layout"])):
            group=(f,z,r[part],r["level_cm"],r["scheme"],
                   r["pair"] if stage!="mean" else "",
                   r["shift"] if stage=="shift" else "")
            by.setdefault(group,[]).append(r)
    out=[]
    for (shape,layout,name,level,scheme,pair,shift),members in by.items():
        assert len(members)==(12 if shape==layout=="all" else (3 if layout=="all" else 4))
        data={"shape":shape,"layout":layout,part:name,"level_cm":level,"scheme":scheme,
              "stage":stage,"pair":pair,"shift":shift,"blocks":len(members)}
        data.update(estimate(members,fields))
        if fields==CHANGE:
            data.update(direction_counts(members))
        out.append(data)
    return out


def gather(raw,fields):
    pairs,means=pairs_and_means(raw,fields)
    macro=[]
    for stage,selected in [("shift",raw),("pair",pairs),("mean",means)]:
        macro.extend(cohorts(selected,fields,stage))
    return pairs,means,macro


def primary(macro):
    overall=[r for r in macro if r["shape"]==r["layout"]=="all"]
    result=[]
    for second,level in product(OTHER,LEVELS):
        active=[r for r in overall if r["comparator"]==second and r["level_cm"]==level]
        singles=[r for r in active if r["stage"]=="shift" and r["scheme"]!="sobol2048"]
        pair=[r for r in active if r["stage"]=="pair" and r["scheme"]!="sobol2048"]
        means=[r for r in active if r["stage"]=="mean"]
        assert (len(singles),len(pair),len(means))==(16,8,3)
        data=dict(comparator=second,level_cm=level)
        for scheme in SCHEMES:
            mean,=[r for r in means if r["scheme"]==scheme]
            pairs=[r for r in active if r["stage"]=="pair" and r["scheme"]==scheme]
            g=estimate(pairs,CHANGE)
            for key in CHANGE:
                close(mean[key],g[key])
            data.update({scheme+"_"+k:mean[k] for k in CHANGE})
            data[scheme+"_negative"]=mean["negative"]
            data[scheme+"_zero"]=mean["zero"]
            data[scheme+"_positive"]=mean["positive"]
            data[scheme+"_pair_min"]=min(r["change"] for r in pairs)
            data[scheme+"_pair_max"]=max(r["change"] for r in pairs)
        for tag,group in (("fresh_shift",singles),("fresh_pair",pair)):
            data.update({tag+"_"+k:v for k,v in direction_counts(group).items()})
        fresh=[m for m in means if m["scheme"]!="sobol2048"]
        data["primary"]=claims(pair,fresh,level) if (second=="capped" and level in (1.,32.)) else "secondary"
        result.append(data)
    return result


def stability(raw,pairs,means):
    def collect(data):
        groups={}
        for r in data:
            groups.setdefault((r["shape"],r["layout"],r["comparator"],r["level_cm"]),[]).append(r)
        return groups
    by_shift,by_pair,by_overall=map(collect,(raw,pairs,means))
    out=[]
    for key,wide in by_overall.items():
        shape,layout,second,level=key
        current={}
        for r in wide:
            assert r["scheme"] not in current
            current[r["scheme"]]=r
        assert set(current)==set(SCHEMES)
        original=current["sobol2048"]
        old_sign=direction(original["floor"],original["ceiling"])
        row=dict(shape=shape,layout=layout,comparator=second,level_cm=level)
        for scheme in SCHEMES:
            item=current[scheme]
            row[scheme+"_mean"]=item["change"]
            row[scheme+"_status"]=direction(item["floor"],item["ceiling"])
            row[scheme+"_shift_reversal"]=item["shift_both_signs"]
            row[scheme+"_pair_reversal"]=item["pair_both_signs"]
        for group,items in (("shift",by_shift[key]),("pair",by_pair[key]),("resolution",wide)):
            fresh=[r for r in items if r["scheme"]!="sobol2048"]
            stats=direction_counts(fresh)
            signs=[direction(r["floor"],r["ceiling"]) for r in fresh]
            mixed=any({sign,old_sign}=={"up","down"} for sign in signs)
            rev=any(ordinary(r["change"])*ordinary(original["change"])<0 for r in fresh)
            row.update({group+"_"+k:v for k,v in stats.items()})
            row[group+"_opposite_original"]=int(mixed)
            row[group+"_opposite_nominal"]=int(rev)
        out.append(row)
    assert len(out)==96
    return out


def manufacturing():
    trial=[]
    for s,z,c,l in product("abcd",[0,1,2],OTHER,LEVELS):
        for scheme in SCHEMES:
            for j in range(2 if scheme=="sobol2048" else 8):
                x = -.375 if (l==1. or not j%2) else .625
                trial.append(dict(shape=s,layout=z,comparator=c,level_cm=l,scheme=scheme,
                                  shift=j,pair=j//2,grid_seed=j,
                                  change=x,floor=x-.0001,ceiling=x+.0001,fp_term=x,fn_term=0.))
    pairs,means,agg=gather(trial,CHANGE)
    result=primary(agg)
    assert len(result)==8
    assert all(r["primary"]=="stable across pairs" for r in result if r["primary"]!="secondary")
    assessed=stability(trial,pairs,means)
    assert all(r["pair_both_signs"]==0 and r["shift_both_signs"]==int(r["level_cm"]!=1.)
               for r in assessed)
