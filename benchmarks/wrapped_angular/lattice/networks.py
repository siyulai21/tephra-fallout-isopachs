"""Grid definitions, directional partitions and input-only calibration checks."""
import math
from pathlib import Path
import json
import os
import tempfile

from environment import (BASE, META, design, inputs, instrument, rules, run, fields,
                         gate, np, digest, read_hash, encoded)

SHAPES = tuple(fields.FIELDS)
LAYOUTS = tuple(fields.SEEDS)
ARMS = ("censored","capped","inspected")
BLOCKS = tuple((f,z) for f in SHAPES for z in LAYOUTS)
JOBS = {f"{f}-{z}-{t}":(f,z,t) for f,z in BLOCKS for t in ARMS}
LEVELS = np.log([.5,1.,8.,32.])
D = design.EARTH.rho_max
A = design.EARTH.axis_scale
FILES = BASE / "inputs"
TOL = 1e-9


def cases():
    records, xy, w = inputs.read(run.STUDY/"synthetic/inputs.npz")
    lookup = {name:obs for name,_,_,_,obs in records}
    out={}
    for name,(shape,seed,arm) in JOBS.items():
        if arm=="censored":
            key=f"{shape}-{seed}-"
            obj=instrument.ceiling(lookup[key+"inspected"],lookup[key+"capped"])
        else:
            obj=lookup[name]
        assert len(obj.xy)==96 and run.survey_hash(obj)==run.survey_hash(obj.canonical())
        out[name]=obj
    return out, xy, w


def shifts(number):
    assert number in (4,8)
    for i,s in enumerate(fields.GRIDS):
        yield dict(geometry="sobol",size=2048,seed=int(s),shift=i,pair=0)
    for n,s in [(2048,389017991),(8192,389018001)]:
        for i in range(number):
            yield dict(geometry="lattice",size=n,seed=s+i,shift=i,pair=i//2)


def locations(number=8):
    # Full arrays include all eight candidate shifts, even in the four-shift fallback.
    # Return absolute reference slices and the compact output column slices separately.
    refs = {}
    off = 0
    for item in shifts(8):
        refs[item["seed"]] = off
        off += item["size"]
    start=0
    for row in shifts(number):
        stop=start+row["size"]
        j=refs[row["seed"]]
        yield row,slice(j,j+row["size"]),slice(start,stop)
        start=stop


def partition(r,theta,bearing,last):
    assert 300 < last < D and np.max(r)<D
    rad=np.searchsorted([12.,30.,100.,300.,last],r,side="right")
    az=np.floor(((theta-bearing+np.pi/4)%(2*np.pi))/(np.pi/2)).astype(int)
    assert np.all((az>=0)&(az<4))
    codes=rad*4+az
    assert np.all((codes>=0)&(codes<24))
    return codes.astype("uint8")


def check_rule(n,seed,r,angle,weight,xy):
    # Independent computation of F, derivative and odd lattice recurrence.
    x,y = np.random.Generator(np.random.PCG64(seed)).random(2)
    factor = int(round((n*((5**.5-1)/2)-1)/2))*2+1
    j=np.arange(n)
    expected=(j+x)/n
    theta=2*math.pi*((((j*factor)%n)/n+y)%1.)
    norm=math.log((8+D)/8)
    rational=(D+128)/D
    cdf=(np.log((r+8)/8)/norm + rational*r/(r+128))/2
    pdf=.5/(norm*(8+r))+.5*128*rational/(128+r)**2
    assert math.gcd(factor,n)==1 and 1<=factor<n
    assert np.all((r>0)&(r<D)) and np.all(np.diff(r)>0) and np.all(weight>0)
    assert np.max(abs(cdf-expected))<2e-14
    assert np.max(abs(np.exp(1j*angle)-np.exp(1j*theta)))<2e-11
    assert np.max(abs(weight*pdf*n/(2*math.pi*r)-1.))<1.e-13
    assert np.max(abs(fields.radius(xy)-r))<1.e-9
    east,north=fields.metric(xy).T
    assert np.max(abs((north+1j*east)/r-np.exp(1j*angle)))<1.e-12
    area=math.fsum(weight)/(math.pi*D*D)-1
    assert abs(area)<=.01
    return dict(earth_relative=area,generator=factor,max_cdf_residual=float(max(abs(cdf-expected))))


def build():
    # No posteriors or fitted outcomes in this stage.
    old,experimental,xy_orig,w_orig,checks = gate.frozen_inputs()
    obs,p0,w0=cases()
    assert np.array_equal(p0,xy_orig) and np.array_equal(w0,w_orig)
    assert len(old)==84 and len(experimental)==13
    jobs={}
    for k,(shape,seed,arm) in JOBS.items():
        independent=experimental[f"{shape}-{seed}-capped"] if arm=="censored" else old[k]
        key=run.survey_hash(obs[k])
        assert key==gate.fingerprint(independent)
        jobs[k]=dict(survey_sha256=key,lower=int(obs[k].lower_censored.sum()),
                     upper=int((obs[k].censored & ~obs[k].lower_censored).sum()),
                     minima=int(obs[k].reported_minimum.sum()))
    assert len(set(v["survey_sha256"] for v in jobs.values()))==36
    arrays = []
    info = []
    for item,source,target in locations():
        seed,n=item["seed"],item["size"]
        if item["geometry"]=="sobol":
            xy=p0[source]
            r=fields.radius(xy)
            angle=np.arctan2(*fields.metric(xy).T)%(2*np.pi)
            w=w0.ravel()[source]
            detail=dict(earth_relative=math.fsum(w)/(math.pi*D*D)-1)
        else:
            r,angle,w=rules.grid(n,"lattice-mixture",seed)
            xy=design.polar(r,angle)
            detail=check_rule(n,seed,r,angle,w,xy)
        assert xy.shape==(n,2) and np.all(np.isfinite(xy))
        arrays.append(np.column_stack([xy,r,angle,w]))
        info.append(dict(item,**detail))
    nodes=np.vstack(arrays)
    total=2*2048+8*(2048+8192)
    assert nodes.shape==(total,5) and len(info)==18 and np.isfinite(nodes).all()
    xy=nodes[:,:2].copy()
    r,angle,w=nodes[:,2:].T
    actual=np.empty((12,total))
    cells=np.empty((12,total),dtype="uint8")
    truth_meta={}
    for i,(shape,layout) in enumerate(BLOCKS):
        b=design.layout(layout)[0]
        arm=obs[f"{shape}-{layout}-inspected"]
        last=float(design.EARTH.rho(arm.xy).max())
        actual[i]=design.true_log_cm(shape,xy,b)
        check=fields.truth(shape,xy,fields.bear(layout))
        assert np.max(abs(check-actual[i]))<=TOL
        for level in LEVELS:
            different=(check>=level)!=(actual[i]>=level)
            assert np.all(np.abs(actual[i,different]-level)<=TOL)
        cells[i]=partition(r,angle,b,last)
        errors=[]
        for item,source,target in locations():
            value=math.fsum(w[source]*np.exp(actual[i,source]))*1e-5
            errors.append(value/design.true_km3(shape)-1)
        truth_meta[f"{shape}-{layout}"]=dict(orientation=b,last=last,
                    independent_max_log=float(np.max(abs(check-actual[i]))),
                    nearest_log_level=float(min(np.min(abs(actual[i]-z)) for z in LEVELS)),
                    relative_volume_error=errors)
    return dict(nodes=nodes,truth=actual,cell=cells),dict(metadata=META,jobs=jobs,
         old_probe_sha256=digest(p0.astype("<f8").tobytes()),original_reader=checks,
         grids=info,truth=truth_meta,blocks=[f"{f}-{z}" for f,z in BLOCKS],
         plan_code_sha256=read_hash(BASE/"networks.py"))


def prepare():
    arrays,meta=build()
    target=FILES/"fixed.npz"
    record=FILES/"fixed.json"
    if FILES.exists():
        ref,details=load()
        assert set(ref)==set(arrays)
        for k in ref:
            assert np.array_equal(ref[k],arrays[k]), k
        assert encoded(details)==encoded(dict(meta,archive_sha256=read_hash(target)))
    else:
        stage=Path(tempfile.mkdtemp(prefix=".grids-",dir=BASE))
        np.savez_compressed(stage/"fixed.npz",**arrays)
        (stage/"fixed.json").write_bytes(encoded(dict(meta,archive_sha256=read_hash(stage/"fixed.npz"))))
        os.rename(stage,FILES)
    return read_hash(record)


def load():
    record=FILES/"fixed.json"
    ref=json.loads(record.read_bytes())
    target=FILES/"fixed.npz"
    assert read_hash(target)==ref["archive_sha256"] and ref["metadata"]==META
    assert ref["plan_code_sha256"]==read_hash(BASE/"networks.py")
    assert ref["blocks"]==[f"{f}-{z}" for f,z in BLOCKS]
    with np.load(target,allow_pickle=False) as raw:
        array=dict(raw)
    assert set(array)=={"nodes","truth","cell"}
    assert array["nodes"].shape==(86016,5)
    assert array["truth"].shape==array["cell"].shape==(12,86016)
    return array,ref
