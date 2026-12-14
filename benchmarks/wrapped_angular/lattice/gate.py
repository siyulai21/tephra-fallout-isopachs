"""Historical survey and forecast checks adapted to the public immutable ZIPs."""
import ast
from hashlib import sha256
from io import BytesIO
import json
import math as m
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fields import FIELDS, SEEDS, active, design, grid_error, radius, truth

PROTOCOL = "501c644047021443f1e52c56854b40aa3124fadd"
DRIVER = "62614916ccabadd8184496d58992d95cf6b95d42"
ENGINE = "8d94fc059fb97d7c1b5330801848731edc29dcab"
REFERENCE = "6add83f5e15eac4c4ad7f8fbd1d8825d10d63cbd"
PATH = "comparisons/wrapped-angular-covariance/calibration"
SNAP = "6628d08b1905cc145e80c49f30e629086eeda62dcb6c421ffe0d52bee46d1aef"
FROZEN = "a236615859840c4bba53db4d578ad71bf5eb57e8f7ed16b99ec5e71969008339"
ZIP = "96e4ab8800b41f0c1484341db45d9974b9d766dc14a7ea2f657f3f4971037b30"
DRIVER_HASH = "de0ce3dc3a8527fd95d408fc0c6d72e6cd689881c9697d8998c9617b32ea0744"
ENGINE_JSON = "f4893a1644177acace24e26167ea5a1df9243238d77fd7e9f57cf666bd8e8299"
ORDERED = "2b96698f95f4ce7e016fc21d2004cb52a7106e041b207fc621368d675dd945ab"
RECEIPT = "b75af9071e22d3550d0f67493c0336e08a625ce7014eb51eea56fcd574e1babe"
MODE = "local-direction"
CONTROL = "single-72437-capped"
LEVELS = [.025, .5, .975]
keys = ("xy", "log_value", "censored", "log_sd", "row_ids", "lower_censored",
        "interval_log_upper", "reported_minimum")


def sha(content):
    return sha256(content).hexdigest()



def configure(tree, calibration):
    global MODEL, STUDY
    MODEL, STUDY = tree, calibration


def get(revision, path, verify=None):
    if revision in (PROTOCOL, REFERENCE) or path == PATH+"/instrument/PLAN.md":
        assert path.startswith(PATH+"/")
        candidate = STUDY/path[len(PATH)+1:]
    else:
        assert revision in (DRIVER, ENGINE)
        candidate = MODEL / path
    result = candidate.read_bytes()
    if verify:
        assert sha(result) == verify, path
    return result


def frozen_inputs():
    plan = f"{PATH}/instrument/PLAN.md"
    original = get(PROTOCOL, plan, "17dd3e5361086da0085eb9f8d49e137aea428376ce367ed025f1f2b1c75ea3d0")
    assert original == get(DRIVER, plan)
    base = "benchmarks/wrapped_angular/"
    get(DRIVER, base+"calibration_instrument.py", DRIVER_HASH)
    receipt = json.loads(get(DRIVER, f"{PATH}/design.json",
                             "c1b2c328491fc881f697e2ed6ba858e9266189af86fcdde03042a9c9803dd970"))
    for name, checksum in receipt["protocol"].items():
        get(DRIVER, (PATH+"/" if name.endswith(".md") else base)+name, checksum)
    with np.load(BytesIO(get(DRIVER, f"{PATH}/synthetic/inputs.npz", FROZEN)), allow_pickle=False) as archive:
        frozen = dict(archive)
    probes = frozen.pop("probes")
    weights = frozen.pop("weights")
    assert set(frozen) == set(keys)
    assert sha(probes.astype("<f8").tobytes()) == receipt["probes_sha256"]
    assert sha(weights.astype("<f8").tobytes()) == receipt["weights_sha256"]
    errors = grid_error(probes, weights)
    surveys = {}
    start = 0
    max_log_difference = 0.
    bins = set()
    for seed in SEEDS:
        for shape in FIELDS:
            for arm, regenerated in design(seed, shape):
                key = f"{shape}-{seed}-{arm}"
                stop = start + len(regenerated["xy"])
                data = {k: v[start:stop] for k, v in frozen.items()}
                assert fingerprint(data) == receipt["surveys"][key], key
                for k, value in regenerated.items():
                    if k == "log_value":
                        diff = np.max(abs(data[k]-value))
                        assert diff < 1e-9
                        for j in np.flatnonzero(abs(data[k]-value)>1.e-12):
                            bins.add((shape,seed,int(data["row_ids"][j])))
                        max_log_difference = max(max_log_difference, float(diff))
                    else:
                        assert np.array_equal(data[k], value, equal_nan=True), (key,k)
                surveys[key] = data
                start = stop
    assert all(len(x) == start == 6626 for x in frozen.values())
    assert len(surveys) == 84 and set(surveys) == set(receipt["surveys"])
    # Inspect the observed ten-decimal rounding tie without changing the frozen data.
    assert bins <= {("fork",191411,35)}
    row = surveys["fork-191411-inspected"]
    xy = row["xy"][row["row_ids"]==35]
    rng = np.random.Generator(np.random.PCG64(191411))
    bearing = rng.uniform(-m.pi,m.pi)
    rng.uniform(-.18,.18,8)
    rng.uniform(-.5,.5,96)
    actual = truth("fork",xy,bearing)[0]+rng.normal(0,.4,96)[34]
    assert abs(actual-4.54266225355)<=10*m.ulp(actual)
    experiment = {"control": surveys[CONTROL]}
    for shape in FIELDS:
        for seed in SEEDS:
            name = f"{shape}-{seed}-capped"
            point = surveys[name]
            full = surveys[f"{shape}-{seed}-inspected"]
            low = full["censored"]
            high = full["log_value"] >= np.log(100.)
            assert np.any(high) and np.any(low) and not np.any(high & low)
            for k in set(keys)-{"reported_minimum","log_value"}:
                assert np.array_equal(full[k], point[k], equal_nan=True)
            assert np.array_equal(point["reported_minimum"], high)
            assert np.array_equal(point["log_value"], np.minimum(full["log_value"], np.log(100.)))
            result = dict(point, lower_censored=high, censored=high|low, reported_minimum=high & False)
            assert active(point["xy"]) and np.all(result["log_value"][low] == np.log(.2))
            experiment[name] = result
    assert len({fingerprint(d) for d in experiment.values()}) == 13
    return surveys, experiment, probes, weights, dict(grid_errors=errors, max_log_difference=max_log_difference,
                                                     rounding_ties=sorted(bins), row35_raw=float(actual))


def fingerprint(data):
    h = sha256()
    for key in keys:
        h.update(key.encode())
        h.update(str(data[key].shape).encode())
        h.update(data[key].astype("<f8").tobytes(order="C"))
    return h.hexdigest()


def inventory():
    """Reconstruct both native receipt orders from the 27-member release."""
    blob = (STUDY/"instrument/instrument.zip").read_bytes()
    assert sha(blob) == "ce674c0e104dc388ed6b6b2b7ee27edcc07153c1a42818f60991474b67b22982"
    with ZipFile(BytesIO(blob)) as packet:
        assert len(set(packet.namelist())) == len(packet.namelist()) == 27
        files = {k:packet.read(k) for k in packet.namelist()}
    first = ["engine.json", "control.json", "control.npz"]
    nominal = first + [k for ext in (".json", ".npz") for k in sorted(files)
                       if k not in first and k.endswith(ext)]
    assert len(nominal) == 27
    for keys, expected in ((nominal, RECEIPT), (sorted(files), ORDERED)):
        assert sha("".join(f"{sha(files[k])}  {k}\n" for k in keys).encode()) == expected
    return files


def source(raw):
    assert sha(raw) == ENGINE_JSON
    meta = json.loads(raw)
    assert meta["transport"] == MODE
    assert meta["python"] == "3.12.14"
    assert meta["packages"] == {"numpy":"2.4.6", "scipy":"1.18.1", "pyproj":"3.8.0"}
    paths = [f.relative_to(MODEL).as_posix() for f in (MODEL/"src").rglob("*.py")]
    objects = {name:get(ENGINE,name) for name in sorted(paths) if name.endswith(".py")}
    assert len(objects) == 51
    assert sha("".join(f"{sha(value)}  {name}\n" for name,value in objects.items()).encode()) == SNAP
    assert len(meta["model_sha256"]) == 12
    for name, digest in meta["model_sha256"].items():
        assert sha(objects["src/empirical_isopach/"+name]) == digest
    report = objects["src/empirical_isopach/models/wrapped_angular/report.py"].decode()
    fn, = [f for f in ast.parse(report).body if isinstance(f,ast.FunctionDef) and f.name=="numerical_checks"]
    assert sha((ast.get_source_segment(report,fn)+"\n").encode()) == meta["numerical_checks_sha256"]
    return meta


def quantiles(values, levels=LEVELS):
    """Linear order-statistic interpolation without numpy.quantile."""
    x = np.sort(np.ravel(values))
    out = []
    for p in levels:
        t = p*(len(x)-1)
        i = m.floor(t)
        a, b = x[i], x[m.ceil(t)]
        out.append(float(a+(t-i)*(b-a)))
    return np.array(out)


def near(a, b, context):
    np.testing.assert_allclose(a,b,rtol=1.e-11,atol=1.e-13,err_msg=context)


def check_draws(record, draws, name):
    assert draws.ndim==2 and draws.shape[0]==2
    assert np.all(np.isfinite(draws)) and np.min(draws)>0
    volume = record["joint_volume"]
    assert volume["probabilities"] == LEVELS
    steps = volume["refinement"]
    assert 2 <= len(steps) <= 5
    good = False
    previous = None
    for i, item in enumerate(steps):
        assert not good
        n = 4**(4+i)
        assert item["regional_draws_per_population"] == n
        q = np.array(item["quantiles_km3"])
        a, b = np.array(item["population_quantiles_km3"])
        for row in [q,a,b]:
            assert row.shape==(3,) and 0<row[0]<=row[1]<=row[2]<np.inf
        split = abs(a-b)/q
        near(split, item["split_relative_difference"], name)
        err = item["maximum_field_quadrature_relative_difference"]
        assert 0<=err<np.inf and item["maximum_source_refinement_km3"]==0
        if i==0:
            assert item["sample_refinement"] is None
        else:
            change = np.abs(q/previous-1)
            near(change,item["sample_refinement"], name)
            good = bool(err<.01 and np.all(split<[.15,.08,.15]) and np.all(change<[.12,.06,.12]))
        previous = q
    assert (good or len(steps)==5) and volume["passed"] is good
    assert draws.shape==(2,n)
    near(q, volume["quantiles_km3"],name)
    near(q, quantiles(draws), name)
    near(a, quantiles(draws[0]), name)
    near(b, quantiles(draws[1]), name)
    tail = record["tail"]
    assert tail["draws"] == 2*n
    near(tail["q99_km3"], quantiles(draws,[.99])[0], name)
    assert tail["max_km3"] == np.max(draws)
    assert tail["above_10000_km3"] == np.count_nonzero(draws>10000.)
    assert tail["above_1000_medians"] == np.count_nonzero(draws>1000*q[1])
    return good


def check_case(name, archive, record_bytes, data, probes, new):
    record = json.loads(record_bytes)
    assert record["archive_sha256"] == sha(archive)
    sig = dict(transport=MODE, latitude=47., engine_sha256=ENGINE_JSON,
               probe_sha256=sha(probes.astype("<f8").tobytes()), survey_sha256=fingerprint(data))
    if new:
        sig.update(name=name,driver_sha256=DRIVER_HASH,inputs=FROZEN)
    assert record["identity"] == sig, name
    expected = MODE if active(data["xy"]) else "crosswind-polar"
    assert record["mode"] == expected
    count = len(data["row_ids"])
    assert record["sites"] == count
    assert record["upper"] == np.count_nonzero(data["censored"]&~data["lower_censored"])
    assert record["minima"] == np.count_nonzero(data["reported_minimum"])
    near(record["max_radius_km"],max(radius(data["xy"])),name)
    if new:
        assert record["lower"]==np.count_nonzero(data["lower_censored"])
        assert (name=="control")==(record["lower"]==0)
        check = record["completion"]
        assert count == 96 and check["count"]==8192
        assert -1e-11<=check["min_upper_margin"]<np.inf
        if name=="control":
            assert check["min_lower_margin"] is None
        else:
            assert -1e-11<=check["min_lower_margin"]<np.inf
        assert 0<record["retained"]<=225792
    fit = record["fit_checks"]
    mass = fit["screen_retained"]
    ess = fit["min_relative_ess"]
    diff = fit["log_evidence_scramble_range"]
    ep = fit["max_ep_residual"]
    assert 0<=mass<=1+1e-10 and 0<=ess<=1+1e-10
    assert 0<=diff<np.inf and 0<=ep<np.inf
    valid = mass>=.99998 and ep<3e-6 and ess>=.1 and diff<.1
    assert fit["passed"] is valid
    a,b,c = record["volumes_km3"]
    assert 0<a<=b<=c<np.inf and 0<=record["beyond_survey_km3"]<=b
    err = np.array(record["map_error"])
    assert err.shape==(3,) and np.min(err)>=0 and np.isfinite(err).all()
    passed_map = bool(np.max(err)<.01)
    assert record["map_passed"] is passed_map
    with np.load(BytesIO(archive), allow_pickle=False) as raw:
        assert sorted(raw.files)==["draws","log_cm"]
        log_cm, draws = raw["log_cm"], raw["draws"]
    assert log_cm.shape==(3,len(probes)) and np.all(np.isfinite(log_cm))
    assert np.all(np.diff(log_cm,axis=0)>=0)
    passed_vol = check_draws(record,draws,name)
    assert record["passed"] is (valid and passed_map and passed_vol)
    info = dict(name=name,role="supplement" if new else "reference",survey_sha256=sig["survey_sha256"],
                json_sha256=sha(record_bytes),npz_sha256=sha(archive))
    return (record,log_cm,draws), info


def check_control(base,new):
    r, x, v = base
    s, y, w = new
    for k in ("sites","minima","upper","passed","mode","map_passed"):
        assert r[k]==s[k]
    for k in ("fit_checks","joint_volume"):
        assert r[k]["passed"]==s[k]["passed"]
    assert r["identity"]["survey_sha256"]==s["identity"]["survey_sha256"]
    assert r["tail"]["draws"]==s["tail"]["draws"]
    err_map = np.max(np.abs(np.array(s["volumes_km3"])/r["volumes_km3"]-1))
    err_q = np.max(np.abs(np.array(s["joint_volume"]["quantiles_km3"])/r["joint_volume"]["quantiles_km3"]-1))
    err_log = np.max(abs(y-x))
    assert max(err_map, err_q, err_log) < 1e-6
    return dict(map_relative=float(err_map), quantiles_relative=float(err_q), probe_log_difference=float(err_log),
                identical_draws=bool(np.array_equal(v,w)), maximum_draw_relative=float(np.max(abs(w/v-1))))


def validate():
    files = inventory()
    metadata = source(files["engine.json"])
    surveys, experiment, probes, weights, checks = frozen_inputs()
    old, trial, hashes = {}, {}, []
    with ZipFile(BytesIO(get(REFERENCE,f"{PATH}/synthetic/local-direction.zip",ZIP))) as z:
        assert z.read("engine.json")==files["engine.json"]
        assert sorted(z.namelist()) == sorted(["engine.json"]+[k+ext for k in surveys for ext in [".json",".npz"]])
        for k, data in surveys.items():
            old[k], row = check_case(k,z.read(k+".npz"),z.read(k+".json"),data,probes,False)
            hashes.append(row)
    assert sorted(files) == sorted(["engine.json"]+[k+ext for k in experiment for ext in [".json",".npz"]])
    for k,data in experiment.items():
        trial[k], row = check_case(k,files[k+".npz"],files[k+".json"],data,probes,True)
        hashes.append(row)
    for shape in FIELDS:
        for seed in SEEDS:
            for arm in ("inspected","capped"):
                record = old[f"{shape}-{seed}-{arm}"][0]
                assert record["passed"] and record["mode"] == MODE
    checks["control"] = check_control(old[CONTROL],trial["control"])
    assert inventory()==files
    checks.update(original=len(old), supplementary=len(trial), reference_sha256=ZIP,
                  source_sha256=SNAP, engine_sha256=ENGINE_JSON, runtime=metadata["packages"],
                  plan=PROTOCOL, source=ENGINE, driver=DRIVER, reference=REFERENCE,
                  manifest_sha256=RECEIPT, inventory_sha256=ORDERED)
    return checks,hashes,old,trial,probes,weights
