"""Read the registered spatial sensitivity without importing the fitting code."""

import csv
from hashlib import sha256
import json
from math import fsum, isclose, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import erfc

ROOT = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"kostenki"
OUT = ROOT/"spacing"
SIZES = (0, 10, 100, 1000)
THRESHOLDS = (1.35, 1.4, 1.45)


def rows(stem, folder=OUT):
    with (folder/(stem+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def arrays():
    with np.load(ROOT/"sections.npz", allow_pickle=False) as f, np.load(OUT/"positions.npz", allow_pickle=False) as g:
        return dict(f), dict(g)


def equal(x, y, tol=1.e-12):
    assert isclose(float(x), float(y), abs_tol=tol, rel_tol=0.)


def test_fixed_reference_and_preserved_completions():
    record = json.loads((OUT/"fit.json").read_text())
    original = json.loads((ROOT/"fit.json").read_text())
    receipt = json.loads((OUT/"receipt.json").read_text())
    assert receipt["protocol"]["nominal"] == sha256((ROOT/"receipt.json").read_bytes()).hexdigest()
    assert receipt["protocol"]["plan"] == sha256((OUT/"PLAN.md").read_bytes()).hexdigest()
    assert record["spacing"] == receipt["protocol"]
    for name, sha in receipt["files"].items():
        assert sha256((OUT/name).read_bytes()).hexdigest() == sha
    for name, count in receipt["counts"].items():
        assert count == len(rows(name))
    assert record["status"] == "complete" and not record["warnings"] and not receipt["warnings"]
    for key in ("commit", "posterior", "array_identity", "checks", "section_index", "held"):
        assert record[key] == original[key]
    assert max(record["disk_agreement"].values()) <= 1.e-9
    assert record["geometry_checks"]["symmetry"] <= 1.e-8
    assert receipt["max_nominal_discrepancy"] <= 1.e-9


def constants(s, a, r, size):
    # The fixed 4fcad031 roster groups 1 + 16 + 16 + 16 shapes per reach.
    damping, code = np.divmod(a["shape"], 294)
    reach_idx, direction = np.divmod(code, 49)
    reach = np.array([30., 100., 300., 1000., 3000., 10000.])[reach_idx]
    e = np.select([direction == 0, direction <= 16, direction <= 32], [0., .6, .9], default=.98)
    d, t = 1.1, size/1000.
    diameter = 2.*6371.007180918
    rim = sqrt(1.-((r+d)/diameter)**2)
    chord = d/rim
    along = d*(1.+1./rim-rim)
    depth = np.hypot(a["scale"], r-d)
    all_terms = 3.*d/depth+(d+e*along)/(reach*(1.-e))
    common = a["scale"]*(d+1.5*(along+d))/depth**2
    second = np.select([damping == 1, damping == 2],
                       [a["scale"]*(3.*d+along)/depth**2,
                        2.*d*a["scale"]/depth**2+(along+d)/depth], default=0.)
    drift = t*(all_terms+3.*e/(1.-e)*(common+second))
    step = 2.*t*d*sqrt(7.*(4.25+sqrt(2.)))/(r-d)
    f = a["noise"]**2*a["fraction"]
    x = sqrt(3.)*t*chord/a["length"]
    error = f*(1.-(1.+x)*np.exp(-x))
    j = SIZES.index(size)
    D = drift+step*a["beta_norm"]+f*a["distance_alpha"][:, j]
    d2 = step**2+2.*error
    v = step*a["basis_residual"]+f*a["distance_lambda"][:, j]
    sd = np.sqrt(s["bed_variance"]-s["independent"])
    L = np.minimum(np.sqrt(d2), (v+error)/sd)
    H = np.minimum(np.sqrt(d2), v/sd)
    return D, d2, L, H


def test_all_location_increments_and_directional_regression():
    s, a = arrays()
    radius = json.loads((OUT/"fit.json").read_text())["geometry_checks"]["radius"]
    assert len(s["weights"]) == 8192
    np.testing.assert_array_equal(s["shape"], a["shape"])
    np.testing.assert_allclose(s["direct_mean"], a["direct_mean"][:, 0], rtol=0., atol=1.e-8)
    w = s["weights"]/fsum(s["weights"])
    v = a["diagonal"][:, 0]
    sd = np.sqrt(v)
    disks = rows("disks")
    sites = rows("sites")
    assert [int(r["radius_m"]) for r in disks] == list(SIZES)
    assert len(sites) == 25
    assert [(int(r["radius_m"]), int(r["azimuth_deg"])) for r in sites[1:]] == [
        (size, az) for size in SIZES[1:] for az in range(0, 360, 45)]
    for disk in disks:
        size = int(disk["radius_m"])
        D, d2, L, H = limits = constants(s, a, radius, size)
        equal(np.min(sd-np.sqrt(d2)), disk["minimum_sd_margin"], 1.e-9)
        assert float(disk["minimum_sd_margin"]) > 0.
        for key, x in zip(("D", "d2", "L", "H"), limits, strict=True):
            equal(x.max(), disk[key+"_maximum"], 1.e-9)
            equal(w@x, disk[key+"_weighted"], 1.e-9)
        for j, row in enumerate(sites):
            if int(row["radius_m"]) != size:
                continue
            assert j == int(row["site"])
            equal(row["checked_m"], size, 1.e-5)
            assert float(row["projection_error_km"]) <= 1.e-8
            assert float(row["chart_km"]) <= 1.1*size/1000.
            slope = a["center"][:, j]/sd-sd
            extra = a["diagonal"][:, j]-a["center"][:, j]**2/v
            assert min(np.min(x) for x in (extra, d2-extra-slope**2, L+slope, H-slope,
                                           D-np.abs(a["direct_mean"][:, j]-s["mean"]))) >= -1.e-8
            assert max(float(row[k]) for k in ("max_mean_error", "max_variance_error")) <= 1.e-8


def test_probe_survivals_and_control_indices():
    s, a = arrays()
    w = s["weights"]/fsum(s["weights"])
    variance = a["diagonal"]+s["independent"][:, None]
    sampled = rows("probes")
    assert [(float(row["thickness_cm"]), int(row["site"])) for row in sampled] == [
        (t, j) for t in THRESHOLDS for j in range(25)]
    for t in THRESHOLDS:
        values = .5*erfc((log(t)-a["direct_mean"])/np.sqrt(2.*variance))
        for row in sampled:
            if float(row["thickness_cm"]) == t:
                val = fsum(w*values[:, int(row["site"])])
                equal(val, row["single"])
                assert float(row["minimum_survival"]) <= val <= float(row["maximum_survival"])
    keys = list(zip(a["noise"], a["fraction"], a["length"], strict=True))
    chosen = [max((i for i, key in enumerate(keys) if key == k), key=lambda i: (w[i], -i)) for k in set(keys)]
    want = {(int(size), float(t), i, side) for size in SIZES for t in THRESHOLDS
            for i in chosen for side in ("minus", "plus")}
    seen = set()
    for row in rows("controls"):
        item = int(row["radius_m"]), float(row["thickness_cm"]), int(row["packet_index"]), row["sign"]
        assert item not in seen
        seen.add(item)
        assert float(row["left"])-1.e-9 <= float(row["normal_integral"]) <= float(row["right"])+1.e-9
        assert float(row["quad_error"]) < 1.e-9
    assert want == seen


def test_grid_limits_and_registered_decisions():
    base = {(float(r["thickness_cm"]), int(r["cells"])): r for r in rows("grids", ROOT)}
    results = rows("survival")
    assert [(float(r["thickness_cm"]), int(r["radius_m"])) for r in results] == [
        (t, size) for t in THRESHOLDS for size in SIZES]
    grids = rows("grids")
    resolved = {t: [] for t in THRESHOLDS}
    for result in results:
        t, size = float(result["thickness_cm"]), int(result["radius_m"])
        series = [r for r in grids if float(r["thickness_cm"]) == t and int(r["radius_m"]) == size]
        middle = series[1]
        refine = any(float(middle[k+"_left"])-1.e-9 <= c <= float(middle[k+"_right"])+1.e-9
                     for k in ("minus", "plus") for c in (.025, .975))
        assert [int(r["cells"]) for r in series] == [2048, 8192]+([32768] if refine else [])
        for row in series:
            n = int(row["cells"])
            for k in ("minus", "plus"):
                gap = float(row[k+"_right"])-float(row[k+"_left"])
                equal(gap, row["expected_"+k+"_width"])
                assert 0. <= gap <= 1./n+1.e-12
                if size == 0:
                    for side in ("left", "right"):
                        equal(row[k+"_"+side], base[(t, n)][k+"_"+side], 1.e-9)
        assert all(result[k] == val for k, val in series[-1].items())
        lo = max(0., float(result["minus_left"])-1.e-9)
        hi = min(1., float(result["plus_right"])+1.e-9)
        equal(lo, result["minimum_survival"])
        equal(hi, result["maximum_survival"])
        state = "high" if hi < .025 else "low" if lo > .975 else (
            "covered" if lo > .025 and hi < .975 else "unresolved")
        assert result["status"] == state
        if state != "unresolved":
            resolved[t].append((size, state))
    decisions = rows("decisions")
    assert [float(r["thickness_cm"]) for r in decisions] == list(THRESHOLDS)
    for entry in decisions:
        series = resolved[float(entry["thickness_cm"])]
        assert len(series) == int(entry["count"])
        largest = (int(entry["largest_resolved_m"]), entry["direction"])
        assert max(series) == largest and len(set(item[1] for item in series)) == 1
