"""Independent scalar reconstruction of the K14 regional derivative checks."""

import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import erfc, fsum, hypot, isclose, log, sqrt
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"kostenki"
OUT = ROOT/"derivative"
PREVIOUS = ROOT/"spacing"
BANDS = (3, 12, 48, 192, 768, 3072, 12288)


def rows(name, root=OUT):
    with (root/(name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def value(row, key):
    return float(row[key])


def equal(x, y, tol=1.e-12):
    assert isclose(float(x), float(y), abs_tol=tol, rel_tol=0.)


def test_derivative_receipt():
    meta = json.loads((OUT/"receipt.json").read_text())
    assert meta["engine"]["commit"] == "4fcad0315a1d591d52abdaba7d6ad77aa357c3fe"
    assert meta["study"]["earlier"] == sha256((PREVIOUS/"receipt.json").read_bytes()).hexdigest()
    assert meta["study"]["plan"] == sha256((OUT/"PLAN.md").read_bytes()).hexdigest()
    assert not meta["warnings"]
    expected = dict(spectra=2, derivatives=384, survival=1, limits=5, controls=8, probes=8)
    assert meta["counts"] == expected
    for name, count in expected.items():
        path = OUT/(name+".csv")
        assert meta["files"][path.name] == sha256(path.read_bytes()).hexdigest()
        assert len(rows(name)) == count


@lru_cache(maxsize=2)
def spectrum(p):
    # Solve for q = exp(-heat_scale²/2) on a bounded interval independent of production.
    moment = {1: 108/85, 2: 1764/2689}[p]
    a, b = 0., 1.
    for _ in range(64):
        q = (a+b)/2
        scores = fsum(2*q**(m*m)*(m*m-moment) for m in range(1, 9))
        if scores < moment:
            a = q
        else:
            b = q
    return q


def two_norms(r, s, a, p):
    diameter = 12742.014361836
    h = r*sqrt(1-(r/diameter)**2)/hypot(r, s)
    zeta = 1-(r/hypot(r, s))**2-1/((diameter/r)**2-1)
    q = spectrum(p)
    ref = [1.] + [h**(2*m)/m**(2*p) for m in range(1, 4)]
    band = [1.] + [2*q**(m*m)*h**(2*m) for m in range(1, 9)]
    eta = fsum(m*w for m, w in enumerate(ref))/fsum(ref)
    mu = fsum(m*w for m, w in enumerate(band))/fsum(band)
    second = fsum(m*m*w for m, w in enumerate(band))/fsum(band)
    common = a*sqrt(fsum(ref)/3)/r
    g = [r*r/(r*r+l*l) for l in BANDS]
    along = fsum(x*x*((2-2*x+zeta*eta)**2+zeta**2*(second-mu**2)) for x in g)
    across = second*fsum(x*x for x in g)
    return common*sqrt(along), common*sqrt(across)


def test_independent_norms():
    r = json.loads((PREVIOUS/"fit.json").read_text())["geometry_checks"]["radius"]
    expected = product((3, 12, 48, 192), (1, 2), (1, 2), (r-1.1, r, r+1.1), range(0, 360, 45))
    coeff = sqrt(1.04*fsum((1+(l/(r+1.1))**2)**-2 for l in BANDS))/(r-1.1)
    for row, (s, a, p, rad, angle) in zip(rows("derivatives"), expected, strict=True):
        assert tuple(float(row[k]) for k in ("scale", "amplitude", "power", "radius_km", "bearing_deg")) == (
            s, a, p, rad, angle)
        radial, transverse = two_norms(rad, s, a, p)
        equal(radial, row["radial_norm"], 1.e-13)
        equal(transverse, row["transverse_norm"], 1.e-13)
        equal(max(radial, transverse), row["norm"], 1.e-13)
        equal(a*coeff, row["upper"], 1.e-13)
        assert max(radial, transverse) <= a*coeff+1.e-10
        assert abs(value(row, "cosine")) <= 1.e-12
        assert 0. <= value(row, "radial_error") < 1.e-8
        assert 0. <= value(row, "transverse_error") < 1.e-8
    limits = {row["term"]: row for row in rows("limits")}
    assert set(limits) == {"D", "d2", "L", "H", "step"}
    with np.load(PREVIOUS/"positions.npz", allow_pickle=False) as f:
        step = f["amplitude"]*coeff*1.1
    with np.load(ROOT/"sections.npz", allow_pickle=False) as f:
        w = f["weights"]
    equal(max(step), limits["step"]["maximum"])
    equal(fsum(w*step)/fsum(w), limits["step"]["mean"])
    for row in limits.values():
        assert value(row, "smallest_improvement") >= -1.e-9
        for k in ("maximum", "mean"):
            assert 0. <= value(row, k) <= value(row, "earlier_"+k)+1.e-9


def test_refinement_decision_and_sites():
    base, = [r for r in rows("survival", PREVIOUS) if value(r, "thickness_cm") == 1.35
             and int(r["radius_m"]) == 1000]
    assert base["status"] == "unresolved"
    final, = rows("survival")
    assert (int(final["radius_m"]), value(final, "thickness_cm"), int(final["cells"])) == (1000, 1.35, 8192)
    for key in ("minus", "plus"):
        width = value(final, key+"_right")-value(final, key+"_left")
        equal(width, final["expected_"+key+"_width"], 1.e-9)
    lo, hi = value(final, "minus_left")-1.e-9, value(final, "plus_right")+1.e-9
    equal(lo, final["minimum_survival"])
    equal(hi, final["maximum_survival"])
    assert value(base, "minimum_survival")-1.e-9 <= lo < hi <= value(base, "maximum_survival")+1.e-9
    assert final["status"] == ("high" if hi < .025 else "unresolved")
    for row in rows("controls"):
        assert value(row, "left")-1.e-9 <= value(row, "normal_integral") <= value(row, "right")+1.e-9
    with np.load(ROOT/"sections.npz", allow_pickle=False) as f:
        w, nu2 = f["weights"], f["independent"]
    with np.load(PREVIOUS/"positions.npz", allow_pickle=False) as f:
        mu, var = f["direct_mean"], f["diagonal"]+nu2[:, None]
    for row, j in zip(rows("probes"), range(17, 25), strict=True):
        assert j == int(row["site"]) and int(row["radius_m"]) == 1000
        z = (log(1.35)-mu[:, j])/np.sqrt(2*var[:, j])
        one = .5*fsum(weight*erfc(x) for x, weight in zip(z, w, strict=True))/fsum(w)
        equal(one, row["single"])
        assert lo <= one <= hi
        assert min(float(v) for k, v in row.items() if k.endswith("_slack")) >= -1.e-8
