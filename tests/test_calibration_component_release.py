"""Independent checks of the archived Campanian fraction decisions.

The archived solver uses vectorized bisection and scalar Brent. Here solve
the charged quadratics directly after high-precision moment sums. Rebuild
the continuous ranges from alternate secant formulas and saved CSV rows.
No fitted field or conditioning code is imported.
"""
from collections import Counter
from csv import DictReader
from decimal import Decimal as D, localcontext
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path

import numpy as np

FOLDER = (Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/
          "calibration"/"component-fraction")
SLOPES = (1, 2, 4, 6, 8, 12, 16, 20, 26, 32)
PRIMARY, DIRECT = range(65), (0, 32, 64)
N = 21


def load(name):
    with (FOLDER/(name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(DictReader(f))


def indexed(name, *keys):
    rows = load(name)
    result = {tuple(row[k] for k in keys): row for row in rows}
    assert len(result) == len(rows)
    return result


def checks():
    return json.loads((FOLDER/"receipt.json").read_text())


def test_report_files_and_node_roster():
    release = checks()
    assert set(release["files"]) == {"fit.json", "groups.csv", "nodes.json", "moments.npz",
                                    "controls.csv", "nodes.csv", "direct.csv", "evidence.csv", "envelopes.csv",
                                    "cells.csv", "sites.csv", "populations.csv", "witnesses.csv"}
    for name, target in release["files"].items():
        assert sha256((FOLDER/name).read_bytes()).hexdigest() == target
    assert release["family"] == 68*(N+1)
    assert len(load("sites")) == N
    for name, count in release["counts"].items():
        assert len(load(name)) == count
    metadata = json.loads((FOLDER/"nodes.json").read_text())
    assert [(r["route"], r["node"]) for r in metadata] == [(0, i) for i in PRIMARY]+[(1, i) for i in DIRECT]
    controls = indexed("controls", "observable", "node")
    assert set(controls) == set(product(["evidence", *(r["evidence_id"] for r in load("sites"))],
                                        map(str, DIRECT)))
    for row in controls.values():
        low = max(float(row["main_low"]), float(row["direct_low"]))
        high = min(float(row["main_high"]), float(row["direct_high"]))
        assert high >= low and row["passed"] == "1"
        assert isclose(high-low, float(row["overlap"]), abs_tol=1.e-12)


def charges():
    for k in SLOPES:
        slope = D(k)/100
        u = (2*slope).exp()
        price = -(1-u*(u-1-2*slope)/4).ln()
        assert 0 < 2*price < slope
        yield slope, price


def invert(block, prices, cost):
    """Each direction is strictly monotone on [0,1] when den > 0."""
    den, num, a, b, c = [sum(D.from_float(float(x)) for x in part) for part in block]
    if den == 0:
        return D(0), D(1)
    lo, hi = D(0), D(1)
    for slope, price in prices:
        for direction in (-1, 1):
            A = -price*c
            B = direction*slope*den+2*price*b
            C = -direction*slope*num-cost-price*a
            assert min(direction*B, direction*(B+2*A)) > 0
            endpoint = int(direction > 0)
            if (A+B)*endpoint+C <= 0:
                continue
            root = -2*C/(B+direction*(B*B-4*A*C).sqrt())
            assert 0 <= root <= 1
            if direction < 0:
                lo = max(lo, root)
            else:
                hi = min(hi, root)
    assert lo <= hi
    return lo, hi


def test_all_charged_quadratics_against_direct_roots():
    evidence = indexed("evidence", "route", "node")
    controls = [indexed(k, "node", "row_id") for k in ("nodes", "direct")]
    ids = [row["row_id"] for row in load("sites")]
    assert len(set(ids)) == N
    with localcontext() as context, np.load(FOLDER/"moments.npz", allow_pickle=False) as archive:
        context.prec = 44
        cost = D(2*68*(N+1)*10*20).ln()
        prices = list(charges())
        for route, name in enumerate(("main", "direct")):
            arrays = archive[name]
            for i, parts in zip((PRIMARY, DIRECT)[route], arrays, strict=True):
                r = evidence[str(route), str(i)]
                records = [(r["ratio_low"], r["ratio_high"])]
                records += [(a["raw_low"], a["raw_high"]) for a in
                            (controls[route][str(i), k] for k in ids)]
                for block, values in zip(parts.transpose(2, 0, 1), records, strict=True):
                    result = invert(block, prices, cost)
                    assert max(abs(x-D(y)) for x, y in zip(result, values, strict=True)) <= D("1e-10")


def extrapolate(series, j):
    """At both ends represent a line as intercept plus slope times cell position."""
    left, right = series[j], series[j+1]
    upper = (left[1], right[1]-left[1])
    lower = []
    if j > 0 and left[0] is not None:
        lower.append((left[0], left[0]-series[j-1][1]))
    if j+2 < len(series) and right[0] is not None:
        slope = series[j+2][1]-right[0]
        lower.append((right[0]-slope, slope))
    return upper, lower


def floor_ratio(numerator, denominator):
    """Minimum of upper hull minus one affine, then truncate log probability at zero."""
    if not numerator:
        return D(0)
    points = [D(0), D(1)]
    if len(numerator) == 2:
        (h, a), (k, b) = numerator
        if a != b:
            midway = (h-k)/(b-a)
            if 0 < midway < 1:
                points.append(midway)
    intercept, slope = denominator
    v = min(max(c+t*d for c, d in numerator)-(intercept+t*slope) for t in points)
    return v.exp()


def probability(a, b):
    upper_a, lower_a = a
    upper_b, lower_b = b
    lo = min(D(1), floor_ratio(lower_a, upper_b))
    hi = D(1)/max(D(1), floor_ratio(lower_b, upper_a))
    return lo, hi


def label(lo, hi):
    x, y = D(".025"), D(".975")
    return "high" if hi < x else "low" if lo > y else "covered" if x < lo <= hi < y else "open"


def augmented(lo, hi, prob):
    a, b = prob
    return (lo+a.ln() if a else None, hi+b.ln())


def test_continuous_limits_and_one_sided_policy():
    evidence = indexed("evidence", "route", "node")
    nodes = indexed("nodes", "row_id", "node")
    cells = indexed("cells", "method", "row_id", "first")
    entire = indexed("envelopes", "method", "row_id")
    with localcontext() as context:
        context.prec = 42
        variance = D(".045")
        broad = D(25)/variance
        tighter = broad*(1-25/(131+variance/16))
        for method, curvature in (("broad", broad), ("intercept", tighter)):
            for site in load("sites"):
                row_id = site["row_id"]
                table = []
                for i in PRIMARY:
                    z = evidence["0", str(i)]
                    row = nodes[row_id, str(i)]
                    s = curvature*(D(4).ln()*i/64)**2/2
                    a, b = D(z["log_low"])+s, D(z["log_high"])+s
                    l, h = D(row["lower"]), D(row["upper"])
                    assert label(l, h) == row["status"]
                    table.append(((a, b), augmented(a, b, (l, h)), augmented(a, b, (1-h, 1-l))))
                missing = 0
                lower, upper = D(1), D(0)
                for j in range(64):
                    row = cells[method, row_id, str(j)]
                    if any(not r[0][0].is_finite() for r in table):
                        lo, hi = D(0), D(1)
                        complete = False
                    else:
                        z, n, m = [extrapolate(series, j) for series in zip(*table)]
                        complete = bool(z[1] and n[1] and m[1])
                        p, q = probability(n, z), probability(m, z)
                        lo = max(D(0), max(p[0], 1-q[1])-D("1e-8"))
                        hi = min(D(1), min(p[1], 1-q[0])+D("1e-8"))
                    assert 0 <= lo <= hi <= 1
                    assert max(abs(lo-D(row["lower"])), abs(hi-D(row["upper"]))) <= D("1e-9")
                    assert row["implication"] == label(lo, hi)
                    assert row["status"] == (row["implication"] if complete else "open")
                    missing += int(not complete)
                    lower, upper = min(lo, lower), max(hi, upper)
                result = entire[method, row_id]
                assert int(result["missing"]) == missing
                assert result["implication"] == label(lower, upper)
                assert result["status"] == ("open" if missing else result["implication"])
                assert result["status"] == site[method]


def test_population_counts_do_not_combine_incompatible_witnesses():
    sites = load("sites")
    rows = indexed("nodes", "row_id", "node")
    counts = indexed("populations", "population", "scope", "node")
    witnesses = indexed("witnesses", "population")
    assert len(counts) == 544 and len(witnesses) == 8
    for (group,), result in witnesses.items():
        selected = [s for s in sites if group in {
            "all", s["trace"], s["evidence_id"],
            "named_"+s["setting"] if s["trace"] == "named" else "compiler"}]
        by_site = {}
        assert len(selected) == int(result["n"])
        for site in selected:
            seq = tuple(rows[site["row_id"], str(i)]["status"] for i in PRIMARY)
            by_site[site["row_id"]] = seq
            statuses = set(seq)-{"open"}
            assert int(site["witnessed"]) == int(len(statuses) > 1)
            changes = [str(i) for i, v in enumerate(seq)
                       if "open" not in (seq[0], v) and v != seq[0]]
            recovered = [str(i) for i, v in enumerate(seq) if seq[0] == "high" and v == "covered"]
            assert changes == site["changed_nodes"].split()
            assert recovered == site["covered_nodes"].split()

        counts_by_node = {}
        for i in PRIMARY:
            row = counts[group, "node", str(i)]
            c = Counter(v[i] for v in by_site.values())
            for k in ("low", "covered", "high", "open"):
                assert int(row[k]) == c[k]
            counts_by_node[i] = sum(v[0] == "high" and v[i] == "covered" for v in by_site.values())
        achievable = max(counts_by_node.values())
        any_shift = sum(v[0] == "high" and "covered" in v for v in by_site.values())
        assert any_shift == int(result["high_to_covered"])
        assert achievable == int(result["common_high_to_covered"]) <= any_shift
        assert result["best_nodes"].split() == [str(i) for i in PRIMARY
                                               if counts_by_node[i] == achievable > 0]
