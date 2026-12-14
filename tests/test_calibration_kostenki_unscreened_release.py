"""Independent arithmetic for the unscreened K14 archive, without loading the fitted model."""

import csv
from hashlib import sha256
import json
from math import exp, expm1, fsum, isclose, log, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

BASE = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"kostenki"
OUT = BASE/"unscreened"
SLOPES = (.01, .02, .04, .06, .08, .12, .16, .20, .26, .32)
CASES = (("plus", 1.35), ("plus", 1.4), ("minus", 1.4), ("single", 1.4))
PENALTY = log(1600.)


def rows(name, directory=OUT):
    with (directory/(name+".csv")).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def near(x, y, tolerance=1.e-12):
    assert isclose(float(x), float(y), abs_tol=tolerance, rel_tol=0.)


def test_complete_sources_and_data_roster():
    record = json.loads((OUT/"fit.json").read_text())
    previous = json.loads((BASE/"fit.json").read_text())
    receipt = json.loads((OUT/"receipt.json").read_text())
    assert receipt["slopes"] == list(SLOPES) and receipt["penalty"] == PENALTY
    for filename, sha in receipt["files"].items():
        assert sha256((OUT/filename).read_bytes()).hexdigest() == sha
    assert record["status"] == "complete" and "failure" not in record
    assert record["study"]["plan"] == sha256((OUT/"PLAN.md").read_bytes()).hexdigest()
    assert record["study"]["nominal"] == sha256((BASE/"receipt.json").read_bytes()).hexdigest()
    for name, value in record["fold"].items():
        assert previous[name] == value
    split = record["fold"]["historical"]
    assert 121 in split["test"] and 121 not in split["train"]
    assert len(split["test"]) == 55 and len(split["train"]) == 130
    assert set(split["test"]).isdisjoint(split["train"])
    assert previous["section_index"] == record["section_index"]


def test_every_covariance_group_and_sampled_label():
    record = json.loads((OUT/"fit.json").read_text())
    sim = record["simulation"]
    assert (sim["pairs"], sim["cells"], sim["block"], sim["labels"]) == (2**20, 32, 4096, 225792)
    assert sim["max_log_ratio"] <= 0. and sim["event_error"] <= 1.e-8
    assert max(sim["ratio_error"], sim["tail_mean_error"], sim["cumulative_error"]) <= 1.e-9
    with np.load(OUT/"moments.npz", allow_pickle=False) as z:
        draws = z["counts"]
    assert draws.shape == (256, 882) and draws.dtype.kind == "i"
    assert np.all(draws >= 0) and draws.sum() == 2**21
    assert np.count_nonzero(draws) == sim["sampled_labels"]
    assert np.count_nonzero(draws.sum(axis=1)) == sim["sampled_groups"]
    table = rows("groups")
    identifiers = set()
    for i, (row, counts) in enumerate(zip(table, draws, strict=True)):
        assert int(row["index"]) == i and int(row["draws"]) == counts.sum()
        assert int(row["sampled"]) == np.count_nonzero(counts)
        assert sum(int(row[k]) for k in ("untilted", "zero", "sequential")) == 882
        variance = float(row["variance"])
        noise = float(row["noise"])**2*(1.-float(row["fraction"]))
        assert variance+1.e-10 >= 1./(.0625+130/noise)
        assert abs(float(row["response_error"])) <= 1.e-8
        key = tuple(float(row[k]) for k in ("scale", "amplitude", "power", "noise", "fraction", "length"))
        assert key not in identifiers
        identifiers.add(key)
    assert len(identifiers) == 256 and len({tuple(sorted(r["order"].split())) for r in table}) == 1


def scalar_bounds(n, b, constant, cross, square):
    centre = n/b

    def dispersion(t):
        return fsum((constant, -2.*cross*t, square*t*t))

    def excess(t):
        def test(lam):
            d = -log1p(-exp(2.*lam)*(expm1(2.*lam)-2.*lam)/4.)
            assert 2.*d < lam
            return lam*abs(n-t*b)-d*dispersion(t)-PENALTY
        return max(map(test, SLOPES))

    assert excess(centre) <= 0.
    left = 0. if excess(0.) <= 0. else brentq(excess, 0., centre, xtol=1.e-15)
    right = 1. if excess(1.) <= 0. else brentq(excess, centre, 1., xtol=1.e-15)
    return centre, left, right, dispersion(centre)/b


def test_invert_intersection_directly_and_compare_to_original():
    with np.load(OUT/"moments.npz", allow_pickle=False) as z:
        den, square = fsum(z["denominator"]), fsum(z["square"])
        moment = {k: list(map(fsum, z[k].T)) for k in ("numerator", "constant", "cross")}
    target = {float(row["thickness_cm"]): row for row in rows("survival", BASE)}
    for j, ((name, t), row) in enumerate(zip(CASES, rows("comparisons"), strict=True)):
        assert name == row["quantity"] and t == float(row["thickness_cm"])
        centre, left, right, v = scalar_bounds(moment["numerator"][j], den, moment["constant"][j],
                                               moment["cross"][j], square)
        near(centre, row["estimate"])
        near(v, row["dispersion"])
        near(den/2**21, row["mean_ratio"])
        near(left, row["lower"])
        near(right, row["upper"])
        guard = float(row["cdf_allowance"])
        assert 0. < guard <= 1.e-8
        near(max(0., left-1.e-8), row["p_low"])
        near(min(1., right+1.e-8), row["p_high"])
        x, y = (("single",)*2 if name == "single" else (name+"_left", name+"_right"))
        near(max(0., float(target[t][x])-1.e-9), row["q_low"])
        near(min(1., float(target[t][y])+1.e-9), row["q_high"])
        lo = float(row["p_low"])-float(row["q_high"])
        hi = float(row["p_high"])-float(row["q_low"])
        near(lo, row["difference_low"])
        near(hi, row["difference_high"])
        assert row["sign"] == ("positive" if lo > 0. else "negative" if hi < 0. else "unresolved")


def test_log_sd_floor_propagation_and_strict_decisions():
    low, high, bottom, one = rows("comparisons")
    rounded, primary = rows("decisions")
    upper = float(one["p_high"])
    mapped = min(1., ndtr(ndtri(upper)+sqrt(2.)*log(1.4/1.35)/.3)+1.e-8)
    near(upper, primary["single_upper"])
    near(mapped, rounded["single_upper"])
    if primary["all_averages"] == "high":
        assert float(high["p_high"]) < .025
    elif primary["all_averages"] == "depends":
        assert float(high["p_low"]) > .025 and upper < .025
    else:
        assert float(high["p_high"]) >= .025 and float(bottom["p_low"]) <= 1.
    assert (rounded["across_rounding"] == "high") == (float(low["p_high"]) < .025)
    assert (rounded["all_averages"] == "depends") == (float(low["p_low"]) > .025 and mapped < .025)
