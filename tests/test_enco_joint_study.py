"""Verify the public joint study without historical fits or numerical checkpoints."""

from csv import DictReader
import gzip
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from benchmarks.wrapped_angular.enco_joint_limits import CUTS, ROLES, SITE, SURVEYS
from benchmarks.wrapped_angular.enco_joint_packet_review import correction

BASE = Path(__file__).resolve().parents[1]/"comparisons/wrapped-angular-covariance"
HERE = BASE/"enco-joint"
TOL = 1.e-8


def read(file):
    with file.open(encoding="utf-8", newline="") as handle:
        return list(DictReader(handle))


def load(key):
    return read(HERE/(key+".csv"))


def limits(row, label):
    a, b = [float(row[label+"_"+k]) for k in ("low", "high")]
    assert np.isfinite([a, b]).all() and a <= b
    return a, b


def close(u, v):
    np.testing.assert_allclose(u, v, rtol=0., atol=2.e-14)


def size(lo, hi, t):
    if max(abs(lo), abs(hi)) < t-TOL:
        return "below"
    if lo > t+TOL or hi < -t-TOL:
        return "above"
    return "open"


def test_survey_receipts_and_baseline_inputs():
    records = load("sources")
    sources = {r["path"]: r["sha256"] for r in records}
    assert len(records) == len(sources) and all(len(x) == 64 for x in sources.values())
    first = load("earlier-sources")
    assert all(sources[r["path"]] == r["sha256"] for r in first)
    for path in (SITE/"sites.csv", SITE/"thresholds.csv", SITE/"adjusted/thresholds.csv", HERE/"design.md"):
        key = path.relative_to(BASE.parents[1]).as_posix()
        assert sources[key] == sha256(path.read_bytes()).hexdigest()
    assert sources["comparisons/wrapped-angular-covariance/enco-joint/design.md"] == (
        "5917504435234bb98ac03d52a8f08cb8a3b82e006586df3d92595d6bf410e01b")
    reference = {r["slug"]: r for r in read(BASE/"enco-overlap/surveys.csv")}
    assert tuple(r["slug"] for r in load("surveys")) == SURVEYS
    for r in load("surveys"):
        old = reference[r["slug"]]
        for k in ("input_sha256", "posterior_sha256", "assignment_sha256", "checkpoint"):
            assert r[k] == old[k]
        assert int(r["disjoint"]) == 0
        assert int(r["labels"]) == 225792
        assert float(r["stored_weight_error"]) <= 1.e-10
        assert float(r["min_stored_variance"]) > 1.e-12
        assert float(r["lower"])-TOL <= float(r["order128"]) <= float(r["upper"])+TOL
        for k in ("position_error", "threshold_error", "packet_error", "marginal_miss"):
            assert float(r[k]) < TOL


def test_evidence_orders_and_ranks():
    groups = load("groups")
    assert len(groups) == 768
    with gzip.open(HERE/"orders.csv.gz", "rt", newline="") as handle:
        rules = list(DictReader(handle))
    with np.load(HERE/"ranks.npz", allow_pickle=False) as ranks:
        assert tuple(ranks) == SURVEYS
        for survey in load("surveys"):
            slug = survey["slug"]
            a = ranks[slug]
            assert a.shape == (256, 882)
            order = np.argsort(a.ravel()).astype("<i8")
            np.testing.assert_array_equal(a.ravel()[order], np.arange(1, a.size+1))
            assert sha256(order.tobytes()).hexdigest() == survey["ranking_sha256"]
            assert int(order[0]) == int(survey["largest"])
            used = int(survey["retained"])
            assert used == (a.size if slug == SURVEYS[0] else min(32768, int(survey["desired"])))
            selected = [g for g in groups if g["slug"] == slug]
            assert [int(g["group"]) for g in selected] == list(range(len(a)))
            np.testing.assert_array_equal([int(g["kept"]) for g in selected], (a <= used).sum(axis=1))
            for receipt, case in (("event_lower","lower"), ("event_upper","upper"), ("omitted_upper","omitted")):
                close(sum(float(g[receipt]) for g in selected), float(survey[case]))
            cells = [r for r in rules if r["slug"] == slug]
            assert len(cells) == (0 if slug == SURVEYS[0] else 25*sum(int(g["kept"]) > 0 for g in selected))
            for r in cells:
                assert int(r["order"]) in (2, 4, 6, 8, 12, 16, 24)
                assert 0. <= float(r["rho"]) < 1.
                assert int(r["labels"]) == int(selected[int(r["group"])]["kept"])
                assert r["met"] == "True" or int(r["order"]) == 24
                assert float(r["analytic"]) <= .25*float(r["factor"])+TOL


def test_gaussian_controls_in_aggregate():
    owen, defects, examples, checks = map(load, ("owen", "defects", "synthetic", "independent"))
    assert [len(t) for t in (owen, defects, examples, checks)] == [209, 7, 63, 78]
    assert max(float(r["error"])+float(r["allowance"]) for r in owen) <= 1.e-9
    for r in defects:
        assert int(r["exact_zero"]) == 2*int(r["nodes"])
        assert int(r["powers"]) == 16*int(r["nodes"])
        assert float(r["error"]) <= TOL
    for r in [*examples, *checks]:
        assert float(r["order_error"]) <= TOL
        assert float(r["floor"])-TOL <= float(r["integrated"]) <= float(r["ceiling"])+TOL
    for r in load("analytic"):
        value = float(r["exact"])
        for name in ("j", "d", r["example"]):
            close(limits(r, "delta_"+name), (value, value))
        for name in ("a", "b", "i", "completion"):
            close(limits(r, "delta_"+name), (0., 0.))


def test_local_survival_complements():
    sites = {(r["slug"], r["role"], r["threshold"]): r for r in load("marginals")}
    expected = {(r["survey"], r["role"], r["threshold"]): r
                for r in read(SITE/"adjusted/thresholds.csv") if r["survey"] in SURVEYS}
    assert set(sites) == set(expected) == set(product(SURVEYS, ROLES, CUTS))
    for key, r in sites.items():
        assert r["disjoint"] == "False"
        previous = expected[key]
        for law, prior in (("p", "full"), ("q", "packet")):
            a, b = limits(r, "old_"+law)
            close((a, b), (1.-float(previous[prior+"_upper"]), 1.-float(previous[prior+"_lower"])))
            c, d = limits(r, law)
            assert 0. <= c <= d <= 1. and max(a, c) <= min(b, d)
        close(float(previous["log_threshold_cm"]), float(r["log_threshold_cm"]))
        (a, b), (c, d) = limits(r, "p"), limits(r, "q")
        close(limits(r, "delta"), (a-d, b-c))


def test_direct_packet_review_and_coordinate_control():
    via = {r["slug"]:r for r in load("surveys")}
    sources = {"sites": SITE/"sites.csv", "thresholds": SITE/"thresholds.csv",
               "pairs": HERE/"pairs.csv", "marginals": HERE/"marginals.csv","surveys": HERE/"surveys.csv"}
    expected = {name: sha256(file.read_bytes()).hexdigest() for name, file in sources.items()}
    for table, repeated in [("packet-correct", False), ("packet-double-scale", True)]:
        rows = load(table)
        assert tuple(r["slug"] for r in rows) == SURVEYS
        for r in rows:
            ref = via[r["slug"]]
            assert r["slots"] == ref["slots"] and r["labels"] == ref["unique_labels"]
            assert r["posterior_sha256"] == ref["posterior_sha256"]
            assert all(r[key+"_sha256"] == value for key, value in expected.items())
            assert int(r["intervals"]) == 595 and r["repeat_axis"] == str(repeated)
            assert 0. <= float(r["largest_abs_correlation"]) < 1.
            assert float(r["order_error"]) < 1.e-10
            misses = [float(v) for k,v in r.items() if k.startswith("miss_")]
            assert len(misses) == 9 and min(misses) >= 0. and max(misses) == float(r["largest_miss"])
            assert r["passed"] == str(not repeated)
            if repeated:
                assert float(r["miss_local"]) > TOL
            else:
                assert max(misses) <= TOL


def test_quadrant_angular_quadrature():
    rho = np.array([-.9,.9,0.])
    x = np.zeros((len(rho),2))
    for weights in np.eye(len(rho)):
        expected = np.arcsin(rho)@weights/(2.*np.pi)
        close(correction(x, x, rho, weights, 32), [expected]*2)


def test_pair_decomposition_and_decisions():
    keys = {(s, a, b, t) for s, (a, b), t in product(SURVEYS, combinations(ROLES, 2), CUTS)}
    for stage in ("earlier", "fresh", "pairs"):
        rows = load(stage)
        assert len(rows) == 210
        assert {(r["slug"], r["first"], r["second"], r["threshold"]) for r in rows} == keys
        for r in rows:
            constituents = ("i", "j", "d")
            if stage == "pairs":
                constituents += ("l", "h", "label", "completion", "residual")
                for law in ("p", "q"):
                    low, high = limits(r, law+"_d")
                    components = [limits(r, law+"_"+k) for k in ("label", "completion", "residual")]
                    assert sum(v[0] for v in components) <= low+TOL
                    assert sum(v[1] for v in components) >= high-TOL
                    if r["slug"] == SURVEYS[0]:
                        assert components[1] == (0., 0.)
            for key in constituents:
                (a,b),(c,d) = limits(r, "p_"+key), limits(r, "q_"+key)
                close(limits(r, "delta_"+key), (a-d, b-c))
                close(limits(r, "abs_"+key), (max(0., a-d, c-b), max(abs(a-d), abs(b-c))))
            for suffix, t in (("010",.01), ("025",.025)):
                local = [size(*limits(r, "delta_"+k), t) for k in ("a", "b")]
                for key in ("j", "d"):
                    out = size(*limits(r, "delta_"+key), t)
                    assert out == r["size_"+key+"_"+suffix]
                    expected = ("yes" if out == "above" and local == ["below", "below"] else
                                "no" if "above" in local or out == "below" else "open")
                    assert r["hidden_"+key+"_"+suffix] == expected
        summary = load(stage+"-summary")
        assert len(summary) == 108
        for r in summary:
            selected = [v for v in rows if v["slug"] == r["slug"] and r["group"] in (v["threshold"], v["kind"])]
            assert len(selected) == int(r["count"])
            for end in ("low","high"):
                close(float(r["max_"+end]), max(float(v["abs_"+r["quantity"]+"_"+end]) for v in selected))
            col = r["quantity"]+"_"+format(round(1000.*float(r["cutoff"])), "03d")
            for label in ("below","above","open"):
                assert int(r[label]) == sum(v["size_"+col] == label for v in selected)
            for label in ("yes","no","open"):
                assert int(r["hidden_"+label]) == sum(v["hidden_"+col] == label for v in selected)
