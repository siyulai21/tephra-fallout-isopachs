"""Audit the released convex-volume arithmetic without a historical field fit."""
import csv
from hashlib import sha256
from math import exp, isfinite, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/"comparisons/wrapped-angular-covariance/enco-convex-volume"
PRIOR = HERE.parent/"enco-moment-transfer"
TOL = 1.e-8


def read(name, folder=HERE):
    with (folder/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["slug"], int(row["subdivisions"]), row["adverse"]=="True", float(row["threshold_km3"])


def close(a, b, tol=1.e-14):
    assert isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def classify(lo, hi):
    assert 0. <= lo <= hi <= 1.
    return "at most" if hi < .025 else "above" if lo > .025 else "unresolved"


def test_inventory_and_prior_continuity():
    files = read("sources")
    old = read("sources", PRIOR)
    assert files[:len(old)] == old
    checks = {r["path"]: r["sha256"] for r in files}
    assert len(checks) == len(files) and all(len(v)==64 for v in checks.values())
    for path in (HERE/"design.md", *[PRIOR/(x+".csv") for x in ("sources","surveys","groups","means","decisions")]):
        assert sha256(path.read_bytes()).hexdigest() == checks[str(path.relative_to(ROOT))]
    assert checks[str((HERE/"design.md").relative_to(ROOT))] == (
        "d7cb308d358a7cb4bf7b47a5700ddcec70b4e70c5e71ee86f2ce13aa74ffee9e")
    for r, v in zip(read("surveys"), read("surveys", PRIOR), strict=True):
        assert r["slug"] == v["slug"] and int(r["labels"]) == 225792
        for name in ("input_sha256", "posterior_sha256", "sigma_sha256", "upper_shift_sha256",
                     "log_mass_sha256", "log_moment_sha256", "checkpoint"):
            assert r[name] == v[name]
        assert len(r["u_sha256"]) == 64
        assert float(r["projection_error"]) <= TOL


def test_independent_manufactured_controls():
    mills, affine, patches, normalized = [read(x) for x in ("mills", "affine", "patches", "normalization")]
    assert [len(x) for x in (mills, affine, patches, normalized)] == [13, 56, 36, 3]
    assert float(mills[0]["end"]) == -104.
    for row in mills:
        assert float(row["ratio_error"]) <= TOL and float(row["log_error"]) <= 1.e-7
        for k in ("value_error", "slope_error"):
            if row[k]:
                assert float(row[k]) <= 1.e-7
    for r in affine:
        assert float(r["ceiling"]) >= float(r["expected"])-TOL
        assert float(r["probit_error"]) <= 1.e-7 and float(r["guarded_error"]) <= TOL
    for r in patches:
        assert float(r["event_error"]) <= 1.e-7 and float(r["mean_error"]) <= 1.e-7
        assert float(r["check_error"]) <= TOL
        assert float(r["upper"]) >= float(r["probability"])-TOL
    for col, sign in (("probit", -1), ("joint_probit", 1)):
        a, m, b = [float(r[col]) for r in normalized]
        assert sign*(2*m-a-b) > TOL


def test_components_and_tangents():
    groups = read("groups")
    assert len(groups) == 512
    for current, old in zip(groups, read("groups",PRIOR), strict=True):
        assert (current["slug"], current["group"]) == (old["slug"], old["group"])
        close(current["sigma"], old["sigma"], TOL)
        assert float(current["largest_displacement"]) >= float(current["largest_projection"]) >= 0.
        assert float(current["largest_displacement"]) >= float(current["largest_remaining"])-TOL
        assert max(float(current[k]) for k in ("variance_error", "remaining_error", "shift_error")) <= TOL
        assert float(current["point_error"]) <= 1.e-7
    for row in read("means"):
        for k, value in row.items():
            if k.endswith("_error"):
                assert float(value) <= 1.e-7
    caps = read("caps")
    assert len(caps) == 48
    for case in caps:
        active = int(case["evaluated"])
        assert 0 < active <= 225792
        assert active+int(case["tiny_mass_labels"])+int(case["very_rare_only"]) == 225792
        assert sum(int(case["used_"+k]) for k in ("first","last","left","right","endpoint")) == active
        assert float(case["closed_probability_error"]) <= TOL
        assert int(case["equal_fallback"]) <= int(case["unit_caps"]) <= active
        assert float(case["final_width"]) <= 64./2.**40+1.e-12
        assert float(case["min_log_cap"]) <= 0.
        if case["slug"] == "mocho-enco":
            assert int(case["finite_upper_truncated"]) == 0
            assert int(case["very_rare_only"]) == 0


def test_pricing_regularization_and_physical_decisions():
    earlier = {key(r):r for r in read("decisions", PRIOR)}
    cases = {key(r):r for r in read("decisions")}
    offers = read("prices")
    assert set(cases) == set(earlier) and len(cases) == 24 and len(offers) == 96
    for stamp, row in cases.items():
        slug, n, adverse, threshold = stamp
        eps = TOL if adverse else 0.
        old = earlier[stamp]
        nominal = earlier[slug,n,False,threshold]
        for law in ("p", "q"):
            below = max(0., min(float(old[law+"_floor"]), float(nominal[law+"_floor"])-eps))
            above = min(1., max(float(old[law+"_upper"]), float(nominal[law+"_upper"])+eps))
            close(below, row[law+"_floor"])
            close(above, row[law+"_previous"])
            assert row["previous_"+law+"_975"] == classify(below, above)
        prices = {r["proposal"]:r for r in offers if key(r) == stamp}
        assert set(prices) == {"zero","unit","left","right"}
        assert all(float(r["error"]) <= TOL for r in prices.values())
        for name, offer in prices.items():
            if name == "zero":
                close(offer["objective"], row["clipped_direct"])
            else:
                multiplier = float(offer["log_lambda"])
                assert isfinite(multiplier) and abs(multiplier) <= 32.
                cost = exp(multiplier)*float(row["clipped_budget"])
                close(cost, offer["budget_term"])
                value = max(float(offer["raw"])+float(offer["reserve"]),float(offer["alternate"]))
                close(cost+value, offer["objective"])
        for k in ("clip_error", "clip_charge","direct_error","p_eval_error","q_eval_error"):
            assert 0. <= float(row[k]) <= TOL
        best = min(float(r["objective"]) for r in prices.values())
        close(best, row["priced_raw"])
        close(best, prices[row["winning_price"]]["objective"])
        charged = min(1., best+float(row["clip_charge"]))
        close(charged, row["priced"])
        budget = min(float(row[k]) for k in ("q_previous", "global_markov","q_direct"))
        close(budget, row["q_budget"])
        close(min(budget,float(row["clipped_sum"])), row["clipped_budget"])
        # The physical Q ceiling never uses a clipped size.
        q = min(float(row["q_previous"]),float(row["q_direct"])+eps,float(row["global_markov"])+eps)
        p = min(float(row["p_previous"]),float(row["p_direct"])+eps,charged+eps)
        close(q, row["q_upper"])
        close(p, row["p_upper"])
        assert row["p_975"] == classify(float(row["p_floor"]),p)
        assert row["q_975"] == classify(float(row["q_floor"]),q)
        assert row["p_gt_q"] == str(float(row["p_floor"]) > q)


def test_enco_probability_bands_and_percentile_implications():
    # Post hoc implications of the registered levels. Use the original
    # floor and both new and earlier adverse ceilings in each case.
    rows = {key(r)[2:]:r for r in read("decisions") if r["slug"] == "mocho-enco"}
    earth = max(t for adverse,t in rows)
    assert set(rows) == {(adverse,t) for adverse in (False,True) for t in (100.,1.e4,1.e6,earth)}
    for adverse in (False,True):
        a,b,c,d = [rows[adverse,t] for t in (100.,1.e4,1.e6,earth)]
        assert float(a["p_floor"]) > .0502544 > .05 > .042348 > float(a["q_upper"])
        assert float(a["p_floor"]) > 1.1867*float(a["q_upper"])
        assert float(a["q_previous"]) > .05
        assert float(b["p_floor"]) < .025 < float(b["p_upper"]) < .031355
        assert float(b["p_floor"]) > .0199136
        assert float(b["q_upper"]) < .01 < float(c["p_floor"])
        for current, following, bound in ((a,b,.018899),(b,c,.002733),(c,d,.002078)):
            assert float(current["p_floor"])-float(following["p_upper"]) > bound
        for row in (a,b,c,d):
            assert float(row["p_upper"]) < float(row["p_previous"])
            assert float(row["p_floor"]) > float(row["q_upper"])
