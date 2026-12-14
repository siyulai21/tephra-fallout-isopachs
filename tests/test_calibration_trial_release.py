"""Check identities across the primary scored archive and its numerical replay."""

from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"
DATA = BASE/"synthetic"
LIMITS = BASE/"monte-carlo"/"prospective"
SHAPES = ("single", "fork", "secondary", "diffuse")
SEEDS = (72437, 191411, 333667)
MODES = ("local-direction", "normalized-transport", "tapered-advection")
ARMS = ("inspected", "detected", "count-control", "capped", "random", "sector", "truncated")
COUNTS = dict(trials=252, pairs=384, summary=42, contrasts=64)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(name, folder=DATA):
    with (folder/(name+".csv")).open(newline="", encoding="utf-8") as stream:
        result = list(csv.DictReader(stream))
    assert len(result) == COUNTS[name]
    return result


def identity(row):
    return row["shape"], int(row["seed"]), row["arm"], row["mode"]


def test_score_and_precision_receipts_identify_the_same_release():
    scores = json.loads((DATA/"score-check"/"receipt.json").read_text())
    numerical = json.loads((LIMITS/"receipt.json").read_text())
    assert scores["counts"] == COUNTS
    assert scores["failures"] == numerical["failures"] == 0
    assert scores["sources"] == numerical["inputs"]
    assert set(scores["sources"]) == {"inputs.npz", *(name+".csv" for name in COUNTS),
                                     *(name+".zip" for name in MODES)}
    for folder, hashes in ((DATA, scores["sources"]), (DATA/"score-check", scores["files"]),
                           (LIMITS, numerical["files"])):
        for name, value in hashes.items():
            assert digest(folder/name) == value


def test_order_free_fit_and_draw_identity():
    expected = set(product(SHAPES, SEEDS, ARMS, MODES))
    main = {identity(r): r for r in rows("trials")}
    limits = {identity(r): r for r in rows("trials", LIMITS)}
    assert set(main) == set(limits) == expected
    for shape, seed, arm in product(SHAPES, SEEDS, ARMS):
        ids = [main[shape, seed, arm, mode]["survey_sha256"] for mode in MODES]
        assert len(set(ids)) == 1
    for mode in MODES:
        with ZipFile(DATA/(mode+".zip")) as z:
            assert z.testzip() is None
            assert len(z.namelist()) == 169 and len(set(z.namelist())) == 169
            for shape, seed, arm in product(SHAPES, SEEDS, ARMS):
                key = (shape, seed, arm, mode)
                row, interval = main[key], limits[key]
                stem = f"{shape}-{seed}-{arm}"
                fit = json.loads(z.read(stem+".json"))
                h = sha256(z.read(stem+".npz")).hexdigest()
                assert fit["archive_sha256"] == h == interval["archive_sha256"]
                assert fit["identity"]["survey_sha256"] == row["survey_sha256"]
                assert fit["mode"] == row["effective_mode"]
                assert int(fit["passed"]) == int(interval["passed"]) == int(row["passed"])
                assert int(row["draws"]) == int(interval["draws"]) == 2*fit["joint_volume"]["refinement"][-1][
                    "regional_draws_per_population"]
                assert interval["status"] != "failure"


def test_summaries_and_paired_numerical_ranges():
    for name in ("summary", "contrasts"):
        cols = ("mode", "arm") if name == "summary" else ("mode", "arm", "effect", "control")
        prefix = "" if name == "summary" else "delta_"

        def key(row):
            return tuple(row[c] for c in cols)

        checked = {(key(r), r["subset"]): r for r in rows(name, LIMITS)}
        assert len(checked) == COUNTS[name]
        by_group = Counter()
        for row in rows(name):
            group, subset = key(row), row["subset"]
            by_group[group] += 1
            interval = checked[group, subset]
            assert 0 <= int(row["blocks"]) == int(interval["blocks"]) <= 12
            assert int(interval["failures"]) == 0
            if subset == "all":
                assert row["blocks"] == "12"
            if interval["blocks"] == "0":
                continue
            for key_metric in ("covered", "draw_abs_log_error", "interval_score", "log_width"):
                field = prefix+key_metric
                assert isclose(float(interval[field]), float(row[field]), abs_tol=1.e-10, rel_tol=1.e-9)
                a, b = (float(interval[field+"_"+part]) for part in ("lower", "upper"))
                assert a <= b
                if name == "contrasts":
                    expected = "positive" if a > 0. else "negative" if b < 0. else "unresolved"
                    assert interval[field+"_sign"] == expected
            before = checked[group, "all"]
            after = checked[group, "converged"]
            if before["blocks"] == after["blocks"]:
                assert {k: v for k, v in before.items() if k != "subset"} == {
                    k: v for k, v in after.items() if k != "subset"}
        assert set(by_group.values()) == {2}



def test_primary_evidence_and_finite_draw_limits():
    """Published decisions are descriptive for this finite packet."""
    main = rows("trials")
    limits = {identity(r): r for r in rows("trials", LIMITS)}
    assert len(limits) == 252
    for row in main:
        assert row["mode"] == row["effective_mode"]
        assert all(row[k] == "1" for k in ("fit_ok", "map_ok", "draw_ok", "passed"))
        assert int(row["minima"]) > 0 if row["arm"] == "capped" else int(row["minima"]) == 0
        status = limits[identity(row)]["status"]
        if status == "inside":
            assert row["covered"] == "1"
        if status == "above":
            assert float(row["draw_q975"]) < float(row["truth_km3"])
    assert Counter(int(r["draws"]) for r in main) == {2048: 202, 8192: 47, 32768: 3}
    assert Counter(r["status"] for r in limits.values()) == {"inside": 190, "unresolved": 33, "above": 29}
    assert sum(int(r["above_1000_medians"]) for r in main) == 0
    assert {identity(r): int(r["above_10000_km3"]) for r in main if int(r["above_10000_km3"])} == {
        ("secondary", 191411, "sector", mode): n for mode, n in zip(MODES, (3, 1, 2), strict=True)}


def test_capped_and_inspected_means_refer_to_the_same_twelve_designs():
    trial = {identity(r): r for r in rows("trials")}
    contrasts = {(r["shape"], int(r["seed"]), r["mode"]): r for r in rows("pairs")
                 if (r["arm"], r["control"]) == ("capped", "inspected")}
    summary = {(r["arm"], r["mode"]): r for r in rows("summary", LIMITS) if r["subset"] == "all"}
    assert set(contrasts) == set(product(SHAPES, SEEDS, MODES))
    for (shape, seed, mode), pair in contrasts.items():
        a, b = (trial[shape, seed, arm, mode] for arm in ("capped", "inspected"))
        assert a["upper"] == b["upper"] and a["max_radius_km"] == b["max_radius_km"]
        assert float(a["map_km3"]) < float(a["truth_km3"])
        delta = float(a["abs_log_error"])-float(b["abs_log_error"])
        assert delta > 0 and isclose(delta, float(pair["delta_abs_log_error"]), abs_tol=1.e-10)
    for mode, n in zip(MODES, (2, 1, 2), strict=True):
        assert int(summary["capped", mode]["covered_count"]) == n
        assert int(summary["capped", mode]["covered_upper_count"]) == 3
        assert int(summary["inspected", mode]["covered_lower_count"]) == 12
    protected = [r for r in rows("contrasts", LIMITS) if r["subset"] == "all" and r["effect"] == "transport"]
    assert len(protected) == 14
    assert all(value == "unresolved" for r in protected for key, value in r.items() if key.endswith("_sign"))
