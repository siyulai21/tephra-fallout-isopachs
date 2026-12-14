"""Reconcile the original and amended CDF claims by independent decimal CSV arithmetic."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

STUDY = (Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"
         /"calibration"/"screen"/"marginals")
TAU = D("1e-10")


def read(name, *, raw=False):
    path = STUDY if raw else STUDY/"adjusted"
    hashes = json.loads((path/"receipt.json").read_text())["files" if raw else "hashes"]
    assert sha256((path/name).read_bytes()).hexdigest() == hashes[name]
    with (path/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def near(record, key, value):
    assert abs(D(record[key])-value) < D("1e-14")


def status(lo, hi, target=0):
    assert lo <= hi
    return "above" if lo > target else "below" if hi < target else "open"


def test_reconcile_decisions_and_transfers():
    widths = {r["survey"]: D(r["allowance"]) for r in read("allowances.csv")}
    original = read("thresholds.csv", raw=True)
    adjusted = read("thresholds.csv")
    assert len(widths) == 29 and len(original) == len(adjusted) == 1015
    positions = {}
    flags = Counter()
    open_counts = Counter()
    groups = defaultdict(list)
    for old, new in zip(original, adjusted, strict=True):
        key = tuple(old[k] for k in ("survey", "role", "threshold"))
        assert key == tuple(new[k] for k in ("survey", "role", "threshold")) and key not in positions
        w = widths[key[0]]
        q = D(old["packet"])
        old_left, old_right = D(old["full_lower"])-w, D(old["full_upper"])+w
        assert w >= 0
        if not 0 <= q <= 1:
            flags["packet"] += 1
            assert new["invalid_packet"] == "True"
        if old_left > 1 or old_right < 0:
            flags["empty"] += 1
            assert new["empty"] == "True"
        p_min, p_max = max(D(0), old_left-TAU), min(D(1), old_right+TAU)
        q_min, q_max = max(D(0), q-TAU), min(D(1), q+TAU)
        low, high = p_min-q_max, p_max-q_min
        positions[key] = (p_min, p_max)
        assert new["sign"] == status(low, high)
        assert new["sign"] == "open" or new["sign"] == old["sign"]
        open_counts[old["bounded"], new["sign"] == "open"] += 1
        smallest = max(D(0), low, -high)
        largest = max(abs(low), abs(high))
        assert largest < D(".01") and new["vs_001"] == new["vs_0025"] == "below"
        near(new, "lower", low)
        near(new, "upper", high)
        near(new, "absolute_lower", smallest)
        near(new, "absolute_upper", largest)
        groups[new["bounded"], new["kind"], new["role"]].append((smallest, largest))
    assert flags == {"packet": 7, "empty": 3}
    assert open_counts == {("True", True): 742, ("True", False): 28,
                           ("False", True): 30, ("False", False): 215}
    intervals = read("intervals.csv")
    assert len(intervals) == 145
    for r in intervals:
        a, b = positions[r["survey"], r["role"], "q0.025"]
        c, d = positions[r["survey"], r["role"], "q0.975"]
        lo, hi = max(0, c-b), min(1, d-a)
        near(r, "lower", lo)
        near(r, "upper", hi)
        assert status(lo, hi, D(".95")) == r["vs_nominal"]
    assert [(r["survey"], r["role"]) for r in intervals if r["vs_nominal"] == "above"] == [
        ("campanian-ignimbrite", "exterior-gap")]
    assert len(groups) == 20
    averages = {}
    for r in read("summary.csv"):
        key = (r["bounded"], r["kind"], r["role"])
        n = (22 if r["bounded"] == "True" else 7)*(4 if r["kind"] == "fixed" else 3)
        assert len(groups[key]) == n and key not in averages
        lows, highs = zip(*groups[key])
        near(r, "maximum_lower", max(lows))
        near(r, "maximum_upper", max(highs))
        averages[key] = sum(lows)/n, sum(highs)/n
        near(r, "mean_lower", averages[key][0])
        near(r, "mean_upper", averages[key][1])
    assert len(averages) == 20
    for r in read("contrasts.csv"):
        key = r["bounded"], r["kind"]
        near_l, near_h = averages[key+("near-measured",)]
        far_l, far_h = averages[key+("far-measured",)]
        gap_l, gap_h = averages[key+(r["role"],)]
        lo, hi = gap_l-(near_h+far_h)/2, gap_h-(near_l+far_l)/2
        near(r, "lower", lo)
        near(r, "upper", hi)
        assert r["sign"] == status(lo, hi)


def test_six_repeated_surveys_keep_same_thresholds_and_overlap():
    rows = read("estimates.csv")
    assert len(rows) == 210
    names = {r["survey"] for r in read("allowances.csv") if D(r["basis"]) > 0}
    assert len(names) == 6
    keys = {(r["survey"], r["role"], r["threshold"]) for r in read("thresholds.csv") if r["survey"] in names}
    for r in rows:
        keys.remove((r["survey"], r["role"], r["threshold"]))
        assert max(D(r["lower"]), D(r["original_lower"])) <= min(D(r["upper"]), D(r["original_upper"]))
    assert not keys
