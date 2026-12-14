"""Controls for the 22 St Vincent southwest refits and paired losses."""
import csv
import json
from math import log
from statistics import fmean

import pytest

from benchmarks import st_vincent_southwest as testbed
from benchmarks import st_vincent_southwest_design as design
from benchmarks import st_vincent_southwest_fit as fits


def read(name):
    with (design.OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_scores_directly_from_measurements_and_archived_folds():
    # Independently link the S1 entries. Linked grain records can have
    # accepted_id without themselves contributing a measurement.
    values = {}
    for unit, count in (("U1", 59), ("U2", 71)):
        path = design.OUT.parent.parent / unit.lower() / "localities.csv"
        with path.open(encoding="utf-8") as stream:
            observed = [(int(r["sample"].rstrip("*")), float(r["value_cm"]))
                        for r in csv.DictReader(stream) if r["kind"] == "measurement"]
        values[unit] = dict(observed)
        assert len(values[unit]) == len(observed) == count
    folds = json.loads((design.OUT / "fits.json").read_bytes())["refits"]
    rows = {(r["job"], int(r["sample"])): r for r in read("predictions.csv")}
    assert len(rows) == 288
    for fold in folds:
        job = fold["job"]
        for i, _, cdf, _, median, low, middle, high in fold["predictions"]:
            row = rows.pop((job, i))
            z = log(values[job[:2]][i])
            assert abs(log(median) - middle) < 1e-9
            assert int(row["covered95"]) == (low <= z <= high) == (.025 <= cdf <= .975)
            assert abs(float(row["bed_log_abs"]) - abs(middle - z)) < 1e-9
            score = high - low + 40*max(0, low - z, z - high)
            assert abs(float(row["score95"]) - score) < 1e-8
    assert not rows


def test_masks_and_control_matches():
    cases, jobs = fits.contexts()
    assert len(jobs) == 22
    assert sum(bool(j.replay) for j in jobs) == 4
    assert len({j.name for j in jobs}) == 22
    assert all(not set(j.train) & set(j.test) for j in jobs)
    assert all(set(j.matched) <= set(j.test) for j in jobs)
    assert {len(j.matched) for j in jobs if j.unit == "U1"} == {12}
    assert {len(j.matched) for j in jobs if j.unit == "U2" and j.replay} == {17}
    assert all(set(j.matched) == design.T for j in jobs if not j.replay)
    for j, k in zip(jobs[6::2], jobs[7::2], strict=True):
        assert j.key == k.key and j.unit == "U1" and k.unit == "U2"
        assert j.train == k.train and j.test == k.test
        for i in j.train:
            a, b = [design.index(unit)[i] for unit in ("U1", "U2")]
            assert (a.lon, a.lat) == (b.lon, b.lat)
    assert cases["U1"]["engine_sha256"] == cases["U2"]["engine_sha256"] == fits.ENGINE


def test_proper_intervals_and_cdf():
    assert testbed.interval(1, 1, 2) == (1, 1)
    assert testbed.interval(3, 1, 2) == (1, 41)
    assert testbed.interval(-1, 1, 2) == (1, 81)
    with pytest.raises(ValueError):
        testbed.interval(1, 2, 1)
    rows = read("predictions.csv")
    assert len(rows) == 288
    for row in rows:
        lo = float(row["lower_cm"])
        hi = float(row["upper_cm"])
        m = float(row["observed_cm"])
        assert lo <= float(row["bed_cm"]) <= hi
        assert (lo <= m <= hi) == bool(int(row["covered95"]))
        assert (.025 <= float(row["cdf"]) <= .975) == bool(int(row["covered95"]))
        score = log(hi/lo)+40*max(0., log(lo/m), log(m/hi))
        assert float(row["score95"]) == pytest.approx(score, abs=2e-8)
        bias = log(float(row["bed_cm"])/m)
        assert float(row["bed_log_bias"]) == pytest.approx(bias, abs=2e-10)


def test_exact_fold_replays_and_all_rows():
    testbed.run()
    cases, jobs = fits.contexts()
    records = fits.bundle(None)["refits"]
    assert len(records) == len(jobs)
    for j, record in zip(jobs, records, strict=True):
        assert fits.validate(j, cases[j.unit], record) == "passed"
        if j.replay:
            block, = [b for b in cases[j.unit]["slots"] if f"{b['design']}-{b['fold']}" == j.replay]
            saved = {r[0]: r[1:] for r in block["forecasts"]}
            for row in record["predictions"]:
                source_id = design.index(j.unit)[row[0]].row_id
                assert row[1:5] == pytest.approx(saved[source_id], rel=1e-8, abs=1e-8)


def test_signed_aggregates_and_support():
    states = read("states.csv")
    paired = read("paired.csv")
    effects = read("effects.csv")
    assert len(states) == 26
    assert len(paired) == 449
    assert sum(bool(e["before"]) for e in effects) == 37
    assert sum(not e["before"] for e in effects) == 10
    for effect in effects:
        terms = [r for r in paired if r["study"] == effect["study"] and
                 r["addition"] == effect["addition"] and
                 (not effect["before"] or r["before"] == effect["before"])]
        assert len(terms) == int(effect["settings"])*int(effect["sites"])
        for metric in testbed.SCORES:
            assert float(effect[metric]) == pytest.approx(
                fmean(float(r[metric]) for r in terms), abs=1e-9)
    assert all(float(r[metric]) == 0 for r in paired if r["study"] == "same-mask"
               for metric in testbed.GEOMETRY)
    assert all(int(r["within250"]) == 0 for r in read("support.csv"))


def test_southwest_chart():
    from PIL import Image
    from benchmarks import st_vincent_southwest_plot as graphic

    with Image.open(graphic.PATH) as chart:
        assert chart.size == (2200, 1700)
        chart.verify()
    pairs = {(r["job"], r["sample"]) for r in read("predictions.csv")}
    for key in (graphic.CONTROL, graphic.ADDED):
        for unit in ("U1", "U2"):
            assert {int(i) for job, i in pairs if job == unit+"-"+key} == design.T
