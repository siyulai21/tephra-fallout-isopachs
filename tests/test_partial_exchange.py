"""Use decimal sums of archived site scores independent of the comparison implementation."""

import csv
from decimal import Decimal
import gzip
import json

import pytest

from benchmarks.wrapped_angular import partial_exchange as worker
from benchmarks.wrapped_angular import partial_exchange_report as report


def test_the_four_masks_include_only_the_two_declared_stations():
    ids = list(range(2, 208))
    common = [i for i in ids if i not in (96, 115)][:153]
    probes = [i for i in ids if i not in (96, 115) and i not in common]
    geo = common + [115], probes + [96]
    out = common + [96], probes + [115]
    conditions = list(worker.sets(ids, geo, out))
    assert len(conditions) == 4
    for name, train, test in conditions:
        assert train == sorted(train) and set(train) - set(common) == set(report.SETS[name])
        assert set(common) <= set(train)
        assert test == probes
    with pytest.raises(ValueError):
        list(worker.sets(ids, geo, geo))
    with pytest.raises(ValueError):
        list(worker.sets(ids, geo, (out[0], out[1][:-1])))


def test_receipts_and_rendered_tables():
    tables = report.make(report.HERE / "records")
    for name, count in (("overview", 16), ("effects", 6), ("controls", 8), ("sites", 816)):
        file = name + ".csv"
        assert tables[file] == (report.HERE / file).read_bytes()
        assert len(tables[file].splitlines()) == count + 1


def test_independent_means_and_conditional_effects():
    source = report.HERE

    def read(name):
        with (source / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    values = {}
    for path in (source / "records").glob("*.json.gz"):
        x = json.loads(gzip.decompress(path.read_bytes()), parse_float=Decimal)["data"]
        i, p = x["identity"], x["result"]["predictions"]
        assert len(p["score"]) == 51
        values[i["fold"], i["law"]] = (
            sum(p["score"]) / 51,
            sum(abs(y - m) for y, m in zip(p["observed"], p["bed"], strict=True)) / 51,
        )
    assert len(values) == 16
    for r in read("overview.csv"):
        mean, error = values[r["include"], r["law"]]
        assert abs(mean - Decimal(r["log_score"])) < Decimal("1e-9")
        assert abs(error - Decimal(r["abs_log_error"])) < Decimal("1e-9")
    for r in read("effects.csv"):
        j = int(r["metric"] == "error_reduction")

        def gain(arm):
            return (-1) ** j * (values[arm, r["law"]][j] - values[arm, "point"][j])

        def same(name, value):
            assert abs(value - Decimal(r[name])) < Decimal("1e-9")

        for a, b in (("jd1", "jd21"), ("jd21", "jd1")):
            same(a + "_alone", gain(a) - gain("neither"))
            same(a + "_given_" + b, gain("both") - gain(b))
            same("interaction", (gain("both") - gain(b)) - (gain(a) - gain("neither")))
        same("both_minus_neither", gain("both") - gain("neither"))


def test_reject_changed_prediction_even_with_new_hash():
    name, law, info, original, rows = next(
        r for r in report.design() if r[0] == "jd21" and r[1] == "threshold"
    )
    x = json.loads(gzip.decompress((report.HERE / "records" / (name + "-" + law + ".json.gz")).read_bytes()))
    x["data"]["result"]["predictions"]["bed"][0] += 1e-5
    raw = report.arch.canonical
    with pytest.raises(ValueError, match="Invalid receipt"):
        report.check(raw(x), info, original, rows)
    x["sha256"] = report.arch.digest(raw(x["data"]))
    with pytest.raises(ValueError, match="Failed control prediction"):
        report.check(raw(x), info, original, rows)
