"""Cross-check the wrapped policy against the separately recorded pre-fit masks."""

import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.wrapped_angular import wrapped_records
from benchmarks.wrapped_angular.catalogue import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.core.validation import automatic_buffer, InsufficientNestedSupport
from src.empirical_isopach.models.wrapped_angular import validation as v
from src.empirical_isopach.models.wrapped_angular.report import validation_digest

ROOT = Path(__file__).resolve().parents[1] / "data"
MASKS = ROOT / "audits/spurr-1992/design/masks.csv"


def survey(month):
    path = ROOT / f"inputs/spurr-1992-{month}-mcgimsey-2001-fitting.csv"
    return path, *read_observations(path)


def opt_in(monkeypatch):
    monkeypatch.setattr(v, "dataset_record", lambda _: {"validation_design": v.OUTER_ONLY})


@pytest.mark.parametrize(
    "month,fraction,level,quadrants",
    [
        ("june", 0.5, "interval-assisted", [3]),
        ("august", 1.0, "measured", [0, 1]),
        ("september", 1.0, "measured", []),
    ],
)
def test_three_planned_comparisons(month, fraction, level, quadrants, monkeypatch):
    path, data, meta = survey(month)
    with pytest.raises(InsufficientNestedSupport):
        automatic_buffer(data)
    monkeypatch.setattr(v, "dataset_record", lambda _: None)
    with pytest.raises(InsufficientNestedSupport):
        list(v.partitions(data, meta, path))
    opt_in(monkeypatch)
    buffer, plan = v.buffer_plan(data, meta, path)
    assert buffer == plan["proposed_km"] * fraction
    assert plan["level"] == level
    assert all(not item["feasible"] for item in plan["nested_attempts"])
    assert [o["fraction"] for o in plan["outer_attempts"]] == [1.0, 0.5, 0.25, 0.0]
    assert plan["masks"]["distal-0"]["repeats"] == ([] if month == "september" else ["geographic-3"])
    with path.open() as f:
        names = {i: r["EvidenceID"] for i, r in enumerate(csv.DictReader(f), 2)}
    with MASKS.open() as f:
        frozen = {
            r["design"] + "-" + r["fold"]: r
            for r in csv.DictReader(f)
            if r["month"] == month and float(r["fraction"]) == fraction and r["design"] in v.DESIGNS
        }
    assert frozen.keys() == plan["masks"].keys()
    for design in v.DESIGNS:
        active = []
        for k, train, test in v.partitions(data, meta, path, design):
            key = f"{design}-{k}"
            before = frozen[key]
            now = plan["masks"][key]
            assert buffer == pytest.approx(float(before["buffer_km"]), abs=5.1e-7)
            for field in ["train", "test", "excluded"]:
                assert sorted(names[i] for i in now.get(field, [])) == sorted(before[field].split())
            assert now["test"] == test.row_ids.tolist()
            if train is not None:
                assert now["status"] in ("measured", "interval-assisted")
                assert now["train"] == train.row_ids.tolist()
                active.append(k)
            else:
                assert now["status"] in ("empty-test", "insufficient-training")
        assert active == {"geographic": [0, 1, 2, 3], "quadrants": quadrants, "distal": [0]}[design]
    translated = replace(data, log_value=data.log_value - 8, interval_log_upper=data.interval_log_upper - 8)
    assert v.buffer_plan(translated, meta, path) == (buffer, plan)
    assert validation_digest(plan) == validation_digest(json.loads(json.dumps(plan)))
    altered = json.loads(json.dumps(plan))
    altered["masks"]["geographic-1"]["test"].pop()
    assert validation_digest(plan) != validation_digest(altered)


def test_support_does_not_promote_thresholds_or_linked_samples():
    _, data, _ = survey("june")
    measured = np.flatnonzero(~data.censored)
    ranges = np.flatnonzero(data.interval)
    six = data.subset(measured[:6])
    assert v._support(six, data, [])["status"] == "measured"
    four = data.subset(np.r_[measured[:4], ranges[:2]])
    assert v._support(four, data, [])["status"] == "interval-assisted"
    three = replace(four, reported_minimum=np.arange(6) == 0)
    assert v._support(three, data, [])["status"] == "insufficient-training"
    ceilings = replace(four, interval_log_upper=None, lower_censored=None)
    assert v._support(ceilings, data, [])["distinct_two_sided"] == 4
    duplicate = four.subset([0, 1, 2, 3, 4, 4, 4])
    assert v._support(duplicate, data, [])["status"] == "insufficient-training"
    line = replace(four, xy=np.stack([np.arange(6)] * 2, axis=1))
    assert v._support(line, data, [])["status"] == "insufficient-training"
    linked = v._support(six, data, [six.row_ids[:2].tolist()])
    assert linked["status"] == "insufficient-training"
    assert linked["linked_not_counted"] == six.row_ids[:2].tolist()


def test_no_feasible_plan_is_a_failure(monkeypatch):
    path, data, meta = survey("june")
    opt_in(monkeypatch)
    with pytest.raises(ValueError, match="Insufficient independent support"):
        v.buffer_plan(data.subset(np.arange(6)), meta, path)
    # Other errors, such as fewer distinct positions than folds, propagate intact.
    with pytest.raises(ValueError, match="n_folds"):
        v.buffer_plan(data.subset(np.arange(3)), meta, path)


def test_registered_nested_packets_keep_all_partition_memberships(monkeypatch):
    # Check the complete previous corpus, including linked Millennium localities.
    opt_in(monkeypatch)
    n = 0
    for record in wrapped_records(datasets()):
        path = record["path"]
        data, meta = audited_data(path)
        if record.get("validation_design") == v.OUTER_ONLY:
            continue
        assert automatic_buffer(data) == v.buffer_plan(data, meta, path)
        archived = json.loads((result_home(record) / "partitions.json").read_text())
        current = {
            f"{d}-{k}": (tr.row_ids.tolist(), te.row_ids.tolist())
            for d in v.DESIGNS
            for k, tr, te in v.partitions(data, meta, path, d)
            if tr is not None and len(tr.xy) and len(te.xy)
        }
        assert current == {k: (o["train"], o["test"]) for k, o in archived.items()}
        n += 1
    assert n >= 29
