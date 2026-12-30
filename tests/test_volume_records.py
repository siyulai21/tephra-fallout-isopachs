"""Fast, offline release checks including mismatches and a CDF crossing."""

import json
import math
import shutil

import pytest

from benchmarks.wrapped_angular import volume_records as records


def test_independent_release(di_vito_replay):
    assert records.audit() == (
        {"below": 24, "above": 2, "unresolved": 1},
        {"none": 20, "log_q975": 7},
    )


def test_separate_tail_comparison_from_crossing():
    rows = records.table(records.STUDY / "replication" / "intervals.csv", 189, "target")

    def pair(k):
        return [rows["enco", "local-direction", prior, k] for prior in ("original", "large")]

    for k in ("log_q025", "log_q500"):
        p, q = pair(k)
        assert float(p["upper"]) < float(q["lower"])
    p, q = pair("log_q975")
    assert float(p["lower"]) > float(q["upper"])
    p, q = pair("gt100")
    assert float(p["lower"]) < float(q["upper"]) and float(q["lower"]) < float(p["upper"])
    ref = rows["enco", "local-direction", "reference", "gt100"]
    assert float(ref["lower"]) < 0.025 < float(ref["upper"])
    # Neither crossing at the threshold nor a point estimate resolves the test.
    assert float(ref["estimate"]) < 0.025 < float(ref["pilot"])
    assert sum(float(row["estimate"]) == 0 for row in rows.values() if row["target"] == "gt_earth") == 13
    assert sum(row["contains_pilot"] == "False" for row in rows.values()) == 19


def test_inversion_corruption_rejected():
    root = records.STUDY / "replication"
    key = ("enco", "local-direction", "reference")
    row = records.table(root / "intervals.csv", 189, "target")[key + ("gt100",)]
    main, old = [
        records.table(p / "estimates.csv", 162, "stream", "resolution")[key + ("all", "final")]
        for p in (root, root.parent)
    ]
    records.pair(row, main, old)
    for change in [
        dict(side="above"),
        dict(lower="0.025"),
        dict(left_reject_margin="-0.001"),
        dict(right_inner="0.026"),
        dict(contains_pilot="False"),
    ]:
        with pytest.raises(ValueError, match="enco-local-direction-reference-gt100"):
            records.pair({**row, **change}, main, old)


def test_log_tail_is_checked_even_when_linear_probability_underflows():
    data = records.table(records.STUDY / "replication" / "estimates.csv", 162, "stream", "resolution")
    rows = [data[("caulle", "local-direction", "small") + run] for run in records.RUNS]
    assert math.exp(float(rows[0]["log_gt_earth"])) == 0
    records.pooling(rows)
    rows[0]["log_gt_earth"] = "-1000"
    with pytest.raises(ValueError, match="gt_earth"):
        records.pooling(rows)


def test_mislabelled_stream_cannot_replace_a_missing_one(tmp_path, di_vito_replay):
    stem = "enco-local-direction"
    out = tmp_path / "replication" / "draws"
    out.mkdir(parents=True)
    (tmp_path / "draws").mkdir()
    for path in (records.STUDY / "draws").glob(stem + ".*"):
        shutil.copyfile(path, tmp_path / "draws" / path.name)
    for path in (records.STUDY / "replication" / "draws").glob(stem + "-*"):
        shutil.copyfile(path, out / path.name)
    args = (
        tmp_path,
        0,
        "enco",
        0,
        "local-direction",
        records.digest(records.BASE / "data" / "inputs" / records.CASES["enco"]),
    )
    records.bundle(*args)
    receipt = out / (stem + "-2.json")
    raw = json.loads(receipt.read_bytes())
    raw["seed"][-1] = 1
    receipt.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="local-direction-2"):
        records.bundle(*args)
