"""Identity, checkpoint, role and failure controls with manufactured inputs."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_component_archive as archive
from benchmarks.wrapped_angular import calibration_component_inputs as inputs
from benchmarks.wrapped_angular import calibration_component_precision as precision


def test_all_earlier_sources_and_role_types():
    protocol = archive.protocol()
    roster = inputs.rows(inputs.HERE/"roster.csv")
    assert protocol["study"]["protocol"]["PLAN.md"] == inputs.PLAN
    assert len(set(a["evidence_id"] for a in roster)) == 76
    assert sum(a["review_group"] == "PPF" and a["role"] == "test_minimum" for a in roster) == 4
    assert all(a["review_group"] == "PPF" and a["source_class"] == "Plinian component"
               for a in roster if a["role"] == "shift")
    assert sum(a["role"] == "test_measurement" for a in roster) == 21


def artificial():
    keys = [str(k) for k in range(2, 282)]
    training = set(range(2, 33))
    test = set(range(33, 38)) | set(range(57, 78))
    data = [dict(EvidenceID=k, Kind="measurement", Reported_lower_limit_cm="2" if int(k) < 57 else "",
                 Thickness="2") for k in keys[:220]]
    ids = []
    for k in keys:
        ppf = 2 <= int(k) <= 26 or 33 <= int(k) <= 36 or 38 <= int(k) <= 56
        ids.append(dict(id=k, kind="lower_limit", accepted_id=k, value_cm="2",
                        review_group="PPF" if ppf else "other",
                        source_class="Plinian component" if ppf else "fixed"))
    cross = [dict(row_id=k, evidence_id=k, fold="3", distal=str(int(int(k) < 78))) for k in keys[55:197]]
    return data, ids, cross, training, test


def test_mixed_roles_and_target_conflict():
    rows, distal = inputs.select(*artificial())
    assert len(rows) == 76 and len(distal) == 21
    assert [a["row_id"] for a in rows if a["role"] == "shift"] == list(range(2, 27))
    for part, key, value in ((1, "source_class", "other"), (2, "fold", "1"),
                             (0, "Thickness", "3"), (2, "evidence_id", "58")):
        args = artificial()
        args[part][0][key] = value
        with pytest.raises(ValueError):
            inputs.select(*args)


def mock_draws():
    pairs = precision.PAIRS[0]
    labels = archive.checks.LABELS
    count = np.zeros(labels, "<i4")
    count[0] = 2*pairs
    raw = precision.aggregate(np.ones((2, pairs)), np.full((2, pairs, 21), .3))
    info = dict(route=0, node=0, shift=0., pairs=pairs, block=precision.BLOCK, labels=labels, mean_ratio=1.,
                cumulative_error=0., event_error=0., ratio_error=0., density_error=0., max_log_ratio=0.,
                normalizer_error=0., sampled_labels=1, sampled_groups=1, log_normalizer=.1)
    for k in ("cdf", "log_mass", "sampled_labels", "sampled_log_ratios", "sampled_values"):
        info[k+"_sha256"] = sha256(k.encode("ascii")).hexdigest()
    return raw, info, count


def test_resume_one_complete_node(tmp_path, monkeypatch):
    record = mock_draws()
    monkeypatch.setattr(archive.sampling, "sample", lambda *args: record)
    args = (tmp_path, "campaign", "groups", (0, 0), np.zeros(21))
    first = archive.checkpoint(*args, members=[object()])
    second = archive.checkpoint(*args, members=None)
    assert first[1] == second[1]
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[2], second[2])
    with pytest.raises(ValueError):
        archive.checkpoint(tmp_path, "other", *args[2:], members=None)
    (tmp_path/"node-0-00.npz").write_bytes(b"incomplete")
    with pytest.raises(ValueError):
        archive.checkpoint(*args, members=None)


def test_damaged_block_withheld(tmp_path):
    raw, info, count = mock_draws()
    for key, value in (("mean_ratio", .2), ("node", 2), ("normalizer_error", None), ("ratio_error", .001)):
        with pytest.raises(ValueError):
            archive.checks.packet(0, 0, dict(info, **{key: value}), raw, count)
    (tmp_path/"failure.json").write_text("{}")
    with pytest.raises(ValueError, match="Unresolved"):
        archive.load(tmp_path)
    with pytest.raises(ValueError, match="Resume"):
        archive.run(Path(), Path(), tmp_path, True)
    archive.install(tmp_path/"a", b"1")
    with pytest.raises(ValueError):
        archive.install(tmp_path/"a", b"2")
    assert (tmp_path/"a").read_bytes() == b"1"
