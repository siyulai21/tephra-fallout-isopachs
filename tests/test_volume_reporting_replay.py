"""Cold checks for the completed detection-limit comparison."""

import csv
from math import exp, expm1, log, log1p
from xml.etree import ElementTree

import pytest
import numpy as np

from benchmarks.wrapped_angular import volume_reporting_audit as replay
from benchmarks.wrapped_angular import volume_reporting_plot as plot
from benchmarks.wrapped_angular import volume_reporting_archive as archive


def test_packet_and_alternate_counts():
    archive.verify(replay.HERE)
    assert replay.audit(replay.HERE) == 4
    with (replay.HERE / "risks.csv").open(encoding="utf-8") as h:
        rows = [r for r in csv.DictReader(h) if r["report"] == "exact"]
    assert len(rows) == 36
    assert all(float(r["lo"]) <= float(r["analytic"]) <= float(r["hi"]) for r in rows)


def test_conditional_hermite_check():
    # Three survey pairs from batch zero of each layout, all 18 rules.
    assert replay.independent(replay.HERE, sample=True) == (324, 0, 0)


def test_separate_local_drift_from_original_identity(tmp_path):
    base = np.array([[1.0, -2.0]])
    count, worst = archive.compare(np.nextafter(base, 0.0), base)
    assert count == 2 and 0 < worst < 1e-12
    for bad in (base + 1e-9, base.ravel(), np.full_like(base, np.nan)):
        with pytest.raises(ValueError):
            archive.compare(bad, base)
    with pytest.raises(ValueError, match="Original fields"):
        archive.saved_fields(replay.HERE, {})
    (tmp_path / "fields.csv").write_bytes((replay.HERE / "fields.csv").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="field table"):
        archive.saved_fields(tmp_path, {})


def test_extreme_endpoints():
    # Closed forms at 1 and N do not use the reference beta quantile.
    target = 0.05 / (504 * 2)
    replay.binomial_tail(0, 0)
    replay.binomial_tail(1, -expm1(log1p(-target) / replay.N))
    replay.binomial_tail(replay.N, exp(log(target) / replay.N))
    with pytest.raises(ValueError):
        replay.binomial_tail(0, 1e-10)
    with pytest.raises(ValueError):
        replay.binomial_tail(1, target / (2 * replay.N))


def test_bits_cross_byte_and_condition_boundaries(tmp_path):
    x = next(replay.blocks(replay.HERE))
    r = x["truths"][0]
    d = r["decisions"]
    d["unresolved"] = [0, 7, 8, 1023, 1024]
    table = dict(replay.decisions(r))
    assert table[replay.KEYS[0]][1] == (1 << 1023) + (1 << 1016) + (1 << 1015) + 1
    assert table[replay.KEYS[1]][1] == 1 << 1023
    for bad in [[False], [1, 1], [-1], [len(table) * 1024]]:
        d["unresolved"] = bad
        with pytest.raises(ValueError, match="Bad index"):
            list(replay.decisions(r))
    d["wrong"] = ""
    with pytest.raises(ValueError, match="length"):
        list(replay.decisions(r))
    (tmp_path / "blocks.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="Missing block"):
        list(replay.blocks(tmp_path))


def test_figure_rebuild():
    data = plot.index(replay.HERE)
    assert len(data) == 36
    svg = plot.figure(data)
    assert svg == (replay.HERE / "reach.svg").read_bytes()
    assert ElementTree.fromstring(svg).tag == "{http://www.w3.org/2000/svg}svg"
