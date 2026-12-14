from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import pelee_may_shore as shore
from benchmarks import pelee_shore_review as cards


def test_classification_edges():
    a = np.array([[255, 254, 255], [255, 253, 255], [252, 252, 252], [248, 248, 248],
                  [247, 247, 247], [60, 60, 60], [59, 59, 59], [184, 196, 194],
                  [184, 197, 194], [130, 87, 190]], dtype=np.uint8)
    assert shore.classify(a) == "WXXXGGXGXX"


def test_unique_directional_brackets():
    assert shore.transitions("W"*37 + "G"*38) == [-8]
    assert shore.transitions("W"*37 + "X" + "G"*37) == [0]
    assert shore.transitions("W"*37 + "XX" + "G"*36) == []
    assert shore.transitions("G"*37 + "W"*38) == []
    assert shore.transitions("W"*4 + "G"*71) == []
    assert shore.transitions("W"*71 + "G"*4) == []
    assert shore.transitions("W"*5 + "G"*5 + "X"*55 + "W"*5 + "G"*5) == [-520, 520]
    with pytest.raises(ValueError, match="75"):
        shore.transitions("W"*20 + "G"*10)
    with pytest.raises(ValueError, match="75"):
        shore.transitions("W"*74 + "Z")
    assert shore.low_edge(np.array([1, 1])) == ("all_land", "")
    assert shore.low_edge(np.array([0, 0])) == ("all_water", "")
    assert shore.low_edge(np.array([0, 1, 0])) == ("multiple_or_reversed", "")
    assert shore.low_edge(np.array([1, 0, 1])) == ("multiple_or_reversed", "")
    assert shore.low_edge(np.array([0, 1, 1])) == ("single", -584)


def direct_edges(trace):
    """Independent exhaustive transition enumeration, including a one-cell gap."""
    shifts = []
    for k in range(5, len(trace) - 4):
        if trace[k-5:k] != "WWWWW":
            continue
        for m in (0, 1):
            if trace[k:k+m] == "X" * m and trace[k+m:k+m+5] == "GGGGG":
                shifts.append(-592 + 16*k - 8 + 8*m)
    return shifts


def test_fixed_profiles_with_direct_transition_recheck():
    payload, report = shore.outputs()
    assert sha256(payload).hexdigest() == cards.TRACE_SHA
    assert shore.REPORT.read_bytes() == report
    rows = cards.traces()
    assert len(rows) == 2017
    assert all(r["in_frame"] == "1" for r in rows)
    for r in rows:
        edges = direct_edges(r["trace"])
        assert list(map(int, r["transitions_m"].split())) == edges
        if r["geometry_ok"] == "1" and len(edges) == 1:
            assert int(r["map_minus_high_m"]) == edges[0]
            if r["low"] == "single":
                assert int(r["map_minus_low_m"]) == edges[0] - int(r["low_minus_high_m"])
        else:
            assert r["map_minus_high_m"] == r["map_minus_low_m"] == ""
    result = json.loads(report)
    assert result["all"]["status"] == {
        "high_geometry": 1013, "multiple_transitions": 3, "no_transition": 177, "single": 824}
    assert result["all"]["high"] == dict(n=824, signed_median_m=-40, abs_median_m=40,
                                           abs_p95_m=197.6, abs_max_m=504, worst=["P0785", "P1197"])
    assert result["all"]["low"]["n"] == 808
    assert result["volcano_northwest"]["high"]["abs_max_m"] == 104
    assert result["volcano_northwest"]["high"]["n"] == 70
    assert sha256(cards.FIGURE.read_bytes()).hexdigest() == cards.PANEL_SHA


def test_normal_orientation_and_sampling():
    stations, centres, normal = shore.normals()
    assert stations[0] == 125
    assert len(stations) == len(centres) == len(normal) == 2017
    assert np.all(np.diff(stations) == 250)
    assert np.allclose(np.linalg.norm(normal, axis=1), 1)
    assert np.array_equal(shore.OFFSETS, np.arange(-592, 593, 16))
    with pytest.raises(ValueError, match="outside"):
        cards.inspection(None, cards.ROOT / "private-copy")
