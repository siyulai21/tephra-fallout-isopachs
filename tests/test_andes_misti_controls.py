from fractions import Fraction

import numpy as np
import pytest

from benchmarks import andes_misti_controls as ctl
from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_tas as tas


def test_convex_witnesses_need_two_bounds():
    f = Fraction
    d = ctl.SCALE
    # End points have equal signed mismatch in the second coordinate.
    ratios = [[f(-1, 2), f(1, 9)], [f(1, 2), f(1, 9)]]
    assert ctl.bounds(ratios, [d//2, d//2], [0, d]) == (d//9, d//9+1)
    with pytest.raises(ValueError):
        ctl.bounds(ratios, [d//2, d//2], [0, -d])
    with pytest.raises(ValueError):
        ctl.bounds(ratios, [d, 0], [0, d])
    with pytest.raises(ValueError):
        ctl.bounds(ratios, [d+1, -1], [0, d])


def test_critique_replay_and_binding_oxide():
    ctl.run()
    records = geo.read(ctl.OUT/"mixture.csv")
    grouped = {r["id"]: r for r in records if r["omit_field"] == "none"}
    assert len(records) == 28 and len(grouped) == 4
    for code in [ch.SW, ch.SE]:
        row = grouped[code]
        assert int(row["v_P2O5"]) == -ctl.SCALE
        assert int(row["w_MI15-21"]) == ctl.SCALE
        assert int(row["lower"])/ctl.SCALE > .23
    assert int(grouped[ch.SW]["lower"])/ctl.SCALE > .33


def test_trace_winner_depends_on_subset():
    rows = geo.read(ctl.OUT/"subsets.csv")
    assert len(rows) == 120*3*13
    all_panels = [r for r in rows if r["panel"] == "trace" and r["membership"] == "available"]
    wins = [r for r in all_panels if r["reference"] == "all" and r["first"] == ch.SE]
    assert len(wins) == 17
    assert all("Rb" not in r["elements"].split() for r in wins)
    held = [r for r in all_panels if r["reference"].startswith("omit_")
            and r["elements"].split() == ch.IMMOBILE]
    assert len(held) == 6 and all(r["first"] == ch.SE for r in held)


def test_name_recognition_has_imperfect_controls():
    controls = geo.read(ctl.OUT/"named.csv")
    for group, n, hits in [("major", 24, 7), ("trace", 12, 2), ("immobile", 24, 6)]:
        rows = [r for r in controls if r["panel"] == group and r["state"] == "tested"
                and r["bed"] != "unresolved_SW_SE"]
        assert len(rows) == n
        assert sum(int(r["rank"]) == 1 for r in rows) == hits


def test_tas_readback_retains_disagreements():
    tas.run()
    rows = geo.read(tas.OUT/"diagram.csv")
    dry = [row for row in rows if row["basis"] == "dry"]
    assert len(dry) == 64 and all(int(row["any_quarter"]) for row in dry)
    assert sum(int(row["same_quarter"]) for row in dry) == 62
    assert sum(int(row["same_half"]) for row in dry) == 63
    assert {r["id"] for r in dry if r["field"] == "trachydacite"} == {"33t-MST-R22-031A"}
    assert tas.classify(65, 6.2) == "dacite"
    assert tas.classify(73, 7.5) == "rhyolite"
    assert all(np.isfinite(float(r["older_px"])) for r in rows)


def test_angle_and_oxide_conventions_preserve_unmatched_square():
    from benchmarks import andes_misti_axes as ax
    ax.run()
    held = {r["case"]: r for r in geo.read(ax.OUT/"performance.csv") if r["role"] == "isolated"}
    assert len(held) == 8
    assert float(held["FeO"]["dx_median"]) < 2 < float(held["translate"]["dx_median"])
    assert 16 < float(held["dry"]["dx_median"]) < 17
    high, middle = sorted(
        (r for r in geo.read(ax.OUT/"matched.csv")
         if r["case"] == "FeO" and r["view"] == "all_centroid"), key=lambda r: r["group"])
    assert high["group"] == "high" and int(high["unique_5"]) == 16
    assert middle["group"] == "middle" and int(middle["unique_10"]) == 4
    m4 = [r for r in geo.read(ax.OUT/"centres.csv") if r["symbol"] == "M4"]
    assert all(not r["assigned_10"] for r in m4 if r["case"] == "FeO")
