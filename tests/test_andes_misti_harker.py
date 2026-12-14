"""Test plot consistency without redistributing the C100 diagrams."""
from collections import Counter
import copy

import numpy as np
import pytest

from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_colours as colour
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_harker as ht
from benchmarks import andes_misti_residuals as ink


def test_registered_square_compositions():
    ht.run()
    stats = geo.read(ht.OUT/"statistics.csv")
    summary = {r["case"]: r for r in stats if r["series"] == "all"}
    assert int(summary["dry"]["any_quarter"]) == 512
    assert int(summary["raw"]["any_quarter"]) == 137
    assert int(summary["FeO"]["any_quarter"]) == 500
    centres = {r["symbol"]: r for r in geo.read(ht.OUT/"recurrences.csv")}
    assert float(centres["M4"]["silica_two_lo"]) > 66.60
    assert float(centres["M4"]["silica_two_hi"]) < 66.73
    assert 99.9 < float(centres["M4"]["total_without_Mn"]) < 99.93
    assert centres["M4"]["assigned"] == ""
    fits = geo.read(ht.OUT/"comparisons.csv")
    for r in fits:
        if r["symbol"] == "M4":
            assert int(r["beyond_half"]) >= 1
        elif r["case"] == "dry" and r["minimax_rank"] == "1":
            assert r["id"] == centres[r["symbol"]]["assigned"]
            assert float(r["worst"]) < 2


def test_exclusive_ink_disagrees_with_simple_id_rule():
    colour.run()
    votes = list(colour.tally(geo.read(ht.OUT/"projections.csv")))
    flags = {r["id"]: r["majority"] for r in votes}
    assert flags[ch.SW] == "younger" and flags[ch.SE] == "older"
    assert flags["MIS-VR21-021A"] == "older"
    assert flags["33t-MST-R22-038D"] == "younger"
    assert flags["MIS-VR21-004I"] == ""


def test_interval_packing_and_hidden_ordinate():
    frame = ht.Frame("a", 0., 1., 0., -1.)
    pt = lambda x, y: ink.support(frame, x, y, "older", 2)
    pair = [pt(0, 4), pt(36, 46)]
    assert len(ink.combined(pair, 2)) == 1
    pair[1] = pt(36, 47)
    assert len(ink.combined(pair, 2)) == 2
    assert len(ink.horizontal(pair)) == 1
    pair.append(pt(90, 4))
    assert len(ink.combined(pair, 2)) == 3
    assert len(ink.horizontal(pair)) == 2
    px = np.asarray([[0, 0], [1, 2], [3, 5]])
    centre = np.asarray([[18000, 21000]])
    assert ink.additional(px, centre).ravel().tolist() == [1999, 999, -1001]


def test_released_witnesses_reject_tampering():
    ink.run()
    proofs = {key: geo.read(ink.OUT/(key+".csv")) for key in ("bounds", "witnesses")}
    reported = {(r["case"], int(r["additional_px"])): int(r["xy_lower"])
                for r in proofs["bounds"] if r["selection"] == "all"}
    assert [reported["dry", n] for n in ink.MARGINS] == [4, 3, 2, 2]
    assert reported["dry_closed_or_converted", 2] >= 3
    assert Counter(int(r["xy_lower"]) for r in proofs["bounds"]
                   if r["case"] == "omit") == {4: 56, 3: 8}
    changed = copy.deepcopy(proofs)
    changed["witnesses"][0]["x"] = "0"
    with pytest.raises(ValueError):
        ink.verify_witnesses(changed)
