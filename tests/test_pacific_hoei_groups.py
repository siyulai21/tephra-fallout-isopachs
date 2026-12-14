"""Independent interval construction for the frozen Hōei label comparison."""
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import pacific_hoei_groups as groups
from benchmarks.european_airfall import read_csv


def table(name):
    return read_csv(groups.OUTPUT/(name+".csv"))


def test_registration_and_group_replay():
    outputs = groups.build()
    for path, data in outputs.items():
        assert path.read_bytes() == data
    receipt = json.loads(outputs[groups.OUTPUT/"provenance.json"])
    assert receipt["registration"] == "f706d56a71929187d39193121a1591d05658a0a3"
    assert receipt["sources_sha256"]["PROTOCOL.md"] == "10fdec7b0a72ca6f7dd844165115d9b7031916897c201972949fcddca6253f15"
    assert receipt["outputs_sha256"] == {p.name: sha256(b).hexdigest() for p, b in outputs.items() if p.suffix == ".csv"}
    assert [(r["maximum"], r["ties"]) for r in table("preliminary")] == [("31", "6"), ("33", "36"), ("30", "36")]


def test_group_counts_and_colocated_amounts():
    data = table("groups")
    assert len(data) == 45 and len({r["loc_id"] for r in data}) == 27
    assert sum(int(r["copies"]) for r in data) == 139
    assert {r["kind"] for r in data if r["literal_matches"] == "True"} == {"Roman"}
    assert [r["group"] for r in data if r["literal_valid"] == "False"] == ["36", "39"]
    assert [r["loc_id"] for r in data if r["kml_exceeds"]] == ["13", "15", "16", "20", "22", "38"]
    assert all(r["kml_exceeds"] == r["plot_exceeds"] for r in data)
    assert [r["spelling"] for r in data if r["reversed"] == "True"] == ["(q-l:45)", "(f-c:18)", "(q-h:25)"]
    original = groups.sources()
    original[15]["I"] = "kg/m^2"
    with pytest.raises(ValueError, match="inventory"):
        groups.groups(original)


def direct(g, assignment, complete):
    """Spell the assignment once per lower-case level. Ignore endpoint optimisation."""
    letters = dict(assignment)
    word = "".join(letters[c] for c in groups.LEVELS)
    first, last = sorted(g.endpoints)
    bare = word[first:last+1]
    visible = "".join(dict.fromkeys(bare.replace("J", "")))
    if complete and (set(word[:first]) | set(word[last+1:])) & set(bare):
        return False
    return visible == g.occupied


@pytest.mark.parametrize("units,n", [(groups.PHASES, 74613), (groups.UNITS, 170544)])
def test_scalar_projection_and_all_optimal_assignments(units, n):
    observed = [g for g in groups.groups(groups.sources()) if g.lower]
    lo, hi = groups.partitions(units)
    assert lo.shape == hi.shape == (n, len(units))
    assert np.all(lo[:, 1:] == hi[:, :-1]+1)
    indices = np.linspace(0, n-1, 37, dtype=int)
    for method in ("complete", "partial"):
        batch = groups.agreements(observed, units, (lo[indices], hi[indices]), method)
        for col, index in enumerate(indices):
            cm = {c: unit for unit, a, b in zip(units, lo[index], hi[index], strict=True)
                  for c in groups.LEVELS[a:b+1]}
            assert batch[:, col].tolist() == [direct(g, cm, method == "complete") for g in observed]
        winners = [r for r in table("winners") if r["names"] == units and r["method"] == method]
        assert len({r["assignment"] for r in winners}) == len(winners)
        for row in winners:
            bins = [block.split("=") for block in row["assignment"].split()]
            assert "".join(u for u, _ in bins) == units and "".join(s for _, s in bins) == groups.LEVELS
            cm = {c: u for u, chars in bins for c in chars}
            dropped = [str(g.number) for g in observed if not direct(g, cm, method == "complete")]
            assert dropped == row["conflicts"].split()
            assert len(observed)-len(dropped) == int(row["matched"])


def test_ties_exceptions_and_held_out_scores():
    rows = table("scores")
    assert [int(r["maximum"]) for r in rows] == [33, 16, 19, 36, 18, 22, 27, 14, 15, 33, 17, 19]
    assert [int(r["ties"]) for r in rows] == [6, 6, 6, 36, 36, 36, 6, 12, 6, 36, 36, 36]
    assert all(int(r["maximum"]) < int(r["observations"]) for r in rows)
    support = [r for r in table("support") if r["names"] == groups.PHASES]
    assert [r["group"] for r in support if r["method"] == "complete" and r["supports"] == "0"] == [
        "12", "14", "24", "26", "33"]
    assert [r["group"] for r in support if r["method"] == "partial" and r["supports"] == "0"] == ["26", "33"]
    assert {r["agreeing_blocks"] for r in support if r["loc_id"] == "15"} == {"HI", "KL"}
    test = [r for r in table("held-out") if r["loc_id"] == "15" and r["names"] == groups.PHASES]
    assert len(test) == 2 and all((r["held_min"], r["held_max"]) == ("2", "2") for r in test)


def test_group_overlap_and_j_asymmetry():
    station = {r["loc_id"]: r for r in table("stations")}
    assert station["15"]["plot_J_cm"] == "20.00372"
    assert station["15"]["cell_sum"] == "50" and station["15"]["distinct_sum"] == "25"
    assert station["15"]["hypothetical_plot_plus_groups"] == "170.891683"
    assert not station["33"]["plot_letters"] and station["33"]["plot_excluded"]
    overlapping = table("plot-intersections")
    assert len(overlapping) == 13 and len({r["loc_id"] for r in overlapping}) == 6
    assert [(r["loc_id"], r["phase"]) for r in overlapping if r["observed_panel"] == "False"] == [("26", "J")]
    assert [(r["loc_id"], r["phase"]) for r in overlapping if r["exceeds_group"] == "True"] == [("36", "H")]
    assert next(r["figure5_x"] for r in overlapping if r["loc_id"] == "36" and r["phase"] == "H") == "120"
