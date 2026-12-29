"""Disjoint sparse-bed accounting and segmented joint development fits."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, read_phases
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.joint_sps import evidence, fit, known, review
from src.empirical_isopach.joint_sps.templates import EXCESS


def register(complete="complete"):
    labels = ["A", "B", "C", "B+C", "A+B", "A", "B", "A", "X"]
    sections = ["one"] * 3 + ["two", "three", "four", "four", "five", "six"]
    rows = tuple(Reading(str(i), s, name, "phase_subset" if "+" in name else "single_phase",
                         "certain", (1.,), complete)
                 for i, (s, name) in enumerate(zip(sections, labels, strict=True)))
    d = Observations(np.zeros((9, 2)), np.log([5., 2., 4., 7., 6., 2., 1., 4., 1.]),
                     [0, 0, 1, 0, 0, 1, 0, 0, 0], np.zeros(9), np.arange(9),
                     lower_censored=[0, 0, 0, 0, 0, 1, 0, 0, 0],
                     interval_log_upper=[np.nan]*5 + [np.log(5.)] + [np.nan]*3,
                     reported_minimum=[0, 0, 0, 1, 0, 0, 0, 0, 0])
    return PhaseTable(d, rows, (0., 0.), "example")


def test_sparse_endpoints_preserve_missing_members_and_aliases():
    b = known.inventory(register(), ("A",))
    assert b.labels == ("B", "C")
    assert b.deferred == ("X",)
    assert b.sections == ("one", "two", "four")
    np.testing.assert_allclose(np.exp(b.data.log_value), [2., 7., 1.])
    np.testing.assert_allclose(np.exp(b.data.interval_log_upper), [6., np.nan, 4.])
    assert b.data.reported_minimum.tolist() == [False, True, False]
    assert known.inventory(register("partial"), ("A",)).data.reported_minimum[-1]
    # No double ownership when the pooled package already contains B.
    assert known.inventory(register(), ("A+B",), exclude=("C",)).labels == ()
    assert "X" in known.inventory(register(), ("A",), confirmed=("X",)).labels


def test_mixed_and_direct_rows_share_one_location_weight():
    t = register()
    b = known.inventory(t, ("A", EXCESS))
    extras = b.extra(("A", EXCESS))
    assert extras[4][0] == (0, 1)
    assert extras[1][0] == (1,)
    assert b.extra(("A",)) == {}
    from types import SimpleNamespace
    components = [SimpleNamespace(owner=o) for o in ("A", EXCESS)]
    blocks = list(fit._blocks(t, reduce_sections(t), components, extra=extras))
    assert sum(np.sum(args[2]) for args in blocks) == pytest.approx(1.)
    obs, group, _, side, _ = blocks[0]
    assert any(s == 1 and g == ((0, 1),) for s, g in zip(side, group, strict=True))
    assert obs.reported_minimum.sum() == 1


def test_remainder_carries_a_floor_once_and_no_map_still_consumes_room():
    z = np.log([[4., 2.], [4., 7.]])
    floor = np.log(5.)
    calc = evidence._ceiling(["x", "y"], {s: [((1,), floor)] for s in ("x", "y")}, 2)
    total, derivative = calc(z)
    np.testing.assert_allclose(np.exp(total), [9., 11.])
    np.testing.assert_allclose(derivative, [[4/9, 0.], [4/11, 7/11]])
    total, derivative = evidence._ceiling(["x"], {"x": [((), floor)]}, 1)(z[:1, :1])
    assert np.exp(total[0]) == pytest.approx(9.)
    assert derivative[0, 0] == pytest.approx(4/9)


def case(slug):
    record = next(r for r in datasets() if r["slug"] == slug)
    return read_phases(data_directory() / record["phases_file"])


def test_okmok_disjoint_pool_no_excess_and_volume_conservation():
    t = case("okmok-ii")
    sec, _, base, joint, _ = evidence.reconstruct(t, resolution=(161, 240))
    model, b, status = known.complete(t, sec, base, joint)
    assert status == "conditional pool" and b.labels == ("A1", "A2")
    assert EXCESS not in model.owners and known.POOL not in joint.owners
    assert model.owners.count(known.POOL) == 1
    assert len(b.floors()) == 6 and len(b.sections) == 19
    assert b.floors()["OK-A01"] == pytest.approx(np.log(114.))
    component = model.components[-1]
    assert component.volume() == pytest.approx(review.quadrature(component), rel=1.e-3)
    assert model.volume_km3 == pytest.approx(sum(model.volumes.values()))
    r = next(r for r in known.accounting(model, b) if r["section"] == "OK-A01")
    assert r["reserved_sum_cm"] == pytest.approx(r["map_sum_cm"] + r["deficit_cm"])
    few = replace(b, data=b.data.subset([0, 3]))
    assert known._pool(joint, few, t, sec)[0] is None


def test_existing_excess_has_no_second_carrier():
    t = case("fuji-1707")
    sec, _, base, joint, _ = evidence.reconstruct(t, resolution=(161, 240))
    model, b, status = known.complete(t, sec, base, joint)
    assert status.startswith("shared remainder") and b.floors()
    assert model.owners == joint.owners
    assert model.named_km3 == joint.named_km3
    assert all(r["carrier"] == EXCESS for r in known.accounting(model, b))


def test_mixed_plus_unmapped_observations_do_not_spend_remainder_twice():
    t = register("partial")
    rows = list(t.readings)
    rows[3] = replace(rows[3], section="three", phases="C", scope="single_phase")
    t = replace(t, readings=tuple(rows))
    reduce_sections(t)
    b = known.inventory(t, ("A", EXCESS))
    extra = b.extra(("A", EXCESS))
    assert extra[3][0] == (1,)
    assert np.exp(extra[3][1]) == pytest.approx(7.)
    assert extra[4][0] == (0, 1)
    assert np.exp(extra[4][1]) == pytest.approx(13.)
    with pytest.raises(ValueError):
        known.inventory(t, ("A", known.POOL))
