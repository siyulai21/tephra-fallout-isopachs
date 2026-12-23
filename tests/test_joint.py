"""Phase membership, bounds, identifiability and exact one-field reduction."""

import csv
import json

import numpy as np
import pytest

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.fitting import model_input
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import design, read_phases
from src.empirical_isopach.models import joint, joint_review


def register(tmp_path, rows):
    path = tmp_path / "source.csv"
    with path.open("w") as f:
        f.write("EvidenceID,SectionID,Lon,Lat,Thickness,Vent Lon,Vent Lat,Kind,Limit_cm,"
                "Lower_cm,Upper_cm,Phases,SequenceScope,PhaseAttribution,ThicknessCompleteness\n")
        csv.writer(f).writerows(rows)
    return path


def entry(i, section, label, y, x=1, lat=0, attribution="certain"):
    scope = ("cumulative_all" if label == "ALL" else
             "phase_subset" if "+" in label or "|" in label else "single_phase")
    return [i, section, x, lat, y, 0, 0, "measurement", "", "", "", label, scope, attribution, "complete"]


def test_read_all_registered_phase_files():
    for case in datasets():
        if "phases_file" not in case:
            continue
        table = read_phases(data_directory()/case["phases_file"])
        assert len(table.data.xy) == len(table.readings) > 0


def test_preserve_canonical_row_ids_and_different_sections_at_one_coordinate(tmp_path):
    rows = [entry("one", "s", "B", 9), entry("two", "t", "ALL", 3),
            entry("three", "u", "A|A+B", 7, attribution="ambiguous"),
            entry("four", "v", "A+B", 5), entry("five", "w", "local", 1, attribution="ambiguous")]
    path = register(tmp_path, rows)
    with pytest.raises(ValueError, match="joint"):
        model_input(path, tmp_path / "fit")
    d = design(read_phases(path), ("A", "B", "C"))
    assert d.unresolved == ("five",)
    assert dict(zip(d.evidence, d.operators)) == {
        ("one",): ((1,),), ("two",): ((0, 1, 2),), ("three",): ((0,), (0, 1)), ("four",): ((0, 1),)}
    for i, record in enumerate(d.table.readings):
        assert rows[d.table.data.row_ids[i]-2][0] == record.evidence
    with pytest.raises(ValueError, match="insufficient direct"):
        joint.fit(d)


@pytest.mark.parametrize("second,error", [
    (entry("e", "t", "B", 5), "duplicate"),
    (entry("f", "s", "B", 5, 1.000001), "multiple positions"),
    (entry("f", "s", "ALL", 5), "overlapping"),
    (entry("f", "s", "A+B", 5), "overlapping"),
    (entry("f", "s", "B+B", 5), "repeated"),
    (entry("f", "s", "B|A+B", 5, attribution="ambiguous"), "overlapping"),
    (entry("f", "t", "C", 5), "unmodelled"),
])
def test_reject_false_section_or_membership(tmp_path, second, error):
    with pytest.raises(ValueError, match=error):
        design(read_phases(register(tmp_path, [entry("e", "s", "A", 1), second])), ("A", "B"))


def test_published_limits_unknown_beds_and_explicit_minimum():
    spurr = read_phases(data_directory()/"inputs/spurr-1992-phases.csv")
    phases = ("Jun", "Aug", "Sep")
    d = design(spurr, phases)
    assert d.unresolved == ("CP92-CP5",)
    assert d.table.data.interval.sum() == 23
    assert (d.table.data.censored & ~d.table.data.interval).sum() == 8
    assert [d.direct(i).sum() for i in range(3)] == [12, 24, 32]
    a = design(spurr, phases, minimum_sections=["01KW-CP5-Pit2a"])
    i = a.evidence.index(("CP92-CP5",))
    assert a.table.data.reported_minimum[i] and a.operators[i] == ((0, 1, 2),)
    assert np.exp(a.table.data.log_value[i]) == pytest.approx(5.)
    p = read_phases(data_directory()/"inputs/vesuvius-pollena-472-phases.csv")
    before = p.data.log_value.copy()
    d = design(p, ("472_PRIM", "472_ASH"), minimum_sections=["AEC-T5b"])
    j, = np.flatnonzero([len(ids) > 1 for ids in d.evidence])
    assert set(d.evidence[j]) == {"AEC-T5b-coarse", "AEC-T5b-fine"}
    assert set(d.unresolved) == {"AEC-B10-fine", "LGM-TM-2b"}
    assert np.exp(d.table.data.log_value[j]) == pytest.approx(26)
    assert d.table.data.reported_minimum[j] and not d.table.data.censored[j]
    np.testing.assert_array_equal(p.data.log_value, before)
    assert p.data.interval.sum() == 2


def test_assumed_total_preserves_range_minimum_and_alternative_identity():
    table = read_phases(data_directory()/"inputs/novarupta-1912-phases.csv")
    table = table.select([r.evidence in {"S58", "SEL", "S82", "S9"} for r in table.readings])
    names = ("A", "B", "C", "D", "E", "F", "G", "H")
    d = design(table, names, undifferentiated_as_total=True)
    assert set(d.assumed_totals) == {"S58", "SEL"}
    assert not d.unresolved
    for key in ("S58", "SEL", "S9"):
        assert d.operators[d.evidence.index((key,))] == (tuple(range(8)),)
    assert len(d.operators[d.evidence.index(("S82",))]) == 2
    i = d.evidence.index(("S58",))
    data = d.table.data
    assert d.table.readings[i].scope == "undifferentiated_distal"
    assert data.interval[i]
    np.testing.assert_allclose(np.exp([data.log_value[i], data.interval_log_upper[i]]), [12, 13.5])
    assert data.reported_minimum[d.evidence.index(("SEL",))]
    assert set(design(table, names).unresolved) == {"S58", "SEL"}


def test_never_promote_one_component_of_a_section(tmp_path):
    row = entry("u", "s", "undifferentiated", 3, attribution="unknown")
    row[12] = "phase_subset"
    source = register(tmp_path, [row, entry("v", "s", "A", 7)])
    with pytest.raises(ValueError, match="component"):
        design(read_phases(source), ("A", "B"), undifferentiated_as_total=True)
    with pytest.raises(ValueError, match="after exclusions"):
        joint_review.run(source, ("A", "B"), tmp_path/"out", exclude=["v"],
                         undifferentiated_as_total=True)
    only = read_phases(register(tmp_path, [row, entry("w", "q", "local", 2, attribution="ambiguous")]))
    d = design(only, ("A",), undifferentiated_as_total=True)
    assert d.direct(0).tolist() == [True] and d.assumed_totals == ("u",)
    assert d.unresolved == ("w",)
    d = design(only, ("A",), undifferentiated_as_total=True, minimum_sections=["s"])
    assert not d.assumed_totals and d.table.data.reported_minimum[0]


def test_mixture_is_one_event_and_never_allocates_to_unrepresented_layer():
    obs = Observations([[0, 0]], np.log([10]), [False], [0.], [2])
    base = np.log([[1., 9., 50.]])
    update = joint.calibrate(base, base[0], obs, [((0,), (0, 1))])
    assert update.probabilities[0][1] > .99
    assert sum(update.probabilities[0]) == pytest.approx(1.)
    assert np.allclose(update.coefficients[2], 0, atol=1e-7)
    for op, sign in [(((0, 1),), 1.), (((0, 1, 2),), -1.)]:
        obs.log_value[:] = np.log(20.)
        result = joint.calibrate(base, base[0], obs, [op])
        assert np.all(result.coefficients[:2, 0]*sign > 0)
        if len(op[0]) == 2:
            assert np.allclose(result.coefficients[2], 0, atol=1e-7)


def test_upper_and_interval_likelihood_and_monotone_extremes():
    base = np.log([[5., 5.]])
    for lower, upper, sign in [(False, np.nan, -1), (True, np.log(24.), 1)]:
        obs = Observations([[0, 0]], np.log([20]), [True], [0.], [2], [lower], [upper])
        update = joint.calibrate(base, base[0], obs, [((0, 1),)])
        assert (sign * update.coefficients[:, 0] > 0).all()
    z = np.linspace(-100, 100, 2001)
    mapped = joint.transform(z[:, None], 0., np.array([[.6, 1.], [-.6, -1.]]))
    deriv = np.diff(mapped, axis=0) / np.diff(z)[:, None]
    assert deriv.min() >= .5 and deriv.max() <= 1.5


def test_single_phase_is_the_exact_base_model(tmp_path):
    rows = [entry(i, f"s{i}", "ALL" if i % 2 else "A", 3+i, .1*np.sin(i), .1*np.cos(i))
            for i in range(8)]
    table = read_phases(register(tmp_path, rows))
    with using_numerics("accelerated"):
        model = joint.fit(design(table, ("A",)))
        base = joint.gap_thinning.fit(table.data, 0.)
        xy = np.array([[0., 0.], [30., -1.], [-40., 52.]])
        np.testing.assert_array_equal(model.phase_logs(xy)[:, 0], joint._median(base, xy))
        np.testing.assert_allclose(model.total_cm(xy), np.exp(joint._median(base, xy)))
        expected = [base.distribution(xy, noise=noise).quantile(.25) for noise in (False, True)]
        joint._compact(base)
        for noise, reference in zip((False, True), expected):
            np.testing.assert_allclose(base.distribution(xy, noise=noise).quantile(.25),
                                       reference, atol=1e-9, rtol=1e-10)


def test_joint_route_preserves_sum_and_fits_direct_rows_once(tmp_path, monkeypatch):
    rows = [entry(f"{k}{i}", f"s{i}", k, 3+i, .1*np.sin(i), .1*np.cos(i))
            for k in ["A", "B"] for i in range(6)]
    rows += [entry("m", "t", "undifferentiated", 12, .2, attribution="unknown")]
    rows[-1][12] = "undifferentiated_distal"
    calls = []

    class Base:
        def median(self, xy):
            return np.log(10.) - np.linalg.norm(xy, axis=1)/8.

    def fake_fit(data, latitude):
        calls.extend(data.row_ids)
        return Base()

    monkeypatch.setattr(joint.gap_thinning, "fit", fake_fit)
    out = tmp_path / "combined"
    joint_review.run(register(tmp_path, rows), ["A", "B"], out, undifferentiated_as_total=True)
    report = json.loads((out/"review.json").read_text())
    assert sorted(calls) == list(range(2, 14))
    assert report["coupled"][0]["evidence"] == ["m"]
    assert report["assumed_totals"] == ["m"] and not report["unresolved"]
    assert report["fixed_sum_local_rank"] == 1 and report["calibration_parameters"] == 4
    assert report["total_km3"] == pytest.approx(sum(p["volume_km3"] for p in report["phases"].values()))
    with np.load(out/"fields.npz", allow_pickle=False) as grid:
        # Check in log space even for subnormal centimetres near the antipode.
        expected = np.logaddexp.reduce(grid["phase_log10_cm"] * np.log(10.), axis=0)
        np.testing.assert_allclose(grid["total_log10_cm"] * np.log(10.), expected, atol=1e-12)
    with pytest.raises(ValueError, match="fresh"):
        joint_review.run("unknown", ["A"], out)
