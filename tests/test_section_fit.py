"""Complete local stacks, one-sided section bounds and conditional shares."""
import csv
from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.phases import design, read_phases
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.models import fractions


def table(tmp_path, rows):
    path = tmp_path / "layers.csv"
    with path.open("w") as f:
        f.write("EvidenceID,SectionID,Lon,Lat,Thickness,Vent Lon,Vent Lat,Kind,Limit_cm,"
                "Lower_cm,Upper_cm,Phases,SequenceScope,PhaseAttribution,ThicknessCompleteness,"
                "SectionCompleteness\n")
        writer = csv.writer(f)
        for i, (section, status, name, amount) in enumerate(rows):
            if isinstance(amount, tuple):
                kind, value, limit, (low, high), bed = "interval", "", "", amount, "range"
            elif isinstance(amount, str):
                kind = "lower_limit" if amount.startswith(">") else "upper_limit"
                value, limit, low, high = "", float(amount[1:]), "", ""
                bed = "minimum" if kind == "lower_limit" else kind
            else:
                value, limit, low, high, bed, kind = amount, "", "", "", "complete", "measurement"
            scope = {"ALL": "cumulative_all", "undifferentiated": "undifferentiated_distal",
                     "A+B": "phase_subset"}
            label = "unknown" if name in ("local", "undifferentiated") else "certain"
            writer.writerow([f"r{i}", section, 1, 0, value, 0, 0, kind, limit, low, high,
                             name, scope.get(name, "single_phase"), label, bed, status])
    return read_phases(path)


def test_deposit_types_round_trip_without_changing_section_evidence(tmp_path):
    from benchmarks.phase_sources import phase_bytes, phase_row

    rows = [
        phase_row("a", "pair", "Pair", 1, 0, (0, 0), "P1", 10, "pumice"),
        phase_row("b", "pair", "Pair", 1, 0, (0, 0), "G", 3, "associated ash"),
        phase_row("c", "stack", "Stack", 2, 0, (0, 0), "P1+G", 13, "both",
                  scope="phase_subset"),
        phase_row("d", "core", "Core", 3, 0, (0, 0), "undifferentiated", 4, "open base",
                  kind="lower_limit", scope="undifferentiated_distal", attribution="unknown"),
    ]
    path = tmp_path / "phases.csv"
    complete = {"pair", "stack"}
    path.write_bytes(phase_bytes(rows, complete=complete))
    old = read_phases(path)
    assert all(r.deposit_type is None for r in old.readings)

    types = {"a": "main_fall", "b": "associated_fall", "c": "combined", "d": "unknown"}
    for row in rows:
        row["DepositType"] = types[row["EvidenceID"]]
    path.write_bytes(phase_bytes(rows, complete=complete))
    new = read_phases(path)
    assert {r.evidence: r.deposit_type for r in new.readings} == types
    assert tuple(replace(r, deposit_type=None) for r in new.readings) == old.readings
    assert new.sha256 != old.sha256
    assert reduce_sections(new).exact_totals() == pytest.approx({"pair": np.log(13), "stack": np.log(13)})
    assert new.data.reported_minimum.tolist() == old.data.reported_minimum.tolist()
    subset = new.select([r.evidence == "b" for r in new.readings])
    assert subset.readings[0].deposit_type == "associated_fall"
    assert subset.readings[0].section_completeness == "partial"

    del rows[-1]["DepositType"]
    with pytest.raises(ValueError, match="DepositType"):
        phase_bytes(rows, complete=complete)


@pytest.mark.parametrize("text", ["", "mixed", "fine_ash", "Unknown"])
def test_present_deposit_type_requires_a_standard_value(tmp_path, text):
    table(tmp_path, [("section", "complete", "G", 4)])
    path = tmp_path / "layers.csv"
    header, row = path.read_text().splitlines()
    path.write_text(f"{header},DepositType\n{row},{text}\n")
    with pytest.raises(ValueError, match="DepositType"):
        read_phases(path)


def test_proportions_use_intact_stack_not_smoothed_prediction(tmp_path):
    t = table(tmp_path, [("log", "complete", "A", 10), ("log", "complete", "B", 5)])
    q = reduce_sections(t)
    assert q.exact_totals() == pytest.approx({"log": np.log(15)})
    study = design(t, ("A", "B", "C", "D"))
    a, b = [fractions.fit(study, np.log([cm, cm]), mode="constant", sections=q)
            for cm in [15, 60]]
    np.testing.assert_allclose(a.coefficients, b.coefficients)
    assert a.coefficients[0, 0] > a.coefficients[0, 1]
    reduced = reduce_sections(t.select([r.phases == "A" for r in t.readings]))
    assert reduced.exact_totals() == {} and reduced.data.reported_minimum[0]
    assert np.exp(reduced.data.log_value[0]) == pytest.approx(10.)


def test_unnamed_components_and_mixed_bounds_do_not_duplicate_the_total(tmp_path):
    t = table(tmp_path, [
        ("a", "complete", "A", 8), ("a", "complete", "local", 2),
        ("b", "complete", "A", (2, 4)), ("b", "complete", "B", "<3"),
        ("c", "partial", "A", (2, 4)), ("c", "partial", "B", 1),
        ("d", "complete", "A", ">6"), ("d", "complete", "B", 1),
        ("e", "complete", "A", "<3"), ("f", "partial", "A", "<5")])
    q = reduce_sections(t)
    assert q.exact_totals() == pytest.approx({"a": np.log(10)})
    assert q.unbounded == ("f",)
    assert sorted(q.ids) == list("abcde")  # One coordinate, five distinct exposures.
    assert set(q.evidence[q.ids.index("a")]) == {"r0", "r1"}
    data = q.data.subset(np.argsort(q.ids))
    np.testing.assert_allclose(np.exp(data.log_value), [10., 2., 3., 7., 3.])
    assert np.exp(data.interval_log_upper[1]) == pytest.approx(7)
    assert data.censored.tolist() == [False, True, False, False, True]
    assert data.reported_minimum.tolist() == [False, False, True, True, False]
    assert design(t, ("A", "B")).unresolved == ("r1",)


def test_an_explicitly_partial_undifferentiated_bed_never_caps_a_total(tmp_path):
    t = table(tmp_path, [("a", "complete", "undifferentiated", (1, 2)),
                         ("b", "partial", "undifferentiated", (2, 4)),
                         ("c", "partial", "undifferentiated", "<3")])
    q = reduce_sections(t)
    assert q.assumed == () and q.data.interval.tolist() == [True, False]
    assert q.data.reported_minimum.tolist() == [False, True]
    assert q.unbounded == ("c",)
    assert reduce_sections(t, assume_undifferentiated=False).data.reported_minimum.tolist() == [False, True]
    study = design(t, ("A", "B"))
    assert study.table.data.reported_minimum.tolist() == [False, True]
    assert study.unresolved == ("r2",)


def test_unknown_coverage_rejected_even_for_an_isolated_bed(tmp_path):
    with pytest.raises(ValueError, match="SectionCompleteness"):
        table(tmp_path, [("s", "unknown", "A", 1)])
    t = table(tmp_path, [("s", "complete", "A", 1)])
    invalid = replace(t.readings[0], section_completeness="unknown")
    with pytest.raises(ValueError, match="SectionCompleteness"):
        reduce_sections(replace(t, readings=(invalid,)))


def test_invalid_stack_or_disagreement(tmp_path):
    first = ("s", "complete", "A", 8)
    for name in ("A", "A+B", "ALL"):
        with pytest.raises(ValueError, match="overlapping|components"):
            reduce_sections(table(tmp_path, [first, ("s", "complete", name, 2)]))
    for status in ("partial", "", "sum"):
        with pytest.raises(ValueError, match="SectionCompleteness"):
            table(tmp_path, [first, ("s", status, "B", 2)])


def test_section_fit_keeps_unnamed_beds_and_one_constraint_per_log(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.empirical_isopach import models
    from src.empirical_isopach.core.earth import EarthDomain
    from src.empirical_isopach.models import joint_review
    from src.empirical_isopach.visualization import deposit_field

    def fit(data, latitude):
        assert len(data.xy) == 127
        assert data.reported_minimum.sum() == 89
        # One bounded section for both beds of Abellinum IIa.
        np.testing.assert_allclose(np.exp(data.log_value[data.interval]), [47.])
        np.testing.assert_allclose(np.exp(data.interval_log_upper[data.interval]), [61.])
        return SimpleNamespace(base=None)

    def sample(view, data, latitude, n_angles):
        earth = EarthDomain.wgs84(latitude)
        radii = np.r_[0., np.geomspace(.1, earth.rho_max, 40)]
        z = np.repeat(2. - np.log10(1. + (radii[:, None]/20.)**3), 48, axis=1)
        return deposit_field.PolarField(radii, z, earth.axis_scale)

    monkeypatch.setattr(models, "wrapped_checks", lambda m: True)
    monkeypatch.setattr(joint_review.joint.crosswind, "fit", fit)
    monkeypatch.setattr(deposit_field, "sample_field", sample)
    monkeypatch.setattr(joint_review, "_plate", lambda *args, **kw: None)
    report = joint_review.run("vesuvius-pollena-472", ("472_PRIM", "472_ASH"), tmp_path / "stack",
                              exclude=["DV472-146-E"], from_sections=True, use_crosswind=True)
    assert report["base"] == "angular-reach+crosswind"
    section = report["section_fit"]
    assert len(section["measured_denominators"]) == 37
    assert not section["assumed"]
    assert set(report["unresolved"]) <= {e for s in section["stacks"] for e in s["evidence"]}
    assert report["total_km3"] == pytest.approx(report["interpolated_total_km3"])
