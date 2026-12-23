"""Field coverage, section-level scale and conditional composition."""
import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import check_grad

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.phases import design, read_phases
from src.empirical_isopach.core.sections import BedRange, composition_loss, section_records
from src.empirical_isopach.models import fractions, joint, joint_review


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_every_catalogue_section_has_exactly_one_decision():
    root = data_directory()
    register = read(root / "inputs/section-completeness.csv")
    template = Path(__file__).resolve().parents[1] / "templates/sections.csv"
    assert list(register[0]) == template.read_text().strip().split(",")
    keys = set()
    for record in datasets():
        source = root / record.get("phases_file", record.get("reported_file", record["file"]))
        sections = section_records(source, read(source))
        assert sections and all(s.basis and s.evidence for s in sections.values())
        keys.update((source.name, section) for section in sections)
        if "phases_file" in record:
            table = read_phases(source)
            assert {r.section: r.section_completeness for r in table.readings} == {
                k: v.completeness for k, v in sections.items()}
    assert len(register) == len(keys)
    assert keys == {(row["Input"], row["SectionID"]) for row in register}


def section(tmp_path, flag="complete", second="B", kind="measurement", value="5"):
    p = tmp_path / "example.csv"
    p.write_text(
        "EvidenceID,SectionID,Lon,Lat,Thickness,Vent Lon,Vent Lat,Kind,Limit_cm,Lower_cm,Upper_cm,"
        "Phases,SequenceScope,PhaseAttribution,ThicknessCompleteness,SectionCompleteness\n"
        f"a,site,1,1,10,0,0,measurement,,,,A,single_phase,certain,complete,{flag}\n"
        f"b,site,1,1,{value},0,0,{kind},,,,{second},"
        f"{'cumulative_all' if second == 'ALL' else 'single_phase'},certain,complete,{flag}\n")
    return p


NAMES = ("A", "B", "C", "D")


def test_closed_local_pair_has_one_total_and_scale_free_composition(tmp_path):
    raw = read_phases(section(tmp_path))
    d = design(raw, NAMES)
    assert len(d.evidence) == 1 and sorted(d.evidence[0]) == ["a", "b"]
    assert d.operators == (((0, 1, 2, 3),),)
    assert dict(d.compositions[0]) == {(0,): 2/3, (1,): 1/3}
    assert len(raw.readings) == 2 and not d.direct(0).any()
    assert np.exp(d.table.data.log_value) == pytest.approx([15])
    assert not d.table.data.reported_minimum.any()
    details = joint_review._total_constraints(d, d.evidence[0])[d.table.readings[0].evidence]
    assert details["thickness_cm"] == 15 and details["evidence"] == d.evidence[0]
    parts = d.compositions[0]
    z = np.log([10., 5., 3., 2.])
    loss, grad = composition_loss(z, parts)
    assert loss == pytest.approx(np.log(20/15))
    assert composition_loss(z + 9., parts)[0] == pytest.approx(loss)
    assert grad.sum() == pytest.approx(0.)
    assert np.all(grad[2:] > 0)
    assert composition_loss(np.log([5., 10., 3., 2.]), parts)[0] > loss
    assert sorted(design(raw, ("A", "B")).operators) == [((0,),), ((1,),)]
    with pytest.raises(ValueError, match="partially select"):
        raw.select([True, False])
    with pytest.raises(ValueError, match="minimum"):
        design(raw, NAMES, minimum_sections=["site"])


def test_free_and_fixed_models_use_closed_sections_once(tmp_path):
    d = design(read_phases(section(tmp_path)), NAMES)
    z = np.log([[10., 5., 5., 5.]])
    fitted = joint.calibrate(z, z[0], d.table.data, d.operators, compositions=d.compositions)
    assert len(fitted.probabilities) == 1
    logs = fitted.phase_logs(z, z[0], d.table.data.xy)[0]
    assert abs(np.exp(logs).sum() - 15) < 10
    assert np.exp(logs[2:]).sum() < 10
    fixed = fractions.fit(d, np.log([15.]), mode="constant")
    cm = np.exp(fixed.phase_logs(d.table.data.xy, np.log([15.])))[0]
    assert cm.sum() == pytest.approx(15)
    assert cm[0] > cm[1] > cm[2] > 0 and cm[2] == pytest.approx(cm[3])
    other = fractions.fit(d, np.log([60.]), mode="constant")
    np.testing.assert_allclose(fixed.coefficients, other.coefficients, atol=1e-10)
    start = np.zeros((1, 4))
    fun, _ = fractions._objective(d.table.data, d.operators, np.log([15.]), np.ones((1, 1)),
                                  start, np.ones_like(start), d.compositions)
    assert check_grad(lambda x: fun(x)[0], lambda x: fun(x)[1], z[0]) < 1e-6


@pytest.mark.parametrize("status", ["unknown", "partial"])
def test_unverified_pair_stays_separate(tmp_path, status):
    t = read_phases(section(tmp_path, status))
    d = design(t, NAMES)
    assert sorted(d.operators) == [((0,),), ((1,),)]
    assert not any(d.compositions)


def test_fail_closed_on_malformed_or_overlapping_claims(tmp_path):
    for name in ("A", "ALL"):
        with pytest.raises(ValueError, match="overlapping"):
            design(read_phases(section(tmp_path, second=name)), NAMES)
    with pytest.raises(ValueError, match="SectionCompleteness"):
        read_phases(section(tmp_path, flag="intact?"))
    p = section(tmp_path)
    p.write_text(p.read_text().replace("complete,complete", "complete,unknown", 1))
    with pytest.raises(ValueError, match="conflicting"):
        read_phases(p)
    p = section(tmp_path)
    p.write_text(p.read_text().replace("5,0,0,measurement,,,,B,single_phase,certain,complete",
                                      ",0,0,lower_limit,5,,,B,single_phase,certain,minimum"))
    with pytest.raises(ValueError, match="minimum"):
        read_phases(p)


def test_closed_stacks_keep_bounds_without_fabricating_phase_depths():
    root = data_directory() / "inputs"
    aira = design(read_phases(root / "aira-osumi-phases.csv"), ("AT1", "AT3", "AT4"))
    i = next(i for i, r in enumerate(aira.table.readings) if r.section == "WAK-WB3")
    assert aira.table.readings[i].reported_cm == (11.5, 12.)
    assert aira.table.data.interval[i] and not aira.compositions[i]
    lengai = design(read_phases(root / "oldoinyo-lengai-2007-phases.csv"), ("Opening", "Late"))
    rows = {r.section: r for r in lengai.table.readings}
    assert rows["OL-001"].reported_cm == pytest.approx((1.2, 1.6))
    assert rows["OL-068"].reported_cm == pytest.approx((8.7,))
    assert "OL-013" not in rows


def test_documented_subsets_cannot_be_assumed_totals():
    t = read_phases(data_directory() / "inputs/novarupta-1912-phases.csv")
    t = t.select([r.section in {"K192", "PP67", "S9"} for r in t.readings])
    d = design(t, tuple("ABCDEFGH"))
    assert d.evidence == (("S9",),)
    assert set(d.unresolved) == {"K192", "PP67-undifferentiated"}
    assert not d.assumed_totals


def test_register_rejects_duplicate_missing_or_stale_decisions(tmp_path, monkeypatch):
    from src.empirical_isopach.core import sections

    root = tmp_path / "inputs"
    root.mkdir()
    monkeypatch.setattr(sections, "data_directory", lambda: tmp_path)
    src = section(root)
    register = root / "section-completeness.csv"
    header = "Input,SectionID,SectionCompleteness,EvidenceIDs,Basis\n"
    entry = "example.csv,site,complete,a|b,field log\n"
    register.write_text(header + entry)
    assert read_phases(src).readings[0].section_completeness == "complete"
    for invalid in ("", entry * 2, entry.replace("a|b", "b"), entry.replace("field log", ""),
                    entry.replace("complete", "partial")):
        register.write_text(header + invalid)
        with pytest.raises(ValueError, match="section|coverage"):
            read_phases(src)


def test_kelud_t1_retains_measured_ratios_and_full_range():
    table = read_phases(data_directory() / "inputs/kelud-2014-phases.csv")
    d = design(table.select([r.section == "GT1" for r in table.readings]),
               ("TFa", "TFb", "B", "D1", "D2", "K115"))
    assert len(d.operators) == 1
    parts, = d.compositions
    assert dict(parts) == {(0,): BedRange(.5, .5), (1,): BedRange(1, 2), (2,): BedRange(3, 3)}
    key = d.table.readings[0].evidence
    info = joint_review._total_constraints(d, [key])[key]
    assert (info["lower_cm"], info["upper_cm"]) == (4.5, 5.5)
    assert "shares" not in info and len(info["component_bounds"]) == 3
    for b in (1., 1.1, 1.9, 2.):
        z = np.log([.5, b, 3., 1., 1., 1.])
        assert composition_loss(z, parts)[0] == pytest.approx(np.log((6.5 + b) / (3.5 + b)))
    for b in (.3, 1.5, 4.):
        z = np.log([.5, b, 3., .2, .3, .4])
        loss, grad = composition_loss(z, parts)
        assert composition_loss(z + 13., parts)[0] == pytest.approx(loss)
        assert check_grad(lambda x: composition_loss(x, parts)[0],
                          lambda x: composition_loss(x, parts)[1], z) < 1e-6
    model = fractions.fit(d, np.log([5.]), mode="constant")
    a, b, main, *_ = np.exp(model.phase_logs(d.table.data.xy, np.log([5.])))[0]
    assert main > b > a


def test_bounds_allow_variable_compositions_and_keep_ceilings():
    parts = (((0,), BedRange(1., 4.)), ((1,), BedRange(0., .5)), ((2,), BedRange(1., 3.)))
    for cm in ([2., .1, 2.], [1., .5, 3.], [4., .4, 1.]):
        assert composition_loss(np.log(cm), parts)[0] == pytest.approx(0., abs=1e-12)
    assert composition_loss(np.log([1., 1., 1.]), parts)[0] > 0
