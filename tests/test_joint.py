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
    assert not d.unresolved and d.assumed_totals == ("CP92-CP5",)
    pit = d.evidence.index(("CP92-CP5",))
    assert d.table.data.reported_minimum[pit] and d.operators[pit] == ((0, 1, 2),)
    assert design(spurr, phases, undifferentiated_as_total=False).unresolved == ("CP92-CP5",)
    assert d.table.data.interval.sum() == 24
    assert (d.table.data.censored & ~d.table.data.interval).sum() == 8
    assert [d.direct(i).sum() for i in range(3)] == [12, 25, 35]
    august = d.evidence.index(("CP92-G-A",))
    september = d.evidence.index(("CP92-G-S",))
    data = d.table.data
    assert d.operators[august] == ((1,),) and not data.censored[august]
    assert np.exp(data.log_value[august]) == pytest.approx(15)
    assert d.operators[september] == ((2,),) and data.interval[september]
    limits = data.log_value[september], data.interval_log_upper[september]
    np.testing.assert_allclose(np.exp(limits), [17, 19])
    a = design(spurr, phases, minimum_sections=["01KW-CP5-Pit2a"])
    i = a.evidence.index(("CP92-CP5",))
    assert a.table.data.reported_minimum[i] and a.operators[i] == ((0, 1, 2),)
    assert np.exp(a.table.data.log_value[i]) == pytest.approx(5.)
    p = read_phases(data_directory()/"inputs/vesuvius-pollena-472-phases.csv")
    before = p.data.log_value.copy()
    d = design(p, ("472_PRIM", "472_ASH"), minimum_sections=["AEC-T5b"])
    j, = np.flatnonzero([len(ids) > 1 for ids in d.evidence])
    assert set(d.evidence[j]) == {"AEC-T5b-coarse", "AEC-T5b-fine"}
    assert d.unresolved == ("ABE-IIa-III", "ABE-IIa-IV", "AEC-B10-fine")
    assert d.assumed_totals == ("LGM-TM-2b",)
    assert np.exp(d.table.data.log_value[j]) == pytest.approx(26)
    assert d.table.data.reported_minimum[j] and not d.table.data.censored[j]
    np.testing.assert_array_equal(p.data.log_value, before)
    assert p.data.interval.sum() == 4


def test_assumed_total_preserves_range_minimum_and_alternative_identity():
    table = read_phases(data_directory()/"inputs/novarupta-1912-phases.csv")
    table = table.select([r.evidence in {"S58", "SEL", "S82", "S9"} for r in table.readings])
    names = ("A", "B", "C", "D", "E", "F", "G", "H")
    d = design(table, names)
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
    assert set(design(table, names, undifferentiated_as_total=False).unresolved) == {"S58", "SEL"}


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
    rows.append(entry("v", "u", "ALL", 12, .3, attribution="ambiguous"))
    calls = []

    class Base:
        def median(self, xy):
            return np.log(10.) - np.linalg.norm(xy, axis=1)/8.

    def fake_fit(data, latitude):
        calls.extend(data.row_ids)
        return Base()

    monkeypatch.setattr(joint.gap_thinning, "fit", fake_fit)
    out = tmp_path / "combined"
    joint_review.run(register(tmp_path, rows), ["A", "B"], out)
    report = json.loads((out/"review.json").read_text())
    assert sorted(calls) == list(range(2, 14))
    assert sorted(r["evidence"] for r in report["coupled"]) == [["m"], ["v"]]
    assert all(r["alternatives"] == [["A", "B"]] for r in report["coupled"])
    assert report["cumulative_constraints"]["v"]["phase_attribution"] == "ambiguous"
    assert report["cumulative_constraints"]["v"]["thickness_cm"] == 12
    assert report["assumed_totals"] == ["m"] and not report["unresolved"]
    assert report["assumed_total_constraints"]["m"]["thickness_cm"] == pytest.approx(12.)
    assert report["fixed_sum_local_rank"] == 2 and report["calibration_parameters"] == 4
    assert report["total_km3"] == pytest.approx(sum(p["volume_km3"] for p in report["phases"].values()))
    with np.load(out/"fields.npz", allow_pickle=False) as grid:
        # Check in log space even for subnormal centimetres near the antipode.
        expected = np.logaddexp.reduce(grid["phase_log10_cm"] * np.log(10.), axis=0)
        np.testing.assert_allclose(grid["total_log10_cm"] * np.log(10.), expected, atol=1e-12)
    with pytest.raises(ValueError, match="fresh"):
        joint_review.run("unknown", ["A"], out)


def test_infer_missing_field_from_sums_and_reject_identical_control():
    angle = np.arange(32) * 2.4
    radius = np.geomspace(10., 500., len(angle))
    xy = np.c_[radius*np.sin(angle), radius*np.cos(angle)]
    base = np.log(20.) - radius[:, None]/30.
    n = len(radius)
    obs = Observations(xy, base[:, 0], np.zeros(n, bool), np.zeros(n), np.arange(n))
    ops = [((0, 1),)] * n
    pivot = np.array([np.log(10.)])
    with pytest.raises(ValueError, match="No positive"):
        joint.calibrate(base, pivot, obs, ops, latent_power=1.5)
    known = joint.LatentFall(np.log(12.), 150., (-.35, .1), 1.5, 0.)
    obs.log_value = np.logaddexp(base[:, 0], known.log_cm(xy))
    update = joint.calibrate(base, pivot, obs, ops, latent_power=1.5)
    target = xy[-12:]
    np.testing.assert_allclose(update.latent.log_cm(target), known.log_cm(target), atol=.35)
    assert update.latent.tilt[0] < 0
    assert np.linalg.norm(update.latent.tilt) < .9
    terms = update.phase_logs(base, pivot, xy)
    assert terms.shape == (n, 2)
    np.testing.assert_allclose(np.logaddexp.reduce(terms, axis=1), obs.log_value, atol=.35)


def test_cloud_requires_radial_and_angular_information():
    theta = np.arange(8) * .7
    xy = np.c_[np.cos(theta), np.sin(theta)]
    n = len(theta)
    obs = Observations(xy, np.zeros(n), np.zeros(n, bool), np.zeros(n), np.arange(n))
    ops = [((0, 1),)] * n
    with pytest.raises(ValueError, match="confounded"):
        joint.CloudPrior.from_training(obs, ops, 1, 1.5)
    with pytest.raises(ValueError, match="thinning power"):
        joint.CloudPrior.from_training(obs, ops, 1, .5)
    with pytest.raises(ValueError, match="Insufficient"):
        joint.CloudPrior.from_training(obs, [((0, 1), (0,))] * n, 1, 1.5)
    obs.reported_minimum[:] = True
    with pytest.raises(ValueError, match="Insufficient"):
        joint.CloudPrior.from_training(obs, ops, 1, 1.5)


def test_cloud_log_jacobian_and_geometry():
    from dataclasses import replace

    g = joint.LatentFall(np.log(15.), 50., (.5, -.4), 1.5, 50.)
    x = np.array([[0., 0.], [4., -16.], [-31., 99.], [25., 0.]])
    h = 1.e-6
    trials = [replace(g, log_vent_cm=g.log_vent_cm+h),
              replace(g, length_km=g.length_km*np.exp(h)),
              replace(g, tilt=(.5+h, -.4)), replace(g, tilt=(.5, -.4+h))]
    np.testing.assert_allclose(g.jacobian(x),
                               np.stack([(a.log_cm(x)-g.log_cm(x))/h for a in trials], axis=1),
                               atol=1.e-5)
    assert (g.log_cm(x*.5) >= (g.log_cm(x) + g.log_vent_cm)*.5 - 1.e-12).all()


def test_latent_review_keeps_totals_out_of_direct_training(tmp_path, monkeypatch):
    rows = [entry(f"a{i}", f"a{i}", "A", 10, .05*np.sin(i), .05*np.cos(i)) for i in range(7)]
    for i in range(12):
        r = .1 + .05*i
        row = entry(f"u{i}", f"o{i}", "undifferentiated", 8*np.exp(-r),
                    r*np.cos(i), r*np.sin(i), "unknown")
        row[12] = "undifferentiated_distal"
        rows.append(row)
    rows += [entry("late", "spot", "G", 5, .3, .3),
             entry("mix", "other", "A|A+G", 4, .2, .3, "ambiguous")]
    calls = []

    class Base:
        def median(self, xy):
            return np.log(10.) - np.linalg.norm(xy, axis=1)/6.

    def fake_fit(data, latitude):
        calls.extend(data.row_ids)
        return Base()

    monkeypatch.setattr(joint.gap_thinning, "fit", fake_fit)
    out = tmp_path/"fits"
    report = joint_review.run(register(tmp_path, rows), ["A"], out, latent_phase="G")
    assert sorted(calls) == list(range(2, 9))
    assert len(report["assumed_totals"]) == 12 and len(report["coupled"]) == 14
    assert report["latent_phase"] == "G"
    assert report["calibration_parameters"] == 6
    assert 4 <= report["fixed_sum_local_rank"] <= 6
    extra = report["phases"]["G"]
    assert extra["exclusive_evidence"] == [("late",)]
    assert "geological_screen" not in extra
    assert extra["geometry"]["multi_loop_levels"] == 0
    assert len(extra["conditioning_row_ids"]) == 14
    mix, = [r for r in report["coupled"] if r["evidence"] == ("mix",)]
    assert sum(mix["conditional_weights"]) == pytest.approx(1.)
    with np.load(out/"fields.npz") as grid:
        assert list(grid["names"]) == ["A", "G"]
        np.testing.assert_allclose(grid["total_log10_cm"]*np.log(10.),
                                   np.logaddexp.reduce(grid["phase_log10_cm"]*np.log(10.), axis=0))


@pytest.mark.parametrize("label,attribution", [
    ("undifferentiated", "unknown"), ("ALL", "ambiguous"), ("ALL", "unknown"),
])
def test_default_totals_keep_all_four_qualifiers_in_joint_and_main_fit(tmp_path, label, attribution):
    from src.empirical_isopach.core.audit import audited_data

    rows = [entry(str(i), f"s{i}", label, 6, i*.01, attribution=attribution)
            for i in range(4)]
    if label == "undifferentiated":
        for row in rows:
            row[12] = "undifferentiated_distal"
    for i, kind, limit, lo, hi, status in [
        (1, "upper_limit", .5, "", "", "upper_limit"),
        (2, "lower_limit", 3, "", "", "minimum"),
        (3, "interval", "", 7, 8, "range"),
    ]:
        rows[i][4] = ""
        rows[i][7:11] = [kind, limit, lo, hi]
        rows[i][-1] = status
    rows.append(entry("v", "other", "ALL", 9))
    source = register(tmp_path, rows)
    before = source.read_bytes()
    table = read_phases(source)
    d = design(table, ("A", "B"))
    assert len(d.assumed_totals) == (4 if label == "undifferentiated" else 0)
    assert not d.unresolved
    assert d.operators == (((0, 1),),)*5
    q = joint_review._total_constraints(d, map(str, range(4)))
    assert all(obs["phase_attribution"] == attribution for obs in q.values())
    assert q["0"]["kind"] == "measurement" and q["0"]["thickness_cm"] == pytest.approx(6)
    assert q["1"]["kind"] == "upper_limit" and q["1"]["limit_cm"] == pytest.approx(.5)
    assert q["2"]["kind"] == "lower_limit" and q["2"]["limit_cm"] == pytest.approx(3)
    assert q["2"]["fitted_at_threshold"]
    assert q["3"]["kind"] == "interval"
    assert (q["3"]["lower_cm"], q["3"]["upper_cm"]) == pytest.approx((7, 8))
    assert "v" not in q
    single = design(table, ("Only",))
    assert single.direct(0).all() and joint_review._total_constraints(single, q) == q
    target = model_input(source, tmp_path / "fit")
    data, meta = audited_data(target)
    assert model_input(target, tmp_path / "repeat") == target
    assert meta["reported_source_sha256"] == table.sha256 and source.read_bytes() == before
    for key in ("xy", "log_value", "censored", "interval_log_upper", "reported_minimum", "row_ids"):
        np.testing.assert_equal(getattr(data, key), getattr(single.table.data, key))
    for extra in (entry("v2", "s1", "ALL", 5, .01), entry("c", "c", "A", 4)):
        with pytest.raises(ValueError, match="joint"):
            model_input(register(tmp_path, [*rows, extra]), tmp_path / "unfit")


def test_uncertain_cumulative_beds_match_lengai_sequence_without_phase_assignment():
    record = next(r for r in datasets() if r["slug"] == "oldoinyo-lengai-2007")
    table = read_phases(data_directory() / record["phases_file"])
    whole = table.select([r.scope == "cumulative_all" for r in table.readings])
    d = design(whole, ("Opening", "Later"), undifferentiated_as_total=False)
    assert not d.assumed_totals and not d.unresolved
    assert d.operators == (((0, 1),),) * 20
    assert not d.direct(0).any() and not d.direct(1).any()
    with (data_directory() / record["reported_file"]).open() as stream:
        reported = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
    uncertain = [r for r in d.table.readings if r.attribution == "ambiguous"]
    assert len(uncertain) == 19
    assert sum(len(r.reported_cm) == 2 for r in uncertain) == 2
    for r in uncertain:
        section = reported[r.section]
        keys = {"measurement": ["Thickness"], "interval": ["Lower_cm", "Upper_cm"]}
        assert r.reported_cm == tuple(float(section[key]) for key in keys[section["Kind"]])


def test_uncertain_total_cannot_be_counted_again_or_swallow_a_partial(tmp_path):
    whole = entry("total", "s", "ALL", 3, attribution="unknown")
    table = read_phases(register(tmp_path, [whole, entry("a", "s", "A", 1)]))
    with pytest.raises(ValueError, match="overlapping"):
        design(table, ("A", "B"))
    rows = [whole, entry("b", "t", "B", 2, attribution="unknown"),
            entry("alt", "u", "A|ALL", 4, attribution="ambiguous")]
    table = read_phases(register(tmp_path, rows))
    d = design(table, ("A", "B"))
    assert d.unresolved == ("b",)
    assert d.operators[d.evidence.index(("alt",))] == ((0,), (0, 1))
    with pytest.raises(ValueError, match="unresolved"):
        design(table, ("A", "B"), minimum_sections=["s"])


def test_joint_cli_default_matches_explicit_total_and_keeps_comparison(monkeypatch, tmp_path):
    from src.empirical_isopach.cli import main

    flags = []

    def capture(*args, **options):
        flags.append(options["undifferentiated_as_total"])
        return dict(total_km3=1., assumed_totals=[], unresolved=[])

    monkeypatch.setattr(joint_review, "run", capture)
    common = ["joint", "demo", "--phases", "A", "B", "--output", str(tmp_path)]
    for flag in ([], ["--undifferentiated-as-total"], ["--no-undifferentiated-as-total"]):
        main([*common, *flag])
    assert flags == [True, True, False]


def test_default_tambora_limits_and_single_field_corbetti():
    table = read_phases(data_directory()/"inputs/tambora-phases.csv")
    beds = table.select([r.phases == "undifferentiated" for r in table.readings])
    study = design(beds, ("A", "B"))
    q = joint_review._assumed_constraints(study)
    assert len(q) == 23 and sum(obs["kind"] == "measurement" for obs in q.values()) == 19
    assert {k: v["limit_cm"] for k, v in q.items() if v["kind"] == "lower_limit"} == {
        "GR": .34395833, "MD98-2160": 2., "GeoB10065-7": 3.}
    assert (q["H07"]["lower_cm"], q["H07"]["upper_cm"]) == (20.32, 25.4)
    assert all(op == ((0, 1),) for op in study.operators)
    table = read_phases(data_directory()/"inputs/corbetti-wkyp-phases.csv")
    study = design(table, ("WKYP",))
    assert study.direct(0).sum() == 43
    assert study.unresolved == ("MER279-1",)  # Ambiguous named bed, no explicit alternatives.
    q = joint_review._assumed_constraints(study)
    assert len(q) == 6 and q["TT-2"]["thickness_cm"] == 20.
    assert {k: v["limit_cm"] for k, v in q.items() if v["kind"] == "upper_limit"} == {
        "CHT-1": .5, "GGT-1": 1.}
