"""Holdout scoring must use source evidence without changing fitted events."""
import csv
from fractions import Fraction as F
import io
import math

import pytest

from benchmarks.wrapped_angular import field_validation as fv, wrapped_records
from src.empirical_isopach.core.catalog import datasets
from benchmarks.wrapped_angular.field_validation import REPORT, ROOT, holdout_summary, input_kinds, render
from benchmarks.wrapped_angular.catalogue import catalogue_row


def test_source_minimum_uses_survival_probability_not_point_density():
    kinds = input_kinds(b"Kind,Thickness,Reported_lower_limit_cm,Pseudo\n"
                        b"measurement,40,40,\nmeasurement,50,,\nmeasurement,0,,yes\n"
                        b"upper_limit,,,\ninterval,,,\n")
    assert kinds == {2: ("point", True), 3: ("point", False), 5: ("upper", False), 6: ("interval", False)}
    rows = [dict(design="geographic", fold=fold, row_id=row_id, kind=kinds[row_id][0], cdf=cdf, log_score=score)
            for fold, row_id, cdf, score in [(0, 2, .01, -10), (0, 3, .5, -2),
                                           (0, 5, .1, -6), (0, 6, .5, -4), (1, 2, 1, -20)]]
    total, first, second = holdout_summary(kinds, rows)
    assert first["minimum_negative_log_score"] == pytest.approx(-math.log(.99))
    assert first["held_out"] == 4 and first["minima"] == first["measured"] == 1
    assert first["measured_negative_log_score"] == 2 and first["measured_coverage95"] == 1
    assert second["measured_coverage95"] is None and second["minimum_cdf_at_one"] == 1
    assert total["minimum_negative_log_score"] == math.inf
    assert total["measured_coverage95"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        list(holdout_summary(kinds, rows + rows))
    with pytest.raises(ValueError, match="reported minimum"):
        input_kinds(b"Kind,Thickness,Reported_lower_limit_cm\nmeasurement,20,40\n")


def test_published_field_validation_replays_archived_predictions(wrapped_root):
    assert (ROOT / REPORT).read_text(encoding="utf-8") == render(wrapped_root)


def test_catalogue_refuses_to_relabel_an_existing_map():
    record, _, _ = next(fv.catalogue(ROOT))
    changed = dict(record, presentation=dict(record["presentation"], target="Different fallout"))
    with pytest.raises(ValueError, match="map and registry"):
        catalogue_row(changed)


def test_catalogue_uses_geographic_field_qualifiers_only(wrapped_root, monkeypatch):
    from benchmarks.wrapped_angular import catalogue

    monkeypatch.setattr(catalogue, "ROOT", wrapped_root)
    with (ROOT / REPORT).open(encoding="utf-8") as handle:
        field = {r["eruption"]: r for r in csv.DictReader(handle)
                 if r["design"] == "geographic" and r["fold"] == "mean"}
    # Compare the tabulator with the independent, retained fold scores.
    volumes = {}
    for record in wrapped_records(datasets()):
        path = wrapped_root / "data" / record["file"]
        volumes[record["slug"]] = catalogue_row(dict(record, path=path))
    assert volumes.keys() == field.keys()
    for slug, row in volumes.items():
        expected = field[slug]
        assert row["geographic_measured_n"] == int(expected["measured"])
        assert row["geographic_minimum_n"] == int(expected["minima"])
        assert row["observations"] == int(expected["held_out"])
        for key in ("measured_negative_log_score", "measured_coverage95", "minimum_negative_log_score"):
            value = row[f"geographic_{key}"]
            if expected[key] == "":
                assert math.isnan(value)
            else:
                assert float(value) == pytest.approx(float(expected[key]), rel=1e-10)


def test_populated_folds_weight_equally_within_each_design():
    kinds = {i: ("point", i == 5) for i in range(2, 6)}
    rows = [dict(design=d, fold=f, row_id=i, kind="point", cdf=p, log_score=-score)
            for d, f, i, p, score in [("geographic", 0, 2, .5, 1), ("geographic", 0, 3, .5, 3),
                                       ("geographic", 1, 4, .99, 8), ("geographic", 2, 5, .8, 50),
                                       ("distal", 0, 5, .99, 200)]]
    by_design = {r["design"]: r for r in holdout_summary(kinds, rows) if r["fold"] == "mean"}
    geo = by_design["geographic"]
    assert geo["measured_negative_log_score"] == 5
    assert geo["measured_coverage95"] == .5
    assert geo["minimum_negative_log_score"] == pytest.approx(-math.log(.2))
    assert by_design["distal"]["measured_coverage95"] is None


def test_paired_effects_use_physical_rows_and_reject_leakage():
    # The distal test overlaps only one geographic fold and the predictions
    # appear out of design order. An omitted buffer row need not join training.
    kinds = {i: ("point", False) for i in range(2, 6)}
    rosters = {"geographic-0": ([3, 4], [2, 5]), "geographic-1": ([2, 5], [4, 3]),
               "distal-0": ([3, 4], [2])}
    parts, validation, rows = {}, {}, []
    for key, (train, test) in rosters.items():
        design, fold = key.split("-")
        parts[key] = dict(train=train, test=test, fit={"training_rows": train})
        validation.setdefault(design, {"folds": [], "all_folds_passed": True, "negative_log_score": 1})["folds"].append(
            dict(fold=int(fold), sites=len(test), negative_log_score=1, checks={"passed": True}))
        rows.extend(dict(design=design, fold=fold, row_id=i, kind="point", cdf=.4, log_score=-1)
                    for i in test)
    rows.insert(0, rows.pop())

    def check():
        return fv.matched_targets(kinds, iter(rows), parts, validation)

    tables = check()
    assert set(tables["distal"]) == {2} and set(tables["geographic"]) == set(kinds)
    assert tables["distal"][2][1] == [3, 4]
    rows[1], rows[2] = rows[2], rows[1]
    with pytest.raises(ValueError, match="order"):
        check()
    rows[1], rows[2] = rows[2], rows[1]
    rows[-1]["row_id"] = 2
    with pytest.raises(ValueError, match="repeated row"):
        check()
    rows[-1]["row_id"] = 3
    rosters["distal-0"][0].append(2)
    with pytest.raises(ValueError, match="partition"):
        check()
    rosters["distal-0"][0].pop()
    rows[0]["log_score"] = -2
    with pytest.raises(ValueError, match="Fold score"):
        check()
    rows[0]["log_score"] = -1
    for r in rows:
        if r["row_id"] == 2:
            r["kind"] = "upper"
            r["cdf"] = math.exp(-1)
    kinds[2] = ("upper", False)
    check()
    rows[0]["cdf"] = .9
    with pytest.raises(ValueError, match="upper probability"):
        check()
    rows[0]["cdf"] = math.exp(-1)
    validation["distal"]["all_folds_passed"] = False
    with pytest.raises(ValueError, match="Failed"):
        check()
    validation["distal"]["all_folds_passed"] = True
    validation["distal"]["folds"][0]["checks"]["passed"] = "False"
    with pytest.raises(ValueError, match="failed validation"):
        check()


def test_reported_minimum_cannot_disappear_even_if_receipts_change(tmp_path):
    record, data, folder = next(row for row in fv.catalogue(ROOT) if row[0]["slug"] == "mazama")
    raw, fit, _ = fv.checked_inputs(record, data, folder)
    counts = fit["observations"]
    p = record["reported_file"]
    record = dict(record, reported_file="field.csv")
    original = tmp_path / "field.csv"
    original.write_bytes(raw)
    with pytest.raises(ValueError, match="fitting markers"):
        fv.verify_evidence(record, tmp_path, raw, counts)
    original.write_bytes((data / p).read_bytes())
    before = io.StringIO(raw.decode(), newline="")
    rows = list(csv.reader(before))
    i = next(i for i, event in fv.input_kinds(raw).items() if event[1])
    rows[i - 1][rows[0].index("Reported_lower_limit_cm")] = ""
    changed = io.StringIO(newline="")
    csv.writer(changed, lineterminator="\n").writerows(rows)
    altered = changed.getvalue().encode()
    assert fv.input_kinds(altered)[i] == ("point", False)
    recounted = dict(counts, measured=counts["measured"] + 1,
                     at_reported_minimum=counts["at_reported_minimum"] - 1)
    with pytest.raises(ValueError, match="reported evidence"):
        fv.verify_evidence(record, tmp_path, altered, recounted)
    with pytest.raises(ValueError, match="observation counts"):
        fv.verify_evidence(record, tmp_path, raw, recounted)


def test_paired_scores_and_exact_median_error_arithmetic():
    assert fv.field_loss({"log_score": -15, "cdf": .75}, "minimum") == pytest.approx(math.log(4))
    with pytest.raises(ValueError, match="survival"):
        fv.field_loss({"log_score": -15, "cdf": 1}, "minimum")
    with pytest.raises(ValueError, match="probability"):
        fv.field_loss({"log_score": 1}, "interval")
    assert fv.depth_interval({"Limit_cm": ".01"}, "upper") == (F(0), F(1, 100))
    assert fv.depth_interval({"Thickness": ".8", "Reported_lower_limit_cm": ".80"}, "minimum") == (F(4, 5), None)
    with pytest.raises(ValueError, match="minimum"):
        fv.depth_interval({"Thickness": "2", "Reported_lower_limit_cm": "2.00000000000000001"}, "minimum")
    with pytest.raises(ValueError, match="interval"):
        fv.depth_interval({"Lower_cm": "20", "Upper_cm": "10"}, "interval")
    big = F(1 << 4000)
    assert fv.mean_log_ratio([big, 1 / big]) == 0
    assert fv.mean_log_ratio([big, big]) == pytest.approx(4000 * math.log(2))
    assert fv.mean_log_ratio([big, 1 / big, F(10**20, 10**20 + 1)]) == pytest.approx(-1e-20 / 3, abs=1e-35)
    with pytest.raises(ArithmeticError, match="underflows"):
        fv.mean_log_ratio([1 + 1 / big])


def test_matched_catalogue_and_influence(wrapped_root):
    results = fv.paired(wrapped_root)
    dg = results["distal-geographic"]
    overall = dg["pooled"]
    assert len(dg["surveys"]) == 38
    assert dg["surveys"]["vesuvius-1631"]["minimum"] == 11
    assert dg["surveys"]["vesuvius-1631"]["lo"] == pytest.approx(.0666218006)
    assert dg["surveys"]["tambora"]["point"] == 12
    assert dg["surveys"]["tambora"]["minimum"] == 4
    categories = ("point", "minimum", "upper", "interval", "same_train")
    assert [overall[k] for k in categories] == [886, 76, 109, 117, 72]
    assert dg["measured_training_size"]["same"]["n"] == 60
    for comparison in results.values():
        assert sum(g["n"] for g in comparison["measured_training_size"].values()) == comparison["pooled"]["point"]
        assert sum(g["n"] for g in comparison["protocols"].values()) == comparison["pooled"]["n"]
    assert (overall["lo"], overall["hi"]) == pytest.approx((.0167263508, .2254462078))
    assert overall["point_error"] == pytest.approx(.0742025715)
    assert dg["cells"] == 97 and dg["equal_cell_point_loss"] == pytest.approx(.1590258098)
    for field, delta in [("point_loss", .1405072567), ("minimum_loss", .1396070088),
                         ("upper_loss", -.0124164462), ("interval_loss", .3376722690)]:
        assert overall[field] == pytest.approx(delta)
        cases = dg["sensitivity"][field]["omit_eruption"]
        reversals = {
            "upper_loss": ["aira-osumi", "pinatubo-1991-layer-c"],
        }.get(field, [])
        assert [slug for slug, x in cases.items() if delta * x < 0] == reversals
    assert dg["sensitivity"]["lo"]["omit_eruption"]["pinatubo-1991-layer-c"] < 0
    assert dg["sensitivity"]["hi"]["omit_eruption"]["pinatubo-1991-layer-c"] == pytest.approx(.0965365868)
    assert dg["sensitivity"]["lo"]["omit_eruption"]["campanian-ignimbrite"] > 0
    qg = results["quadrants-geographic"]
    assert "hudson-1991" not in qg["surveys"] and len(qg["surveys"]) == 37
    assert qg["pooled"]["n"] == 4575 and qg["pooled"]["point"] == 3153
    assert qg["pooled"]["point_loss"] == pytest.approx(.4286656253)
    assert qg["sensitivity"]["minimum_loss"]["equal_eruption"] < 0 < qg["pooled"]["minimum_loss"]
    assert min(qg["sensitivity"]["point_loss"]["omit_eruption"].values()) > 0
    assert qg["measured_training_size"]["larger"]["point_loss"] < 0
    dq = results["distal-quadrants"]
    assert dq["pooled"]["n"] == 1157 and dq["pooled"]["point_loss"] == pytest.approx(-.1918325072)
    v6 = dq["protocols"]["wrapped-angular-local-direction-v6"]
    assert v6["n"] == 217
    assert (v6["lo"], v6["hi"]) == pytest.approx((-.1098831805, .0408413337))
    vincent = dq["surveys"]["soufriere-st-vincent-2021"]
    assert (vincent["point"], vincent["minimum"]) == (11, 8)
    # Recover both earlier samples with the same held-out rows.
    previous = {k: (217 * v6[k] - 19 * vincent[k]) / 198 for k in ("lo", "hi")}
    assert previous == pytest.approx({"lo": .0208197758, "hi": .1431290533})
    alaska = dq["surveys"]["aniakchak-1931-t1"]
    assert alaska["n"] == 10
    for key, earlier in (("lo", -.0388571119), ("hi", .0455287827)):
        assert (198 * previous[key] - 10 * alaska[key]) / 188 == pytest.approx(earlier)


def test_depth_stress_changes_bounds_only(wrapped_root):
    with pytest.raises(ValueError, match="factor"):
        fv.paired(wrapped_root, F(99, 100))
    result = fv.paired(wrapped_root, F(21, 20))["distal-geographic"]
    s = result["sensitivity"]
    assert result["pooled"]["point_loss"] == pytest.approx(.1405072567)
    assert result["pooled"]["point_error"] == pytest.approx(.0742025715)
    assert s["hi"]["omit_eruption"]["pinatubo-1991-layer-c"] == pytest.approx(.1127654796)
    assert s["lo"]["omit_eruption"]["campanian-ignimbrite"] == pytest.approx(.0932857612)


def test_refresh_preserves_field_notes_on_both_sides_of_contours():
    from benchmarks.wrapped_angular.catalogue import support_page

    heading = "## Thickness–√area extrapolations\n"
    summary = dict(largest_gap=None, contours=[])
    first = support_page("Local stratigraphy.\n\n" + heading + "Volume.", summary)
    edited = first.replace(heading, "Late ash.\n\n" + heading)
    assert support_page(edited, summary) == edited
    assert "Local stratigraphy." in edited and "Late ash." in edited
