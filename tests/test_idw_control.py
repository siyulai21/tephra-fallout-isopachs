"""Frozen IDW benchmark, including independent score and neighbour checks."""
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
from statistics import fmean

import pytest

from benchmarks.wrapped_angular import idw_control as ic


def site(lon, lat, depth):
    return ic.Site(0, "", "measured", lon, lat, depth)


def predict(training, point=(0., 0.)):
    transform = ic.make_laea_transform(*point)[0]
    return ic.support_rows(training, [site(*point, 1.)], point, transform)[0]


def test_absent_single_and_constant_control():
    empty = predict([])
    assert empty["locations"] == 0 and empty["arithmetic_cm"] is None and empty["hull"] == "undefined"
    only = predict([site(1., 1., 6.)])
    assert only["locations"] == only["neighbours"] == only["effective_k"] == 1
    assert only["radial"] == "below" and only["hull"] == "outside"
    fixed = predict([site(i, i+1, 6.) for i in range(1, 20)])
    assert fixed["neighbours"] == 15 and 1 < fixed["effective_k"] < 15
    for r in (only, fixed):
        for key in ("arithmetic_cm", "geometric_cm", "constant_cm"):
            assert r[key] == pytest.approx(6.)
    with pytest.raises(ValueError):
        predict([site(1., 1., None)])
    with pytest.raises(ValueError):
        predict([site(1., 1., 0.)])


def test_inverse_square_and_constant_are_distinct():
    # WGS84 equatorial distances are exactly proportional to longitude in this range.
    record = predict([site(-1., 0., 2.), site(2., 0., 32.)])
    assert record["arithmetic_cm"] == pytest.approx(.8*2 + .2*32)
    assert record["geometric_cm"] == pytest.approx(2**.8 * 32**.2)
    assert record["constant_cm"] == pytest.approx(8.)
    assert record["effective_k"] == pytest.approx(25/17)
    assert record["hull"] == "inside" and record["radial"] == "below"
    other = predict([site(-1., 0., 2.), site(-1., 0., 8.), site(2., 0., 32.)])
    assert other["locations"] == 2 and other["arithmetic_cm"] == pytest.approx(.8*5 + .2*32)
    assert other["geometric_cm"] == pytest.approx(4**.8 * 32**.2)
    assert other["constant_cm"] == pytest.approx(math.sqrt(4*32))
    extreme = predict([site(-1., 0., 1e-300), site(1., 0., 1e300)])
    assert extreme["geometric_cm"] == pytest.approx(1.)
    assert extreme["arithmetic_cm"] == pytest.approx(.5e300)


def test_tie_coincidence_pole_and_dateline():
    training = [site(float(i), 0., 1.) for i in range(1, 16)] + [site(-15., 0., 10.)]
    equal = predict(training)
    assert equal["neighbours"] == 16 and equal["extra_ties"] == 1
    assert predict(training[::-1]) == equal
    repeated = predict([site(180., 0., 1.), site(-180., 0., 9.), site(-179., 0., 10.)], (180., 0.))
    assert repeated["locations"] == 2 and repeated["neighbours"] == 1
    assert repeated["nearest_m"] == repeated["last_m"] == 0 and repeated["zero_distance"]
    assert repeated["arithmetic_cm"] == 5. and repeated["geometric_cm"] == pytest.approx(3.)
    polar = predict([site(88., 90., 1.), site(-10., 90., 25.)], (0., 90.))
    assert polar["locations"] == 1 and polar["hull"] == "inside" and polar["zero_distance"]
    assert polar["arithmetic_cm"] == 13 and polar["geometric_cm"] == pytest.approx(5.)
    split = predict([site(179.9, 0., 4.), site(-179.9, 0., 8.)], (180., 0.))
    assert split["arithmetic_cm"] == pytest.approx(6.) and 11000 < split["nearest_m"] < 11200
    assert split["hull"] == "inside"
    with pytest.raises(ValueError):
        ic.canonical(0., 91.)


def sample_packet():
    source = b"""EvidenceID,Lon,Lat,Thickness,Kind,Reported_lower_limit_cm,Pseudo
measured,1,0,4,measurement,,
minimum,-1,0,12,measurement,12,
up,2,0,,upper_limit,,
interval,0,2,,interval,,
masked,0.000001,0,1000,measurement,,
target,0,0,6,measurement,,
pseudo,0,0,333,measurement,,true
"""
    held = b"""row_id,kind,log_score,cdf,primary_median_cm,bed_median_cm,design,fold
7,point,-0.01,0.5,4,6,geographic,0
"""
    fit = dict(training_rows=[2, 3, 4, 5], screen_mass_retained=.99999, max_ep_residual=0.,
               corrections=[dict(relative_ess=1., log_evidence_correction=0.)])
    parts = {"geographic-0": dict(train=[2, 3, 4, 5], test=[7], fit=fit)}
    diagnostics = dict(screen_retained=.99999, max_ep_residual=0., min_relative_ess=1.,
                       log_evidence_scramble_range=0., passed=True)
    data = {"input": source, "partitions.json": ic.serialize(parts), "heldout.csv.gz": ic.compressed(held)}
    report = dict(input_sha256=ic.digest(source), vent_lonlat=[0., 0.],
                  observations=dict(sites=6, measured=3, at_reported_minimum=1, upper=1, interval=1),
                  regional_numerics=diagnostics, artifacts_sha256={k: ic.digest(v) for k, v in data.items()},
                  validation=dict(geographic=dict(all_folds_passed=True,
                                                  folds=[dict(fold=0, sites=1, checks=diagnostics)])))
    return dict(data, **{"report.json": ic.serialize(report)})


def replace_content(raw, key, data):
    report = json.loads(raw["report.json"])
    report["artifacts_sha256"][key] = ic.digest(data)
    return {**raw, key: data, "report.json": ic.serialize(report)}


def test_archived_split_mask_qualifiers_and_identity(tmp_path):
    raw = sample_packet()
    blocks, pairs = ic.score_case("sample", raw)
    assert len(blocks) == 9 and len(pairs) == 2
    assert all(r["status"] == "absent" for r in blocks[1:])
    first = blocks[0]
    assert first["status"] == "passed" and first["masked"] == first["pseudo_skipped"] == 1
    assert first["train"] == 4 and first["fitted_train_omitted"] == 2 and first["measured_train_omitted"] == 3
    assert [r["arithmetic_cm"] for r in pairs] == [8., 4.]
    assert pairs[0]["geometric_cm"] == pytest.approx(math.sqrt(48.))
    assert all(r["bed_cm"] == 6. and r["measured_cm"] == 6. for r in pairs)
    with pytest.raises(ValueError, match="input mismatch"):
        ic.verify_source("sample", dict(raw, input=raw["input"]+b"\n"))
    duplicate = gzip.decompress(raw["heldout.csv.gz"])
    duplicate += duplicate.splitlines()[1]+b"\n"
    with pytest.raises(ValueError, match="duplicate forecast"):
        ic.verify_source("sample", replace_content(raw, "heldout.csv.gz", ic.compressed(duplicate)))
    overlap = json.loads(raw["partitions.json"])
    overlap["geographic-0"]["train"].append(7)
    with pytest.raises(ValueError, match="train and test IDs"):
        ic.verify_source("sample", replace_content(raw, "partitions.json", ic.serialize(overlap)))
    paths = ic.case_paths({"slug": "sample", "file": "inputs/sample.csv"})
    for k, p in paths.items():
        file = tmp_path / p
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw[k])
    (tmp_path / "data/datasets.json").write_bytes(ic.serialize(dict(datasets=[
        {"slug": "sample", "file": "inputs/sample.csv"}])))
    assert ic.published("sample", tmp_path) == ("sample", raw)
    with pytest.raises(ValueError, match="registered dataset"):
        ic.published("absent", tmp_path)


def test_problem_disclosure_retains_failures_and_skips_only_in_clean_view():
    raw = sample_packet()
    split = json.loads(raw["partitions.json"])
    split["geographic-0"]["fit"]["max_ep_residual"] = 3e-6
    failed = replace_content(raw, "partitions.json", ic.serialize(split))
    report = json.loads(failed["report.json"])
    group = report["validation"]["geographic"]
    group.update(all_folds_passed=False)
    group["folds"][0]["checks"].update(max_ep_residual=3e-6, passed=False)
    failed["report.json"] = ic.serialize(report)
    slots, rows = ic.score_case("failed", failed)
    assert slots[0]["reason"] == "ep_residual" and slots[0]["status"] == "failed"
    summary, _, _ = ic.summarise_all(slots, rows)
    assert summary[0]["paired"] == 0 and summary[0]["bed_log_abs"] is None
    assert summary[1]["paired"] == 1 and summary[1]["bed_log_abs"] == 0.
    assert ic.numerical_status({}, {})[0] == "unverified"
    assert ic.forecast(None)[2] == "forecast_missing"
    assert ic.forecast({"bed_median_cm": "NaN", "primary_median_cm": ".1"})[2] == "invalid_bed"
    header = gzip.decompress(raw["heldout.csv.gz"]).splitlines()[0]+b"\n"
    slots, rows = ic.score_case("empty", replace_content(raw, "heldout.csv.gz", ic.compressed(header)))
    assert slots[0]["bad_forecasts"] == 1 and slots[0]["fitted_usable"] == 0
    assert all(r["invalid"] == "forecast_missing" for r in rows)
    split["geographic-0"]["train"] = split["geographic-0"]["fit"]["training_rows"] = [3]
    slots, rows = ic.score_case("floor", replace_content(raw, "partitions.json", ic.serialize(split)))
    assert rows[0]["neighbours"] == 1 and rows[1]["invalid"] == "no_training_points"


def test_equal_eruption_then_fold_and_exact_factor_of_two():
    def single(slug, fold, multiplier):
        r = dict(slug=slug, fold=fold, measured_cm=1., bed_cm=multiplier, primary_cm=1.,
                 arithmetic_cm=1., geometric_cm=1., constant_cm=1., invalid="", status="passed")
        return {**r, "_metrics": ic.metrics(r)}
    rows = [single("a", 0, 2.)]*10 + [single("a", 1, 8.), single("b", 0, .5)]
    result = ic.summarise(rows, clean=True)
    assert (result["paired"], result["folds"], result["cases"]) == (12, 3, 2)
    assert result["bed_log_abs"] == pytest.approx(1.5*math.log(2.))
    assert result["bed_log_bias"] == pytest.approx(.5*math.log(2.))
    assert result["bed_over_twice"] == .25 and result["bed_below_half"] == 0
    assert result["positive_arithmetic"] == 2 and result["negative_arithmetic"] == 0


def test_published_aggregates_independently_from_measured_pairs():
    root = ic.BASE
    assert ic.digest((root / "PROTOCOL.md").read_bytes()) == ic.PROTOCOL
    assert ic.digest((root / "manifest.json").read_bytes()) == ic.PIN
    for folder in (root, *sorted((root / "additional").glob("*"))):
        receipt = json.loads((folder / "receipt.json").read_text())
        for filename, expected in receipt["uncompressed_sha256"].items():
            data = (folder / filename).read_bytes()
            assert ic.digest(gzip.decompress(data) if filename.endswith(".gz") else data) == expected
        grouped = defaultdict(list)
        rows = list(csv.DictReader(io.StringIO(gzip.decompress((folder / "pairs.csv.gz").read_bytes()).decode())))
        assert len(rows) == 2*receipt["population"]["measured"]
        for r in rows:
            if r["status"] != "passed" or r["invalid"]:
                continue
            for method in ic.METHODS:
                key = (r["design"], r["policy"], method, r["slug"], r["fold"])
                ratio = float(r[method+"_cm"]) / float(r["measured_cm"])
                grouped[key].append(abs(math.log(ratio)))
        by_case = defaultdict(list)
        for key, vals in grouped.items():
            by_case[key[:-1]].append(fmean(vals))
        by_study = defaultdict(list)
        for key, vals in by_case.items():
            by_study[key[:-1]].append(fmean(vals))
        with (folder / "scores.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["slug"] == "all" and row["scope"] == "clean":
                    for method in ic.METHODS:
                        per_case = by_study[row["design"], row["policy"], method]
                        assert int(row["cases"]) == len(per_case)
                        assert float(row[method+"_log_abs"]) == pytest.approx(fmean(per_case), abs=3e-10)
    assert len(json.loads((root / "manifest.json").read_text())["cases"]) == 29
    with (root / "folds.csv").open() as stream:
        slots = list(csv.DictReader(stream))
    assert Counter(row["status"] for row in slots) == {"passed":245, "absent":16}
    assert sum(int(r["test_measured"]) for r in slots) == 5818
    assert sum(int(r["test"]) for r in slots) == 8252
    assert sum(r["status"] == "passed" and not int(r["test_measured"]) for r in slots) == 4
    assert min(int(r["train_measured"]) for r in slots if r["status"] == "passed") == 2


@pytest.mark.parametrize("slug,count", [("mount-st-helens-1980", 180), ("fuji-1707", 69), ("tambora", 26)])
def test_superseded_cases_and_registry_can_be_read_offline(tmp_path, monkeypatch, slug, count):
    frozen = json.loads((ic.BASE / "manifest.json").read_text())
    entries = [dict(path="data/datasets.json", sha256=frozen["registry_sha256"]),
               *(frozen["cases"][slug][key] for key in ic.FILES)]

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected dependency on the Git object database")

    monkeypatch.setattr(ic.subprocess, "check_output", forbidden)
    restored = {}
    for item in entries:
        local = tmp_path / item["path"]
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text("replaced by later edition")
        data = ic.read_source(tmp_path, item["path"], item["sha256"])
        assert ic.digest(data) == item["sha256"]
        saved = ic.BASE / "baseline" / item["path"]
        if slug == "tambora" and local.name in ic.FILES:
            saved = ic.ROOT / "data/audits/tambora-1815/legacy" / local.name
        assert data == saved.read_bytes()
        restored[local.name] = data
    report = json.loads(restored["report.json"])
    assert report["observations"]["sites"] == report["observations"]["measured"] == count


def test_matched_helens_forecasts_and_training_set_changes():
    root = ic.BASE / "helens-matched"
    with (root / "targets.csv").open() as source:
        records = list(csv.DictReader(source))
    keys = {(r["design"], r["code"]) for r in records}
    assert len(keys) == len(records) == 412
    paired = [r for r in records if r["old_fold"] != ""]
    assert Counter(r["design"] for r in paired) == {"geographic": 180, "quadrants": 180, "distal": 45}
    assert Counter(r["status"] for r in records) == {"changed_label": 36, "same_label": 369, "revision_only": 7}
    for r in records:
        if r["status"] == "revision_only":
            assert r["design"] == "distal" and not r["old_bed_cm"]
        elif r["status"] == "changed_label":
            assert r["design"] == "geographic" and r["old_fold"] != r["new_fold"]
        assert float(r["new_nearest_any_km"]) <= float(r["new_nearest_measured_km"])
    by_fold = defaultdict(list)
    for r in records:
        by_fold[r["design"], r["old_fold"], r["new_fold"]].append(r)
    with (root / "folds.csv").open() as source:
        blocks = list(csv.DictReader(source))
    assert len(blocks) == len(by_fold)
    for block in blocks:
        subsample = by_fold[block["design"], block["old_fold"], block["new_fold"]]
        targets = {r["code"] for r in subsample}
        assert set(block["target_ids"].split("|")) == targets
        assert int(block["targets"]) == len(targets)
        used = set()
        for key in ("added", "removed", "retained", "new_minimum", "new_interval"):
            labels = set(filter(None, block[key+"_ids"].split("|")))
            size = {"new_minimum": "new_minima", "new_interval": "new_intervals"}.get(key, key)
            assert len(labels) == int(block[size] or "0")
            assert not labels & (targets | used)
            used |= labels
        if block["old_fold"]:
            assert int(block["legacy_old"]) == int(block["retained"]) + int(block["removed"])
            assert int(block["legacy_new"]) == int(block["retained"]) + int(block["added"])
    with (root / "summary.csv").open() as source:
        scores = list(csv.DictReader(source))
    for r in scores:
        if r["targets"] == "matched" and r["group"] == "all":
            rows = [s for s in paired if s["design"] == r["design"]]
            error = [math.log(float(s[r["arm"]+"_bed_cm"])/float(s["measured_cm"])) for s in rows]
            assert len(rows) == int(r["n"])
            assert fmean(map(abs, error)) == pytest.approx(float(r["bed_mean_abs_log"]), abs=1e-9)
            assert sum(z < -math.log(2) for z in error) == int(r["bed_below_half"])


def test_helens_fixed_identical_targets_and_checked_envelopes():
    root = ic.BASE / "helens-fixed"
    rec = json.loads((root / "receipt.json").read_bytes())
    for file, expected in rec["uncompressed_sha256"].items():
        raw = (root / file).read_bytes()
        assert ic.digest(gzip.decompress(raw) if file.endswith(".gz") else raw) == expected
    with (ic.ROOT / "data/inputs/mount-st-helens-1980-reinspection-fitting.csv").open() as f:
        source = dict(enumerate(csv.DictReader(f), 2))
    with (root / "pairs.csv").open() as f:
        pairs = {(r["design"]+"-"+r["fold"], int(r["row_id"])): r for r in csv.DictReader(f)}
    assert len(pairs) == 464
    assert Counter(r["kind"] for r in pairs.values()) == dict(point=412, minimum=40, interval=12)
    assert rec["numerical_checks_passed"] == rec["total_numerical_checks"] == 16
    expected = {"geographic-0": 4, "geographic-1": 22, "geographic-2": 26, "geographic-3": 26,
                "quadrants-0": 4, "quadrants-1": 26, "quadrants-3": 16, "distal-0": 26}
    for name, added in expected.items():
        run = {}
        for arm in ("legacy", "revised"):
            envelope = json.loads(gzip.decompress((root / arm / (name+".json.gz")).read_bytes()))
            data = envelope["data"]
            assert ic.digest(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()) == envelope["sha256"]
            info = data["identity"]
            assert info["law"] == "point" and info["backend"] == "accelerated" and info["power"] == 12
            assert info["engine_sha256"] == rec["engine_sha256"] and info["study"] == rec["trial_sha256"]
            assert info["input_sha256"] == rec["signed_revision"]["input"]
            assert not set(info["training_rows"]) & set(info["target_rows"])
            assert info["fold"] == name
            if arm == "legacy":
                assert info["fixed_mask_protocol"] == rec["protocol_sha256"]
                assert info["legacy_input"] == rec["legacy_input_sha256"]
                assert info["legacy_arm_code"] == ic.digest((ic.BASE / "helens_refit.py").read_bytes())
            details = data["result"]["detail"]
            evidence = [r["log_evidence_correction"] for r in details["corrections"]]
            assert data["result"]["checks"]["passed"]
            assert details["screen_mass_retained"] >= .99998 and details["max_ep_residual"] < 3e-6
            assert min(r["relative_ess"] for r in details["corrections"]) >= .1
            assert max(evidence)-min(evidence) < .1
            run[arm] = info, data["result"]["predictions"]
        (before, old), (after, new) = run.values()
        assert before["target_rows"] == after["target_rows"]
        assert before["training_rows"] == [row for row in after["training_rows"] if row <= 181]
        assert len(after["training_rows"]) - len(before["training_rows"]) == added
        assert old["kind"] == new["kind"] and old["observed"] == new["observed"]
        for j, idx in enumerate(after["target_rows"]):
            pair = pairs.pop((name, idx))
            field = source[idx]
            assert pair["code"] == field["EvidenceID"] and pair["kind"] == new["kind"][j]
            assert pair["joint_checks_passed"] == "True"
            if pair["kind"] == "point":
                assert idx <= 181 and float(pair["measured_cm"]) == float(field["Thickness"])
            else:
                assert idx > 181 and not pair["measured_cm"]
                assert pair["minimum_cm"] == field["Reported_lower_limit_cm"]
                assert (pair["lower_cm"], pair["upper_cm"]) == (field["Lower_cm"], field["Upper_cm"])
            for arm, pred in (("legacy", old), ("revised", new)):
                assert float(pair[arm+"_event_log_score"]) == pytest.approx(pred["score"][j], rel=1e-10)
                for method in ("bed", "primary"):
                    val = math.log(float(pair[arm+"_"+method+"_cm"]))
                    assert val == pytest.approx(pred[method][j], abs=1e-10)
    assert not pairs


def test_helens_equal_fold_contrasts_only_count_measurements():
    root = ic.BASE / "helens-fixed"
    groups = defaultdict(list)
    with (root / "pairs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["kind"] == "point":
                groups[r["design"], r["fold"]].append(r)
    assert len(groups) == 8
    by_design = defaultdict(list)
    for (design, _), subset in groups.items():
        stats = {}
        for arm in ("legacy", "revised"):
            vals = [math.log(float(r[arm+"_bed_cm"])/float(r["measured_cm"])) for r in subset]
            stats[arm] = fmean(map(abs, vals))
        by_design[design].append((len(subset), stats["legacy"], stats["revised"]))
    with (root / "designs.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 6 and {s["scope"] for s in scores} == {"clean", "all_finite"}
    for s in scores:
        folds = by_design[s["design"]]
        assert len(folds) == int(s["folds"])
        assert sum(n for n, _, _ in folds) == int(s["eligible"]) == int(s["paired"])
        delta = fmean(b-a for _, a, b in folds)
        assert float(s["change_bed_abs_log"]) == pytest.approx(delta, abs=1e-10)
        assert float(s["legacy_bed_abs_log"]) == pytest.approx(fmean(a for _, a, _ in folds), abs=1e-10)
        assert float(s["revised_bed_abs_log"]) == pytest.approx(fmean(b for _, _, b in folds), abs=1e-10)
