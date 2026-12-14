"""Audit the reduction on synthetic forecasts, without a fresh Monte Carlo fit."""
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import pacific_hoei_review as r
from benchmarks.european_airfall import read_csv


def test_planned_target_reduction_and_sign():
    rows = []
    for tag in read_csv(r.OUT/"targets.csv"):
        score = {"core": -.5, "candidate": -2.}.get(tag["panel"], -1.)
        rows.append(dict(**tag, passed=True, observed_cm=7., log_score=score,
                         absolute_log_error=.5, cdf=.5, inside50=True, inside95=True))
    paired = r.pairs(rows)
    assert len(rows) == 495 and len(paired) == 568
    stats = r.aggregate(paired)
    by = {(v["panel"], v["comparator"], v["test"], v["weight"]): v for v in stats}
    core = by[("core", "release", "geographic", "group")]
    assert (core["targets"], core["units"]) == (63, 59)
    assert core["nll_change"] == -.5 and core["lower_loss"] == 59
    assert by[("candidate", "core", "geographic", "group")]["nll_change"] == 1.5
    assert by[("core", "release", "geographic-split", "site")]["units"] == 33
    assert by[("candidate", "release", "gsj-broad", "site")]["units"] == 3
    assert by[("core", "release", "gsj-clear", "site")]["units"] == 5
    assert by[("candidate", "release", "distal", "site")]["units"] == 2
    assert by[("release", "release", "geographic", "site")]["tied"] == 63
    rows[0]["observed_cm"] = 6.
    with pytest.raises(ValueError, match="Different test observation"):
        r.pairs(rows)


def test_exposure_vs_site_weight():
    paired = []
    for group, target, change in (("xx", "x", 1.), ("xx", "y", 1.), ("zz", "z", -1.5)):
        paired.append(dict(panel="core", comparator="release", target=target, group=group,
                           design="geographic-0", direct_split="False", pair_passed=target != "x",
                           nll=1., nll_change=change, absolute_log_error=1., error_change=0.,
                           cdf=.5, inside50=True, inside95=True))
    result = {(v["test"], v["weight"]):v for v in r.aggregate(paired)}
    assert result["geographic", "group"]["nll_change"] == -.25
    assert result["geographic", "site"]["nll_change"] == pytest.approx(1./6)
    assert not result["geographic", "group"]["passed"]


def test_effect_masks_gain_loss_and_truncation():
    a = dict(median_map_km3=1., regional_numerics_passed=True, integration_passed=True)
    b = dict(median_map_km3=2., regional_numerics_passed=True, integration_passed=True)
    def fake(values, cm):
        rays = {k:[[0, v, 500]]*len(r.LEVELS) for k, v in values.items()}
        return dict(sites_log_cm={"site": [0., np.log(cm), 2.]}, last_reach_km=rays)
    probes = dict(a=fake({"a":-1, "b":2, "c":500}, 4.), b=fake({"a":2, "b":-1, "c":495}, 2.))
    x = r.contrast("a", "b", dict(a=a, b=b), probes, ["site"])
    assert x["integral_flag"] and x["relative_median_change"] == -.5
    assert x["changed_sites"] == "site" and x["doubling_or_halving"] == 1
    assert x["vanished"] == "a" and x["appeared"] == "b"
    assert x["reach_change_km"] == 5. and x["reach_flag"]


def test_replay_checks_code_and_numeric_values(tmp_path):
    key = "test.csv.gz"
    payload = r.packed([dict(source="name", reading=12.)], compress=True)
    blob = dict(meta=True, products={key:sha256(payload).hexdigest()})
    (tmp_path/key).write_bytes(payload)
    (tmp_path/"receipt.json").write_text(json.dumps(blob))
    def trial(n):
        other = r.packed([dict(source="name", reading=n)], compress=True)
        receipt = dict(meta=True, products={key:sha256(other).hexdigest()})
        r.verify(tmp_path, {key:other, "receipt.json":json.dumps(receipt).encode()})
    trial(12.000000001)
    with pytest.raises(ValueError, match="Changed numeric result"):
        trial(12.1)
    (tmp_path/key).write_bytes(b"damage")
    with pytest.raises(ValueError, match="Changed archived result"):
        trial(12.)


def test_executed_protocol_cardinality_scores_and_area_partitions():
    """Check scientific totals in the shipped summaries without requiring the fit cache."""
    folder = r.OUT/"results"
    receipt = r.read(folder, "receipt")
    assert receipt["plan"] == r.PLAN and receipt["engine_sha256"] == r.ENGINE
    assert receipt["completed"] == 173 and not receipt["missing"]
    for name, checksum in receipt["products"].items():
        assert sha256((folder/name).read_bytes()).hexdigest() == checksum
    designs, folds = r.plan()
    surveys = {v["scenario"]: v for v in read_csv(folder/"surveys.csv")}
    assert surveys.keys() == designs.keys()
    assert all(v["input_sha256"] == designs[name]["fitting_sha256"] for name, v in surveys.items())
    assert all(v["integration_passed"] == v["regional_numerics_passed"] == "True" and
               v["unstable"] == "False" for v in surveys.values())
    allocations = read_csv(folder/"allocations.csv")
    for name, survey in surveys.items():
        fine = [v for v in allocations if v["scenario"] == name and v["rule"] == "fine"]
        for split in (True, False):
            binned = [v for v in fine if (v["bin"] in r.BINS) == split]
            for k in r.VALUE:
                assert sum(float(v[k+"_share"]) for v in binned) == pytest.approx(1., abs=1.e-10)
                assert sum(float(v[k]) for v in binned) == pytest.approx(float(survey[k+"_map_km3"]), abs=1.e-10)
    assert r.read(folder, "numerics")["passed"]
    forecasts = read_csv(folder/"fits.csv")
    assert len(forecasts) == len(folds)
    for row in forecasts:
        key = row["design"]+"-"+row["panel"]
        assert row["passed"] == "True"
        assert all(row[field] == folds[key][field] for field in ("training_sha256", "test_sha256"))
    rows = read_csv(folder/"predictions.csv")
    assert len(rows) == 495
    changes = {}
    geographic = {}
    for row in rows:
        assert row["passed"] == "True"
        if row["design"].startswith("geographic-"):
            geographic.setdefault(row["target"], {})[row["panel"]] = (row["group"], float(row["log_score"]))
    assert len(geographic) == 63
    for station in geographic.values():
        group, core = station["core"]
        release_group, release = station["release"]
        assert group == release_group
        changes.setdefault(group, []).append(release-core)
    group_means = [sum(x)/len(x) for x in changes.values()]
    assert len(group_means) == 59 and sum(v < 0 for v in group_means) == 51
    entry = next(row for row in read_csv(folder/"scores.csv") if row["panel"] == "core" and
                 row["weight"] == "group" and row["test"] == "geographic")
    assert sum(group_means)/len(group_means) == pytest.approx(float(entry["nll_change"]), abs=1.e-12)
    assert float(entry["nll_change"]) == pytest.approx(-.4805, abs=.0001)
    assert len(read_csv(folder/"effects.csv")) == 258
