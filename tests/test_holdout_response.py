"""Cases where the spatial training mask can depend on a held-out report type."""

import csv
import json
import math
import numpy as np
import pytest
from benchmarks.wrapped_angular import holdout_response as h
from benchmarks.wrapped_angular import holdout_support as control
from benchmarks.wrapped_angular import holdout_challenge as direct
from benchmarks.wrapped_angular import holdout_results as reduction
from benchmarks.wrapped_angular import holdout_receipts as receipts
from benchmarks.wrapped_angular import holdout_portability as portability
from src.empirical_isopach.core.observations import Observations

GRID = [
    [2, 4],
    [-6, 4],
    [0, 0],
    [2, -3],
    [6, -6],
    [-3, -2],
    [1, -1],
    [-5, -6],
    [-6, -6],
    [-5, 6],
    [-4, 2],
    [3, -3],
    [-3, -1],
    [-3, 6],
]
META = {"vent_lonlat": [0, 0]}


def manufactured(tmp_path, stations=None, codes=None):
    pts = GRID if stations is None else stations
    records = codes or {}
    n = len(pts)
    path = tmp_path / "locations.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Lon", "Lat", "EvidenceID"])
        for j, (x, y) in enumerate(pts):
            w.writerow([x / 100, y / 100, records.get(j + 2, "")])
    return Observations(
        pts, np.arange(n) / 16, np.zeros(n, bool), np.zeros(n), np.arange(2, n + 2)
    ).canonical(), path


def test_one_heldout_report_can_change_its_own_training_data(tmp_path):
    d, path = manufactured(tmp_path)
    i = int(np.flatnonzero(d.row_ids == 11)[0])
    before = h.actual(d, META, path)
    g = control.Geometry(d)
    control.compare(before, g.masks(1, META, path), "starting geometry")
    assert before.buffer == pytest.approx(math.sqrt(2))
    assert g.challenged()[11]
    for change in ("double", "half"):
        assert h.actual(h.intervention(d, i, change), META, path) == before
    altered = h.intervention(d, i, "type")
    after = h.actual(altered, META, path)
    control.compare(after, g.masks(0.5, META, path), "altered geometry")
    assert g.resolve(g.exact - {11}) == after.fraction == 0.5
    for stage in (before, after):
        fold = stage.blocks["geographic-1"]
        assert 11 in fold.test and 11 not in fold.train
    a, b = before.blocks["geographic-1"], after.blocks["geographic-1"]
    assert a.test == b.test and b.train == a.train | {7} and 7 not in a.train
    d.reported_minimum[i] = True
    assert h.actual(d, META, path) == before
    assert h.actual(d.reported_bounds(), META, path) == after


def test_unmodified_full_experiment_and_geometric_challenge_agree(tmp_path):
    d, path = manufactured(tmp_path)
    base = h.actual(d, META, path)
    result = direct.experiment(d, META, path, base)
    events = result["events"]
    assert result["comparisons"] == 42
    assert events and all(e["change"] == "type" for e in events)
    geometry = control.Geometry(d)
    assert {e["row"] for e in events} == geometry.challenged().keys()
    for e in events:
        i = e["row"]
        f = geometry.resolve(geometry.exact - {i})
        alt = geometry.masks(f, META, path)
        assert direct.difference(base, alt, i) == {
            k: v for k, v in e.items() if k not in ("change", "row", "kind")
        }


def test_tied_values_do_not_make_different_stations(tmp_path):
    d, path = manufactured(tmp_path, GRID + [GRID[0]], {2: "sun-YC", 4: "costa-P79"})
    i = int(np.flatnonzero(d.row_ids == 16)[0])
    d.log_value[i] = 0.05
    changed = h.intervention(d, i, "half")
    assert not np.array_equal(d.row_ids, changed.row_ids)
    for f in (0, 0.5, 1):
        canonical = control.Geometry(d).masks(f, META, path)
        assert control.Geometry(changed).masks(f, META, path) == canonical
        for k, block in canonical.blocks.items():
            if 2 in block.test:
                assert not block.train & {16, 4}
            if 16 in block.test or 4 in block.test:
                assert 2 not in block.train
        for kind in h.DESIGNS:
            for k, a, b in h.rules._blocks(
                d, META, *h.rules._inputs(path), kind, f * control.Geometry(d).proposal
            ):
                assert h.Block(h.ids(a), h.ids(b)) == canonical.blocks[f"{kind}-{k}"]


def test_support_conventions_distinguish_minimum_and_interval(tmp_path):
    d, _ = manufactured(tmp_path)
    train, test = d.subset(np.arange(7)), d.subset([7])
    train.reported_minimum[:2] = True
    assert h.rules._support(train, test, [])["status"] == "insufficient-training"
    assert control.supported(list(map(tuple, train.xy[~train.censored])))
    train.reported_minimum[1] = False
    assert h.rules._support(train, test, [])["status"] == "measured"
    train.censored[1] = True
    train.interval_log_upper[1] = train.log_value[1] + 1
    assert h.rules._support(train, test, [])["status"] == "interval-assisted"
    group = train.row_ids[2:4].tolist()
    assert h.rules._support(train, test, [group])["status"] == "insufficient-training"


def test_small_counts_and_affine_rank_are_separate():
    line = [(x, 2 * x) for x in range(6)]
    assert not control.supported(line)
    assert not control.supported([(0, 0), (1, 0), (0, 1)] * 4)
    assert not control.supported(line[:4] + [(0, 1)])
    assert control.supported(line[:5] + [(0, 1)])
    with pytest.raises(ValueError, match="collinearity"):
        control.supported(line[:5] + [(0, 1e-14)])
    with pytest.raises(ValueError):
        control.divide([(0, 0)], 2)


def test_minimum_reversal_and_stress_allow_a_separate_joint_change(tmp_path):
    d, path = manufactured(tmp_path)
    d.reported_minimum[d.row_ids == 11] = True
    base = h.actual(d, META, path)
    data = reduction.supplement(d, META, path, base, control.Geometry(d))
    lower = data["minima"]
    assert lower["targets"] == [11] and lower["fraction"] == 0.5
    [movement] = [a for a in lower["changes"] if a["block"] == "geographic-1"]
    assert movement["held_affected"] == [11] and movement["training_added"] == [7]
    assert not movement["test_removed"] and not movement["test_added"]
    assert min(data["stress"]["point_counts"].values()) == 5
    assert data["first_weakest"] in data["stress"]["failed_training"]
    # The intervention must leave the original event intact.
    assert d.reported_minimum.sum() == 1 and not d.censored.any()
    d.reported_minimum[:] = False
    null = reduction.supplement(d, META, path, base, control.Geometry(d))
    assert null["minima"]["targets"] == null["minima"]["changes"] == []
    assert null["minima"]["point_counts"] == null["point_counts"]


def test_incomplete_and_invalidated_responses_are_rejected(tmp_path):
    d, path = manufactured(tmp_path)
    base = h.actual(d, META, path)
    g = control.Geometry(d)
    result = direct.experiment(d, META, path, base)
    controls = reduction.row_challenge(d, META, path, base, result, g)
    assert {c["row"] for c in controls} == g.challenged().keys()
    with pytest.raises(ValueError, match="Threshold probes missing"):
        reduction.row_challenge(d, META, path, base, {**result, "comparisons": 41}, g)
    with pytest.raises(ValueError, match="Critical set"):
        reduction.row_challenge(d, META, path, base, {**result, "events": []}, g)
    result["events"][0]["change"] = "double"
    with pytest.raises(ValueError, match="magnitude"):
        reduction.row_challenge(d, META, path, base, result, g)


def test_counts_and_example_use_raw_extent_and_supported_targets(capsys):
    # The strict historical CLI also re-opens the original 31-survey
    # registry and source. Allow new entries and new model versions in CI.
    def totals(name, *columns):
        with (h.STUDY / name).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return tuple(sum(int(row[key]) for row in rows) for key in columns)

    assert totals("surveys.csv", "rows", "reported_minima") == (4231, 637)
    assert totals(
        "designs.csv", "available_blocks", "nonempty_tests", "targets_with_training", "nominal_targets"
    ) == (262, 263, 9408, 9531)
    assert totals(
        "collective.csv", "changed_blocks_when_supported", "lost_blocks", "held_target_block_changes"
    ) == (116, 24, 1564)
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.models.wrapped_angular.validation import DESIGNS, partitions

    source = receipts.ROOT / "data/replay/tambora-supplied-observations.csv"
    data, meta = audited_data(source)
    masks = {f"{d}-{k}": {"train": train.row_ids.tolist(), "test": test.row_ids.tolist()}
             for d in DESIGNS for k, train, test in partitions(data, meta, source, d)}
    receipts.check_example(rebuilt=masks)
    with (receipts.ROOT / "comparisons/model-holdouts.csv").open() as stream:
        original = [r for r in csv.DictReader(stream) if r["eruption"] == "tambora"]
    assert len(original) == 27
    for r in original:
        ids = masks[f"{r['design']}-{r['fold']}"]
        assert r["split_sha256"] == receipts.digest(json.dumps(ids, sort_keys=True).encode())
        assert r["input_sha256"] == meta["input_sha256"]
        assert int(r["training"]) == len(ids["train"])
        assert int(r["withheld"]) == int(r["measured"]) == len(ids["test"])
    out = capsys.readouterr().out
    assert "Line 4  118.72, -8.45  10 cm  added to training" in out


def test_changed_record_is_rejected_even_with_new_file_digest(tmp_path):
    path = h.STUDY / "cases/tambora.json"
    changed = path.read_bytes().replace(b'"comparisons": 78', b'"comparisons": 77')
    assert changed != path.read_bytes()
    copy = tmp_path / path.name
    copy.write_bytes(changed)
    with pytest.raises(ValueError, match="edition"):
        receipts.receipt(copy, h.digest(path))
    with pytest.raises(ValueError, match="Broken record"):
        receipts.receipt(copy, h.digest(copy))


def test_unsupported_survey_records_and_aggregate_counts_are_separate():
    unsupported = h.Sample(None, None, {})
    original = h.Sample(
        1.0,
        1.0,
        {
            "geographic-0": h.Block(frozenset({2}), frozenset({3})),
            "quadrants-3": h.Block(frozenset(), frozenset({2, 3})),
        },
    )
    delta = reduction.changes(original, unsupported, {2, 3})
    assert delta == {"unavailable": True, "lost": ["geographic-0"]}
    assert reduction.changed_totals(delta) == ["none", 1, 0, 0, 0]


def test_cross_installation_changes_limited_to_buffer_distance():
    original = dict(identity=dict(slug="a", buffer_km=20.0), events=[])
    repeat = dict(identity=dict(slug="a", buffer_km=20.0 + 1e-12), events=[])
    assert 0 < float(portability.pair(original, repeat)[2]) < 1e-9
    assert portability.pair(original, original)[2] == 0
    for key, value in [("events", [{"row": 17}]), ("extra", True)]:
        with pytest.raises(ValueError, match="response"):
            portability.pair(original, {**repeat, key: value})
    with pytest.raises(ValueError, match="one micrometre"):
        portability.pair(original, dict(identity=dict(slug="a", buffer_km=20.0 + 1e-8), events=[]))
    assert original["identity"]["buffer_km"] == 20.0


def test_two_saved_installations_preserve_membership_and_all_group_checks():
    other = portability.SECOND
    receipts.checked(
        other / "evidence.json", "37e01acb4c379aa58f0eaa4d68e2e3a7fb93b7f76fd5e89a17d3d43a2b6e1dff"
    )
    saved = (h.STUDY / "portability.csv").read_bytes()
    assert portability.compare(other / "cases", other) == saved
    rows = list(csv.DictReader(saved.decode().splitlines()))
    assert len(rows) == 31
    assert sum(float(row["difference_km"]) > 0 for row in rows) == 11
    assert sum(float(row["difference_km"]) < 0 for row in rows) == 20
    largest = max(rows, key=lambda row: abs(float(row["difference_km"])))
    assert largest["survey"] == "el-chichon-1982"
    assert largest["difference_km"] == "-5.2975E-12"


def test_same_stack_portability_negative_control(tmp_path):
    study = h.STUDY
    body = portability.compare(study / "cases", study).decode().splitlines()
    rows = list(csv.DictReader(body))
    assert len(rows) == 31 and all(float(r["difference_km"]) == 0 for r in rows)
    with pytest.raises(ValueError, match="Incomplete second run"):
        portability.compare(tmp_path, study)
