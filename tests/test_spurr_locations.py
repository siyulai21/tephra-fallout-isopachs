"""Membership and interrupted replay checks for the June location trial."""

import json
import numpy as np
import pytest

from benchmarks.wrapped_angular import spurr_locations as study


def test_single_locations_cover_each_reading_once():
    latitude, folds = study.planned_folds()
    assert latitude == pytest.approx(61.266291333)
    assert len(folds) == 12
    assert sorted(id for *_, split in folds for id in split["test"]) == list(range(2, 14))
    assert sorted(set(split["buffer_km"] for *_, split in folds)) == pytest.approx([2.758201], abs=5e-7)
    assert {int((~train.censored).sum()) for train, _, _ in folds} == {6, 7}
    assert sum(int(test.interval[0]) for _, test, _ in folds) == 3
    assert sum(int(test.censored[0] and not test.interval[0]) for _, test, _ in folds) == 2
    for train, test, split in folds:
        assert set(train.row_ids) == set(range(2, 14)) - set(test.row_ids)
        assert np.linalg.norm(train.xy - test.xy, axis=1).min() == split["nearest_km"]


def test_resume_is_specific_to_the_held_site_and_complete_prediction(tmp_path, monkeypatch):
    trained = []

    def control(train, test, latitude):
        trained.append(int(test.row_ids[0]))
        return dict(kind="control", cdf=0.37, checks={"passed": False})

    monkeypatch.setattr(study, "forecast", control)
    monkeypatch.setattr(study, "engine_sha256", lambda: "test")
    study.run(tmp_path)
    study.run(tmp_path)
    assert sorted(trained) == list(range(2, 14))
    source = tmp_path / "location-01.json"
    target = tmp_path / "location-02.json"
    actual = json.loads(target.read_text())
    target.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="corrupt"):
        study.run(tmp_path)
    actual["prediction"]["cdf"] = 0.9
    target.write_text(json.dumps(actual))
    with pytest.raises(ValueError, match="corrupt"):
        study.run(tmp_path)
    assert len(trained) == 12
