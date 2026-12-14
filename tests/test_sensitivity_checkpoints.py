"""Test isolated refit reuse on an actual revised input, without running a large fit."""
import json

import numpy as np
import pytest

from benchmarks.wrapped_angular import survey_sensitivity as driver
from benchmarks.wrapped_angular import toya_caulle_sensitivity as worker


def test_reuse_and_reject_tampering(tmp_path, monkeypatch):
    slug = "mount-st-helens-1980"
    threshold, sentinels, choices = driver.review(slug)
    name = next(iter(choices))
    scenarios = {name: choices[name]}
    fits = []

    class Uniform:
        def quantiles(self, xy, q):
            return np.zeros((len(q), len(xy)))

    def fit(train, lat):
        fits.append(len(train.xy))
        return Uniform(), None, None, None

    def integrate(*args):
        return {"passed": True, "volumes_km3": (0.1, 0.2, 0.3)}

    def trial(level):
        worker.run_scenarios(slug, False, scenarios, sentinels, level,
                             checkpoints=tmp_path, output=tmp_path / "results.csv")
        return (tmp_path / "results.csv").read_bytes()

    monkeypatch.setattr(worker, "fit", fit)
    monkeypatch.setattr(worker, "integrate", integrate)
    monkeypatch.setattr(worker, "numerical_checks", lambda detail: {"passed": True})
    original = trial(3)
    assert trial(3) == original and len(fits) == 1
    checkpoint, = (tmp_path / slug).glob("*.json")
    assert trial(4) != original and len(fits) == 2
    edited = json.loads(checkpoint.read_text())
    edited["result"]["median_map_km3"] = 1.0
    checkpoint.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="Damaged sensitivity checkpoint"):
        trial(3)
