"""Fixed comparison surveys and control geometry for Lago Teo."""
import numpy as np
import pytest

from benchmarks import andes_chaiten_teo as teo
from benchmarks import andes_chaiten_teo_effect as effect


def test_historical_comparison_changes_one_cell(tmp_path):
    scenarios = list(effect.inputs(tmp_path))
    assert [r[0]["input_sha256"] for r in scenarios] == [
        teo.PREVIOUS[teo.coastal.FITTING],
        "1f4ae8fd1ac36835e625e31c5935620d3aac3e774c19e0ccff9c8a8bc5d161ad",
        effect.LAKE_INPUT]
    _, a, b = [r[1] for r in scenarios]
    np.testing.assert_array_equal(a.xy, b.xy)
    assert a.row_ids[a.log_value != b.log_value].tolist() == [331]
    places, angles, xy = effect.geometry()
    assert xy.shape == (79, 2) and [z["bearing_deg"] for z in angles] == list(range(0, 360, 5))
    assert places[0]["site"] == "LT-LTT-1"
    assert min(s["gap_km"] for s in places[1:]) == pytest.approx(1.149933, abs=1e-6)
    for z in angles:
        bearing, _, radius = teo.GEOD.inv(*teo.VENT, z["lon"], z["lat"])
        assert (bearing-z["bearing_deg"]+180) % 360-180 == pytest.approx(0, abs=1e-9)
        assert radius == pytest.approx(z["radius_km"]*1000, abs=1e-6)
