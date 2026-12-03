"""The real Campanian source-cell crossing keeps its fitted median."""
from pathlib import Path
import numpy as np

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from benchmarks.wrapped_angular.source_continuation import study_input
from src.empirical_isopach.models.wrapped_angular.packet import MapView, read
from src.empirical_isopach.visualization.thickness_band import PROBABILITIES, field_quantiles


def test_conditioned_quartiles_preserve_median_at_real_crossing():
    record = next(r for r in datasets() if r["slug"] == "campanian-ignimbrite")
    _, meta = audited_data(study_input(record))
    folder = Path(__file__).resolve().parents[1] / "eruptions/campanian-ignimbrite/results/wrapped-angular-covariance"
    view = MapView(read(folder / "posterior.npz", meta), meta["vent_lonlat"][1])
    xy = np.array([[2.92276514, 4.24719476], [90., 35.]])
    raw = view.values(xy, PROBABILITIES)
    assert raw[2, 0] < raw[1, 0]
    band = field_quantiles(view, xy)
    assert np.all(np.diff(band, axis=0) >= 0)
    np.testing.assert_array_equal(band[1], raw[1])
    np.testing.assert_array_equal(band[:, 1], raw[:, 1])
