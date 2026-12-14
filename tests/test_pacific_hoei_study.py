"""Tests of support allocation, holdouts and resumable units without model fitting."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import pacific_hoei_study as h
from benchmarks import pacific_hoei_variants as specs


@pytest.fixture(scope="module")
def planned():
    designs, folds = h.plan()
    return designs, folds, h.probe_layout(designs)


def test_layout_and_checkpoints(tmp_path, planned):
    designs, folds, layout = planned
    places, rays, coordinates, primary = layout
    assert len(primary) == 98 and set(primary) <= set(places)
    assert set(places) == primary | {k for d in designs.values() for k in d["add"]}
    assert coordinates.shape == (len(places) + len(h.KM)*15, 2)
    assert list(rays)[-1] == "release-ichihara"
    origins = coordinates[len(places)::len(h.KM)]
    assert np.allclose(origins[:-1], designs["candidate"]["vent_lonlat"], rtol=0, atol=1e-10)
    assert np.allclose(origins[-1], designs["release"]["vent_lonlat"], rtol=0, atol=1e-10)
    case = "geographic-0-core"
    key = h.identity(case, "accelerated", designs, folds)
    assert not h.complete(tmp_path, key)
    p = tmp_path/"prediction.json"
    h.atomic_json(p, {"data": 42})
    frame = tmp_path/"complete.json"
    h.atomic_json(frame, dict(identity=key, artifacts={p.name: h.digest(p)}))
    assert h.complete(tmp_path, key)
    with pytest.raises(ValueError, match="Stale"):
        h.complete(tmp_path, h.identity(case, "reference", designs, folds))
    p.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Damaged"):
        h.complete(tmp_path, key)


class Flat:
    params = None

    def bank(self, xy):
        return np.zeros((2, 4, len(xy)))

    def quantiles(self, xy, levels, **kwargs):
        assert tuple(levels) == tuple(h.PROBABILITIES)
        return np.broadcast_to(np.log([[.1], [2.], [4.]]), (3, len(xy)))


def test_capture_and_partition_of_known_surface():
    xy = np.array([[1, 1], [2, 1], [1, 2], [20, 3]], float)
    data = SimpleNamespace(xy=xy, censored=np.array([False, False, False, True]))
    report = h.full_integral(Flat(), data, {"vent_lonlat": [138, 35]})
    assert report["support"]["maximum_km"] == pytest.approx(np.sqrt(5))
    assert report["integral"]["farthest_station_radius_km"] > 19
    area = np.pi*h.EarthDomain.wgs84(35).rho_max**2
    volumes = report["integral"]["volumes_km3"]
    np.testing.assert_allclose(volumes, area*1.e-5*np.array([.1, 2, 4]), rtol=5.e-6)
    for rule, composition in zip(report["integral"]["rules"], report["support"]["volumes_km3"], strict=True):
        np.testing.assert_allclose(np.sum(composition, axis=0), rule["volumes_km3"], rtol=1.e-11)
    np.testing.assert_allclose(np.sum(report["support"]["shares"], axis=1), 1., rtol=1.e-11)
    assert len(h.BINS) == 5


def test_support_priority_and_angles():
    # The origin is closer than every measurement yet enclosed by their hull.
    enclosed = h.Support(np.array([[0, 2], [2, 0], [0, -2], [-2, 0]], float))
    assert enclosed.start == 0. and enclosed.width == 90.
    assert enclosed.index(np.array([[0., 0.]]))[0] == 0
    g = h.Support(np.array([[1., 0.], [1., 1.], [3., 0.]]))
    probes = np.array([[1., .5], [.5, 0.], [-4., 1.], [0., 2.], [2., 1.]])
    np.testing.assert_array_equal(g.index(probes), np.arange(5))


def test_ray_thresholds_and_nonarrival(planned):
    designs, _, layout = planned
    trial = h.queries(Flat(), designs["candidate"]["vent_lonlat"], layout, True)
    assert len(trial["last_reach_km"]) == 15
    for records in trial["last_reach_km"].values():
        np.testing.assert_array_equal(records, [[-1, 500, 500]]*3+[[-1, -1, 500], [-1]*3, [-1]*3])
    only = h.queries(Flat(), designs["release"]["vent_lonlat"], layout, False)
    assert not only["last_reach_km"]
    assert trial["sites_log_cm"] == only["sites_log_cm"]


def test_no_case_labels_needed_for_replay(tmp_path, planned):
    designs, folds, _ = planned
    ledger, symbols = specs.inputs()
    tables = specs.render(designs, ledger, symbols)
    folder = tmp_path/"inputs"
    folder.mkdir()
    for case in ("core", "ceiling-mixed", "release"):
        path = folder/(case+".csv")
        path.write_bytes(tables[case])
        data, meta, held, ids = h.inputs_for(tmp_path, case, designs, folds)
        assert len(data.xy) == designs[case]["n"]
        assert meta["input_sha256"] == designs[case]["fitting_sha256"]
        assert data.censored.sum() == (2 if case == "ceiling-mixed" else 0)
        assert held is None and ids is None
        path.write_bytes(tables[case]+b"\n")
        with pytest.raises(ValueError, match="Changed input"):
            h.inputs_for(tmp_path, case, designs, folds)


def test_forecast_identity(monkeypatch):
    data = SimpleNamespace(xy=np.array([[0., 1.], [1., 0.], [2., 1.]]))
    held = SimpleNamespace(row_ids=np.array([3, 2]), log_value=np.log([2., 4.]))
    meta = {"vent_lonlat": [138., 35.]}
    def fake(train, latitude, target):
        assert train is data and latitude == 35. and target is held
        return None, None, dict(row_id=held.row_ids, log_score=[-5., 1.], cdf=[.25, .975],
                                bed_median_cm=[1., 4.], primary_median_cm=[.5, 3.]), {}
    monkeypatch.setattr(h, "effective", lambda d, m: "original")
    monkeypatch.setattr(h, "fit", fake)
    monkeypatch.setattr(h, "numerical_checks", lambda d: {"passed": True})
    result = h.forecast(data, meta, held, {2:"deep", 3:"shallow"})
    records = result["scores"]
    assert records["shallow"]["inside50"] and records["deep"]["inside95"]
    assert records["shallow"]["absolute_log_error"] == pytest.approx(np.log(2.))
    assert not records["deep"]["inside50"] and records["deep"]["log_score"] == 1.
    assert json.loads(h.encode(result)) == result
