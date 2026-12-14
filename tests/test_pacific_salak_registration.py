"""Check the two independent terrain registrations, graticule controls and block exclusions."""
from collections import Counter
import csv
from io import StringIO

import numpy as np
from PIL import Image
import pytest

from benchmarks import pacific_salak_registration as r


@pytest.fixture(scope="module")
def published():
    files = r.output()
    r.save(r.OUT,files,True)
    return {k[:-4]:list(csv.DictReader(StringIO(b.decode()))) for k,b in files.items() if k.endswith(".csv")}


def test_screening_and_unexpected_scale(published):
    controls = published["graticule"]
    assert len(controls)==38
    outliers = [(z["panel"],z["control"]) for z in controls if abs(float(z["withheld_m"]))>30.]
    assert outliers==[("a","S1")]
    assert [z["control"] for z in controls if z["used"]=="no"]==["S1"]
    point = next(z for z in controls if z["used"]=="no")
    assert point["x"]=="438.5" and float(point["screened_m"]) < -380.
    bars = {(z["panel"],z["method"]):float(z["calculated_m"]) for z in published["bars"]}
    assert bars["a","graticule"]==pytest.approx(9876,abs=1)
    assert 13470 < bars["b","terrain"] < 13500
    assert 13645 < bars["b","graticule"] < 13665


def test_calibration_blocks_have_no_shared_source_windows():
    for p in "ab":
        data = r.read_csv(r.SOURCE/"relief-windows.csv")
        rows = [z for z in data if z["panel"]==p]
        xy = np.asarray(r.windows(p))
        assert xy.shape == ({"a":63,"b":54}[p],2)
        count = Counter()
        for _,train,test in r.blocks(rows):
            count.update(test)
            assert not set(train).intersection(test)
            assert len(train)+len(test)<len(rows)
            spacing = abs(xy[train,None,:]-xy[None,test,:]).max(axis=-1)
            assert np.min(spacing)>2*(r.PATCH+r.SEARCH)
        assert count == Counter({i:2 for i in range(len(rows))})


def test_independent_block_error_reduction_and_pixel_aspect(published):
    for p in "ab":
        blocks = [z for z in published["validation"] if z["panel"]==p and z["block"]!="all"]
        assert len(blocks)==6
        for z in blocks:
            assert float(z["max_m"]) < 70.
            assert float(z["aligned_rms_m"]) < float(z["grid_rms_m"])*.3
        t = r.transforms(p)
        assert abs(t["terrain"][0,1]+t["terrain"][1,2])<.02
        assert abs(t["graticule"][0,1]+t["graticule"][1,2])>.2


def test_reproject_each_candidate_at_native_resolution():
    for p in "ab":
        picks = r.read_csv(r.SOURCE/f"reading-{p}.csv")
        transform = r.transforms(p)["terrain"]
        for item in picks:
            xy = np.array([int(item[k]) for k in ("x","y")])
            lon,lat = r.ll(transform,xy)
            assert 106.44 < lon < 106.9 and -6.88<lat< -6.50
            assert np.linalg.norm(r.pixel(transform,(lon,lat))-xy)<1.e-6


def test_crater_independent_agreement_without_symbol_pairing(published):
    features = published["features"]
    positions = {(z["panel"],z["feature"]):(float(z["longitude"]),float(z["latitude"]))
                 for z in features if z["method"]=="terrain" and z["part"]=="center"}
    a = positions["a","southwest-crater"]
    assert r.separation(a,positions["b","southwest-crater"]) < 85
    assert r.separation(a,positions["a","cibeureum"])>7000.
    assert r.separation(a,positions["a","kawah-ratu"])>1500.
    assert ("b","kawah-ratu") not in positions


def test_frame_controls_are_linked_to_raster_ink():
    with Image.open(r.PLATE) as image:
        plate = image.convert("L")
        ticks = r.read_csv(r.SOURCE/"frame.csv")
        r.frame(ticks,plate)
        edited = dict(ticks[0],x="168")
        with pytest.raises(ValueError,match="Tick mismatch"):
            r.frame([edited],plate)


def test_graticule_is_stable_to_inverse_projection_roundoff(monkeypatch):
    rng = np.random.default_rng(75)
    original = r.residuals

    def perturbed(t,controls):
        # A few nanometres in the metre-scaled residuals.
        return original(t,controls)+rng.normal(size=len(controls))*3.e-9

    with Image.open(r.PLATE) as image:
        mono = image.convert("L")
        for panel in "ab":
            rows = [z for z in r.read_csv(r.SOURCE/"frame.csv") if z["panel"]==panel]
            controls,omit = r.frame(rows,mono)
            for exclude in [(),omit]:
                monkeypatch.setattr(r,"residuals",original)
                expected = r.graticule(panel,controls,exclude)
                monkeypatch.setattr(r,"residuals",perturbed)
                assert np.array_equal(r.graticule(panel,controls,exclude),expected)
