from collections import Counter
from datetime import timedelta
import math
import struct

import numpy as np
import pandas as pd
import pytest

from benchmarks import andes_chaiten_era5 as arc
from benchmarks import andes_chaiten_era5_compare as study
from benchmarks import andes_chaiten_weather as weather


def test_hourly_archive_and_chile_days():
    evidence = arc.verify()
    assert evidence["bytes"] == 436571998 and evidence["requests"] == 1026
    assert evidence["independent_comparison"]["checked"] == 196
    assert evidence["independent_mask"]["checked"] == 49
    schedule, data = study.extracts()
    assert len(schedule) == 67
    assert data["u"].shape == data["v"].shape == (67, 4, 49)
    assert np.isfinite(data["z"]).sum() == 11*4*49
    assert (data["surface_pa"] > 85000).all()
    local = Counter(weather.chile_day(arc.EPOCH+timedelta(hours=n)) for n in arc.schedule())
    assert len(local) == 34 and Counter(local.values()) == {1: 23, 4: 11}
    assert [day.isoformat() for day, n in local.items() if n == 4] == [
        "2008-05-15", *(f"2008-05-{k}" for k in range(26, 32)), *(f"2008-06-0{k}" for k in range(1, 5))]


def test_blocks_can_arrive_out_of_order():
    # Compressed storage order [2, 0, 1] in a synthetic three-block chunk.
    raw = struct.pack("<4B6I", 2, 1, 33, 4, 3*arc.BLOCK, arc.BLOCK, 800, 244, 530, 28)
    assert arc.block_spans(raw, 3*arc.BLOCK) == [(244, 530), (530, 800), (28, 244)]
    duplicate = raw[:-4]+struct.pack("<I", 244)
    with pytest.raises(ValueError, match="offsets"):
        arc.block_spans(duplicate, 3*arc.BLOCK)


def test_full_offline_replay_and_vertical_agreement():
    study.run()
    columns = pd.read_csv(study.OUT / "columns.csv")
    assert len(columns) == 67*8
    assert (columns.records == columns.above).all()
    assert not (columns.within10_ge2 == columns.records).any()
    assert not (columns.locality == columns.records).any()
    assert not columns.loc[columns.period == "after-visit", "broad_ge2"].any()
    success = columns[columns.narrow_ge2 == columns.records]
    assert set(success.utc) == {"2008-05-28T06:00Z"}
    assert set(success.method) == {"nearest", "nearest+coarse"}
    assert len(success) == 3
    treated = columns[(columns.method == "grid") & (columns.band == "850-700-600")].set_index("utc")
    assert treated.at["2008-05-28T06:00Z", "narrow_ge2"] == 26
    assert treated.at["2008-05-28T12:00Z", "narrow_ge2"] == 2


def test_bilinear_vector_and_850_hpa_disagreement():
    source = pd.read_csv(arc.SOURCE / "era5.csv.gz")
    target = pd.read_csv(study.OUT / "sites.csv")
    lon, lat = study.POSITIONS["vent"]
    fx, fy = (lon+72.75)/.25, (-lat-42.75)/.25
    hours = ["2008-05-28T06:00Z", "2008-05-28T12:00Z"]
    subset = source[(source.hpa == 850) & source.utc.isin(hours)].set_index(["utc", "lon", "lat"])
    for utc, expected in zip(hours, (306.09, 250.93), strict=True):
        vector = 0.
        for i, wx in enumerate((1-fx, fx)):
            for j, wy in enumerate((1-fy, fy)):
                node = subset.loc[(utc, -72.75+.25*i, -42.75-.25*j)]
                vector += wx*wy*complex(node.v, node.u)
        direction = math.degrees(math.atan2(vector.imag, vector.real)) % 360
        paired = target[(target.hpa == 850) & (target.utc == utc) & (target.position == "vent")].set_index("method")
        assert direction == pytest.approx(expected, abs=.01)
        assert direction == pytest.approx(paired.at["bilinear", "towards"], abs=1.e-5)
        assert abs(vector) == pytest.approx(paired.at["bilinear", "speed"], abs=1.e-6)
        assert not paired.at["bilinear", "narrow_ge2"]
        assert bool(paired.at["nearest", "narrow_ge2"]) == (utc == hours[0])


def test_mask_precedes_direction_even_for_aligned_winds():
    grid = pd.DataFrame(dict(u=[-1., -1., 0.], v=[3., 3., 0.], z=[15000.]*3,
                             hpa=[850]*3, surface_pa=[84999., 85001., 96000.]))
    classified = study.classify(grid, {"entity": (-1, 1), "locality": (-5, 5)})
    assert classified.narrow_ge2.tolist() == [False, True, False]
    assert classified.calm.tolist() == [False, False, True]
    assert classified.towards.isna().tolist() == [True, False, True]
