from collections import Counter
from datetime import timedelta
import math
import struct

import pandas as pd
import pytest

from benchmarks import andes_chaiten_era5 as arc
from benchmarks import andes_chaiten_era5_compare as study
from benchmarks import andes_chaiten_weather as weather


def test_hourly_chile_days():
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


def test_bilinear_vector_at_850_hpa():
    source = pd.read_csv(arc.SOURCE / "era5.csv.gz")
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
        assert direction == pytest.approx(expected, abs=.01)


def test_mask_precedes_direction_even_for_aligned_winds():
    grid = pd.DataFrame(dict(u=[-1., -1., 0.], v=[3., 3., 0.], z=[15000.]*3,
                             hpa=[850]*3, surface_pa=[84999., 85001., 96000.]))
    classified = study.classify(grid, {"entity": (-1, 1), "locality": (-5, 5)})
    assert classified.narrow_ge2.tolist() == [False, True, False]
    assert classified.calm.tolist() == [False, False, True]
    assert classified.towards.isna().tolist() == [True, False, True]
