"""Check the lake profile, terrain mask and chemical run groups against source data."""

import numpy as np
import pytest

from benchmarks import andes_chaiten_teo as teo
from benchmarks import andes_chaiten_teo_basin as basin
from benchmarks import andes_chaiten_teo_groups as groups
from benchmarks import andes_chaiten_teo_vectors as vectors
from benchmarks.european_airfall import read_csv


def test_section_disagreement():
    bands = read_csv(teo.SOURCE/"profile.csv")
    assert [float(r["span_cm"]) for r in bands] == [1.8747, 3.12486]
    assert int(bands[1]["first_12_points_in_band"]) == 3
    assert float(bands[1]["minimum_x_inside_pt"]) > float(bands[1]["maximum_x_outside_pt"])
    sections = read_csv(teo.SOURCE/"graphics.csv")
    assert len(sections) == 7
    for row in sections:
        if row["section"] == "Section 11":
            assert row["scale_status"] == "broken" and not row["local_span_cm"]
        elif row["section"] == "Pumalín-2":
            assert 8.95 < float(row["local_median_cm"]) < 8.97 < 9.93 < float(row["local_span_cm"]) < 9.95
        else:
            assert row["section"] == "LTT-1" and 1.879 < float(row["local_span_cm"]) < 1.881
    with pytest.raises(ValueError, match="contact paths"):
        vectors.profile({"items": [("c",)]})


def test_basin_and_dms_precision():
    with np.load(basin.MASKS, allow_pickle=False) as a:
        altered = {k: a[k].copy() for k in a.files}
    altered["2020"][79, 80] = 10
    with pytest.raises(ValueError, match="DMS rounding"):
        basin.terrain(altered)


def test_probe_run_effects():
    rows = {r["subset"]: r for r in groups.moments()}
    assert rows["slash"]["Cl_observed"] == 0 and rows["dash"]["Cl_observed"] == 29
    assert float(rows["dash"]["Na2O_mean"])-float(rows["slash"]["Na2O_mean"]) > .79
    for run in ("slash", "dash"):
        assert abs(float(rows["7-8-"+run]["Na2O_mean"])-float(rows["8-9-"+run]["Na2O_mean"])) < .013
    p2 = [r for r in groups.separate() if r["id"] == "LT-P2"]
    assert [(r["si_table"], r["series_prefix"], r["n"]) for r in p2] == [
        (1, "13-04-19-", 17), (2, "13-04-19-", 22), (4, "13-04-1-", 22)]
