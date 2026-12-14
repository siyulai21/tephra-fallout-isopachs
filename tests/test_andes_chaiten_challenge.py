"""The pre-inclusion Chumildén predictions and their exploratory calibration warning."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from benchmarks import andes_chaiten_challenge as testbed
from benchmarks.andes_chaiten import AUDIT
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.distributions import Marginals


def test_village_normal_reference_and_explicit_mm_conversion():
    # Two lognormal point laws. A prediction of 0.2 cm has exactly half its mass >= 2 mm.
    mu, sd = np.log([.2, .001]), np.array([.7, .3])
    law = Marginals(np.ones(1), mu[None, :], sd[None, :]**2)
    x = testbed.fields(law)
    expected = 10*np.exp(mu[:, None] + sd[:, None]*ndtri(testbed.LEVELS))
    np.testing.assert_allclose(x[:, :3], expected, rtol=1e-8)
    thresholds_cm = np.array([.05, .1, .2, .4])
    tails = ndtr((mu[:, None]-np.log(thresholds_cm))/sd[:, None])
    np.testing.assert_allclose(x[:, 3:], tails, rtol=1e-12)
    assert x[0, 5] == pytest.approx(.5)
    assert 0 < x[1, 5] < 1e-30


def test_latent_maxima_keep_replicates_and_mm_scale():
    mm = np.array([[.2, .6, 1.1], [4.1, 2.1, 2.1]])
    a, b, all_rows = testbed.maximum_summary({("dummy", 250): np.log(mm/10)})
    assert (a["n_ge_0_5"], a["n_ge_1"], a["n_ge_2"], b["n_ge_2"]) == (2, 1, 0, 3)
    assert all_rows["n_ge_4"] == 1 and all_rows["n"] == 6
    assert all_rows["median_mm"] == pytest.approx(1.6)
    with pytest.raises(ValueError, match="Incomplete"):
        list(testbed.maximum_summary({("invalid", 0): np.array([[np.nan], [.2]])}))


def test_checked_predictions_on_nested_domains():
    out = testbed.OUT
    receipt = testbed.verify(out)
    assert receipt["posterior_sha256"] == testbed.PACKET
    assert receipt["engine_sha256"] == testbed.ENGINE
    assert receipt["maximum_absolute_differences"] == dict(weight=0, beta=0, covariance=0)
    assert receipt["unique_nodes"] == 766
    grid = testbed.sampling_grid()
    for name in ("entity", "locality", "land5"):
        assert set(grid.sites((name, 500))) <= set(grid.sites((name, 250)))
        assert grid.names["village"] in grid.cells[name, 500]
    assert grid.names["locality"] not in grid.cells["entity", 250]
    assert not len(grid.edges["land5", 250])
    named = pd.read_csv(out / "named.csv").set_index("site")
    assert set(named.index) == set(testbed.west.GEO)
    assert "island" not in named.index
    assert named.loc["village", "latent_median_mm"] == pytest.approx(.0087207055)
    assert named.loc["village", "bed_median_mm"] == pytest.approx(.0083903353)
    assert named.loc["village", "bed_p_ge_2"] == pytest.approx(4.302148e-5)
    points = pd.read_csv(out / "regional.csv")
    assert (points.max_q975_mm < .186).all()
    assert (points.max_p_ge_0_5 < .003).all()
    assert (points.max_p_ge_2 < .000105).all()
    maxima = pd.read_csv(out / "latent-maxima.csv")
    parent = maxima[(maxima.region == "locality") & (maxima.spacing_m == 250)]
    assert list(parent.n_ge_2) == [1, 0, 1]


def test_block_extremes_are_concentrated_and_dependent():
    out = testbed.OUT
    blocks = pd.read_csv(out / "block-points.csv.gz")
    counts = pd.read_csv(out / "block-comparison.csv")
    assert set(counts.n) == {275}
    assert list(counts.n_upper_tail_as_small) == [16, 1]
    assert list(counts.n_upper_025 + counts.n_lower_025) == [87, 106]
    assert not counts.n_abs_log_ge_village_bed.any()
    extreme = blocks[blocks.upper_tail <= counts.village_bed_tail.iloc[0]]
    assert set(extreme.loc[extreme.design == "geographic", "fold"]) == {3}
    assert list(extreme.loc[extreme.design == "quadrants", "EvidenceID"]) == ["W-08-08"]
    index = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    assert all(49.75 < float(index[k]["bearing_from_vent_deg"]) < 62.38 for k in extreme.EvidenceID)
    assert blocks.loc[blocks.ratio_bed.idxmax(), "EvidenceID"] == "W-09-01"


def test_inventory_and_identity_guard(tmp_path):
    out = testbed.OUT
    for file in [*testbed.ARTIFACTS, "SHA256SUMS"]:
        shutil.copyfile(out / file, tmp_path / file)
    (tmp_path / "SHA256SUMS").write_text("")
    with pytest.raises(ValueError, match="inventory"):
        testbed.verify(tmp_path)
    # A self-consistently rehashed copy must still reference the same model.
    receipt = json.loads((out / "receipt.json").read_bytes())
    receipt["posterior_sha256"] = "0"*64
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    (tmp_path / "SHA256SUMS").write_text(
        "".join(f"{testbed.west.digest(tmp_path / f)}  {f}\n" for f in testbed.ARTIFACTS))
    with pytest.raises(ValueError, match="signed-packet"):
        testbed.verify(tmp_path)


def test_native_grid_rejects_microscopic_coordinate_changes():
    import gzip
    with gzip.open(testbed.OUT / "nodes.csv.gz", "rt") as stream:
        rows = pd.read_csv(stream)
    grid = testbed.sampling_grid()
    testbed.check_positions(grid.xy, rows)
    rows.loc[0, "latitude"] += 1e-9  # about 0.11 mm
    with pytest.raises(ValueError, match="sampling grid"):
        testbed.check_positions(grid.xy, rows)
