from collections import Counter
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pytest

from benchmarks import andes_chaiten as case
from benchmarks import andes_chaiten_columns as profiles
from benchmarks import andes_chaiten_sensitivity as influence


def test_registered_source_checksums():
    case.check_sources()


def test_reused_iron_assays_do_not_fix_a_collection_position():
    rows = {(r["source"], r["site"]): r for r in case.table("Shovel-provenance")}
    for k in ("1", "2"):
        thesis, paper = rows["TH", "TCHA" + k], rows["GB", "CH" + k]
        for field in ["Fe_an1_63", "Fe_an1_11"]:
            assert thesis[field] == paper[field]
        for field in ["Fe_ad_63", "Fe_ad_11", "Al2O3", "SiO2", "Fe2O3", "TiO2"]:
            for a, b in zip(thesis[field].split("±"), paper[field].split("±"), strict=True):
                assert Decimal(a).quantize(Decimal(b), rounding=ROUND_HALF_UP) == Decimal(b)
    assert rows["TH", "TCHA2"]["locality"] == "Trelew" and rows["GB", "CH2"]["locality"] == "Epuyen"
    for field in "SiO2 Al2O3 Fe2O3 MgO MnO Na2O CaO K2O TiO2 P2O5".split():
        assert rows["TH", "TCHA1"][field] == rows["B1", "Chaitén"][field] == rows["B2", "Chaitén"][field]


def test_chaiten_checkpoint_rejects_tampering(tmp_path):
    token = {"source": "test", "engine": 1}

    def value():
        return dict(scenario="test", median_map_km3=1., regional_numerics_passed=True, integration_passed=True)

    assert influence.receipt(tmp_path, token, value) == value()
    assert influence.receipt(tmp_path, token, lambda: None) == value()
    path, = tmp_path.glob("*.json")
    path.write_text(path.read_text().replace('"median_map_km3": 1.0', '"median_map_km3": 2.0'))
    with pytest.raises(ValueError, match="Altered sensitivity checkpoint"):
        influence.receipt(tmp_path, token, lambda: None)


def test_thesis_profiles_keep_blank_merged_and_partial_cells():
    columns = profiles.columns()
    raw = case.table("Alfano-thesis-cells")
    assert len(columns) == 69 and len(raw) == 520
    assert Counter(not row["printed_cm"] for row in raw) == {True: 95, False: 425}
    assert all(row["loci"].split()[0] == row["top"] for row in raw)
    assert Counter(c.value[0] for c in columns.values()) == {"measurement": 30, "lower_limit": 32, "interval": 3, "": 4}
    assert {k for k, c in columns.items() if not c.value[0]} == {"F22", "F23", "F26", "F30"}
    assert columns["RA03"].value == ("interval", "5.9", "6.0")
    assert columns["F25"].value == ("interval", "3.0", "3.5")
    assert columns["F16"].value == ("interval", "15.0", "15.5")
    assert columns["F18"].value == ("lower_limit", "17.5", "")
    assert columns["RA06"].literal == ("lower_limit", "20.8", "")
    assert columns["RA06"].AJ == ("measurement", "13.0", "")
    assert columns["RA06"].early == ("measurement", "14.6", "")
    assert profiles.check_ra06(columns["RA06"])["B_from_A_cm"] == "0.30211"
    assert [columns[k].corrected_alpha for k in profiles.ALPHA] == [
        "2.5", "5.0", "3.0", "3.0", "4.0", "4.0", "2.8", "2.0", "1.5", "1.1"]
    assert profiles.normalized(columns["F11"].summary()["original_alpha_cm"]) == "trace"
    assert not columns["F14"].summary()["original_alpha_cm"]
    parts = [(["M", "N"], "2.0"), (["A"], "5.0")]
    assert profiles.aggregate(parts) == ("measurement", "7.0", "")
    assert profiles.aggregate(parts, {"A", "M"}) == ("lower_limit", "5.0", "")


def test_sector_partition_integrates_uniform_thickness_and_rejects_disordered_nodes():
    class Uniform:
        params = None

        def bank(self, xy):
            return np.zeros((2, 5, len(xy)))

        def quantiles(self, xy, probs, **kwargs):
            return np.zeros((len(probs), len(xy)))

    post = influence.Capture(Uniform())
    earth = influence.integrate(post, np.array([[500, 0]]), influence.VENT[1])
    totals = influence.sector_integrals(post.values, earth)
    for prefix, share in (("NE", .25), ("SE", .25), ("W", .5)):
        assert totals[prefix + "_km3"] == pytest.approx(share * earth["volumes_km3"][1])
        assert totals[prefix + "30_km3"] == pytest.approx(share * np.pi * 30**2 * 1e-5)
    with pytest.raises(ValueError, match="Earth node sequence changed"):
        influence.sector_integrals(list(reversed(post.values)), earth)
