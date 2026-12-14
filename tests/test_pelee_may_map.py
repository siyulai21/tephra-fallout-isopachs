"""Independent geometric controls on the May 1902 S3 reading packet."""
import csv
from hashlib import sha256
import json

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer
import pytest

from benchmarks import pelee_may_cards as cards
from benchmarks import pelee_may_map as projection
from benchmarks import pelee_may_sources as sources


def test_unknown_edition_rejected_before_decoding(tmp_path):
    edition = tmp_path / "unknown.pdf"
    edition.write_bytes(b"%PDF-1.7")
    with pytest.raises(ValueError, match="Unexpected Pelée source"):
        sources.raster(edition)


def test_map_readers_reconcile_every_symbol():
    marks, reads = sources.crosscheck()
    assert [sum(r["rule"] == c for r in marks.values()) for c in (
        "#8257be", "#11f0e9", "#58ffff", "#ff831e")] == [23, 1, 2, 1]
    assert [sum(int(r["n"]) for r in marks.values() if r["rule"] == c) for c in (
        "#8257be", "#11f0e9", "#58ffff", "#ff831e")] == [21198, 924, 1854, 3159]
    assert [r["native_cm"] for r in reads.values()] == [
        "3", "3", "0.5", "0.5", "0.3", "70", "34", "10", "6", "5", "0.8",
        "0.1", "0.1", "0.3", "0.1", "0.15", "0.1", "0.2", "0.2", "0.1",
        "0.1", "0.15", "0.1", "5", "24", "20", ""]
    assert reads["H17"]["thumbnail_cm"] == "0.2"
    assert reads["H17"]["native_cm"] == "0.1"
    assert set(marks) - set(reads) == set(sources.CITIES)
    assert sha256(sources.SECOND.read_bytes()).hexdigest() == (
        "00e541775a25a601664a66ebb9dc260cc738cbac2d23c9340e77ea31a46f280f")


def test_crossed_pair_fails(monkeypatch):
    old = sources.read

    def crossed(path):
        rows = old(path)
        if path == sources.READINGS:
            rows[0]["review_id"], rows[1]["review_id"] = "2", "1"
        return rows

    monkeypatch.setattr(sources, "read", crossed)
    with pytest.raises(ValueError, match="crossed"):
        sources.crosscheck()


def test_geometry_components_use_four_neighbours_and_integer_moments():
    mask = np.array([[1, 0, 0], [0, 1, 1], [0, 1, 1]], dtype=bool)
    picked, = sources._components(mask, 30, 20, 2)
    assert sources.centre(picked) == (31.5, 21.5)
    assert picked["n"] == 4 and picked["xsum"] == 126 and picked["ysum"] == 86


def test_site_projection_via_independent_linear_least_squares():
    marks, _ = sources.crosscheck()
    x = np.array([771 + 1/3, 2037, 3302])
    y = np.array([918 + 2/3, 2184, 3449 + 1/3])
    ae = np.polyfit(x, [689000, 709000, 729000], 1)
    an = np.polyfit(y, [1640000, 1620000, 1600000], 1)
    crs = Transformer.from_crs("EPSG:4326", "EPSG:32620", always_xy=True)
    stored = sources.read(projection.POSITIONS)
    assert len(stored) == 36
    for r in stored:
        key = r["mark"]
        u, v = sources.centre(marks[key])
        independent = np.array([np.polyval(ae, u), np.polyval(an, v)])
        public = np.array([float(r["e_32620"]), float(r["n_32620"])])
        recovered = crs.transform(float(r["lon"]), float(r["lat"]))
        assert np.max(np.abs(independent - public)) < 0.00051
        assert np.max(np.abs(independent - recovered)) < 0.00061
        if key.startswith(("H", "B")):
            assert float(r["high_m"]) > 0
            assert float(r["second_m"]) < 0.64
    suspended = [r["mark"] for r in stored if r["mark"][0] in "HB" and float(r["gshhg_f_m"]) < 0]
    assert suspended == ["H01", "H05"]
    assert [r["mark"] for r in stored if r["outside_tick_box"] == "1"] == [
        "H01", "H02", "H03", "H04", "H23", "D01", "D07"]


def test_angular_coverage_and_no_automatic_duplicates():
    for path, content in projection.outputs().items():
        assert path.read_bytes() == content
    report = json.loads((sources.AUDIT / "registration.json").read_text())
    assert report["historical"]["0_to_5_km"]["n"] == 2
    assert report["historical"]["0_to_5_km"]["largest_gap_deg"] == 335.219
    assert report["historical"]["20_to_40_km"]["largest_gap_deg"] == 308.871
    assert report["gshhg_components"] == {"f": 35, "h": 33, "i": 3}
    assert projection.angular([])["n"] == 0
    assert projection.angular([{"azimuth_deg": 300, "mark": "X"}])["largest_gap_deg"] == 360
    geo = Geod(ellps="WGS84")
    with projection.POSITIONS.open(encoding="utf-8") as f:
        pos = {r["mark"]: (float(r["lon"]), float(r["lat"])) for r in csv.DictReader(f)}
    assert min(geo.inv(*pos[a], *pos[b])[2] for a in pos for b in pos
               if a.startswith("H") and b.startswith("H") and a != b) == pytest.approx(801.54, abs=.01)
    assert min(geo.inv(*pos[a], *pos[b])[2] for a in pos for b in pos
               if a.startswith("H") and b.startswith("B")) == pytest.approx(2278.45, abs=.01)


def test_visual_index_private_review_and_digest_guards(tmp_path):
    assert cards.INDEX.read_bytes() == sources.encoded_csv(cards.index())
    assert sha256(cards.LOCATOR.read_bytes()).hexdigest() == cards.LOCATOR_SHA256
    with Image.open(cards.LOCATOR) as graphic:
        assert graphic.size == (2399, 2169)
        graphic.verify()
    with pytest.raises(ValueError, match="outside"):
        cards.local_cards(None, sources.ROOT / "private-copy")
    wrong = tmp_path / "wrong.pdf"
    wrong.write_bytes(b"Unrelated source")
    with pytest.raises(ValueError, match="Unexpected"):
        sources.raster(wrong)
