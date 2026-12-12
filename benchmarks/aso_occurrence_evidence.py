"""Verify the registered Aso-4 field edition against source records and fit semantics."""
import csv
import hashlib
import json
import struct
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from pyproj import Geod

from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.fitting import fitting_bytes

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/Aso-4/occurrence-review"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_gis(rows):
    """Check original point geometry and all five DBF fields in feature order."""
    with zipfile.ZipFile(AUDIT / "gsj-fall-points.zip") as archive:
        files = {Path(name).suffix: name for name in archive.namelist()}
        dbf = archive.read(files[".dbf"])
        shp = archive.read(files[".shp"])
        encoding = archive.read(files[".cpg"]).decode().strip()
    count, start, width = struct.unpack_from("<IHH", dbf, 4)
    assert count == len(rows)
    columns = [(dbf[i:i+11].split(b"\0")[0].decode(), dbf[i+16])
               for i in range(32, start - 1, 32)]
    offset = 100
    for i, row in enumerate(rows):
        record, words = struct.unpack_from(">ii", shp, offset)
        shape, lon, lat = struct.unpack_from("<idd", shp, offset + 8)
        assert record == int(row["gsj_id"]) == i + 1 and shape == 11  # ESRI PointZ
        np.testing.assert_allclose([lon, lat], [float(row["longitude"]), float(row["latitude"])],
                                   rtol=0, atol=1e-10)
        offset += 8 + words * 2
        cursor = start + i * width + 1
        for key, length in columns:
            assert dbf[cursor:cursor+length].decode(encoding).strip() == row[key].strip()
            cursor += length
    assert offset == len(shp)


def verify_leg_127_positions(case):
    stations = {r["hole"]: r for r in read_csv(AUDIT / "odp-leg127-stations.csv")}
    assert set(stations) == {"794A", "795A", "795B", "797B"}
    a, b = stations["795A"], stations["795B"]
    for row in (a, b):
        for axis in ("latitude", "longitude"):
            assert float(row[f"odp_{axis}"]) == float(row[f"event_{axis}"])
    position = float(a["odp_latitude"]), float(a["odp_longitude"])
    assert position == (43.987, 138.967)
    for hole in ("794A", "795A", "797B"):
        station, site = stations[hole], case[f"ODP-{hole}"]
        for axis in ("latitude", "longitude"):
            # The master resolves these stations to 0.001 degrees.
            assert abs(float(site[axis]) - float(station[f"odp_{axis}"])) <= 0.0005, hole
    assert float(b["odp_longitude"]) < position[1]
    geod = Geod(ellps="WGS84")
    _, _, offset = geod.inv(position[1], position[0], float(b["odp_longitude"]), float(b["odp_latitude"]))
    assert abs(offset - 185) < 100  # Shipboard offset (m), allowing for coordinate rounding.
    site = case["ODP-795A"]
    assert (float(site["latitude"]), float(site["longitude"])) == position
    assert (site["source_kind"], site["limit_cm"]) == ("upper_limit", "5")
    atlas = read_csv(ROOT / "eruptions/aso-4/observations/sites.csv")
    plotted, = [r for r in atlas if r["evidence_id"] == site["id"]]
    assert (float(plotted["latitude"]), float(plotted["longitude"])) == position
    assert (plotted["fit_event"], float(plotted["reported_value_cm"])) == ("Upper limit", 5)


def verify():
    info = json.loads((AUDIT / "provenance.json").read_text())
    for name, expected in info["files"].items():
        assert hashlib.sha256((AUDIT / name).read_bytes()).hexdigest() == expected, name
    path = resolve_dataset("aso-4")
    source = ROOT / info["cases"]["principal"]["file"]
    assert fitting_bytes(source) == path.read_bytes()
    data, _ = audited_data(path)
    accepted = read_csv(AUDIT / "localities.csv")
    raw = read_csv(source)
    case = {r["id"]: r for r in accepted}
    verify_leg_127_positions(case)
    assert len(case) == len(accepted) == len(data.xy) == 116
    assert Counter(r["source_kind"] for r in accepted) == dict(measurement=89, lower_limit=3, upper_limit=9, interval=15)
    for item in accepted:
        row = raw[int(item["accepted_csv_row"]) - 2]
        assert row["EvidenceID"] == item["id"] and row["Kind"] == item["source_kind"]
        for a, b in [("Lat", "latitude"), ("Lon", "longitude"), ("Thickness", "thickness_cm"),
                     ("Limit_cm", "limit_cm"), ("Lower_cm", "lower_cm"), ("Upper_cm", "upper_cm")]:
            assert row[a] == item[b], (item["id"], a)
        assert item["primary_reference"] and item["evidence"] and item["caveat"]
    for code, k, use, value in [
        ("ODP-797B", "measurement", "thickness_cm", "3"), ("YASUDA-1", "measurement", "thickness_cm", "15"),
        ("YASUDA-2", "upper_limit", "limit_cm", "7"), ("IODP-U1425B", "upper_limit", "limit_cm", "9"),
        ("BIWA-BT22", "lower_limit", "limit_cm", "2"), ("SHATSKY-39", "measurement", "thickness_cm", "2.5"),
    ]:
        assert (case[code]["source_kind"], float(case[code][use])) == (k, float(value))
    for code, interval in [("ODP-794A", (.5, 1)), ("HOK-IZUMIKAWA", (.1, 1)), ("HOK-PONYANBETSU", (5, 30)),
                           ("ASO-LEGACY-068", (2, 4)), ("ASO-LEGACY-069", (10, 12))]:
        r = case[code]
        assert r["source_kind"] == "interval" and (float(r["lower_cm"]), float(r["upper_cm"])) == interval
    other = read_csv(AUDIT / "other-evidence.csv")
    archive_ids = {r["id"] for r in other}
    assert len(archive_ids) == len(other) and not archive_ids.intersection(case)
    assert {"ASO-LEGACY-020", "ROUGIER-73", "C9001A-T17", "ASO-LEGACY-067"} <= archive_ids
    candidate, = [r for r in other if r["id"] == "ROUGIER-87"]
    assert (candidate["represented_by"], candidate["status"]) == ("ODP-795A", "misidentified sample")
    assert "1H-2" in candidate["site"] and "1H-4" in case["ODP-795A"]["site"]
    all_ids = archive_ids | set(case)
    for filename, key, start, n in [("gsj-crosswalk.csv", "gsj_id", 1, 105),
                                    ("takarada-crosswalk.csv", "s2_number", 1, 71),
                                    ("rougier-crosswalk.csv", "n", 2, 98),
                                    ("previous-input-crosswalk.csv", "original_csv_row", 2, 98)]:
        records = read_csv(AUDIT / filename)
        assert [int(x[key]) for x in records] == list(range(start, start + n))
        assert all(r["linked_id"] in all_ids for r in records if r["linked_id"]), filename
        if filename == "gsj-crosswalk.csv":
            verify_gis(records)
        if filename == "previous-input-crosswalk.csv":
            assert sum(not r["linked_id"] for r in records) == 6
    negatives = read_csv(AUDIT / "rougier-nondetections.csv")
    assert len(negatives) == 11 and all(float(r["literal_workbook_cm"]) == 0 for r in negatives)
    assert len(read_csv(AUDIT / "jaqua-field-guide.csv")) == 51
    inventory, _ = load_inventory(path)
    assert len(inventory["sites"]) == info["archive_only_positions"] == 33
    wb6, = [r for r in inventory["sites"] if r["id"] == "ASO-LEGACY-067"]
    assert wb6["reading"] == "occurrence_only" and wb6["reported_fallout_limit_cm"] is None
    np.testing.assert_allclose([wb6["latitude"], wb6["longitude"]],
                               [36 + 29.3015 / 60, 135 + 25.6223 / 60], rtol=0, atol=1e-6)
    assert {r["id"] for r in inventory["sites"]} <= archive_ids


if __name__ == "__main__":
    verify()
    print("Verified Aso-4 source edition, field crosswalks, original GIS, fitting bounds and archive inventory.")
