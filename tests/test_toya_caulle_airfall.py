import pytest

from benchmarks import toya_caulle_airfall as survey
from benchmarks.toya_caulle_airfall import caulle, toya


def test_caulle_transcription_replay_and_corruption(tmp_path):
    (tmp_path / "upstream.json").write_bytes((survey.SOURCE / survey.CAULLE / "upstream.json").read_bytes())
    table = tmp_path / "layer-table.csv"
    raw = (survey.ROOT / "data/audits" / survey.CAULLE / table.name).read_bytes()
    table.write_bytes(raw)
    rows = survey.station_table(tmp_path, table)
    assert len(rows) == 96
    assert survey.csv_bytes(survey.CAULLE_COLUMNS, rows) == raw
    table.write_bytes(raw.replace(b"19G 251281", b"19G 251280", 1))
    with pytest.raises(ValueError, match="transcription has changed"):
        survey.station_table(tmp_path, table)
    table.write_bytes(raw)
    (tmp_path / "Pistolesi-ESM1.docx").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Table ESM1 has changed"):
        survey.station_table(tmp_path, table)


def test_toya_rejects_changed_local_copy(monkeypatch):
    publish = survey.publication_files

    def altered_inventory(*args, **kwargs):
        files = publish(*args, **kwargs)
        path = survey.ROOT / "data/audits" / survey.TOYA / "provenance.json"
        data = survey.json.loads(files[path])
        data["source_sha256"]["Machida-Table1.pdf"] = "0" * 64
        files[path] = survey.json_bytes(data)
        return files

    monkeypatch.setattr(survey, "publication_files", altered_inventory)
    with pytest.raises(ValueError, match="Source checksum mismatch"):
        survey.build(survey.TOYA)


def test_caulle_zone_boundary_and_unit_subtotals():
    rows, _, _ = caulle()
    sites = {r["id"]: r for r in rows}
    # Fig. 1 puts these key sections on opposite sides of the UTM boundary.
    for key, longitude in (("PC-057", -72.0272), ("PC-001", -71.9444)):
        assert float(sites[key]["longitude"]) == pytest.approx(longitude, abs=.0001)
    assert float(sites["PC-057"]["value_cm"]) == 15 + 24 + 12 + 17 + 11 + 7
    assert (sites["PC-038"]["kind"], sites["PC-038"]["value_cm"]) == ("lower_limit", "3")
    assert not sites["PC-CC10MV"]["kind"]
    assert sum(bool(r["kind"]) for r in rows) == 76


def test_toya_original_sections_and_cruise_position():
    rows, _, _ = toya()
    sites = {r["id"]: r for r in rows}
    assert (sites["T044"]["value_cm"], sites["T044"]["upper_cm"]) == ("15", "55")
    mixed = sites["T050"]
    assert mixed["kind"] == "interval"
    assert float(mixed["value_cm"]) == float(mixed["upper_cm"]) - 8
    assert sites["T053"]["reading"] == "cryptotephra_only"
    assert not sites["T040"]["longitude"] and not sites["T040"]["kind"]
    assert float(sites["T055"]["longitude"]) == pytest.approx(138 + 13.86 / 60)
    assert sites["T058"]["kind"] == "upper_limit"
    assert float(sites["T058"]["longitude"]) > float(sites["MD3308"]["longitude"])
    assert not sites["MD3308"]["kind"]
