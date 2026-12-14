from collections import Counter
from xml.etree import ElementTree as ET

import pytest

from benchmarks import unalaska_holocene_sources as src


def test_manifest_and_source_headers():
    src.verify()
    ledger = {r["file"]: r for r in src.read("editions")}
    assert len(ledger) == 12
    for table, (sheet, n) in src.WORKBOOKS.items():
        key = table.lower()
        data = src.read(key)
        original = ledger[f"{key}.csv"]
        assert len(data) == n == int(original["n_records"])
        assert original["sheet"] == sheet
        assert int(original["n_fields"]) + 1 == len(data[0])
        assert original["first"] == data[0]["row"] == "2"
        assert original["last"] == data[-1]["row"]
        fields = list(data[0])[1:]
        guide = [r["ColumnID"] for r in src.read(f"{key}-dictionary")]
        assert len(fields) == len(guide)
        difference = [(a, b) for a, b in zip(fields, guide) if a != b]
        assert difference == ([("Group", "GroupID"), ("Point", "PointID")]
                              if table == "EPMA-Standards" else [])
    june = {f for f, v in ledger.items() if v["xml_modified"].startswith("2026-06-16")}
    assert june == {"epma.csv", "samples.csv"}


def test_native_rows_and_unchanged_layer_metadata():
    d = {int(r["row"]): r for r in src.read("layers")}
    assert set(range(2, 2347)) - d.keys() == {1398}
    assert d[485]["station_id"] == d[490]["station_id"] == "12MKJFL009"
    assert d[1399]["stratlayer_name"] == "15MKJRS504-1"
    assert d[1924]["stratlayer_name"] == "23MKJFL565-12"
    assert d[1924]["stratsection_name"].startswith("16cm, series")
    assert not d[1924]["station_id"]
    assert not any(r["tephra_name"] or r["eruption_name"] for r in d.values())
    assert sum(bool(r["tephra_guess"]) for r in d.values()) == 305
    assert Counter(r["stratlayer_order_start_at_top"] for r in d.values()) == {
        "1": 90, "0": 12, "": 2242,
    }
    assert Counter(r["thickness_units"] for r in d.values()) == {
        "centimeters": 2308, "meters": 28, "millimeters": 7, "cm": 1,
    }


def test_analytical_identifiers_and_whitespace_survive():
    epma = src.read("epma")
    assert sum(r["ATNumber"] != r["ATNumber"].strip() for r in epma) == 997
    assert sum(not r["ATNumber"] for r in epma) == 43
    assert len({r["SampleID"] for r in epma}) == 128
    assert Counter(k for r in src.read("samples") for k, v in r.items() if "\n" in v) == {
        "ATNumber": 1, "Type2": 1, "Description": 6,
    }
    methods = {r["MethodID"] for r in epma}
    conditions = {r["MethodID"] for r in src.read("analytical-conditions")}
    standards = {r["Method"] for r in src.read("epma-standards")}
    assert methods - conditions == {"2016_1", "2016_2"}
    assert conditions - standards == {"2023_3", "2023_4"}


def test_sparse_sheet_reader_is_lossless_and_fails_closed():
    assert src.coordinates("BH19") == (19, 60)
    sheet = ET.fromstring("""
        <worksheet xmlns="urn:test">
          <sheetData>
            <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
            <row r="2"><c r="B2" t="s"><v>2</v></c></row>
            <row r="5"><c r="A5"><v>4.506E-2</v></c></row>
            <row r="7"><c r="A7" t="b"><v>0</v></c></row>
          </sheetData>
        </worksheet>""")
    strings = ["x", "y", "  original\ntext  "]
    assert src.table(sheet, strings) == [
        {"row": "2", "x": "", "y": strings[2]},
        {"row": "5", "x": "4.506E-2", "y": ""},
        {"row": "7", "x": "0", "y": ""},
    ]
    with pytest.raises(ValueError, match="header"):
        src.table(sheet, ["same", "same"])
    with pytest.raises(ValueError, match="string index"):
        src.table(sheet, ["x", "y"])
    ET.SubElement(sheet[0][1][0], "{urn:test}f")
    with pytest.raises(ValueError, match="formula"):
        src.table(sheet, strings)
