"""A shared follower can have no formula text and still contain a formula."""

from hashlib import sha256
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pytest

from benchmarks import andes_chaiten_grains as grains
from benchmarks import andes_chaiten_loads as loads
from benchmarks.andes_chaiten_grains import check_shared_accumulation


def sheet():
    # Invented sheet. The values also match if all formulas are stripped.
    return ET.fromstring("""
    <worksheet xmlns="urn:synthetic">
      <sheetData>
        <row r="5"><c r="A5"><v>2</v></c><c r="C5"><f t="shared" ref="C5:C7" si="8">A5+C4</f><v>2</v></c></row>
        <row r="6"><c r="A6"><v>3</v></c><c r="C6"><f t="shared" si="8"/><v>5</v></c></row>
        <row r="7"><c r="A7"><v>5</v></c><c r="C7"><f t="shared" si="8"/><v>10</v></c></row>
      </sheetData>
    </worksheet>
    """)


def test_literal_text_cannot_decide_whether_a_formula_is_present():
    xml = sheet()
    follower = xml.find(".//{*}c[@r='C6']")
    assert not follower.findtext("{*}f")
    check_shared_accumulation(xml, "C", "A", 5, 7)
    follower.remove(follower.find("{*}f"))
    assert not follower.findtext("{*}f")
    assert follower.findtext("{*}v") == "5"
    with pytest.raises(ValueError, match="one formula"):
        check_shared_accumulation(xml, "C", "A", 5, 7)


@pytest.mark.parametrize(
    "action",
    [
        "duplicate",
        "missing",
        "wrong expression",
        "shift range",
        "absolute",
        "not shared",
        "no key",
        "invalid key",
        "extra member",
        "second formula",
        "changed group",
        "redefinition",
        "second range",
        "unaddressed",
        "overflow",
        "wrong type on leader",
    ],
)
def test_damaged_formula_structure_is_detected_even_with_matching_numbers(action):
    xml = sheet()
    e = xml.find(".//{*}c[@r='C5']/{*}f")
    c = xml.find(".//{*}c[@r='C7']")
    f = c.find("{*}f")
    if action == "duplicate":
        xml.append(c)
    elif action == "missing":
        c.set("r", "D7")
    elif action == "wrong expression":
        e.text = "B5+C4"
    elif action == "shift range":
        e.set("ref", "C5:C6")
    elif action == "absolute":
        e.text = "A$5+C4"
    elif action == "not shared":
        f.set("t", "normal")
    elif action == "no key":
        del e.attrib["si"]
    elif action == "invalid key":
        e.set("si", "na")
    elif action == "extra member":
        extra = ET.SubElement(xml, "c", r="D7")
        ET.SubElement(extra, "f", t="shared", si="8")
    elif action == "second formula":
        ET.SubElement(c, "f")
    elif action == "changed group":
        f.set("si", "9")
    elif action == "redefinition":
        f.text = "A7+C6"
    elif action == "unaddressed":
        extra = ET.SubElement(xml, "c")
        ET.SubElement(extra, "f", t="shared", si="8")
    elif action == "overflow":
        for form in xml.findall(".//{*}f"):
            form.set("si", str(2**32))
    elif action == "wrong type on leader":
        e.set("t", "normal")
    elif action == "second range":
        f.set("ref", "C5:C7")
    else:
        raise AssertionError(action)
    with pytest.raises(ValueError):
        check_shared_accumulation(xml, "C", "A", 5, 7)


def test_cache_independent_of_formula():
    xml = sheet()
    xml.find(".//{*}c[@r='C6']/{*}v").text = "99"
    check_shared_accumulation(xml, "C", "A", 5, 7)


def test_read_only_workbook_command(tmp_path, monkeypatch, capsys):
    # Invent a different workbook and register it locally for this test.
    archive = tmp_path / "trial.xlsx"
    with ZipFile(archive, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet()))
    dig = sha256(archive.read_bytes()).hexdigest()
    (tmp_path / "originals.csv").write_text(
        f"id,local_name,sha256\nA16-S2,trial.xlsx,{dig}\n", encoding="ascii"
    )
    monkeypatch.setattr(loads, "SOURCES", tmp_path)
    monkeypatch.setattr(grains, "OUT", tmp_path / "no-output")
    monkeypatch.setattr(grains, "run", lambda *a: pytest.fail("full extraction requested"))
    calls = []

    def check_test_sheet(xml):
        check_shared_accumulation(xml, "C", "A", 5, 7)
        calls.append(1)

    monkeypatch.setattr(grains, "check_shared_accumulation", check_test_sheet)
    cmd = ["--workbook-only", "--originals", str(tmp_path), "--verify"]
    grains.main(cmd)
    assert "Cached values were not tested" in capsys.readouterr().out
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong edition"):
        grains.main(cmd)
    assert calls == [1]
    assert not grains.OUT.exists()
    for args in (cmd[:-1], ["--workbook-only", "--verify"]):
        with pytest.raises(SystemExit) as exc:
            grains.main(args)
        assert exc.value.code == 2
