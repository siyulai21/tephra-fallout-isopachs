"""Check Davies et al. PATICE v2 workbook facts from the public archive.

Read the provider's CC BY-NC 3.0 workbooks in memory. Check a core
attribution, a printed location and preselected leads.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as et
from zipfile import ZipFile


POSITIONS = Path(__file__).resolve().parents[1]/"data/sources/reclus-r1/benitez/positions.csv"
NESTED = "6d191a63078dcc96293c6ecd43f4b838041194fc62db72c31a49521418507240"
MEMBERS = {
    "Radiocarbon_ages": ("7d07a3cdd80445ca602082534049ca293e36c95cb973ef06b2def49d0977e271",
                         "Terrestrial"),
    "Tephra": ("e8ac3a17b0a18d7de54cc25e4a6e7f665eb7d0bf35d056829f57e4fe95e426ec",
                "Sheet1"),
}


def rows(book, sheet):
    """Read unformatted values via the actual sheet relationship."""
    sheets = et.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
    entry, = (s for s in sheets if s.attrib["name"] == sheet)
    rid, = (v for k, v in entry.attrib.items() if k.endswith("}id"))
    relations = et.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    path, = (r.attrib["Target"] for r in relations if r.attrib["Id"] == rid)
    strings = ["".join(t.text or "" for t in x.iterfind(".//{*}t"))
               for x in et.fromstring(book.read("xl/sharedStrings.xml"))]

    def decode(cell):
        raw = cell.findtext("{*}v")
        return strings[int(raw)] if cell.get("t") == "s" else raw

    table = et.fromstring(book.read("xl/"+path))
    for row in table.findall(".//{*}row"):
        values = {c.attrib["r"].rstrip("0123456789"): decode(c) for c in row.findall("{*}c")}
        yield int(row.attrib["r"]), values


def extract(path):
    with ZipFile(path) as wrapper:
        payload = wrapper.read("Supplementary data.zip")
    if sha256(payload).hexdigest() != NESTED:
        raise ValueError("Unexpected PATICE edition")
    with ZipFile(BytesIO(payload)) as supplement:
        out = []
        for name, (digest, sheet) in MEMBERS.items():
            body = supplement.read(f"Supplementary data/Ages_Excel_Data_tables/{name}.xlsx")
            if sha256(body).hexdigest() != digest:
                raise ValueError(name)
            with ZipFile(BytesIO(body)) as book:
                out.append(dict(rows(book, sheet)))
    return tuple(out)


def check(terrestrial, tephra):
    # O and P contain R and its uncertainty. M is a different field.
    refs = [terrestrial[r] for r in range(592, 603)]
    if any(r["E"] != "Sagredo et al. 2011" for r in refs):
        raise ValueError("Sagredo citation")
    radio_heads = tuple(terrestrial[1][k] for k in "CDEJKLMNOPRSX")
    if radio_heads != ("SampleID", "Site_Numbe", "Reference", "Lat", "Long", "Descriptio",
                       "Age", "Calib_curv", "Reportd_C14_age", "ERROR14C", "Del13C",
                       "Material_dated", "Altitude_masl"):
        raise ValueError("Radiocarbon worksheet labels")
    with POSITIONS.open(encoding="utf8", newline="") as f:
        record, = (r for r in csv.DictReader(f) if r["source"] == "PATICE")
    vb = terrestrial[596]
    if (record["locator"] != "Terrestrial 596" or
            tuple(float(vb[k]) for k in "KJX") !=
            tuple(float(record[k]) for k in ("x", "y", "elevation_m"))):
        raise ValueError("Site 9 location")
    if (vb["C"] != "CAMS 107093" or "Vega Benitez" not in vb["D"] or
            any(term not in vb["L"] for term in ("PS0403AT2", "PS0403AT3", "968-970 cm")) or
            (int(vb["O"]), int(vb["P"]), int(vb["R"]), vb["S"]) != (14520, 140, -25, "Bulk")):
        raise ValueError("Site 9 material or age")
    if tuple(tephra[1][k] for k in "EFJKMN") != (
            "Location", "Tephra_Source", "Tephra_layer", "Tephra_age_Stern", "Latitude", "Longitude"):
        raise ValueError("Tephra worksheet labels")
    r1 = {k: row for k, row in tephra.items() if row.get("J") == "R1"}
    if sorted(r1) != [2, 3, 4, 17, 22] or any(
            row["F"] != "Reclus" or int(row["K"]) != 14780 for row in r1.values()):
        raise ValueError("R1 leads")
    return len(refs), len(r1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Davies et al. v2 full public download")
    radio, ash = check(*extract(parser.parse_args().archive))
    print(f"Checked Site 9 and its context in {radio} basal rows. {ash} separate R1 leads.")
