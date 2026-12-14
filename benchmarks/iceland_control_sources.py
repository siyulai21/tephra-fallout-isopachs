"""Public-source replay for the preservation controls.

The original Office files include application metadata we do not distribute.
Retain only worksheet values, with original coordinates and source hashes.
Use public Dugmore tables for local analysis without copying them into Git.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import urllib.request
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/grimsvotn-2011"
OUT = ROOT / "data/audits/grimsvotn-2011"
DESIGN = "dccca45ac7a48c970f76839c9d13844ac2f730e6b0c3c8c96257e61654d0daaa"
ED = "https://datashare.ed.ac.uk/bitstreams/"
PUB = "https://ars.els-cdn.com/content/image/1-s2.0-S0031018217306338-mmc"
LICENSE = "b34e17103bfb246f2549fc82a279e6ba28834e0cb42f76a92efc14b72e3a3723"
BOOKS = {
    "GC1": ("G2011 Control 1.xlsx", "a59ea817-cd1f-48f2-bd55-4f10b0b56e23",
            "e84332be241aed21492ced06f023b21bdd227258b20d915ac3458d38092020e3"),
    "GC2": ("G2011 Control 2.xlsx", "1ba6e3f5-8e0c-4283-9e75-32a45daa25dc",
            "3de5ba126f9ef555a2eb879487ee9d264b738d47f2e09205b2423ebbfcf43185"),
    "GC3": ("G2011 Control 3.xlsx", "52a2aa11-547b-473f-8056-260a901c78eb",
            "ae658506b0f05286e116879fabe0bf4a5e2eba891c193d4b46d0d1bbe7ea8fb8"),
    "HC": ("H1947 Control.xlsx", "b0b72257-754d-4a6b-b299-d8d26d653ca3",
           "d679b530569f6be0d5b5d501539f071389e74666e010278b18146980414fbe39"),
    "GC": ("G2011 Site C raw thickness.xlsx", "44e1da1d-898f-41a7-ac01-3a3f700691f4",
           "2be8f4cdf0bb580953f6c48108579ca376c1fbb4f7e5f5a97075b60b9a1cb13b"),
}
DATA = {
    "GC-grain.csv": ("medianPSA_thickness_G2011.csv", "d6dc00ed-e9fe-403e-8890-d83bbe1351df",
                     "2dce9e38546fc8aab202dec6bd5dd14176282ae5716847d966733d5b168bf620"),
    "GC-median.csv": ("Median_Kal_um_gravistat.csv", "b649e2a0-398a-4fc2-a202-838b878fc44b",
                      "51152a119a23568e7728c364204049c555cdef805a9e29c222f116fc209217ca"),
    "GC-mean-label.csv": ("Mean_kal.csv", "a432178e-6922-49ea-8ff5-6bc75c7cbf24",
                          "6729de4c8b3a5b7b8854619d01feea431703dd7fb98046489d926d2a7f1d3900"),
    "morison-metrics.csv": ("Morison_and_Streeter_2022_key_metrics_of_tephra_samples.csv",
                            "dbd71e19-898d-4cc4-859c-b97ce7e38513",
                            "32cdd65f36f0bc918728548fc87b4bbbbf7e8ad0ec23bd9005f2d470b9135b04"),
    "morison-bins.csv": ("Morison_and_Streeter_2022_binned_volumes_of_tephra_samples.csv",
                         "4369f83b-4b64-4973-abf1-cd111f012c10",
                         "5cd11d02a1428f08a4b43d9d4f34a31dcd704d75d1340491dd3a2d20473407c7"),
}
DOCUMENTS = {
    "ED3104-doc.docx": ("Data description.docx", "3a5763ab-1039-4fcd-b8b6-2be12a4caf8b",
                        "2675ff9a0ce3f0a1b677bab7f55bfa9df617ea64ac05d353d62611bb3613e4c6"),
    "ED3104-license.txt": ("license_text", "d1175bdc-5e06-426a-b91b-3fc0e10ea83e", LICENSE),
    "ED3452-doc.docx": ("Morison_and_Streeter_2022_accompanying_metadata_for_repository.docx",
                        "2da66f5a-b852-4439-ac06-0904a7f87fdc",
                        "cc0646b6b7b765eaf18f998f5b904d976abefbf0791223913db03578ef52b7f0"),
    "ED3452-license.txt": ("license_text", "6d30afa6-6eaa-40b9-ad41-f6b4b95dc69b", LICENSE),
}
SUPPLEMENTS = {
    1: "97c609081545d9d9eeecea49124782b13840f07793354d959eaf2c2928d22296",
    2: "05dd925cf2313321f529d7f1f55394ed4c9f5628f825e8c345abe6a90a11b383",
    3: "6475ba42fbe57e4c2712c65d1d5f9f635f2d2662bd9aec132040b4d3f3b60af0",
    4: "c2eaef0827850d1b023ea20edb5a9d09bcdeb64ca8e8897abd309976cdd3db47",
}
CELLS = "1b349e7e21148db3cc119fcc2d64dd84f2d7a8c193de35e857d3f4a3e2fb35ae"


def digest(raw):
    return sha256(raw).hexdigest()


def checked(data, expected, key):
    if digest(data) != expected:
        raise ValueError(f"Check source revision {key} (received {digest(data)})")
    return data


def inventory():
    records = {}
    for key, (name, uuid, expected) in {**BOOKS, **DATA, **DOCUMENTS}.items():
        local = key+".xlsx" if key in BOOKS else key
        doi = "10.7488/ds/3452" if key.startswith(("morison", "ED3452")) else "10.7488/ds/3104"
        records[local] = dict(source=name, doi=doi, url=ED+uuid+"/download", sha256=expected)
    for i, expected in SUPPLEMENTS.items():
        records[f"pal2017-mmc{i}.csv"] = dict(source=f"1-s2.0-S0031018217306338-mmc{i}.csv",
                                              doi="10.1016/j.palaeo.2017.10.002",
                                              url=f"{PUB}{i}.csv", sha256=expected)
    return records


def retrieve(cache, fetch):
    for name, entry in inventory().items():
        path = cache / name
        if fetch and not path.exists():
            headers = {"User-Agent": "Tephra-isopachs research/1.0 (+https://github.com/siyulai21/tephra-fallout-isopachs)"}
            req = urllib.request.Request(entry["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=60) as response:
                data = checked(response.read(), entry["sha256"], name)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        checked(path.read_bytes(), entry["sha256"], name)


def xml_rows(book, data):
    """Read values from the hash-pinned five source workbooks, including the second GC2 sheet."""
    checked(data, BOOKS[book][2], book)
    with ZipFile(io.BytesIO(data)) as f:
        shared = ET.fromstring(f.read("xl/sharedStrings.xml"))
        names = ["".join(t.text or "" for t in item.findall(".//{*}t")) for item in shared]
        workbook = ET.fromstring(f.read("xl/workbook.xml"))
        links = ET.fromstring(f.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in links}
        for tab in workbook.findall(".//{*}sheet"):
            name = tab.attrib["name"]
            rel = tab.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            sheet = ET.fromstring(f.read("xl/"+targets[rel]))
            if sheet.findall(".//{*}f"):
                raise ValueError("Unexpected formula. Review raw values and calculation.")
            for line in sheet.findall(".//{*}row"):
                row = dict(workbook=book, sheet=name, row=int(line.attrib["r"]), A="", B="", C="")
                for cell in line.findall("{*}c"):
                    value = cell.findtext("{*}v")
                    if value is None:
                        if cell.find("{*}is") is not None:
                            raise ValueError("Inline string needs review")
                        continue
                    kind = cell.attrib.get("t", "n")
                    ref = re.fullmatch("([ABC])([0-9]+)", cell.attrib["r"])
                    if not ref or int(ref[2]) != row["row"] or kind not in ("s", "n") or row[ref[1]]:
                        raise ValueError(f"Unexpected field {book} {name} {cell.attrib['r']}")
                    row[ref[1]] = names[int(value)] if kind == "s" else value
                yield row


def raw_cells(folder):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=["workbook", "sheet", "row", "A", "B", "C"], lineterminator="\n")
    writer.writeheader()
    for key in BOOKS:
        writer.writerows(xml_rows(key, (folder / (key+".xlsx")).read_bytes()))
    return stream.getvalue().encode()


def raw_data(name):
    raw = gzip.decompress((SOURCE / (name+".gz")).read_bytes())
    return checked(raw, CELLS if name == "worksheet-values.csv" else DATA[name][2], name)


def csv_rows(name):
    return list(csv.DictReader(io.StringIO(raw_data(name).decode("utf-8"), newline="")))


def verify_sources(folder, fetch=False, write=False):
    retrieve(folder, fetch)
    manifest = (json.dumps(inventory(), indent=2, ensure_ascii=False)+"\n").encode()
    files = {name: (folder / name).read_bytes() for name in DATA}
    files["worksheet-values.csv"] = checked(raw_cells(folder), CELLS, "worksheet values")
    path = SOURCE / "inventory.json"
    if write:
        path.write_bytes(manifest)
        for name, raw in files.items():
            with (SOURCE / (name+".gz")).open("wb") as f:
                with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as archive:
                    archive.write(raw)
    if path.read_bytes() != manifest or any(raw_data(name) != data for name, data in files.items()):
        raise ValueError("Published source material differs from the upstream data")
    print(f"Verified all original files, 6 worksheet transcriptions and {len(DATA)} source CSVs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Retrieve missing public originals")
    parser.add_argument("--write", action="store_true", help="Generate the compact CC BY source bundle")
    args = parser.parse_args()
    verify_sources(args.cache, args.fetch, args.write)
