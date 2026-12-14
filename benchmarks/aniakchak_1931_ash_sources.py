"""Audit Aniakchak T1 field, sample and analytical identities.

By default check the recorded observations, independently of network access.
--raw reads local copies of the registered public records. No assay values
are used to classify a layer and no archived numerical fit enters this code.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from urllib.parse import parse_qs
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/aniakchak-1931"
SOURCE = ROOT / "data/sources/aniakchak-1931-t1"
EVIDENCE = AUDIT / "ash/evidence"
ASH = ("66", "AC-02", "AC-03", "AC-04", "AC-05")
ID_CONTROL = {"ANI-35", "ANI-16F", "97ANB45f"}
DECOYS = {"AC-5A", "AC-5B", "AC-5C", "AC-5D", "98AC2D", "ANI-39-1", "ANI-40-1"}
ADJACENT = {"97ANB45f", "98ANB65A", "NA93-94a", "NA94-20C", "ANI-41-01a", "ANI-41-01b"}
CONTROLS = ID_CONTROL | DECOYS | ADJACENT
PROBES = {"AC-02F", "AC-03D", "AC-04C", "AC-03C", "AC-04B", "ANI-65A", "ANI-66F", "ANI-66G"}
MATERIAL = {"1": "Whole-rock", "2": "Glass"}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def keyed(rows, field):
    lookup = {r[field]: r for r in rows}
    require(len(lookup) == len(rows), f"Duplicate {field}")
    return lookup


def one(pattern, text):
    hits = re.findall(pattern, text)
    require(len(hits) == 1, f"Expected one match for {pattern!r}, found {len(hits)}")
    return hits[0]


def sample_page(file, uid):
    html = file.read_text(encoding="utf-8")
    name = one(r"<h1>Sample:\s*([^\s<]+)", html)
    sid, station = one(r'href="/geochem/station/(\d+)">([^<]+)</a>', html)
    y, x = one(r"L\.latLng\(([\d.]+),\s*(-[\d.]+)\)", html)
    text = " ".join(re.sub("<[^>]*>", " ", html[html.index('<div class="afternav"'):]).split())
    observer, date, kind = one(r"Collector: (.+?) Date sampled: (.*?) ?Sample type 1: "
                               r"(.+?) (?:Sample type 2: .*? |Color: )", text)
    refs = re.findall(r'href="/explore/reference/(\d+)', html)
    final, label = one(r"Final unit: (.*?) ?Text Description: (.*?) Sample Location:", text)
    if kind == "Tephra Fall":
        unit, bed, depth = one(r"^Unit (T[123]); Layer ([\w-]+); (\S+ (?:cm|mm))?", label)
    else:
        # Keep descriptive text distinct from the Final unit field.
        unit = "DC" if label.startswith("Unit DC;") else ""
        bed = depth = ""
    return dict(id=uid, sample=name, station_id=sid, station=station, lat=y, lon=x,
                collector=observer, sampled=date, sample_type=kind, final=final, text_unit=unit,
                text_layer=bed, initial_depth=depth, refs=" ".join(refs))


def linked(file):
    pairs = re.findall(r'href="/geochem/sample/(\d+)">([^<]+)</a>', file.read_text(encoding="utf-8"))
    require(len(dict(pairs)) == len(pairs), f"Non-unique links {file}")
    return dict(pairs)


def appendix(file):
    """Read only identification fields A–H, including both worksheets."""
    result = []
    with ZipFile(file) as z:
        sheets = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")]
        require(sheets == ["Table B1", "Table B2"], "Check PP1810 sheets")
        shared = ET.fromstring(z.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.findall(".//{*}t")) for si in shared]
        for n, sheet in enumerate(sheets, 1):
            xml = ET.fromstring(z.read(f"xl/worksheets/sheet{n}.xml"))
            for row in xml.findall(".//{*}row"):
                cells = {}
                for cell in row.findall("{*}c"):
                    col = cell.get("r").rstrip("0123456789")
                    value = cell.findtext("{*}v")
                    if col not in list("ABCDEFGH") or value is None:
                        continue
                    require(cell.find("{*}f") is None, "Review formula in identification fields")
                    cells[col] = strings[int(value)] if cell.get("t") == "s" else value
                sample = cells.get("A", "")
                if (sample.startswith(("AC-0", "ANI-66", "RNANI-66")) or
                        sample in ADJACENT | {"RNANI-31M", "RNANI-22A", "RNANI-35", "NA94-20c"}):
                    result.append(dict(sheet=sheet, row=row.get("r"), sample=sample, year=cells["B"],
                                       geologist=cells["C"].strip(), nad83_N=cells["D"],
                                       nad83_W=cells["E"], map_unit=cells["F"], kind=cells["G"],
                                       location=cells["H"]))
    return result


def queries(folder, register, refs, contacts):
    out = []
    exports = {}
    targets = {r["sample"] for r in contacts if r["sample"]}
    stations = {"Aniakchak_Site_66", *("Aniakchak_"+k for k in ASH[1:])}
    for rec in register:
        if rec["role"] != "run" or not rec["file"]:
            continue
        file = folder / rec["file"]
        code = file.stem.removeprefix("ash-query-")
        payload = json.loads(file.read_text(encoding="utf-8"))
        params = parse_qs(rec["form"], strict_parsing=True)
        material = MATERIAL[code[-1]]
        require(params["material_id"] == [code[-1]] and material in payload["searchParams"], code)
        rows = read(file.with_suffix(".csv")) if payload["rows"] else []
        require(len(rows) == int(payload["rows"]) and all(r["Material"] == material for r in rows),
                f"Export count or material changed, {code}")
        names = {r["SampleID"] for r in rows}
        if code.startswith("allbeds"):
            require(set(params["sample_id"][0].split()) == targets, "Specimen set changed")
        if code.startswith("controls"):
            require(set(params["sample_id"][0].split()) == PROBES | ID_CONTROL, "Controls changed")
        if code.startswith("names"):
            require(set(params["sample_id"][0].split()) == PROBES, "Probe set changed")
        ids = {r["UniqueID"] for r in rows}
        out.append(dict(query=code, material=material, rows=len(rows), ids=len(ids), labels=len(names),
                        linked_3658=len(ids & refs["3658"].keys()),
                        linked_6132=len(ids & refs["6132"].keys()),
                        target_labels=len(names & targets),
                        target_station_ids=len({r["UniqueID"] for r in rows if r["StationID"] in stations}),
                        matches_majors_6132=sum(r["REF majors"] == "6132" for r in rows),
                        matches_trace_3658=sum(r["Ref trace"] == "3658" for r in rows)))
        exports[code] = rows
    return out, exports


def catalog(exports, refs):
    """Coverage by numeric sample key. A count of rows is not a count of analyses."""
    ids = dict(refs["3658"])
    mp = keyed(read(SOURCE/"checks/mp164-samples.csv"), "sampleid")
    counts = {}
    special = {}
    for code, records in exports.items():
        counts[code] = Counter(r["UniqueID"] for r in records)
        for r in records:
            uid, name = r["UniqueID"], r["SampleID"]
            if uid in ids or name in CONTROLS or code.startswith(("paper", "thesis")):
                require(ids.setdefault(uid, name) == name, f"Check alias {uid}")
            if name in CONTROLS:
                fields = dict(id=uid, sample=name, station=r["StationID"], lat=r["Latitude"],
                              lon=r["Longitude"], collector=r["Collector"], date=r["Date Visited"],
                              eruption=r["Eruption"])
                require(special.setdefault(uid, fields) == fields, f"Multiple controls or aliases {uid}")
    # Verify labels even where a key was first inserted by a different query.
    for code, records in exports.items():
        for r in records:
            uid, name = r["UniqueID"], r["SampleID"]
            if uid in ids or name in ids.values():
                require(ids.get(uid) == name, f"Unresolved alias {uid} {name}")
            if not code.startswith("edifice"):
                require(uid in counts["edifice"+code[-1]], f"New coverage outside edifice {uid}")
    results = []
    for uid in sorted(ids, key=int):
        name = ids[uid]
        item = mp.get(name, {})
        results.append(dict(id=uid, sample=name, link_3658=int(uid in refs["3658"]),
                            link_6132=int(uid in refs["6132"]), mp_station=item.get("stationid", ""),
                            mp_refs=item.get("citationid", ""), mp_unit=item.get("unit", ""),
                            **{k: c[uid] for k, c in sorted(counts.items()) if sum(c.values())}))
    return results, [special[k] for k in sorted(special, key=int)]


def extract(folder, strict=True):
    register = read(EVIDENCE/"archives.csv")
    refs, st, cases = {}, {}, []
    for rec in register:
        if not rec["file"]:
            require(rec["status"] == "HTTP 502", "Review unresolved response")
            continue
        f = folder / rec["file"]
        if strict or rec["role"] == "appendix":
            require(sha256(f.read_bytes()).hexdigest() == rec["sha256"], f"Snapshot changed {f}")
        uid = rec["url"].split("/")[-1]
        if rec["role"] == "sample":
            cases.append(sample_page(f, uid))
        if rec["role"] in {"citation", "station"}:
            (refs if rec["role"] == "citation" else st)[uid] = linked(f)
        if rec["role"] == "datacite":
            require(json.loads(f.read_text())["meta"]["total"] == 0, "New DOI search lead")
    require(not refs["3491"] and refs["6132"].items() <= refs["3658"].items(), "Review citations")
    for sid, links in st.items():
        require(links == {r["id"]: r["sample"] for r in cases if r["station_id"] == sid},
                f"Station links changed {sid}")
    contacts = read(EVIDENCE/"contacts.csv")
    search, exports = queries(folder, register, refs, contacts)
    links, controls = catalog(exports, refs)
    return {f"{k}.csv": table(v) for k, v in {
        "samples": cases, "queries": search, "coverage": links, "lookalikes": controls,
        "appendix": appendix(folder / "p1810_B.xlsx")}.items()}


def check_field(cases, profiles, contacts, mp):
    t1 = keyed(read(AUDIT/"T1.csv"), "site")
    t2 = keyed(read(AUDIT/"T2.csv"), "site")
    positions = keyed(read(AUDIT/"positions.csv"), "site")
    require(set(profiles) == {k for k, r in t1.items() if r["fitted_kind"]}, "T1 membership changed")
    for site, r in profiles.items():
        expected = " ".join(pair.split("=")[0] for pair in t1[site]["components"].split())
        require((r["page"], r["T1_layers"]) == (t1[site]["page"], expected), f"Section {site}")
        require((site in ASH) == (r["pumice_color"] == "unmentioned")
                == (r["fine_relation"] == "only"), f"Material {site}")
    require(len(contacts) == 38 and {r["site"] for r in contacts} == set(ASH), "Contact coverage")
    specimens = keyed([r for r in contacts if r["sample"]], "sample")
    require(len(specimens) == 21, "Check specimen list")
    for site in ASH:
        profile = [r for r in contacts if r["site"] == site]
        require([r["layer"] for r in profile] == list("ABCDEFGHIJKLMNO"[:len(profile)]),
                f"Layer order at {site}")
        for unit, log in (("T1", t1[site]), ("T2", t2[site])):
            layers = [r for r in profile if r["field_unit"] == unit]
            components = " ".join(f"{r['layer']}={r['thickness']}{r['units'].removeprefix('cm')}"
                                  for r in reversed(layers))
            require(components == log["components"], f"Thickness at {site} {unit}")
        require(t2[site]["symbol"] == "minimum" and t2[site]["panel"] == "11", f"T2 symbol {site}")
        require(t1[site]["map_symbol"] == ("minimum" if site == "66" else "complete"),
                f"T1 symbol {site}")
        for row in profile:
            require(row["units"] in {"cm", "mm"} and row["page"] == profiles[site]["page"],
                    f"Page or units at {site}")
            name = row["sample"]
            if not name:
                continue
            r = cases[name]
            expected = (row["field_unit"], row["layer"], f"{row['thickness']} {row['units']}")
            require((r["text_unit"], r["text_layer"], r["initial_depth"]) == expected,
                    f"AVO assignment {name}")
            require((r["station"], r["lat"], r["lon"], r["text_unit"]) ==
                    tuple(mp[name][k] for k in ("stationid", "lat_nad83", "long_nad83", "unit")),
                    f"Review MP164 {name}")
            require(r["collector"].split(",")[0] == positions[site]["recorder"] and
                    r["station"] == ("Aniakchak_Site_66" if site == "66" else f"Aniakchak_{site}"),
                    f"Recorder or site mismatch {name}")
    require({r["sample"] for r in contacts if r["field_unit"] == "T1" and r["sample"]} ==
            {"AC-02F", "AC-03D", "AC-04C"}, "Review basal sample IDs")


def check(folder=EVIDENCE):
    cases = keyed(read(folder/"samples.csv"), "sample")
    links = keyed(read(folder/"coverage.csv"), "id")
    mp = keyed(read(SOURCE/"checks/mp164-samples.csv"), "sampleid")
    check_field(cases, keyed(read(EVIDENCE/"sections.csv"), "site"),
                read(EVIDENCE/"contacts.csv"), mp)
    for label, n in (("3658", 286), ("6132", 24)):
        linked_names = {r["sample"] for r in links.values() if r["link_"+label] == "1"}
        in_mp = {k for k, r in mp.items() if label in r["citationid"].split()}
        require(len(linked_names) == n and in_mp <= linked_names, f"Citation {label}")
    for name, item in cases.items():
        record = links[item["id"]]
        require(name == record["sample"], f"Sample key {name}")
        for ref in ("3658", "6132"):
            require((ref in item["refs"].split()) == (record["link_"+ref] == "1"),
                    f"Link discrepancy {name}")
    queries = keyed(read(folder/"queries.csv"), "query")
    require(len(queries) == 17 and "tephra1" not in queries, "Review export coverage")
    for key, item in queries.items():
        require(item["target_labels"] == item["target_station_ids"] == "0",
                f"New specimen or station hit {key}")
        if not key.startswith(("edifice", "eruption")):
            n = [int(r.get(key, "0")) for r in links.values()]
            require((sum(n), sum(k > 0 for k in n)) == (int(item["rows"]), int(item["ids"])),
                    f"Coverage count {key}")
    require({k for k, r in links.items() if int(r["paper1"]) and r["link_6132"] == "1"} ==
            {"63552", "63592", "63602"}, "Review sample links versus assay references")
    require({r["sample"] for r in links.values() if int(r["controls1"])} == ID_CONTROL and
            {r["sample"] for r in links.values() if int(r["controls2"])} == {"ANI-35"},
            "Positive controls")
    require({r["sample"] for r in read(folder/"lookalikes.csv")} == CONTROLS,
            "Review aliases")
    require({(r["sheet"], int(r["row"])) for r in read(folder/"appendix.csv")} ==
            {("Table B1", n) for n in (18, 28, 70, 71, 108, 109, 110, 111, 112, 246, 269, 294, 298, 299)} |
            {("Table B2", 63), ("Table B2", 67)}, "Review appendix aliases")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="folder of public snapshots in archives.csv")
    parser.add_argument("--compare-fields", action="store_true",
                        help="allow live response hashes to change, still compare every extracted field")
    parser.add_argument("--output", type=Path, help="write extracted CSVs to a new directory")
    args = parser.parse_args(argv)
    if args.raw is None and (args.output or args.compare_fields):
        parser.error("--output and --compare-fields require --raw")
    if args.raw:
        files = extract(args.raw, strict=not args.compare_fields)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            if args.output:
                (args.output/name).write_bytes(data)
            if not args.output or args.compare_fields:
                require(data == (EVIDENCE/name).read_bytes(), f"Changed fields in {name}")
    check(args.output or EVIDENCE)


if __name__ == "__main__":
    main()
