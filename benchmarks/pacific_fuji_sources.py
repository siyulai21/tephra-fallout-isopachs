"""Read and cross-check the GSJ Fuji workbooks, summit logs and crater survey."""
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from benchmarks.source_documents import check_document
from benchmarks.european_airfall import SOURCE, read_csv
from benchmarks.sakurajima_satsuma import sheet

FOLDER = SOURCE / "fuji-holocene"
DIGESTS = {
    "upstream.json": "9a730d6dd06c01bf2184dbd0f1f619f36345e63c3998910177802f01bba6d703",
    "summit-sections.csv": "b9aea126eb843948040ee1df846dbec97d6773b4be0603531cedae4bab011bba",
    "shirotsuka-dem.csv": "94e4e6e57b7cefe03914cdde08945843fbeda948292109e673ea07f2ff133a33",
    "trench-recheck.csv": "f3719f46d180a741079c147a1073cd820d215e6e790035d20ced6081b6c4df11",
    "field-review.csv": "5f81dac12589aea5e98e83976c471c29c9e062586f14d8fb9b41c180e8d77133",
}
VENT_BOOK = "OpenFile_Fuji_Craters_Eruptions.xlsx"
UNIT_ALIASES = {
    "Kng": {"S-22", "湯舟2 S-22"},
    "Msd": {"S-18", "三島岳 S-18"},
    "Syk": {"大沢 Os", "大沢 Os (A-9)"},
}


def source_hashes():
    """Authenticate the manifest before reading hashes of the unedited members."""
    hashes = DIGESTS.copy()
    for name, expected in DIGESTS.items():
        if sha256((FOLDER / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Fuji source changed: {name}")
    receipts = json.loads((FOLDER / "upstream.json").read_text(encoding="utf-8"))
    for report in receipts["open_files"].values():
        for entry in report.get("members", {"pdf": report}).values():
            name = entry["local"]
            if name in {"gsj_openfile_626.pdf", "gsj_openfile_691_2.pdf"}:
                if not check_document(FOLDER / name, entry["sha256"]):
                    hashes[name] = entry["sha256"]
                    continue
            content = (FOLDER / name).read_bytes()
            if len(content) != entry["bytes"] or sha256(content).hexdigest() != entry["sha256"]:
                raise ValueError(f"GSJ source changed: {name}")
            hashes[name] = entry["sha256"]
    for name, entry in receipts["sections"].items():
        content = (FOLDER / name).read_bytes()
        if len(content) != entry["bytes"] or sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"Takada & Kobayashi section changed: {name}")
        hashes[name] = entry["sha256"]
    return hashes


def workbook(hashes, name):
    """Use worksheet relationships. Excel sheetIds can differ from file numbers."""
    path = FOLDER / name
    with ZipFile(path) as book:
        targets = {r.get("Id"): r.get("Target") for r in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        pages = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
    result = {}
    for page in pages:
        link = next(v for key, v in page.attrib.items() if key.endswith("}id"))
        index = int(re.fullmatch(r"worksheets/sheet(\d+)\.xml", targets[link])[1])
        result[page.get("name")] = dict(sheet(path, index, expected_sha256=hashes[name]))
    return result


def table(hashes, name):
    (rows,) = workbook(hashes, f"gsj_openfile_{name}.xlsx").values()
    return rows


def coordinate(raw):
    """Strip suffixes and XML floating-point noise. No input has >6 decimal places."""
    text = raw.strip().rstrip(",").rstrip("NE")
    number = Decimal(text)
    rounded = number.quantize(Decimal("0.000001"))
    if abs(rounded - number) > Decimal("0.000000001"):
        raise ValueError(f"Unreviewed coordinate precision: {raw}")
    return format(rounded.normalize(), "f")


@dataclass
class Section:
    title: str
    cells: dict
    site_id: str
    longitude: str
    latitude: str
    first: int
    locality_row: int = 0
    place: str = ""

    def beds(self, unit):
        return [(i, row) for i, row in self.cells.items() if i >= self.first
                and row.get("C", "").strip() in UNIT_ALIASES[unit]]


def sections(hashes):
    """Join by the identifier written inside the log, independently of worksheet title."""
    register = table(hashes, "732_2")
    if [register[1][k] for k in "DE"] != ["Latitude (˚N)", "Longitude (˚E)"]:
        raise ValueError("Unexpected locality register axes")
    names = {r["A"]: (i, r) for i, r in register.items() if i > 1}
    modern, older = {}, {}
    for title, cells in workbook(hashes, "gsj_openfile_732_3.xlsx").items():
        key = cells[2]["C"]
        if title != {"030225-3": "03225-3", "191211-2": "191211-02"}.get(key, key):
            raise ValueError(f"Unknown OFR 732 station alias: {title}, {key}")
        if [cells[3][k] for k in "ABCD"] != ["積算厚", "単層厚", "ユニット名", "ユニット厚"]:
            raise ValueError(f"Unexpected OFR 732 log headings: {title}")
        if cells[4]["B"].strip() != "cm" or (title != "031030-4" and cells[4]["D"].strip() != "cm"):
            raise ValueError(f"Unexpected OFR 732 units: {title}")
        i, entry = names.pop(key)
        lon, lat = coordinate(entry["E"]), coordinate(entry["D"])
        if (lon, lat) != (coordinate(cells[2]["E"]), coordinate(cells[1]["E"])):
            raise ValueError(f"OFR 732 position mismatch at {key}")
        modern[key] = Section(title, cells, key, lon, lat, 5, i, entry["C"])
    for title, cells in workbook(hashes, "gsj_openfile_601.xlsx").items():
        if [cells[5][k] for k in "ABCD"] != ["積算厚cm", "単層厚cm", "ユニット名", "ユニット厚cm"]:
            raise ValueError(f"Unexpected OFR 601 log headings: {title}")
        code = cells[3]["C"]
        key = "031030-4" if code == "031029-4" else code
        lon, lat = coordinate(cells[3]["E"]), coordinate(cells[2]["E"])
        if key in older or (lon, lat) != (modern[key].longitude, modern[key].latitude):
            raise ValueError(f"Unreviewed OFR 601 position or alias: {code}")
        older[key] = Section(title, cells, code, lon, lat, 6)
    if names or len(modern) != 62 or len(older) != 22:
        raise ValueError("Unexpected number of GSJ sections")
    return modern, older


def summit_records():
    """Transcribed from the single-bed and unit columns of all 23 tabulated profiles."""
    records = read_csv(FOLDER / "summit-sections.csv")
    if [int(r["page"]) for r in records] != list(range(1, 24)) or len({r["site_id"] for r in records}) != 23:
        raise ValueError("Incomplete OFR 626 summit log")
    for r in records:
        for unit in UNIT_ALIASES:
            t, parts = r[unit+"_unit_cm"], r[unit+"_beds_cm"]
            if not parts:
                if t:
                    raise ValueError("Missing OFR 626 component")
                continue
            if (r["page"], unit) == ("18", "Syk"):
                if t or parts != ">500+350+>150":
                    raise ValueError("OFR 626 p. 18 Kusushidake minima changed")
                continue
            total = sum(int(x) for x in parts.split("+") if x != "?")
            if total != int(t) and (r["page"], unit, t, parts) != ("18", "Msd", "490", "270"):
                raise ValueError(f"Unreviewed component mismatch at {r['site_id']} {unit}")
    return {r["site_id"]: r for r in records}


def verify_pdf():
    """Optional direct transcription test using Poppler on the two retained PDF sources."""
    for name, pages in [("626", list(summit_records().values())), ("691_2", [summit_records()["030804-1"]])]:
        path = FOLDER / f"gsj_openfile_{name}.pdf"
        raw = subprocess.check_output(["pdftotext", "-layout", "-enc", "UTF-8", path, "-"])
        text = raw.decode().strip().split("\f")
        for s, row in zip(text, pages, strict=True):
            if (row["name"] != s.splitlines()[0].strip() or row["site_id"] not in s[:460]
                    or re.findall(r"(?:35|138)\.\d+", s[:460]) != [row["latitude"], row["longitude"]]):
                raise ValueError(f"Position or ID mismatch in {name}, {row['site_id']}")
            for unit in UNIT_ALIASES:
                lines = [v.split("Sc-"+unit) for v in s.splitlines() if "Sc-"+unit in v]
                t = re.match(r"(\d+)", lines[0][1].strip()) if lines else None
                parts = [re.findall(r">?\d+", left) for left, _ in lines]
                signature = (t[1] if t else "", "+".join(p[-1] if p else "?" for p in parts))
                if signature != (row[unit+"_unit_cm"], row[unit+"_beds_cm"]):
                    raise ValueError(f"Transcription mismatch: {row['site_id']} {unit}")


RIM_IDS = {17: "C053", 42: "C053", 56: "C036", 57: "C040", 59: "C036",
           164: "C072", 169: "C027", 170: "C075"}


def crater_rims(*, include_hoei=False):
    """WGS84 lines in Fuji_craters.zip, joined to the DBF by record number."""
    rim_ids = RIM_IDS.copy()
    if include_hoei:
        rim_ids.update(dict.fromkeys((64, 82, 85, 110, 113, 141), "C001"))
    with ZipFile(FOLDER / "Fuji_craters.zip") as archive:
        base = "Fuji_craters/fuji_craters."
        if b"GCS_WGS_1984" not in archive.read(base+"prj"):
            raise ValueError("Unexpected crater CRS")
        dbf, data = archive.read(base+"dbf"), archive.read(base+"shp")
    count, head, width = struct.unpack_from("<IHH", dbf, 4)
    if dbf[64:73] != b"crater_ID" or dbf[48] != 254 or dbf[80] != 254:
        raise ValueError("Unexpected OFR 777 fields")
    rims, offset = {}, 100
    for i in range(count):
        number, words = struct.unpack_from(">ii", data, offset)
        row = dbf[head + width*i:head + width*(i+1)]
        if number != i+1 or row[0] != 32:
            raise ValueError("Crater geometry/attribute mismatch")
        crater = row[255:509].decode().strip()
        if crater in rim_ids.values():
            geom = data[offset+8:offset+8+2*words]
            shape, = struct.unpack_from("<i", geom)
            parts, length, first = struct.unpack_from("<iii", geom, 36)
            if shape != 13 or parts != 1 or first != 0 or len(geom) != 64+24*length:
                raise ValueError(f"Unsupported OFR 777 geometry {number}")
            rims[number] = (crater, list(struct.iter_unpack("<dd", geom[48:48+length*16])))
        offset += 8+2*words
    if offset != len(data) or {i: k for i, (k, _) in rims.items()} != rim_ids:
        raise ValueError("Unreviewed summit or southern crater geometry")
    return {i: points for i, (_, points) in rims.items()}


def centre(line):
    """Polygon centroid in a local equirectangular plane, translated for precision."""
    x0, y0 = line[0]
    xy = [(x-x0, y-y0) for x, y in line]
    dx = dy = area2 = 0.0
    for (a, b), (c, d) in zip(xy, xy[1:] + xy[:1]):
        cross = a*d - b*c
        area2 += cross
        dx += (a+c)*cross
        dy += (b+d)*cross
    return round(x0+dx/(3*area2), 9), round(y0+dy/(3*area2), 9)


def shirotsuka(rims):
    """Find the summit of the ~1400 m Shirotsuka cone, never a surveyed trench fix."""
    z, x_tile = 15, 29007
    n = 2**z
    heights = {(int(row["tile_y"]), int(row["row"]), int(row["column"])): float(row["elevation_m"])
               for row in read_csv(FOLDER / "shirotsuka-dem.csv")}
    peaks = {}
    for record in (17, 42):
        xs, ys = zip(*rims[record])
        candidates = []
        indices = [j for j in range(256) if min(xs) <= (x_tile+(j+.5)/256)/n*360-180 <= max(xs)]
        for tile in (12942, 12943):
            for i in range(256):
                lat = math.degrees(math.atan(math.sinh(math.pi*(1-2*(tile+(i+.5)/256)/n))))
                if min(ys) <= lat <= max(ys):
                    for j in indices:
                        lon = (x_tile+(j+.5)/256)/n*360-180
                        candidates.append((heights.pop((tile, i, j)), lon, lat))
        peaks[record] = max(candidates)
    if heights or peaks[17][0] >= 1350 or peaks[42][0] != 1396.53:
        raise ValueError("Unresolved Shirotsuka summit")
    _, lon, lat = peaks[42]
    xs, ys = zip(*rims[42])
    if lon <= (min(xs)+max(xs))/2 or lat >= (min(ys)+max(ys))/2:
        raise ValueError("Peak inconsistent with the southeast site description")
    return f"{lon:.4f}", f"{lat:.4f}"


def dainichido_formula(hashes):
    """Independently inspect the summation error carried over from OFR 601 to 732."""
    results = []
    for book, title, row in [("601", "大日堂", 37), ("732_3", "031101-1", 36)]:
        path = FOLDER / f"gsj_openfile_{book}.xlsx"
        if sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError("Unexpected Dainichido workbook")
        with ZipFile(path) as archive:
            pages = ET.fromstring(archive.read("xl/workbook.xml")).findall(".//{*}sheet")
            link = next(value for v in pages if v.get("name") == title
                        for key, value in v.attrib.items() if key.endswith("}id"))
            rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            file = next(r.get("Target") for r in rels if r.get("Id") == link)
            page = ET.fromstring(archive.read("xl/"+file))
            cells = {e.get("r"): e for e in page.findall(".//{*}c")}
        d = cells[f"D{row}"]
        expected = "+".join(f"B{j}" for j in range(row, row+7)).replace(f"+B{row+4}", f"*B{row+4}")
        if d.findtext("{*}f") != expected:
            raise ValueError(f"Unexpected unit formula in {book}, {title}")
        def value(address):
            return Decimal(cells[address].findtext("{*}v"))
        beds = [value(f"B{j}") for j in range(row, row+7)]
        top, bottom = value(f"A{row-1}"), value(f"A{row+6}")
        wrong = sum(beds[:3]) + beds[3]*beds[4] + sum(beds[5:])
        if wrong != value(f"D{row}") or wrong != 82 or bottom-top != sum(beds) or sum(beds) != 91:
            raise ValueError("Dainichido unit correction no longer justified")
        results.append(dict(workbook=path.name, worksheet=title, xml="xl/"+file,
                            cell=f"D{row}", formula=expected, top_address=f"A{row-1}",
                            bottom_address=f"A{row+6}", bed_range=f"B{row}:B{row+6}",
                            published_cm=float(wrong), top_cm=float(top), bottom_cm=float(bottom),
                            beds_cm=list(map(float, beds)), corrected_cm=int(sum(beds))))
    return results
