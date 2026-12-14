"""Extend the 328-place Chaitén survey with one June field estimate from Chumildén.

Keep every earlier observation and its source unchanged. Preserve a compact
extension ledger and an explicit link to the earlier ledger and probe inventory.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import check_output

from shapely.geometry import Point, shape

from benchmarks import andes_chaiten as base
from benchmarks.andes_chaiten import AUDIT, FOLDER, GEOD, ROOT, SLUG, VENT, dist, nearest, point
from benchmarks.european_airfall import accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes
from src.Laea import make_laea_transform
from src.empirical_isopach.visualization.shorelines import local_mask

SOURCE = FOLDER / "west"
OUT = AUDIT / "west"
REPORTED = base.REPORTED.with_name(f"{SLUG}-coastal-reported.csv")
FITTING = base.FITTING.with_name(f"{SLUG}-coastal-fitting.csv")
MANIFEST = "36cfff1496a1fdd3268da2841109ad925a69af34aec0a6ab06f6defcc301412e"
PREVIOUS = {
    base.REPORTED: "7366cbc59c5fa647969a7e8f3fd4b955a8bda3ea7f523f5065870de4dc51552e",
    base.FITTING: "ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b",
    AUDIT / "localities.csv": "e8d903e372bb345aeca6b8f9924f9ab28d33f95929e3b5aad83b985815837378",
    AUDIT / "provenance.json": "a2046363df4006f1fbeee98a10a0b51ef303a70c73f9481d97f6c92673e8d886",
    AUDIT / "archive-sites.json": "4e6b75239ee39dc8bf8a5805cd6b21872f864e8fbcf2178532b9d5beaef84a0d",
}
DEFINITION = (base.DEFINITION + " Includes about 2 mm by 2 June at Chumildén, a settlement-level estimate "
              "of fine ash subject to active wind redistribution. Accumulation period unresolved.")
KEY = "S18-Chumilden"
GEO = ("village", "cape", "trig", "light", "cove", "school17", "school23", "locality")
SCHOOL = {
    "E08": ("Directorio_oficial_EE_2008.csv", "f09d81c71302410a32277cc0b0ec02a9c369526fca5551ab4abfed25bba20afb"),
    "E17": ("Directorio_Oficial_EE_2017.csv", "b7a5f302e2b576c545f68feb5a413a8d07a017d32a2ead02eb759f72ff0e41f6"),
    "E23": ("20230912_Directorio_Oficial_EE_2023_20230430_WEB.csv",
            "17049be80957cf78a683002c1ca0908b8501af67560e59b1ec61c79baabdbbfe"),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(name):
    return read_csv(SOURCE / f"{name}.csv")


def index(name):
    rows = table(name)
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated {name} keys")
    return result


def check_evidence():
    base.check_sources()
    if digest(SOURCE / "SHA256SUMS") != MANIFEST:
        raise ValueError("Changed coastal source manifest")
    for entry in (SOURCE / "SHA256SUMS").read_text().splitlines():
        expected, name = entry.split("  ")
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Changed coastal evidence {name}")
    for p, expected in PREVIOUS.items():
        if digest(p) != expected:
            raise ValueError(f"Prior Chaitén survey changed at {p.name}")
    for r in table("originals"):
        if r["bundled"] == "yes" and digest(SOURCE / r["file"]) != r["sha256"]:
            raise ValueError(f"Changed census response {r['file']}")


def census():
    parts = {}
    for key, name, identity in [("entity", "entities", 27133), ("locality", "locality", 7282),
                                ("label", "label", 554)]:
        source = json.loads((SOURCE / f"INE-{name}.geojson").read_bytes())
        entry, = [e for e in source["features"] if e["properties"]["OBJECTID"] == identity]
        props = entry["properties"]
        if (source["crs"]["properties"]["name"] != "EPSG:4326" or props["CUT"] != 10401
                or props["LOCALIDAD"] != "CHUMELDÉN" or props.get("ID_LOCALIDAD", 104012008) != 104012008):
            raise ValueError("Different census locality or CRS")
        if key == "entity" and (props["ID_ENTIDAD"] != 1040100802808 or props["ENTIDAD"] != "CHUMELDÉN"):
            raise ValueError("Wrong census entity")
        parts[key] = shape(entry["geometry"])
        if not parts[key].is_valid:
            raise ValueError("Invalid census geometry")
    return parts


def fixed_points(records):
    """Name checks and distances only. A named point does not identify an exposure."""
    places = index("places")
    village = point(places["village"])
    areas = census()
    if tuple(map(float, point(places["locality"]))) != areas["label"].coords[0]:
        raise ValueError("INE label changed")
    fwd = make_laea_transform(*VENT)[0]
    fitted = [r for r in records if r["kind"]]
    for key, r in places.items():
        if not r["longitude"]:
            continue
        lon, lat = map(float, point(r))
        a, _, d = GEOD.inv(*VENT, lon, lat)
        geo = Point(lon, lat)
        centre = fwd.transform(lon, lat)
        land = local_mask([centre[0]], [centre[1]], VENT, "f")[0, 0]
        site, gap = nearest(fitted, point(r))
        result = dict(id=key, longitude=r["longitude"], latitude=r["latitude"],
                      distance_vent_km=f"{d/1000:.4f}", azimuth_deg=f"{a % 360:.3f}",
                      distance_village_km=f"{dist(point(r), village)/1000:.4f}",
                      inside_entity=areas["entity"].covers(geo), inside_locality=areas["locality"].covers(geo),
                      land=int(land), closest=site["id"], separation_km=f"{gap/1000:.4f}",
                      closest_kind=site["kind"], closest_cm=site["value_cm"], closest_high_cm=site["upper_cm"])
        if key in ("village", "school17", "school23"):
            if not (result["inside_entity"] and result["inside_locality"] and land == 1):
                raise ValueError(f"Check spelling or geography for {key}")
            if dist(point(r), village) > 100 or gap < 25_000:
                raise ValueError(f"Check village match or earlier survey for {key}")
        yield result


def dispatches():
    origins = index("originals")
    marker = index("places")
    for key, d in index("dispatches").items():
        source = origins[d["source"]]
        loc = marker[d["place"]] if d["place"] else None
        xy = point(loc) if loc else ("", "")
        link = f"{source['author']}, {d['locator']}, {source['url']}"
        label = " ".join(v for v in [d["raw"], d["unit"]] if v)
        row = record(key, d["site"], *xy, "", d["status"], link, (d["time"] + " " + label).rstrip())
        row.update(linked_record="", review_flag="", position_source="", marker="",
                   distance_from_vent_km="", bearing_from_vent_deg="")
        if loc:
            a, _, metres = GEOD.inv(*VENT, *map(float, xy))
            row.update(position_source=loc["source"], marker=loc["feature"],
                       distance_from_vent_km=f"{metres/1000:.4f}", bearing_from_vent_deg=f"{a % 360:.3f}")
        if d["status"] != "estimate":
            hold(row, "", d["interpretation"])
            yield row
            continue
        if (key, label, d["place"], d["source"], d["locator"]) != (
                KEY, "~2 mm", "village", "SERN", "18 §1.2 p.67"):
            raise ValueError("Review the proposed field estimate")
        value = base.express_mm(d["raw"].removeprefix("~"))
        row.update(source_value_cm="~"+value, source_class="Field estimate",
                   reference=(f"OVDAS-SERNAGEOMIN (2008), Technical Report 18 §1.2, PDF pp.66–67, "
                              f"about 2 mm by 2 June during wind redistribution, {source['url']}#page=67, "
                              "settlement proxy https://www.geonames.org/3884914/ (CC BY 4.0)"),
                   review_flag="Approximate, exposure and accumulation period unresolved")
        accept(row, "measurement", value, d["interpretation"])
        yield row


def check_originals(directory, *, core=False):
    """Optional replay from external publications. Never copy a full directory into the repository."""
    original = index("originals")
    paths = {}
    for key, r in original.items():
        if core and key not in {"SERN", "GN", "E08", "E17", "E23"}:
            continue
        paths[key] = (SOURCE if r["bundled"] == "yes" else directory) / r["file"]
        if digest(paths[key]) != r["sha256"]:
            if core and key == "GN":
                print("GeoNames page changed. Checking gazetteer records against the dated transcriptions.")
                continue
            raise ValueError(f"Different external edition for {key}")
    text = check_output(["pdftotext", "-layout", str(paths["SERN"]), "-"]).decode().split("\f")
    checks = {
        21: ("Chumilden, a unos 40 km al nor-noroeste",),
        26: ("a 23 km al oeste del volcán, cerca de la isla Talcán",),
        34: ("sobre el buque Aquiles y en la isla Talcán",
             "En sectores del buque la película de ceniza alcanzó entre 0,5 y 1,0 mm de espesor"),
        38: ("el buque Aquiles se desplazó desde Queilen hasta la bahía norte de la isla Talcán",),
        66: ("02 DE JUNIO DE 2008", "desde Auchemó hasta Chumildén e isla Talcán"),
        67: ("En Chumildén había precipitado unos 2 mm de espesor de ceniza fina",
             "el viento arrachado del norte la removía sobre todo el sector poblado"),
        70: ("noche del 02 y la madrugada del 03.06.08", "gran parte de la ceniza caída"),
    }
    for page, snippets in checks.items():
        line = " ".join(text[page-1].split())
        if any(s not in line for s in snippets):
            raise ValueError(f"Change in technical report p. {page}")
    for r in table("places"):
        key = r["source"]
        if key not in paths:
            continue
        if key in SCHOOL:
            file, expected = SCHOOL[key]
            path = directory / file
            if digest(path) != expected:
                raise ValueError(f"School file changed {file}")
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fp:
                records = csv.DictReader(fp, delimiter=";")
                match, = [line for line in records if line.get("RBD", line.get("rbd")) == r["feature"]]
                school = {k.upper(): v for k, v in match.items()}
            if (school["NOM_RBD"] != r["place"] or school["COD_COM_RBD"] != r["code"]
                    or school["RURAL_RBD"] != "1"):
                raise ValueError(f"School identity changed {key}")
            for column, name in (("longitude", "LONGITUD"), ("latitude", "LATITUD")):
                value = school.get(name, "").replace(",", ".")
                if bool(value) != bool(r[column]) or (value and float(value) != float(r[column])):
                    raise ValueError(f"School position changed {key}")
        if key in ("GN", "GT", "GC", "GF"):
            script, = re.findall(r'<script[^>]*id="ng-state"[^>]*>(.*?)</script>', paths[key].read_text(), re.S)
            markers, = [v["b"]["markers"] for v in json.loads(script).values()
                        if isinstance(v, dict) and "markers" in v.get("b", {})]
            feature, = [s for s in markers if str(s["id"]) == r["feature"]]
            fields = ["place", "code", "longitude", "latitude"]
            if [feature[k] for k in ["name", "c", "lng", "lat"]] != [r[k] for k in fields]:
                raise ValueError(f"Different gazetteer entry {r['id']}")
            if r["id"] == "village" and "Chumelden" not in feature["altname"].split(","):
                raise ValueError("Check the geographic synonym")


def build():
    check_evidence()
    records = read_csv(AUDIT / "localities.csv")
    extra = list(dispatches())
    if [r["id"] for r in extra if r["kind"]] != [KEY]:
        raise ValueError("A single new field estimate was expected")
    files = publication_files(f"{SLUG}/west", VENT, DEFINITION, [*records, *extra], REPORTED, FITTING,
                              source_dir=SOURCE)
    # Retain a byte-for-byte extension. Avoid storing a second copy of the baseline inventory and ledger.
    for p, q in ((base.REPORTED, REPORTED), (base.FITTING, FITTING), (AUDIT / "localities.csv", OUT / "localities.csv")):
        if not files[q].startswith(p.read_bytes()):
            raise ValueError(f"Earlier evidence changed while extending {p.name}")
    if files.pop(OUT / "archive-sites.json") != (AUDIT / "archive-sites.json").read_bytes():
        raise ValueError("A regional report has become a site-level probe")
    del files[OUT / "localities.csv"]
    files[OUT / "additions.csv"] = csv_bytes(list(extra[0]), extra)
    controls = list(fixed_points(records))
    files[OUT / "positions.csv"] = csv_bytes(list(controls[0]), controls)
    receipt = json.loads(files[OUT / "provenance.json"])
    receipt.update(previous_edition_sha256={p.relative_to(ROOT / "data").as_posix(): v for p, v in PREVIOUS.items()},
                   previous_rows_reviewed=len(records), additional_rows_reviewed=len(extra),
                   additions_sha256=sha256(files[OUT / "additions.csv"]).hexdigest())
    if receipt["rows_fitted"] != 329 or receipt["distinct_fitted_coordinates"] != 329:
        raise ValueError("Coastal edition length or station uniqueness changed")
    files[OUT / "provenance.json"] = json_bytes(receipt)
    return files


def run(verify=True):
    files = build()
    for p, data in files.items():
        if verify:
            if p.read_bytes() != data:
                raise ValueError(f"Coastal edition has changed at {p}")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--originals", type=Path, help="Directory with every original as inspected")
    check.add_argument("--core-originals", type=Path, help="Check just SERN, GeoNames GN and school directories")
    options = parser.parse_args()
    if options.originals:
        check_originals(options.originals)
    if options.core_originals:
        check_originals(options.core_originals, core=True)
    for p, data in run(options.verify).items():
        print(sha256(data).hexdigest(), p.relative_to(ROOT))


if __name__ == "__main__":
    main()
