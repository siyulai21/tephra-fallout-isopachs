"""Replay the Hōei Unit A audit from the publisher's KML and check the units."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from pyproj import Transformer

from benchmarks.source_documents import check_document
from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, record
from benchmarks.japanese_caldera_airfall import GEOD, publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

SLUG = "fuji-1707"
FOLDER = SOURCE / SLUG
KMZ = "1-s2.0-S0377027311001879-mmc2.kmz"
SUPPLEMENTS = "Magill-2015-ESM.zip"
UNITS = "ABCDEFGHIKLMNOPQ"  # No J point file in the publisher's KMZ.
VENT = (138.75, 35 + 20 / 60)  # GVP 283030, subfeature Hoei Craters.
TARGET = "Primary opening Plinian fall of the Mount Fuji Hōei eruption on 16 December 1707, Unit A only."
MAGILL = "Magill et al. (2015)"
MIYAJI = "Miyaji et al. (2011), Supplement 2"


def check_sources():
    sources = json.loads((FOLDER / "upstream.json").read_text())["sources"]
    for name, info in sources.items():
        if name == "s00445-015-0967-2.pdf":
            check_document(FOLDER / name, info["sha256"])
            continue
        if info["preserved"] and sha256((FOLDER / name).read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Source differs from the audit receipt: {name}")
    members = sources[SUPPLEMENTS]["members"]
    with ZipFile(FOLDER / SUPPLEMENTS) as archive:
        if {k: sha256(archive.read(k)).hexdigest() for k in archive.namelist()} != {
            k: info["sha256"] for k, info in members.items()
        }:
            raise ValueError("Magill supplementary file changed")


def survey():
    """Keep all 16 point files. Retain the exact KML label even when the numeric field is empty."""
    layers = []
    with ZipFile(FOLDER / KMZ) as archive:
        for unit in UNITS:
            name = f"suppl2_{unit}_pntdata.kml"
            doc = ElementTree.fromstring(archive.read(name))
            if doc.findtext("{*}Document/{*}name") != f"101204{unit}.kml":
                raise ValueError(f"Unexpected unit in {name}")
            sites = {}
            for point in doc.findall(".//{*}Placemark"):
                label = point.findtext("{*}name")
                site, value, key = point.findtext("{*}description").splitlines()
                lon, lat = point.findtext("{*}Point/{*}coordinates").split(",")
                number = int(key.removeprefix("loc-id="))
                if (number in sites or not site.startswith("locality：") or value.strip() != label
                        or not label.endswith("kg/m^2")):
                    raise ValueError(f"Ambiguous label or repeated locality in {name}: {key}")
                sites[number] = (site.removeprefix("locality："), lon, lat, label)
            if len(sites) != 96:
                raise ValueError(f"Unexpected station count in {name}")
            layers.append(sites)
        expected = {f"suppl2_{u}_pntdata.kml" for u in UNITS}
        if expected != {p for p in archive.namelist() if not p.endswith("_contour.kml")}:
            raise ValueError("Review new KML members")
    result = []
    for number, (site, lon, lat, _) in layers[0].items():
        r = dict(loc_id=number, site=site, longitude=lon, latitude=lat)
        for unit, layer in zip(UNITS, layers, strict=True):
            if layer[number][:3] != (site, lon, lat):
                raise ValueError(f"Conflicting station identity at {number} in {unit}")
            r[unit] = layer[number][3]
        result.append(r)
    return result


def unit_check(positive):
    """Forward-plot the station table against Magill ESM 1. Never invert a simulated value."""
    with ZipFile(FOLDER / SUPPLEMENTS) as archive:
        text = archive.read("445_2015_967_MOESM1_ESM.ps").decode("latin-1")
    phase = text.split("phaseA_")[1]
    panel = phase.split("-R293000/491000/3861000/4018000")[1].split("%%GMT: ")[0]
    axis = phase.split("-R0/650/0/650")[1].split("Measured accumulation")[1].split("%%GMT: ")[0]
    positions = re.findall(r"^5 (\d+) (\d+) SC$", panel, re.M)
    measured = re.findall(r"^6 (\d+) \d+ SC$", axis, re.M)
    utm = Transformer.from_crs(4326, 32654, always_xy=True)
    height = 300 * 1.9929625982  # plotter points at 300/in, per psxy's -JX
    checks = []
    for index, (r, (x, y), reading) in enumerate(zip(positive, positions, measured, strict=True), 1):
        east, north = utm.transform(float(r["longitude"]), float(r["latitude"]))
        if (round((east - 293000) * 750 / 198000), round((north - 3861000) * height / 157000)) != (int(x), int(y)):
            raise ValueError(f"ESM 1 station order or footprint changed at {r['id']}")
        cm = float(r["source_value_cm"])
        predicted = round(cm * 10 * height / 650)
        observed = int(reading)
        if r["id"] == "HO-A-028":
            if (predicted, observed) != (37, 32):
                raise ValueError("Revisit SPEED rounding")
            result = "SPEED, primary reading at whole-cm precision"
        elif r["id"] == "HO-A-072":
            if observed != 0:
                raise ValueError("Revisit Hongo station account")
            result = "Hongo, use explicit 2 mm in the text"
        elif predicted != observed:
            raise ValueError(f"Revisit the Unit A conversion at {r['id']}")
        else:
            result = "matches cm"
        checks.append(dict(id=r["id"], esm1_ordinal=index, map_x=x, map_y=y, measured_axis_x=reading,
                           x_if_raw_cm=predicted, x_if_raw_kg_m2=round(cm * height / 650), result=result))
    return checks


def locality(site):
    key = site["loc_id"]
    label = site["A"]
    raw = label.removesuffix("kg/m^2")
    ref = f"{MIYAJI}, Unit A loc-id={key}"
    r = record(f"HO-A-{key:03d}", site["site"], site["longitude"], site["latitude"], raw,
               "Unit A point record", ref)
    r.update(kml_label=label, loc_id=key)
    if raw == "+":
        hold(r, "occurrence_only", "Positive Unit A occurrence. No thickness, detection floor or enclosing local bed is quantified.")
    elif raw == "0":
        hold(r, "unresolved_horizon", "The source prints zero. No site-specific detection threshold or evidence of complete retention supports a ceiling.")
    elif raw == "":
        hold(r, "unresolved_horizon", "Unit A is unreported. Other layers cannot establish inspection, presence or a bound for A.")
    elif key == 72 and raw == "0.02":
        r["reference"] += f" / {MAGILL}, pp. 4, 6 and 8"
        accept(r, "measurement", "0.2", "Tokyo-Hongo. The site account gives approximately 2 mm of A in roughly 20 mm total. Retain the conflicting KML literal separately.")
    elif key == 28 and raw == "4":
        accept(r, "measurement", raw, "SPEED. Keep the primary integer. The later plotted loading is consistent with rounding to 4 cm.")
    elif float(raw) > 0:
        accept(r, "measurement", raw, "Unit A field thickness in cm. Despite the KML suffix, the numeral reproduces the measured loading after conversion from cm.")
    else:
        raise ValueError(f"Unreviewed evidence at {key}")
    return r


def sector_support(rows):
    """Separate the farthest known arrival from the stations reaching each plotted level."""
    records = []
    for index, sector in enumerate(("N", "NE", "E", "SE", "S", "SW", "W", "NW")):
        arrivals = [r for r in rows if (r["kind"] or r["reading"] == "occurrence_only")
                    and int((float(r["bearing_deg"]) + 22.5) % 360 // 45) == index]
        for level in ("arrival", "measured", "1", "2", "4", "8", "16", "32"):
            candidates = [r for r in arrivals if level == "arrival" or
                          (r["kind"] and (level == "measured" or float(r["value_cm"]) >= int(level)))]
            far = max(candidates, key=lambda r: float(r["distance_km"]), default={})
            records.append(dict(sector=sector, level_cm=level, count=len(candidates),
                                farthest_id=far.get("id", ""), distance_km=far.get("distance_km", ""),
                                observed_cm=far.get("value_cm", "")))
    return records


def build():
    check_sources()
    layers = survey()
    rows = [locality(site) for site in layers]
    fitted = [r for r in rows if r["kind"]]
    if len(fitted) != 69 or len({(r["longitude"], r["latitude"]) for r in fitted}) != 69:
        raise ValueError("Review locality count against Magill et al. Table 1")
    if Counter(r["source_value_cm"] for r in rows if not r["kind"]) != {"0": 12, "+": 7, "": 8}:
        raise ValueError("Reopen the Unit A omissions")
    for row in rows:
        point = float(row["longitude"]), float(row["latitude"])
        azimuth, _, distance = GEOD.inv(*VENT, *point)
        separation, other = min(
            (GEOD.inv(*point, float(r["longitude"]), float(r["latitude"]))[2], r["id"])
            for r in fitted if r["id"] != row["id"]
        )
        row.update(distance_km=f"{distance/1000:.3f}", bearing_deg=f"{azimuth%360:.2f}",
                   nearest_other_fitted=other, separation_m=f"{separation:.1f}")
    base = ROOT / "data/replay" / f"{SLUG}-unit-a"
    files = publication_files(SLUG, VENT, TARGET, rows, Path(f"{base}-reported.csv"), Path(f"{base}-fitting.csv"))
    audit = ROOT / "data/audits" / SLUG
    for name, table in [("unit-check.csv", unit_check(fitted)), ("layer-table.csv", layers),
                        ("sector-support.csv", sector_support(rows))]:
        files[audit / name] = csv_bytes(list(table[0]), table)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Fuji audit differs: {path}")
        else:
            path.write_bytes(content)
