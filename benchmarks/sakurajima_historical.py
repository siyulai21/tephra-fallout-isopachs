"""Rebuild the Bunmei and An-ei observation editions from their row-level sources."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata

from pyproj import Geod

from benchmarks.source_documents import cited_documents
from benchmarks.sakurajima_satsuma import BOOKS, SRC as WORKBOOKS, csv_bytes, sheet
from src.empirical_isopach.core.fitting import fitting_bytes

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/sources/sakurajima-historical"
AUDIT = ROOT / "data/audits/Sakurajima-historical"
VENT = {"Vent Lon": 130 + 39 / 60 + 32 / 3600, "Vent Lat": 31 + 34 / 60 + 38 / 3600}
CASES = {"P3": ("Bunmei", "I", "N"), "P2": ("Anei", "H", "M")}
FIELDS = ["EvidenceID", "Site", "Lon", "Lat", "Thickness", *VENT, "Kind", "Limit_cm", "Lower_cm", "Upper_cm", "Reference"]
NO_AMOUNT = {
    "": "No entry for this layer. Exposure, preservation and a local detection threshold are unknown.",
    "scat": "Scattered pumice in soil. The source supplies neither bed contacts nor a local recovery-to-bulk calibration.",
    "obs": "Layer reported without thickness. No section-specific bound is supplied.",
    "tr": "Microscopic occurrence. The local concentration, recovery and bulk-thickness conversion are unresolved.",
}


def events(raw):
    value = unicodedata.normalize("NFKC", raw).strip().replace("‐", "-").lstrip("~∼")
    if value.rstrip("?") in NO_AMOUNT or value == "?":
        return {}
    if re.fullmatch(r"\d+(?:\.\d+)?-\d+(?:\.\d+)?", value):
        lower, upper = value.split("-")
        return {"Kind": "interval", "Lower_cm": lower, "Upper_cm": upper}
    if value.startswith(("<", ">")):
        return {"Kind": "upper_limit" if value[0] == "<" else "lower_limit", "Limit_cm": value[1:]}
    if not re.fullmatch(r"\d+(?:\.\d+)?", value) or float(value) <= 0:
        raise ValueError(f"Unclassified thickness {raw!r}")
    return {"Kind": "measurement", "Thickness": value}


def source_rows(unit):
    name, field, excavation = CASES[unit]
    rows = []

    def add(sid, site, lon, lat, raw, value, source, location, reason, original=""):
        fit = events(value)
        if not fit and not reason:
            reason = NO_AMOUNT.get(raw, "Questioned attribution, no defensible local primary-fall bound.")
        rows.append(dict(EvidenceID=sid, Site=site, Lon=lon, Lat=lat, raw=raw, location=location,
                         decision=reason, original=original, Reference=source, **VENT, **fit))

    for n, row in sheet(WORKBOOKS / "nishihara-2022-tables.xlsx", 2):
        if n < 7 or "D" not in row:
            continue
        raw = row.get(field, "")
        add(f"S2-{field}{n}", row.get("C") or row["B"], row["E"], row["D"], raw, raw,
            f"Nishihara et al. (2022), Table S2 {field}{n}", f"Table S2 D{n}:E{n}",
            "Measured pumice-fall section. Retain the field team's original qualifier." if events(raw) else "")
    assert len(rows) == 65
    for n, row in sheet(WORKBOOKS / "gsj-737.xlsx", 1):
        if n == 1:
            continue
        raw = row.get(excavation, "")
        reason = "Site-specific thickness or range of the assigned fall horizon in the native excavation catalogue." if events(raw) else ""
        if row["A"] == "1A-07":
            reason = ("GSJ 737 reassigns the excavators' P2 to P3. The working table gives 56–69 cm; the companion text rounds to 60–70 cm."
                      if unit == "P3" else "Originally identified as P2 and reassigned to P3 by GSJ 737. Fits only Bunmei.")
        add("GSJ-" + row["A"], row["B"], row["E"], row["D"], raw, raw,
            f"GSJ Open-File 737, {row['A']}, {excavation}{n}", f"GSJ 737 D{n}:E{n}", reason,
            " | ".join(filter(None, [row.get("AB"), row.get("AD")])))
    assert len(rows) == 197
    with (SOURCES / f"{unit}-literature.csv").open() as stream:
        for row in csv.DictReader(stream):
            raw, reason = row["source_cm"], row["decision"]
            add(row["id"], "Mapped literature station " + row["id"], row["lon"], row["lat"], raw,
                raw if reason == "accepted" else "", f"Nishihara et al. (2022), Figs. S1–S2, {row['id']}",
                "Registered vector diamond; original page coordinates in literature.csv",
                "Label attached to the compiled field station (cm)." if reason == "accepted" else reason)
    with (SOURCES / "field-accounts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["unit"] == unit:
                add(row["id"], row["site"], row["lon"], row["lat"], row["raw"], row["cm"],
                    row["reference"], row["location_source"], row["decision"])
    if unit == "P2":
        review = SOURCES / "anei-review"
        for filename in ("field-records.csv", "other-records.csv"):
            with (review / filename).open() as stream:
                for row in csv.DictReader(stream):
                    add(row["id"], row["site"], row["lon"], row["lat"], row["raw"], row["cm"],
                        row["reference"], row["location_source"], row["decision"], row["source_url"])
    return rows


def read_soil_pits(base):
    """Verify the four tabulated beds and recover their mapped positions."""
    registration = json.loads((base / "registration.json").read_text())
    for name, digest in registration["artifact_sha256"].items():
        if sha256((base / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed soil pit evidence {name}")
    with (base / "table-5.csv").open(encoding="utf-8") as stream:
        ledger = list(csv.DictReader(stream))
    with (base / "soil-pits.csv").open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    selected = [row for row in ledger if row["EvidenceID"]]
    pits = {row["EvidenceID"]: row["Pit"] for row in selected}
    if len(ledger) != 180 or len({row["Pit"] for row in ledger}) != 180:
        raise ValueError("Check Table 5 pit identifiers")
    if len(pits) != len(selected) or len(pits) != len(records) or set(pits) != {r["EvidenceID"] for r in records}:
        raise ValueError("Check the match between soil pits and accepted observations")
    mapped = {}
    m_lon, m_lat = registration["metres_per_degree"]
    for sheet in registration["sheets"]:
        east, north, scale, angle = sheet["parameters"]
        for pit in sheet["sites"]:
            key = pit["id"]
            if key in mapped:
                raise ValueError(f"Duplicate mapped soil pit {key}")
            axes = zip(pit["xy"], registration["registration_px"],
                       registration["native_px"], sheet["center"], strict=True)
            x, y = [(v * new / old - offset) * scale for v, new, old, offset in axes]
            lon = sheet["origin"][0] + (east + x * math.cos(angle) + y * math.sin(angle)) / m_lon
            lat = sheet["origin"][1] + (north + x * math.sin(angle) - y * math.cos(angle)) / m_lat
            mapped[key] = (f"{lon:.6f}", f"{lat:.6f}", str(pit["base_cm"] - pit["top_cm"]))
    if mapped.keys() != pits.keys():
        raise ValueError("Check mapped soil pit identifiers")
    for row in records:
        key = row["EvidenceID"]
        if key != f"KS64-{int(pits[key]):03}" or mapped[key] != (row["Lon"], row["Lat"], row["Thickness"]):
            raise ValueError(f"Reconsider the location and contacts at {key}")
    return records


def build(unit, verify):
    name = CASES[unit][0]
    case_dir = AUDIT / name.lower()
    rows = source_rows(unit)
    selected = [r for r in rows if r.get("Kind")]
    if len({r["EvidenceID"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evidence ID")
    def publish(path, content):
        if verify:
            if path.read_bytes() != content:
                raise ValueError(f"Replay differs at {path}")
        else:
            path.write_bytes(content)
    reported = ROOT / f"data/eruptions/Sakurajima_{name}.csv"
    accepted = reported.with_stem(reported.stem + "_fit")
    publish(reported, csv_bytes(FIELDS, [{k: r.get(k, "") for k in FIELDS} for r in selected]))
    if any(r["Kind"] == "lower_limit" for r in selected):
        publish(accepted, fitting_bytes(reported))
    else:
        accepted = reported
    for i, row in enumerate(selected, start=2):
        row["accepted_csv_row"] = i
    columns = [*FIELDS, "raw", "location", "decision", "original", "accepted_csv_row"]
    localities = rows
    sources = [*sorted(WORKBOOKS / f for f in BOOKS), *sorted(p for p in SOURCES.iterdir() if p.is_file() and p.suffix != ".md")]
    if unit == "P2":
        review = SOURCES / "anei-review"
        sources.extend(sorted(p for p in review.rglob("*") if p.is_file() and p.suffix != ".md"))
        canonical = ROOT / "data/inputs"
        # Keep Tsukui's rounded 0.4 mm in the historical edition and ledger.
        # Appendix 15 gives volume per area. Carry both endpoints into the
        # current survey, rounded outwards to 0.01 cm (anei/akechi.md).
        current = [{k: r.get(k, "") for k in FIELDS} for r in selected]
        akechi, = (r for r in current if r["EvidenceID"] == "T11-15-AK")
        akechi.update(Kind="interval", Thickness="", Lower_cm="0.03", Upper_cm="0.04",
                      Reference="Tsukui (2011), Appendix 15, pp. 90–91, 93. Akechi, 6–7 gō "
                                "per square of side 6 shaku up to dusk. Appendix 16 reports "
                                "fall into the evening. Local accumulation only.")
        previous = ROOT / "data/replay"
        survey = previous / "sakurajima-anei-second-review-reported.csv"
        publish(survey, csv_bytes(FIELDS, current))
        publish(previous / "sakurajima-anei-second-review-fitting.csv", fitting_bytes(survey))

        # Numbered soil pits are separate from the unnumbered Table 3 profiles.
        current.extend(read_soil_pits(ROOT / "data/sources/sakurajima-anei"))
        if len({r["EvidenceID"] for r in current}) != len(current):
            raise ValueError("Duplicate An-ei soil pit")
        survey = previous / "sakurajima-anei-pre-seto-reported.csv"
        publish(survey, csv_bytes(FIELDS, current))
        publish(previous / "sakurajima-anei-pre-seto-fitting.csv", fitting_bytes(survey))

        # Core No. 1 gives a conditional ceiling across the unresolved P1/P2 contact.
        with (case_dir / "seto.csv").open(encoding="utf-8") as stream:
            bed, = csv.DictReader(stream)
        if (bed["EvidenceID"], bed["Kind"], bed["Limit_cm"]) != ("JMA-V43", "upper_limit", str(802 - 515)):
            raise ValueError("Check the Kurokami Seto pumice interval")
        current.append({k: bed[k] for k in FIELDS})
        # Keep the historical review counts and source rows intact. The four
        # intervening pits have their own ledger. Row numbers include the header.
        localities = [*rows, dict(current[-1], raw="5.15–8.02 m", location="JMA-V43, No. 1, pp. 357, 363",
                                 decision="Conditional P2 ceiling within an unresolved P1/P2 package.",
                                 accepted_csv_row=len(current) + 1)]
        with (AUDIT.parent / "sakurajima-anei/karimata.csv").open(encoding="utf-8") as stream:
            for wall in csv.DictReader(stream):
                current.append({k: wall[k] for k in FIELDS})
                localities.append(dict(current[-1], raw=f'{wall["Lower_cm"]}–{wall["Upper_cm"]} cm',
                                       location=wall["Site"], decision="Trace both contacts of bed Ib.",
                                       accepted_csv_row=len(current) + 1))
        survey = canonical / "sakurajima-anei-seto-reported.csv"
        publish(survey, csv_bytes(FIELDS, current))
        publish(canonical / "sakurajima-anei-seto-fitting.csv", fitting_bytes(survey))
    publish(case_dir / "localities.csv", csv_bytes(columns, localities))
    provenance = dict(cases={"principal": dict(definition=f"{name} ({unit}) Plinian airfall, from field sections, archaeological horizons, published stations and site accounts.",
            sha256=sha256(reported.read_bytes()).hexdigest())}, fitting_sha256=sha256(accepted.read_bytes()).hexdigest(),
            rows_reviewed=len(rows), rows_fitted=len(selected), reported_events=dict(Counter(r["Kind"] for r in selected)),
            vent="JMA Minamidake summit reference, 31°34′38″ N 130°39′32″ E. Both events erupted from flank vents.",
            sources=sorted(
                [dict(file=str(p.relative_to(ROOT)), sha256=sha256(p.read_bytes()).hexdigest()) for p in sources]
                + [dict(file=str((SOURCES / name).relative_to(ROOT)), sha256=digest)
                   for name, digest in cited_documents(SOURCES).items() if SOURCES / name not in sources],
                key=lambda item: (
                    item["file"].startswith("data/sources/sakurajima-historical/"),
                    item["file"].startswith("data/sources/sakurajima-historical/anei-review/"),
                    item["file"],
                ),
            ))
    if unit == "P2":
        provenance["preceding_release"] = {
            "revision": "8bcef9e98d0277b867ced47ff5a393808e1f64be",
            "input": "data/replay/sakurajima-anei-p2-observations.csv",
            "sha256": "55a8951a70a7bcf21e2c7f4cf7815682585a7dd559170d3b99d57db394fb7f10",
            "observations": 74,
        }
        with (ROOT / provenance["preceding_release"]["input"]).open() as stream:
            previous = list(csv.DictReader(stream))
        previous_ids = {r["EvidenceID"] for r in previous}
        geod = Geod(ellps="WGS84")
        neighbors = []
        for row in selected:
            if row["EvidenceID"] in previous_ids:
                continue
            def distance(old):
                return geod.inv(float(row["Lon"]), float(row["Lat"]), float(old["Lon"]), float(old["Lat"]))[2]
            nearest = min(previous, key=distance)
            neighbors.append(dict(EvidenceID=row["EvidenceID"], preceding_id=nearest["EvidenceID"],
                                  distance_km=round(distance(nearest) / 1000, 2)))
        publish(case_dir / "nearest-preceding-stations.csv", csv_bytes(["EvidenceID", "preceding_id", "distance_km"], neighbors))
    publish(case_dir / "provenance.json", (json.dumps(provenance, indent=2, ensure_ascii=False)+"\n").encode())
    print(unit, len(rows), len(selected), provenance["reported_events"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for unit in CASES:
        build(unit, args.verify)
