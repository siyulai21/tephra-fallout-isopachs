"""Assemble two St Vincent April 2021 early-unit surveys without fitting."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.european_airfall import accept, hold, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.st_vincent_crater import LL
from benchmarks.st_vincent_context import ARGYLE
from benchmarks.st_vincent_evidence import GEOD, ORIGIN, PAIRS, audit, positions
from benchmarks.st_vincent_panels import read, survey
from benchmarks.st_vincent_sources import AUDIT, ROOT, SLUG, SRC, json_bytes
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.observations import read_observations

SOURCE = "Constantinescu et al., Table S1, doi:10.6084/m9.figshare.23507363.v1"
COLE = "Cole et al., doi:10.1144/SP539-2022-292"
HORWELL = "Horwell et al., Table 1, doi:10.1144/SP539-2023-46"
N = {"U1": 59, "U2": 71}
TARGET = {
    "U1": "Basal lapilli-rich fallout, unit U1",
    "U2": "Overlying ash-rich fallout, unit U2",
}
DATES = {"U1": "9–10 April 2021", "U2": "10 April 2021"}
NAMES = {2: "Coulls Hill", 3: "Richmond Vale Academy", 5: "Chateaubelair",
         10: "Windward Trail head", 11: "Old Sandy Bay", 15: "Sandy Bay School",
         20: "Barrouallie", 32: "Troumaca", 37: "Dark View Falls area",
         40: "Georgetown area", 62: "River Bed area", 67: "Dry Wallibou area"}
INPUTS = ROOT / "data/replay"


def case(unit):
    return f"{SLUG}-{unit.lower()}"


def path(unit):
    return INPUTS / f"{case(unit)}-table-s1-observations.csv"


def registry(unit):
    title = "La Soufrière, St Vincent, " + unit
    audit_root = f"audits/{SLUG}/{unit.lower()}"
    return dict(name=title, slug=case(unit),
                presentation=dict(title=title, age=DATES[unit], target=TARGET[unit],
                                  age_source="https://doi.org/10.1144/SP539-2022-292"),
                file=f"replay/{path(unit).name}", audit=f"{audit_root}/provenance.json",
                audit_case="principal", archive_evidence=f"{audit_root}/archive-sites.json")


def evidence_id(unit, i):
    return f"SVG-{unit}-{i:02d}"


def site(i):
    name = NAMES.get(i, "St Vincent" if i < 78 else "Barbados")
    return f"{name} · S1 {i}"


def flag(i, unit):
    notes = []
    if i == 3:
        notes.append("Horwell SV_06–12 tabletop, 26 April. Possible rain. Count U2 once.")
    elif i in (4, 76):
        notes.append("Western shore uncertain. Both annual land-cover masks put the point just offshore.")
    elif i in (7, 27) and unit == "U2":
        notes.append("Possible interchange in Cole Fig. 10b.")
    elif i in (11, 16):
        notes.append("Possible interchange in Cole Fig. 10. Frey preserves a 10 cm total at S1-11.")
    elif i in (20, 32):
        notes.append("Horwell wall-top samples at this locality may have experienced rain.")
    elif i in (23, 24):
        notes.append("Touching marks on Cole Fig. 10. Keep reported ordering.")
    elif i == 29 and unit == "U1":
        notes.append("Nearby 5 mm in Cole Fig. 10a is a weak assignment.")
    elif i == 37:
        notes.append("Dark View thicknesses and section numbers differ across sources.")
    elif i == 48 and unit == "U2":
        notes.append("Nearby 35 mm in Cole Fig. 10b is a weak assignment.")
    elif i in (53, 54, 61, 63):
        notes.append("Close pair with different unit vectors. Retain separate positions.")
    elif i == 65 and unit == "U1":
        notes.append("Exceeds the approximately 20 cm narrative maximum. Table and loading agree on 23 cm.")
    elif i in (69, 70):
        notes.append("The adjacent unit is unresolved. Compare the clustered sites near Jacob's Well.")
    elif i == 75 and unit == "U1":
        notes.append("Colour near 50 cm in Fig. S2 conflicts with S1 and the reported maximum.")
    if i in range(71, 78) and unit == "U2":
        notes.append("Two archived CSVs imply one tenth the S1 loading. PEST inputs support S1.")
    if i in (36, 37, 40, 41):
        notes.append("Retain ahead of a possible grain-sample repeat.")
    return " ".join(notes)


def links():
    out = {}
    for m in audit("panel-matches.csv"):
        for i in m["possible_S1"].split("+"):
            if i:
                out.setdefault(int(i), []).append(m["mark"])
    return {i: " ".join(v) for i, v in out.items()}


def entry(unit, i, source, xy, matches, shore):
    raw, load = source[unit + "_cm"], source[unit + "_kg_m2"]
    if i >= 78:
        label = "Barbados loading only" if unit == "U2" else "Barbados zero"
    elif i in PAIRS:
        label = "possible repeat"
    elif i == 73:
        label = "disputed position"
    elif raw == "0":
        label = "printed zero"
    else:
        label = "reported depth"
    ref = f"{SOURCE}, {unit}, sample {source['sample']}"
    row = record(evidence_id(unit, i), site(i), *(f"{v:.8f}" for v in xy),
                 raw, label, ref, "grain-size sample" if 42 <= i <= 52 else "")
    row.update(sample=source["sample"], E_m=source["E_m"], N_m=source["N_m"],
               loading_kg_m2=load, matches=matches, WC20_signed_m=shore.get("WC20_m", ""),
               field_note=flag(i, unit))
    if i in PAIRS:
        primary = PAIRS[i]
        hold(row, f"Possible repeat of S1-{primary}. Reported {raw} cm.",
             "Separate grain-size sample within 46 m, same U2, no distinct Fig. 2 mark. Link once.",
             evidence_id(unit, primary))
    elif i == 73:
        hold(row, f"Reported {raw} cm at contested position.",
             "No station near this point in Fig. 1 or Cole Fig. 2. Two competing assignments farther north.")
    elif i in (78, 79):
        nearby = ("BB_01 from 10 April is 483 m away." if i == 78 else
                  "BB_02 from 12 April is 495 m away. S1 position falls on water.")
        if unit == "U2":
            hold(row, f"Reported {load} kg/m², no depth. S1 does not specify collection dates.",
                 f"{nearby} No verified matching trap, complete U2 inventory or local deposit density.")
        else:
            hold(row, "Printed zero, no quantified U1 search or depth.",
                 f"{nearby} No surveyed U1 detection threshold. S1 only documents a U2 loading.")
        row["reference"] += f". Compare {HORWELL}."
    elif raw == "0":
        caution = {
            20: " The 1 cm wall total has uncertain rain loss.",
            32: " The 3.5 cm wall total has conflicting descriptions and possible rain loss.",
            69: " This proximal zero is flanked by thick U2 stations.",
            70: " Frey sampled U1 at Jacob's Well nearby.",
        }.get(i, "")
        hold(row, "Printed zero. Identification, preservation and local detection limit unresolved.",
             "No interpretable positive threshold for this unit." + caution)
    elif unit == "U1" and i == 28:
        if raw != "4" or load != "60":
            raise ValueError("Check the S1-28 edition")
        row["reference"] += f", printed 4 cm. Conditional 4 mm from {COLE}, Fig. 10a."
        row["source_class"] = "map correction"
        accept(row, "measurement", "0.4",
               "Conditional on the isolated matching station. Fig. 10a reads 4 mm. "
               "The tabulated 40 mm exceeds the 20 mm total in Fig. 10e.")
    else:
        accept(row, "measurement", raw, "One S1 field thickness. Loading duplicates depth at assumed density.")
    return row


def probe(unit, key, title, ref, literal, interpretation, xy, matches, raw="", profile=""):
    row = record(f"SVG-{unit}-{key}", title, *(f"{v:.6f}" for v in xy),
                 raw, "additional evidence", ref, profile)
    row.update(sample="", E_m="", N_m="", loading_kg_m2="", matches=matches,
               WC20_signed_m="", field_note="")
    hold(row, literal, interpretation)
    return row


def extra(unit):
    """Supplemental sites have no defensible quantitative early-unit observation."""
    mapped = {m["mark"]: m for m in audit("panel-matches.csv")}
    samples = {r["sample"]: r for r in read("horwell-table1.csv")}

    def coord(code):
        return float(samples[code]["W_deg_signed"]), float(samples[code]["N_deg"])

    def approximate(code):
        m = mapped[code]
        return LL.transform(*(round(float(m[k]) / 10) * 10 for k in ("map_E_m", "map_N_m")))

    yield probe(unit, "XA", "Western inland mark", COLE + ", Fig. 10a–e",
                "Printed zero for U1 and U2. Possible combined total 5 mm.",
                "Approximate map position. No unit detection limit or verified total attribution.",
                approximate("C10a-XA"), "C10a-XA C10b-XA C10c-XA C10d-XA C10e-XA", "0")
    yield probe(unit, "XB", "Ratho Mill, near Calliaqua", HORWELL + ", SV_13–15. " + COLE + ", Fig. 10.",
                "Timed dry samples on 10 April. Dawn ash at Calliaqua. No unit depth.",
                "The Fig. 10 southern mark is nearby. Site identity, duration and unit assignment unresolved.",
                coord("SV_13"), "C10a-XB C10b-XB C10c-XB C10d-XB C10e-XB", profile="SV_13–15")
    yield probe(unit, "XC", "Unnumbered western cluster", COLE + ", Figs 2 and 10",
                "Competing U1 and U2 label assignments at adjacent points.",
                "Tentative tie to C2-XW outside the control hull. Do not repeat the 10 and 40 mm labels.",
                approximate("C2-XW"), "C2-XW C10a-XC C10b-XC C10c-XC C10d-XC C10e-XC")
    yield probe(unit, "SV01", "Rabacca river mouth", HORWELL + ", SV_01",
                "Whole deposit at collection on 10 April, no depth.",
                "No stratigraphic split or measured depth. Possible overlap with S1-9.",
                coord("SV_01"), "", profile="grassy roadside field")
    if unit == "U1":
        yield probe(unit, "TVSA", "Argyle International Airport",
                    "EC JRC EMSR509, doi:10.2905/jrc.vhh0ydg. TVSA weather reports.",
                    "Ashfall reported in the activation account. Airborne ash on 9 April.",
                    "Approximate airfield centroid only. No bed depth, precise location or verified unit split.",
                    ARGYLE, "", profile="airport locality")


def candidates(unit):
    table = survey()
    marks = links()
    shores = {r["sample"]: r for r in audit("coast-sites.csv")}
    rows = [entry(unit, i, s, xy, marks.get(i, ""), shores.get(s["sample"], {}))
            for i, (s, xy) in enumerate(zip(table, positions(table), strict=True), 1)]
    rows.extend(extra(unit))
    for r in rows:
        az, _, metres = GEOD.inv(*ORIGIN, float(r["longitude"]), float(r["latitude"]))
        r.update(unit=unit, distance_km=f"{metres / 1000:.4f}", bearing_deg=f"{az % 360:.2f}")
    if Counter(r["kind"] for r in rows if r["kind"]) != {"measurement": N[unit]}:
        raise ValueError("Accepted station set changed")
    return rows


def archive_bytes(payload):
    """Keep the descriptive ledger reading, use categorical archive vocabulary for release."""
    inventory = json.loads(payload)
    for row in inventory["sites"]:
        suffix = row["id"].rsplit("-", 1)[-1]
        if row["confidence"] in {"printed zero", "Barbados zero"} or suffix == "XA":
            category = "unresolved_horizon"
        elif row["confidence"] == "Barbados loading only":
            category = "unclear_thickness"
        elif suffix in {"73", "XB", "XC", "SV01", "TVSA"}:
            category = "attribution_uncertain"
        else:
            raise ValueError(f"Review archive category for {row['id']}")
        row["inspection"] = row["reading"] + " " + row["inspection"]
        row["reading"] = category
    return json_bytes(inventory)


def build(unit):
    target = TARGET[unit] + (", 9–10 April" if unit == "U1" else ", 10 April")
    target += (" 2021, La Soufrière, St Vincent. Preserved bulk thickness assigned to this unit "
               "as a proxy for local primary fallout. Excludes other units, pyroclastic density "
               "currents and remobilised material.")
    files = publication_files(f"{SLUG}/{unit.lower()}", ORIGIN, target, candidates(unit),
                              path(unit), path(unit), source_dir=SRC)
    archive = AUDIT / unit.lower() / "archive-sites.json"
    files[archive] = archive_bytes(files[archive])
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Rebuild the two case packets")
    p.add_argument("--registry", type=Path, help="Export registry proposals into an existing directory")
    args = p.parse_args()
    for unit in N:
        files = build(unit)
        for dest, payload in files.items():
            if args.write:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
            if dest.read_bytes() != payload:
                raise ValueError(f"Check {dest}")
        data, _ = read_observations(path(unit))
        load_inventory(path(unit), supplied=AUDIT / unit.lower() / "archive-sites.json")
        if len(data.xy) != N[unit]:
            raise ValueError(f"Unexpected number of effective rows in {unit}")
        if args.registry:
            (args.registry / f"{case(unit)}-registry.json").write_bytes(json_bytes(registry(unit)))
        print(f"{case(unit)} {N[unit]} SHA-256 {sha256(files[path(unit)]).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
