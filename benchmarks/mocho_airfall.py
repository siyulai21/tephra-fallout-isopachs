"""Replay the four Mocho-Choshuenco fallout surveys, including the thesis crosswalk."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import re

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import sheet

BASE = SOURCE / "mocho-choshuenco"
WORKBOOK = BASE / "Supplementary_material_Rawson.xlsx"
DIGEST = "34e1474a75447b192865977c2f04b10f70b849d88d1359f5e8e9cb2afee6f089"
APPENDIX = BASE / "table-a6.csv"
APPENDIX_DIGEST = "04cf275ca3dfdac4893080fd1c8d8aec281efe7a26d4ce7cb6c758359af77d95"
# Rawson et al. (2015), §3.2. Mocho cone centre from GLO-90, see data/audits/vent-locations.md.
VENT = (-72.02792, -39.93029)
CASES = {
    "mocho-neltume": ("MC4", 7, 95, 87, "Neltume main Plinian pumice fall (MC4C)."),
    "mocho-pirehueico": ("MC5", 97, 129, 31, "Pirehueico Plinian fall sequence (MC5)."),
    "mocho-huilo": ("MC9", 131, 175, 43, "Huilo main Plinian pumice fall (MC9A)."),
    "mocho-enco": ("MC15C", 177, 231, 53, "Enco sub-Plinian scoria fall (MC15C)."),
}
# Retain each witness even when the workbook repeats the same field position.
ALIASES = {26: 21, 27: 22, 58: 52, 221: 222, 225: 189}
COMMENTS = {
    8: "Fig. 3C caption names this outcrop but SD1 names 302-02. Bomb size supplies no bed thickness.",
    9: "Column B type values 2.5 cm MP, 0.7 cm ML and 300 cm Th agree with this station.",
    18: "Separate traverse and clasts from row 39 roughly 14 m away. Local variation or revisit is possible.",
    25: "The minimum refers to the bed. The large clasts in D and E are independent measurements.",
    28: "A.6 prints CLD060. Use CLD160 as in SD6 and Fontijn S1 at this position. Chinay is a likely repeat.",
    29: "A.6 latitude conflicts with the survey. §3.2.1.1 and Fontijn confirm the Lanín site and 27 cm.",
    33: "CLD153 is outside the main northern fan. Chemistry does not give thickness.",
    34: "The text calls it 030113-1. Same Villarrica position and 63 cm in SD6 and A.6 for 030114-1.",
    36: "§3.2.1.1 confirms 11 cm including the 7 cm basal colour zone. CLD168 is a separate named exposure.",
    37: "A.6 prints 72.58° W. SD6 and the Fontijn MC4 locality list place this site on the survey traverse.",
    41: "Retain both reported local bounds. No attribution of this range to the nearby clast-only row 62.",
    44: "A.6 differs by about 0.015° latitude. Retain SD6 for this unquantified outcrop.",
    57: "A.6 has a different rounded longitude. Prefer SD6 position on the 116 traverse.",
    63: "SD6 MC9 row 153 independently repeats this position. Prefer it to the discrepant MC4 KMZ longitude.",
    88: "Table 3 assigns 300 cm to B but matches the grain measurements at nearby row 9. Do not duplicate that reading at a rounded position.",
    92: "§3.2.1.1 confirms 8 m. Keep separate from 130118-01, 28 m away with its own size and thickness readings.",
    101: "A.6 repeats the preceding position. Use the station-specific SD6 coordinate along the Argentine traverse.",
    105: "§3.2.1.2 independently identifies 3 m here and gives a separate 25 cm bomb size.",
    140: "A.6 confirms the local 5–10 m range. Proximal site west of the reserve maximum described in the text.",
    141: "A.6 confirms 9 m, with 25 cm pumice. Independent of 110114-1 some 46 m away. Test both by omission.",
    143: "Column C, Table 3 gives the same 166 cm of MC9A beneath a separate 10 cm scoria.",
    144: "§3.2.1.3 confirms 330 cm in the reserve. SD6 and A.6 resolve the incomplete printed latitude.",
    166: "§3.2.1.3 confirms the 20 cm distal fall near Lago Huechulafquen.",
    170: "Inequalities apply to clast diameters in D/E. F is an unqualified local thickness.",
    172: "Logged separately from row 173 about 20 m away. Distinct contacts or lateral variability are possible.",
    174: "Only a local ceiling is established. Keep it upper-censored.",
    184: "Table 3, type section K. Keep 12 cm MC15C separate from the earlier falls and 110 cm current.",
    185: "No coordinates, exposure dimensions or field thickness accompany this chemistry sample.",
    215: "§3.2.1.5 confirms 2.1 m fall. Exclude the 13 cm bomb diameter and the separate flow maximum.",
    228: "A.6 agrees with the SD6 position and limit. SD1 photo O is of MC18 at a different latitude. Test omission.",
}


def key(i):
    return f"SD6-{i:03d}"


def decimal_degrees(raw):
    """Preserve the source precision in the ledger. South and west are negative."""
    parts = [Decimal(v) for v in raw.split()]
    if not 1 <= len(parts) <= 3 or any(not 0 <= x < 60 for x in parts[1:]):
        raise ValueError(f"Invalid station coordinate {raw}")
    return format(-sum(x / 60**i for i, x in enumerate(parts)), ".9f")


def field_reading(row, raw, reason):
    if re.fullmatch(r"\d+(?:\.\d+)?", raw):
        accept(row, "measurement", raw, reason)
    elif re.fullmatch(r"[<>]\d+", raw):
        accept(row, "lower_limit" if raw[0] == ">" else "upper_limit", raw[1:], reason)
    elif re.fullmatch(r"\d+-\d+(?:\.\d+)?", raw):
        low, high = raw.split("-")
        accept(row, "interval", low, reason, high)
    else:
        raise ValueError(f"Unreviewed thickness token at {row['id']}: {raw}")


def survey(unit, start, end, count):
    cells = dict(sheet(WORKBOOK, 6, expected_sha256=DIGEST))
    assert cells[6]["F"] == "Th (cm)" and cells[start]["A"].split()[0] == unit
    if sha256(APPENDIX.read_bytes()).hexdigest() != APPENDIX_DIGEST:
        raise ValueError("Check the original thesis transcription")
    appendix = {int(r["SD6"]): r for r in read_csv(APPENDIX) if r["unit"] == unit}
    rows = []
    for i in range(start + 1, end + 1):
        if i not in cells:
            continue
        c = cells[i]
        app = appendix.pop(i, {})
        raw = c.get("F", "")
        if app and app["Th_cm"] != raw:
            raise ValueError(f"SD6 / Table A.6 thickness disagreement at {i}")
        site = c["A"]
        lon, lat = c.get("C", ""), c.get("B", "")
        location = "SD6 decimal degrees"
        if i in (109, 138):
            # The SD6 positions of two distinct printed sections C and E differ by only 3 m.
            lon, lat = decimal_degrees("71 52"), decimal_degrees("39 57")
            location = "SD1 column E and Table 3, whole minutes"
        if i in (110, 121, 147):
            # Match outcrop identifiers across units, never the thicknesses.
            matches = {(p["C"], p["B"]) for j, p in cells.items()
                       if p.get("A") == site and j != i and p.get("B") and p["C"] != p["B"]}
            (lon, lat), = matches
            location = {110: "SD6 rows 145 and 229", 121: "SD6 rows 169 and 186", 147: "SD6 row 127"}[i]
            if i != 147:
                a, b = ((145, 229) if i == 110 else (169, 186))
                assert all(cells[a][k] == cells[b][k] for k in "ABC")
        if i == 107:
            lon, lat = app["lon"], app["lat"]
            location = "Table A.6 only, unresolved"
        reference = f"Rawson et al. (2015), SD6 row {i}, {unit}"
        if i == 109:
            reference += " and Table 3, E"
        if app:
            reference += f" / Rawson (2015), Table A.6 p. {app['page']}"
        r = record(key(i), site, lon, lat, raw, f"{unit} outcrop", reference, location)
        r.update(original_longitude=c.get("C", ""), original_latitude=c.get("B", ""),
                 MP_cm=c.get("D", ""), ML_cm=c.get("E", ""), chemistry=c.get("G", ""),
                 thesis_outcrop=app.get("outcrop", ""), thesis_lon=app.get("lon", ""),
                 thesis_lat=app.get("lat", ""), thesis_Th_cm=app.get("Th_cm", ""))
        note = COMMENTS.get(i, "")
        if i in ALIASES:
            other = ALIASES[i]
            assert all(c[k] == cells[other][k] for k in "BC")
            assert not raw or raw == cells[other].get("F")
            hold(r, "", f"Identical position to {key(other)}. Count the location once.",
                 key(other) if cells[other].get("F") else "")
        elif i == 107:
            hold(r, "unclear_thickness", "SD6 repeats latitude as longitude. A.6 places 14 m far east of the "
                 "reported 3 m maximum. No corroborating local log or reliable longitude. Test separately.")
        elif i == 109:
            # A, C, D, F are primary. B and E may be surge ash or intervening fall.
            minimum = 60 + 62 + 80 + 18
            accept(r, "interval", minimum, "Table 3 at E resolves 60 + 62 + 80 + 18 cm of pumice. "
                   "Allow 10 + 9 cm of possible ash fall. Test the conflicting SD6 total separately.", minimum + 10 + 9)
        elif not raw:
            proxy = "Clast dimensions in D/E" if r["MP_cm"] or r["ML_cm"] else "Outcrop identification"
            hold(r, "occurrence_only", f"{proxy} cannot bound the bed. Column F is blank. {note}".strip())
        else:
            note = note or "Local fallout thickness in column F, separate from clast-size measurements."
            if i in (110, 121, 138):
                note += " Original position conflicted with the outcrop register. Use " + location + "."
            field_reading(r, raw, note)
        rows.append(r)
    if appendix or len(rows) != count:
        raise ValueError(f"Unreconciled source records for {unit}")
    return rows


def build(slug):
    unit, start, end, n, target = CASES[slug]
    rows = survey(unit, start, end, n)
    for a in read_csv(BASE / "sections.csv"):
        if a["unit"] != unit:
            continue
        raw = a["thickness_cm"]
        r = record(a["id"], a["site"], decimal_degrees(a["west"]), decimal_degrees(a["south"]),
                   raw, unit + " field record", f"{a['source']}, {a['section']}")
        r.update(original_longitude=a["west"] + " W", original_latitude=a["south"] + " S")
        if a["id"] == "MC5-F":
            # Rawson SD6 joins the paired column F identifiers for MC4. Use only its GPS.
            pair = dict(sheet(WORKBOOK, 6, expected_sha256=DIGEST))[24]
            assert pair["A"] == "130111I09/140114-3"
            r.update(longitude=decimal_degrees(pair["C"].lstrip("-")),
                     latitude=decimal_degrees(pair["B"].lstrip("-")),
                     profile="SD6 row 24 paired F locality", source_value_cm="20",
                     reference="Rawson et al. (2015), Fig. 2 F, §3.2.1.2 and SD6 row 24 GPS. "
                               "Approx. 20 cm from 140114-03E in Rawson (2015), Fig. 2.2 F. Thornhill (2026), Table 2.1, HT 07-04.1.")
            accept(r, "measurement", "20", "One 20 cm tick for the MC5 pumice above separate scoria. "
                   "Prefer the pink link to E and the Pirehueico sample at F to the conflicting Huilo reference in §3.2.2.")
        elif a["decision"] in {"measurement", "interval"}:
            field_reading(r, raw, a["reason"])
            assert r["kind"] == a["decision"]
        elif a["decision"] == "lower_limit":
            accept(r, "lower_limit", raw, a["reason"])
        else:
            hold(r, a["decision"], a["reason"])
        rows.append(r)
    for r in rows:
        if r["longitude"] and not (-73 < float(r["longitude"]) < -71 and -41 < float(r["latitude"]) < -39):
            raise ValueError(f"Position outside field area at {r['id']}")
    sites = [(float(r["longitude"]), float(r["latitude"])) for r in rows if r["kind"]]
    if len(set(sites)) != len(sites):
        raise ValueError("Repeated fitted location")
    stem = f"{slug}-field-sections"
    data = ROOT / "data/inputs"
    return publication_files(slug, VENT, "Mocho-Choshuenco, " + target, rows,
                             data / f"{stem}-reported.csv", data / f"{stem}-fitting.csv", source_dir=BASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for slug in args.cases or CASES:
        if slug not in CASES:
            parser.error(f"Unknown case {slug}")
        for path, content in build(slug).items():
            if args.verify:
                if path.read_bytes() != content:
                    raise ValueError(f"Source replay disagrees with {path}")
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(content)
        rows = read_csv(ROOT / "data/audits" / slug / "localities.csv")
        print(slug, len(rows), dict(Counter(r["kind"] or "held" for r in rows)))


if __name__ == "__main__":
    main()
