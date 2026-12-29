"""Replay the 472 and 1631 Somma–Vesuvius primary fallout surveys."""
import argparse
import csv
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json

from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.phase_sources import phase_bytes, phase_row
from benchmarks.sakurajima_satsuma import csv_bytes, sheet

SLUG = "vesuvius-pollena-472"
STEM = f"{SLUG}-di-vito-2024"
VENT = (14.426, 40.821)
DEFINITION = ("Somma–Vesuvius, 472 CE Pollena eruption. Primary fallout including "
              "the main sequence and late ash, excluding current and lahar deposits.")
BOOK_SHA = "6795c6636ac6f5f610ec3231826e71166918f06b7835cd32af66e5f4867846fb"
METADATA_SHA = "4601f29ea419d88730c195ff06bbd2b2a418c9b35f6557febfea5eded241799b"
PROJECT = Transformer.from_crs(32633, 4326, always_xy=True)


def centimetres(cell):
    """Remove only spreadsheet floating-point tails on whole-centimetre readings."""
    if cell is None:
        return None
    cm = Decimal(cell) * 100
    if cm < 0 or abs(cm - round(cm)) > Decimal("1e-10"):
        raise ValueError(f"Review the precision or qualifier of {cell!r} m")
    return round(cm)


def missing(row, site, cells):
    """A missing primary bed and a missing lahar carry different information."""
    flag = cells["M"]
    if site == 104:
        hold(row, "", "AC3_39 shares AC3_36's coordinates and no-visible-fallout label. "
             "The lahar readings differ. One diagnostic position at DV472-103 suffices.")
    elif site == 164:
        hold(row, "unresolved_horizon", "Lauro_villa. Fig. C11 shows no exposed fallout inside the villa, "
             "possibly because of roofing. Appendix C5's 70 cm cannot be located at this section.")
    elif site == 337:
        hold(row, "unresolved_horizon", "A05 recurs as ID 431 at this position with a different absence label. "
             "Neither record establishes preservation of the original surface.")
    elif site == 431:
        hold(row, "", "Repeat of A05 at ID 337. See DV472-337 for the single diagnostic position.")
    elif site in (235, 236):
        hold(row, "unresolved_horizon", "The missing-eruption label coexists with a syn-eruptive lahar value. "
             "Transported material cannot bound local primary fallout.")
    elif flag == "No visible fallout":
        hold(row, "unresolved_horizon", "No visible fallout reported. The record does not resolve local loss, "
             "exposure of the original surface or a bed-recognition threshold.")
    elif flag == "The eruption is missing":
        hold(row, "", "The compiler marks the eruption missing. No independently identified intact horizon or limit.")
    elif flag == "Y":
        hold(row, "unresolved_horizon", "Erosion recorded. Neither primary component is measured and the "
             "removed thickness is unknown.")
    elif flag == "Anthropic fill":
        hold(row, "", "Anthropic fill. No intact target surface or measured primary deposit.")
    elif flag == "N/A":
        reason = ("A lahar record cannot establish in-place fallout." if {"G", "H", "R"} & cells.keys()
                  else "No Pollena primary reading or confirmed inspection of its original surface.")
        hold(row, "", f"{reason} The erosion assessment is unavailable.")
    else:
        raise ValueError(f"Unreviewed blank at {site}")


def locality(number, cells):
    site = int(cells["A"])
    lon, lat = PROJECT.transform(float(cells["C"]), float(cells["D"]))
    main, ash = (centimetres(cells.get(k)) for k in "EF")
    erosion = cells["M"]
    total = sum(x for x in (main, ash) if x is not None)
    if main is None and ash is None:
        scope = "No primary reading"
    elif not ash:
        scope = "Main sequence only"
    elif main is None:
        scope = "Late ash only"
    else:
        scope = "Main sequence and late ash"

    row = record(f"DV472-{site:03d}", cells["B"], f"{lon:.9f}", f"{lat:.9f}", str(total) if total else "",
                 scope, f"Di Vito et al. (2024), Dataset row {number}, ID {site}, cols E/F/M",
                 f"{cells['T']}, {cells['U']}")
    row.update(workbook_row=number, source_id=site, utm33n_e_m=cells["C"], utm33n_n_m=cells["D"],
               main_m=cells.get("E", ""), ash_m=cells.get("F", ""), erosion_472=erosion,
               syn_lahar_m=cells.get("G", ""), post_lahar_m=cells.get("H", ""))
    if site == 146:
        hold(row, "", "Pozzonuovo US1 has a literal 1 m of ash beside US2's 3 cm. This conflicts with the "
             "local sequence described in Appendix C1. Do not rescale it or count both units at this excavation. "
             "Use US2's preserved minimum.", "DV472-147")
    elif site == 288:
        hold(row, "attribution_uncertain", "Nola_capanna pairs 10 cm in 472_PRIM with 'The eruption is missing'. "
             "No independent section resolves attribution.")
    elif not total:
        missing(row, site, cells)
    elif erosion not in {"N", "Y", "N/A"}:
        raise ValueError(f"Unreviewed erosion code at {site}")
    elif erosion == "Y" or not main or not ash:
        reasons = []
        if main is None:
            reasons.append("The ash is measured but the main sequence is unreported.")
        if ash is None:
            reasons.append("The main sequence is measured but late ash is unreported.")
        if ash == 0:
            reasons.append("The ash cell is explicitly zero. Only the preserved main sequence contributes.")
        if erosion == "Y":
            reasons.append("The erosion flag allows loss of primary beds or erosion within the lahars.")
        if site == 147:
            reasons.append("Single Pozzonuovo minimum from US2. See DV472-146.")
        accept(row, "lower_limit", total, " ".join(reasons + ["Use the preserved minimum."]))
    else:
        note = ("Erosion assessment unavailable." if erosion == "N/A" else "No erosion flagged.")
        accept(row, "measurement", total, f"Sum the main sequence and late fallout ash once. {note}")
    return row


def field_database():
    source = SOURCE / SLUG
    if sha256((source / "zenodo-10814860.json").read_bytes()).hexdigest() != METADATA_SHA:
        raise ValueError("Check the field definitions against the original Zenodo record")
    worksheet = sheet(source / "Dataset_2024.xlsx", 1, expected_sha256=BOOK_SHA)
    _, headings = next(worksheet)
    if [headings[k] for k in "IJKLM"] != ["1631_PRIM", "1631_ASH", "1631_SYN", "1631_POST", "EROSION_472"]:
        raise ValueError("Check the event columns")
    sites, original = [], []
    for number, cells in worksheet:
        if "A" in cells:
            sites.append((number, cells))
        elif cells.keys() - set("NOPQRS"):
            raise ValueError(f"Unassigned field observation at row {number}")
        raw = dict(workbook_row=number, parent_id=int(sites[-1][1]["A"]))
        raw.update({name.strip(): cells.get(col, "") for col, name in headings.items()})
        original.append(raw)

    ids = {int(cells["A"]) for _, cells in sites}
    if ids != set(range(1, 576)) - {222, 310} or len(sites) != 573 or len(original) != 592:
        raise ValueError("Unexpected site list or continuation rows")
    return sites, original


# Structure midpoints at Aeclanum and street midpoint at Atripalda.
# See the Pollena audit README for the site ties, uncertainty and overlap decisions.
IRPINIA = {
    "ABE-IIa": ("Abellinum · Via Cesinali IIa", "14.826299", "40.914308"),
    "AEC-B10": ("Aeclanum · Baths Room 10", "15.009453", "41.055262"),
    "AEC-T5b": ("Aeclanum · Theatre Trench 5b", "15.011272", "41.054909"),
    "LGM-BDEJ": ("Lago Grande di Monticchio", "15.6054", "40.9311"),
}
AECLANUM = "De Simone & Russell (2019), doi:10.1017/S1047759419000187, author ms p. 14"
ABELLINUM = ("Colucci Pescatori (1986), doi:10.4000/books.pcjb.2446, p. 123, Fig. 6, IIa. "
             "De Simone & Russell (2019), doi:10.1017/S1047759419000187, author ms p. 12 n. 99")
MONTICCHIO = ("Wulf et al. (2004), doi:10.1016/j.quaint.2004.01.028, Table 1, TM-2b 35 mm. "
              "Composite profile, IntChron wulf2007dts lake proxy. Excludes TM-2a (AD 512).")


def pollena_phases(rows, *, irpinia=False):
    """Keep the survey's two packages separate, including intact components at incomplete sites."""
    vent = tuple(f"{v:.9f}" for v in VENT)
    beds = []
    for row in rows:
        sid = row["id"]
        if not row["kind"] and sid != "DV472-146":
            continue
        for col, unit, field in (("E", "472_PRIM", "main_m"), ("F", "472_ASH", "ash_m")):
            if not row[field] or (sid == "DV472-146" and col == "F"):
                continue
            cm = centimetres(row[field])
            if not cm:  # T38 reports zero in F, with no calibrated detection threshold.
                continue
            flag = row["erosion_472"]
            ref = (f"Di Vito et al. (2024), doi:10.5281/zenodo.10814860, Dataset "
                   f"{col}{row['workbook_row']} ({row[field]} m), ID {row['source_id']}, M={flag}")
            if sid == "DV472-146":
                ref += ". US1 main only. Alternative to US2 at this excavation. Ash disputed."
            # M marks erosion at the site. A surviving upper ash below the lahar
            # protects the main fall in the revised reading (see the section crosswalk).
            minimum = flag == "Y"
            if (irpinia and minimum and col == "E" and centimetres(row["ash_m"] or "0")
                    and Decimal(row["syn_lahar_m"] or "0") > 0):
                minimum = False
                ref += (". Main fallout beneath recorded late ash. Bed completeness inferred "
                        "from Di Vito et al. (2024), sections 4.1 and C1.")
            beds.append(phase_row(f"{sid}-{col}", sid, row["site"], row["longitude"], row["latitude"],
                                  vent, unit, cm, ref, kind="lower_limit" if minimum else "measurement"))

    # Keep the town proxy only for replay of the original edition.
    for sid, unit, cm, upper, note in (
        ("AEC-B10", "fine", 10, 12, "Fig. 12, primary ash on pavement or silt"),
        ("AEC-T5b", "coarse", 8, 11, "Fig. 13, lowest coarse ash"),
        ("AEC-T5b", "fine", 18, None, "Fig. 13, middle fine ash below eroded top"),
    ):
        site, lon, lat = IRPINIA[sid]
        proxy = "Aeclanum building proxy (OSM contributors)" if irpinia else "Aeclanum proxy DARE 21759"
        if not irpinia:
            lon, lat = "15.010364", "41.054064"
        beds.append(phase_row(f"{sid}-{unit}", sid, site, lon, lat, vent, f"AEC_{unit}", cm,
                              f"{AECLANUM}, {proxy}. {note}", kind="interval" if upper else "measurement",
                              upper=upper, attribution="ambiguous"))
    beds.append(phase_row("LGM-TM-2b", "LGM-BDEJ", *IRPINIA["LGM-BDEJ"], vent,
                          "undifferentiated", "3.5", MONTICCHIO,
                          scope="undifferentiated_distal", attribution="unknown"))
    # E + F with a negative erosion flag. At 101 infer coverage from both beds.
    intact = {r["id"] for r in rows if r["kind"] == "measurement" and r["erosion_472"] == "N"}
    partial = {r["id"] for r in rows if r["kind"] == "lower_limit"} | {"AEC-T5b"}
    intact.add("DV472-101")
    partial.update({"DV472-146", "AEC-B10", "LGM-BDEJ"})
    if irpinia:
        # Only IIa. IIb is another exposure along the same wall.
        for layer, unit, low, high in (("IV", "lapilli", 28, 35), ("III", "ash", 19, 26)):
            beds.append(phase_row(f"ABE-IIa-{layer}", "ABE-IIa", *IRPINIA["ABE-IIa"], vent,
                                  f"ABE_{unit}", low, f"{ABELLINUM}, {layer}, street proxy.",
                                  kind="interval", upper=high, attribution="ambiguous"))
        intact.add("ABE-IIa")
    return phase_bytes(beds, complete=intact, partial=partial)


def distal_sections(companion):
    """Sum disjoint beds within the same exposure, with no ceiling on partial stacks."""
    beds = list(csv.DictReader(StringIO(companion.decode("utf-8-sig"))))
    for sid, (site, lon, lat) in IRPINIA.items():
        local = [b for b in beds if b["SectionID"] == sid]
        if not local or any((b["Lon"], b["Lat"]) != (lon, lat) for b in local):
            raise ValueError(f"Check the shared section coordinates at {sid}")
        low = sum(Decimal(b["Thickness"] or b["Lower_cm"]) for b in local)
        high = sum(Decimal(b["Thickness"] or b["Upper_cm"]) for b in local)
        ref = " / ".join(b["Reference"] for b in local)
        row = record(sid, site, lon, lat, f"{low}–{high}", "Retained primary beds", ref)
        if local[0]["SectionCompleteness"] == "complete":
            accept(row, "interval", low, "Range of the retained stack.", high)
        else:
            accept(row, "lower_limit", low, "Surviving minimum conditional on no local enrichment.")
            row["reference"] += " Partial section, minimum assuming no enrichment."
        yield row


def build():
    sites, original = field_database()
    rows = [locality(number, cells) for number, cells in sites]
    events = Counter(r["kind"] for r in rows)
    positions = {(r["longitude"], r["latitude"]) for r in rows if r["kind"]}
    if events != {"measurement": 37, "lower_limit": 86, "": 450} or len(positions) != 123:
        raise ValueError(f"Review the accepted Pollena input: {events}, {len(positions)} positions")

    inputs = ROOT / "data/inputs"
    audit = ROOT / "data/audits" / SLUG
    replay = ROOT / "data/replay"
    prior = f"{SLUG}-pre-irpinia"
    files = publication_files(SLUG, VENT, DEFINITION, rows, replay / f"{prior}-reported.csv",
                              replay / f"{prior}-fitting.csv")
    files[audit / "workbook-rows.csv"] = csv_bytes(list(original[0]), original)
    companion = inputs / f"{SLUG}-phases.csv"
    previous = replay / f"{prior}-phases.csv"
    files[previous] = pollena_phases(rows)
    receipt = audit / "provenance.json"
    manifest = json.loads(files[receipt])
    # Preserve the original manifest, including the then-current register path.
    manifest["files"] = {f"inputs/{companion.name}": sha256(files[previous]).hexdigest()}
    files[receipt] = json_bytes(manifest)

    files[companion] = pollena_phases(rows, irpinia=True)
    distal = list(distal_sections(files[companion]))
    reported = inputs / f"{SLUG}-irpinia-reported.csv"
    fitting = inputs / f"{SLUG}-irpinia-fitting.csv"
    updated = publication_files(SLUG, VENT, DEFINITION, rows + distal, reported, fitting)
    files[reported], files[fitting] = updated[reported], updated[fitting]
    files[audit / "irpinia.csv"] = csv_bytes(list(distal[0]), distal)
    current = json.loads(updated[receipt])
    current["accounts"] = f"audits/{SLUG}/README.md"
    current["files"] = {str(path.relative_to(ROOT / "data")): sha256(files[path]).hexdigest()
                        for path in (companion, audit / "irpinia.csv", receipt)}
    files[audit / "irpinia-provenance.json"] = json_bytes(current)
    return files


def locality_1631(number, cells):
    site = int(cells["A"])
    lon, lat = PROJECT.transform(float(cells["C"]), float(cells["D"]))
    main, ash = (centimetres(cells.get(k)) for k in "IJ")
    parts = [cm for cm in (main, ash) if cm is not None]
    if any(cm <= 0 for cm in parts):
        raise ValueError(f"Review non-positive primary thickness at {site}")
    scope = {(False, False): "No primary reading", (True, False): "Main sequence only",
             (False, True): "Late ash only", (True, True): "Main sequence and late ash"}
    row = record(f"DV1631-{site:03d}", cells["B"], f"{lon:.9f}", f"{lat:.9f}",
                 str(sum(parts)) if parts else "", scope[main is not None, ash is not None],
                 f"Di Vito et al. (2024), Dataset row {number}, ID {site}, cols I/J",
                 f"{cells['T']}, {cells['U']}")
    row.update(workbook_row=number, source_id=site, utm33n_e_m=cells["C"], utm33n_n_m=cells["D"],
               main_m=cells.get("I", ""), ash_m=cells.get("J", ""),
               syn_lahar_m=cells.get("K", ""), post_lahar_m=cells.get("L", ""))
    if not parts:
        hold(row, "", "Only lahar information. No local primary bound." if cells.keys() & {"K", "L"}
             else "No 1631 entry. No evidence of absence.")
    elif len(parts) == 1:
        missing_unit = "Main sequence" if main is None else "Late ash"
        reason = f"{missing_unit} unreported. Use the preserved component as a minimum."
        if site == 494:
            reason += " Retain Pila13 as entered. The nearby lahar sections give no primary reading."
        accept(row, "lower_limit", parts[0], reason)
    else:
        accept(row, "measurement", sum(parts), "Add the two disjoint preserved fallout components once.")
    return row


def build_1631():
    sites, _ = field_database()
    rows = [locality_1631(number, cells) for number, cells in sites]
    villa = record("SV-G3C", "Villa Augustea, Somma Vesuviana", "14.424110", "40.875767",
                   "~40", "Aggregate fallout", "Niihori et al. (2007), p. 131, §4.5 and Appendix 4-6",
                   "G3C-Af, North Wall N6. Archaeological site position, not a surveyed wall coordinate.")
    accept(villa, "measurement", 40, "Approximate total including about 5 cm of basal layers. "
           "Use one section for the excavation. Exclude overlying mudflows.")
    lake = record("TM23-1", "Lago Grande di Monticchio", "15.605699", "40.929600",
                  "1", "Tentative 1631 correlation", "d’Oliveira et al. (2026), Table B.2, D.1.1 and PANGAEA.989981",
                  "MONTI23-II, MON23-1 A01_40-41. Core top and base at 40 and 41 cm.")
    accept(lake, "measurement", 1, "Measured bed. Assignment rests on stratigraphic position and "
           "two glass analyses. Test omission and the older TM-1 reading separately.")
    rows.extend((villa, lake))
    events = Counter(r["kind"] for r in rows)
    positions = {(r["longitude"], r["latitude"]) for r in rows if r["kind"]}
    if events != {"measurement": 22, "lower_limit": 51, "": 502} or len(positions) != 73:
        raise ValueError(f"Review the 1631 survey: {events}, {len(positions)} positions")
    definition = ("Somma–Vesuvius, December 1631. Preserved primary fallout including late ash "
                  "and a tentative distal lake bed. Excludes density currents and lahars.")
    inputs = ROOT / "data/inputs"
    return publication_files("vesuvius-1631", VENT, definition, rows,
                             inputs / "vesuvius-1631-airfall-reported.csv",
                             inputs / "vesuvius-1631-airfall-fitting.csv", source_dir=SOURCE / SLUG)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in (build() | build_1631()).items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


if __name__ == "__main__":
    main()
