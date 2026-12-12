"""Replay the Pollena primary-fall review from Di Vito et al.'s field database."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256

from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, record
from benchmarks.japanese_caldera_airfall import publication_files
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


def build():
    source = SOURCE / SLUG
    if sha256((source / "zenodo-10814860.json").read_bytes()).hexdigest() != METADATA_SHA:
        raise ValueError("Check the field definitions against the original Zenodo record")
    worksheet = sheet(source / "Dataset_2024.xlsx", 1, expected_sha256=BOOK_SHA)
    _, headings = next(worksheet)
    rows, original = [], []
    for number, cells in worksheet:
        if "A" in cells:
            rows.append(locality(number, cells))
        elif cells.keys() - set("NOPQRS"):
            raise ValueError(f"Unassigned field observation at row {number}")
        raw = dict(workbook_row=number, parent_id=rows[-1]["source_id"])
        raw.update({name.strip(): cells.get(col, "") for col, name in headings.items()})
        original.append(raw)

    ids = {r["source_id"] for r in rows}
    if ids != set(range(1, 576)) - {222, 310} or len(original) != 592:
        raise ValueError("Unexpected site list or continuation rows")
    events = Counter(r["kind"] for r in rows)
    positions = {(r["longitude"], r["latitude"]) for r in rows if r["kind"]}
    if events != {"measurement": 37, "lower_limit": 86, "": 450} or len(positions) != 123:
        raise ValueError(f"Review the accepted Pollena input: {events}, {len(positions)} positions")

    inputs = ROOT / "data/inputs"
    files = publication_files(SLUG, VENT, DEFINITION, rows, inputs / f"{STEM}-reported.csv",
                              inputs / f"{STEM}-fitting.csv")
    files[ROOT / "data/audits" / SLUG / "workbook-rows.csv"] = csv_bytes(list(original[0]), original)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


if __name__ == "__main__":
    main()
