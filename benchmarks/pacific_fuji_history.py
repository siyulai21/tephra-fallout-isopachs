"""Check each target bed in the 22 logs common to GSJ OFR 601 and OFR 732."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import unicodedata

from benchmarks.pacific_fuji import Fuji, cm, csv_bytes, json_bytes, station_id
from benchmarks.pacific_fuji_context import map_checks
from benchmarks.pacific_fuji_miyaji import maps
from benchmarks.pacific_fuji_registration import receipt
from benchmarks.pacific_fuji_sources import FOLDER, UNIT_ALIASES

DESTINATION = FOLDER/"history"
CHANGES = {
    # 601 station and row, 601 label, 732 label.
    ("011202-3", 7): ("三島岳 S-18", "S-22"),
    ("011202-3", 9): ("S-17'", "S-18"),
    ("030225-6", 7): ("三島岳 S-18", "S-22"),
    ("030225-6", 9): ("S-17", "S-18"),
    ("030226-5", 7): ("三島岳 S-18", "S-22"),
    ("030227-1", 9): ("湯舟2 S-22", "S-18"),
    ("030227-1", 11): ("三島岳 S-18", "S-17´"),
    ("031029-2", 14): ("二ッ塚　FTT (S-23)", "S-22"),
    ("031029-2", 18): ("湯舟2 S-22", "S-19"),
}
INTERPRETATION = {
    "011202-3": "Hirano. The 49 cm upper bed changed from S-18 to S-22. The lower 30 cm bed changed from S-17′ to S-18.",
    "030225-6": "Itazuma. Two separate 11 cm beds with 4 cm of soil between them. The upper (4.4 cm clast) became S-22. The lower (2.8 cm clast) became S-18.",
    "030226-5": "Onohara. The 6 cm bed above Komakado became S-22. No separate S-18.",
    "030227-1": "Midono. The upper 23 cm changed from S-22 to S-18. The 8 cm beneath 3 cm of soil became S-17′.",
    "031029-2": "Kamitakatsuka. The 37 cm upper bed became S-22. The old 22 cm S-22 has matching facies and clasts in a revised 19 cm S-19 bed. The intervening 3 cm at C15 is assigned to S-21.",
}


def relevant(section):
    return {i for unit in UNIT_ALIASES for i, _ in section.beds(unit)}


def fields(section, i, suffix):
    result = {"row": "", "top_cm": "", "base_cm": "", "bed_cm": "", "label": "", "published_total_cm": "",
              "clast_cm": "", "facies": ""}
    if i:
        row = section.cells[i]
        def number(key):
            return f'{float(row[key]):.10g}' if row.get(key) else ""
        result.update(row=i, top_cm=f'{float(section.cells[i-1]["A"]):.10g}',
                      base_cm=number("A"), bed_cm=cm(row["B"]), label=row["C"].strip(),
                      published_total_cm=number("D"), clast_cm=number("F"), facies=row["E"])
    return {k+"_"+suffix: v for k, v in result.items()}


def pair(old, new, j):
    """One fewer header row in 732. Check log alignment at each position before pairing."""
    latest = fields(new, j, "732")
    if (new.site_id, j) == ("090913-2", 28):
        if (latest["label_732"], latest["bed_cm_732"], latest["top_cm_732"],
                old.cells[28]["B"], old.cells[29]["C"]) != ("S-22", "90", "1304", "800", "星山期溶岩流 H-ud"):
            raise ValueError("Revisit the Umagaeshi lower profile")
        return dict(**fields(old, 0, "601"), **latest, decision="deeper section",
                    reason="An added scoria bed from 090913-3 below the 800 cm lahar in the extended log. "
                           "No primary S-22 thickness in the earlier log. Yamamoto et al. (2020) Fig. 8 places the 90 cm bed at Loc. 127. Their 2.5 cm maximum clast differs from 6.5 cm in the log.")
    previous = fields(old, j+1, "601")
    old_label, new_label = previous["label_601"], latest["label_732"]
    old_text, new_text = previous["facies_601"], latest["facies_732"]
    if unicodedata.normalize("NFKC", old_text) != unicodedata.normalize("NFKC", new_text):
        raise ValueError(f"Unaligned descriptions for {new.site_id} row {j}")
    key = new.site_id, j+1
    if previous["clast_cm_601"] != latest["clast_cm_732"] and key != ("011130-1", 38):
        raise ValueError(f"Unreviewed clast diameter for {key}")
    if (previous["bed_cm_601"] != latest["bed_cm_732"] or
            previous["published_total_cm_601"] != latest["published_total_cm_732"]) and key != ("031029-2", 18):
        raise ValueError(f"Unreviewed bed difference at {key}")
    for book, row in [("601", previous), ("732", latest)]:
        span = Decimal(row["base_cm_"+book])-Decimal(row["top_cm_"+book])
        if span != Decimal(row["bed_cm_"+book]) and (key, book) != (("090913-4", 16), "601"):
            raise ValueError(f"Cumulative depth differs from the bed at {key}")
    why = "Same bed and assignment. Facies text and thickness agree."
    if key in CHANGES:
        if CHANGES[key] != (old_label, new_label):
            raise ValueError(f"Check the classification change at {key}")
        return dict(**previous, **latest, decision="reassigned", reason=INTERPRETATION[new.site_id])
    if not any(old_label in names and new_label in names for names in UNIT_ALIASES.values()):
        raise ValueError(f"Unreviewed reassignment at {key}")
    if key == ("011130-1", 38):
        why += " Tarobo clast diameter revised from 7.2 to 6.2 cm. Keep the bed at 50 cm."
    if key == ("090913-4", 16):
        why += " The older depth interval spans 24 cm. Both bed cells and both unit cells give 25 cm, confirmed by the newer depth interval."
    if new.site_id == "031101-1" and new_label == "S-18":
        why += " Both unit totals share the same multiplication error. The seven beds span 91 cm."
    return dict(**previous, **latest, decision="same assignment", reason=why)


def crosswalk(source):
    result = []
    for code, old in source.earlier.items():
        new = source.latest[code]
        exposure = dict(id=station_id(source.by_code[code]), sheet_601=old.title, station_601=old.site_id,
                        sheet_732=new.title, station_732=new.site_id)
        indices = {i-1 for i in relevant(old)} | relevant(new)
        if indices:
            for j in sorted(indices):
                result.append(dict(**exposure, **pair(old, new, j)))
        else:
            result.append(dict(**exposure, **fields(old, 0, "601"), **fields(new, 0, "732"),
                               decision="no target", reason="Neither log names a target primary bed."))
    if set(CHANGES) != {(r["station_601"], r["row_601"]) for r in result if r["decision"] == "reassigned"}:
        raise ValueError("Missing classification changes")
    return result


def files(source):
    records = crosswalk(source)
    data = csv_bytes(list(records[0]), records)
    hoei = [r for r in maps() if r["panel"] == "ho"]
    controls = map_checks()
    summary = dict(profiles=len(source.earlier), rows=dict(Counter(r["decision"] for r in records)),
                   shared_source_sha256={name: source.hashes[name] for name in
                                         ("gsj_openfile_601.xlsx", "gsj_openfile_732_3.xlsx", "gsj_openfile_702_1.xlsx")},
                   exposure_crosswalk_sha256=sha256(data).hexdigest())
    return {DESTINATION/"exposure-crosswalk.csv": data, DESTINATION/"comparison.json": json_bytes(summary),
            DESTINATION/"map-registration.json": json_bytes(receipt()),
            DESTINATION/"context-map-checks.csv": csv_bytes(list(controls[0]), controls),
            DESTINATION/"miyaji-hoei-total.csv": csv_bytes(list(hoei[0]), hoei)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, payload in files(Fuji()).items():
        if args.verify:
            if payload != path.read_bytes():
                raise ValueError(f"Unreplayed Fuji assignments at {path}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(payload)


if __name__ == "__main__":
    main()
