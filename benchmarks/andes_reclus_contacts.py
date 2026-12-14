"""Reconcile assay identifiers, contact directions and field readings at R1 sites.

Keep the unlicensed compiler local. The public product contains aggregate
matches, source labels of discrepancies and the corresponding field readings.
"""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from benchmarks import andes_boom as boom
from benchmarks import andes_reclus_ages as ages


SRC = ages.SRC
RESULT = ages.OUT / "contact-check.json"
FIELDS = ("Rb", "Sr", "Ba", "Y", "Nb", "La")
CODES = ("QL-4293", "QL-4294")
FILES = ("age-contacts.csv", "S11-T2.csv", "S11-T3.csv")


def context():
    x = ages.read_csv(SRC/"S11-T2.csv")
    if len(x) != 15 or len(set(r["sample"] for r in x)) != len(x):
        raise ValueError("Inspect duplicate labels")
    plates = {r["sample"]: r for r in x}
    dates = {s.key: s for s in ages.load()[0]}
    for k in CODES:
        if k not in dates:
            raise ValueError("Missing peat sample")
    return plates, dates


def deposits(records, plates):
    found = set()
    flags = set()
    thickness_conflicts = []
    checks = 0
    for r in records:
        k = r["SampleID"]
        if k not in plates or k in found or r["Event"] != "R1":
            raise ValueError("Check S11 section identity")
        found.add(k)
        row = plates[k]
        expected = row["thickness_cm"]
        reported = boom.reading(r["DepositThickness_cm"])
        if reported != boom.reading("" if expected == "-" else expected):
            thickness_conflicts.append(k)
        if "Position_Issue" in r["Flag"]:
            flags.add(k)
        for symbol in FIELDS:
            if Decimal(r[symbol]) != Decimal(row[symbol.lower()]):
                raise ValueError(f"Trace mismatch {symbol} for {k}")
            checks += 1
    if found != set(plates):
        raise ValueError("Missing S11 analyses")
    return dict(analyses=len(found), trace_matches=checks, trace_fields=list(FIELDS),
                position_flags=sorted(flags), thickness_conflicts=sorted(thickness_conflicts))


def bracketing(records, dates):
    """Compare printed lab codes and dates before testing the two ordering signs."""
    discrepancies = []
    seen = set()
    for r in records:
        k = r["RadiocarbonLabCode"]
        if (k not in CODES or k in seen or r["TypeOfRegister"] != "Organic matter"
                or int(r["RadiocarbonAge"]) != dates[k].age
                or int(r["RadiocarbonAgeError"]) != dates[k].sd):
            raise ValueError("Check Chorrillo Rosario lab identity")
        seen.add(k)
        sign = {"Below R1.": "younger", "Above R1.": "older"}[r["StratigraphicPosition"]]
        if sign != dates[k].direction:
            discrepancies.append(k)
    if seen != set(CODES):
        raise ValueError("Missing a contact")
    return dict(code_and_age_matches=len(seen), contact_conflicts=sorted(discrepancies))


def provenance():
    return dict(inventory_sha256=boom.DIGEST,
                sources={f: ages.digest(SRC/f) for f in FILES})


def compute(path):
    if sha256(path.read_bytes()).hexdigest() != boom.DIGEST:
        raise ValueError("Supply the pinned BOOM file")
    plates, dates = context()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        all_r1 = [r for r in csv.DictReader(stream) if (r["Volcano"], r["Event"]) == ("Reclus", "R1")]
    s11 = [r for r in all_r1 if r["Authors"] == "Stern et al., 2011"]
    linked = [r for r in all_r1 if r["SampleID"] == "CS-103"]
    peat = [r for r in linked if r["Authors"] == "Heusser et al., 1989"]
    linked2008 = [r for r in linked if r["Authors"] == "Stern, 2008"]
    if (len(linked2008) != 2 or {r["AnalyzedMaterial"] for r in linked2008} != {"Glass shards", "Bulk tephra"}
            or any((Decimal(r["Longitude"]), Decimal(r["Latitude"])) != (Decimal("-70.1"), Decimal("-53.45"))
                   or not Decimal("2") <= Decimal(r["DepositThickness_cm"]) <= Decimal("3") for r in linked)):
        raise ValueError("Inspect CS-103 linkage")
    legacy = [r for r in all_r1 if r["SampleID"] == "<907 cm" and r["Location"].startswith("Vega Ben")]
    if (len(legacy) != 2 or any(r["StratigraphicPosition"] != "Above R1." for r in legacy)
            or {int(r["RadiocarbonAge"]) for r in legacy} != {dates["VB-above"].age, 12325}
            or {int(r["RadiocarbonAgeError"]) for r in legacy} != {40}):
        raise ValueError("Inspect older Vega Benítez references")
    return {**provenance(), "S11_table2": deposits(s11, plates),
            "Chorrillo_Rosario": dict(**bracketing(peat, dates), linked_pyroclastic=len(linked2008)),
            "Vega_Benitez": dict(assays=sum(r["Location"] == "Vega Benítez" for r in s11),
                                 archived_older_source_dates_above_lower=len(legacy))}


def run(*, inventory=None, write=False):
    if inventory is not None:
        raw = ages.json_bytes(compute(inventory))
        if write:
            RESULT.write_bytes(raw)
        elif RESULT.read_bytes() != raw:
            raise ValueError("Inspect changed label checks")
    elif write:
        raise ValueError("Supply the pinned BOOM inventory")
    context()
    doc = json.loads(RESULT.read_text())
    if any(doc[k] != v for k, v in provenance().items()):
        raise ValueError("Changed readings or compiler")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--write", action="store_true")
    print(run(**vars(parser.parse_args())))
