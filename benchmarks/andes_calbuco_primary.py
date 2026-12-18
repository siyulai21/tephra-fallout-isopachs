"""Rebuild the Calbuco primary edition. Contains data supplied by UKRI."""
import argparse
import json

from benchmarks import andes_calbuco as original
from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.wrapped_angular import calibration_calbuco_study as ledger

AUDIT = original.AUDIT / "primary"
REPORTED = ROOT / "data/inputs/calbuco-2015-primary-reported.csv"
FITTING = REPORTED.with_name("calbuco-2015-primary-fitting.csv")
MIXED = {"V-CAL028", "V-CAL029", "V-CAL030"}
DUST = {f"V-CAL0{i}" for i in range(73, 80)}
NONPRIMARY = {"V-CAL020", "V-CAL087"}


def review():
    """Join the original 335 records to the authenticated, row-addressable workbook audit."""
    ledger.receipt(ledger.RELEASE)
    evidence = read_csv(ledger.RELEASE / "decisions.csv")
    choices = {(d["evidence_id"], d["scenario"]): d for d in read_csv(ledger.RELEASE / "alternatives.csv")}
    rows = original.localities()
    van = [r for r in rows if r["id"].startswith("V-")]
    for i, (row, d) in enumerate(zip(van, evidence, strict=True), 2):
        key = row["id"]
        if (key, str(i), row["kind"]) != (d["evidence_id"], d["feed_row"], d["prior_kind"]):
            raise ValueError(f"Calbuco crosswalk changed at {key}")
        row["reference"] += f" Table S3 D{d['s3_row']} (UKRI 114389)."
        if d["map_row"]:
            row["reference"] += f" CalbucoMapLocs row {d['map_row']}."
        if d["flags"]:
            row["review_flag"] = "|".join(filter(None, [row["review_flag"], d["flags"]]))
        sign = d["candidate_kind"]
        reason = d["omit_reason"]
        if sign in ("upper", "lower"):
            row.update(reading="", review_flag="signed-" + sign)
            accept(row, sign + "_limit", d[sign + "_cm"],
                   "Use the strict Table S3 inequality. The numeric feed loses the sign.")
        elif key in NONPRIMARY:
            if reason != "nonprimary":
                raise ValueError(f"Check deposit identity at {key}")
            row.update(kind="", value_cm="", upper_cm="")
            hold(row, "unclear_thickness", "Companion F identifies non-primary material. "
                 "No isolated fall component or defensible bound.")
        elif key in MIXED:
            row["review_flag"] = "ambiguous-signed-range"
            accept(row, "lower_limit", choices[key, "weak_lower"]["lower_cm"],
                   "Leading > before range. Provisionally retain only the shared floor. "
                   "No secure upper endpoint or unique threshold.")
        elif key == "V-CAL006":
            if (d["map_row"], reason) != ("7", "accumulation"):
                raise ValueError("Check the two CAL006 reports")
            accept(row, "upper_limit", "0.1", "Companion F7 distinguishes <1 mm locally from 2–3 mm "
                   "of accumulation. Use the first provisionally for preserved cover.")
        elif key == "V-CAL052":
            accept(row, "measurement", choices[key, "s3_nominal"]["point_cm"],
                   "S3 and companion E give 1 mm, tentative in F. No support for the feed maximum.")
        elif key == "V-CAL093":
            v = choices[key, "location_large"]
            accept(row, "interval", v["lower_cm"], "Provisional. Companion F94 gives 11–12 mm, E94 gives "
                   "12 mm. S3 gives one tenth as much. Grain row 53 repeats the report.", v["upper_cm"])
        elif key == "V-CAL032":
            row["decision"] = "Accumulation, uncertain origin. Keep the 5–10 mm range provisionally."
        elif key in DUST:
            row["decision"] = "Keep the nominal 0.5 mm in S3 and companion E. F questions a <1 mm limit."
        elif key == "V-CAL112":
            row["decision"] = "Use the preserved range. The separate 10 cm original estimate lacks a method."
    return rows


def tables(rows):
    return publication_files("calbuco-2015/primary", original.VENT, original.DEFINITION, rows,
                             REPORTED, FITTING, source_dir=original.FOLDER)


def build():
    rows = review()
    files = tables(rows)
    pairs = list(original.near_pairs(rows))
    files[AUDIT / "near-pairs.csv"] = csv_bytes(list(pairs[0]), pairs)
    path = AUDIT / "provenance.json"
    receipt = json.loads(files[path])
    receipt.update(acknowledgement="Contains data supplied by UKRI.", bgs_accession="114389",
                   workbook_sha256=ledger.EXTERNAL, ledger_sha256=ledger.FIRST,
                   ledger_path=str(ledger.RELEASE.relative_to(ROOT)))
    files[path] = json_bytes(receipt)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise SystemExit(f"Calbuco primary edition changed at {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
