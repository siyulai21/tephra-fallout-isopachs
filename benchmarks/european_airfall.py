"""Replay the Laacher See and Campanian field-data audits without fitting a model."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from benchmarks.sakurajima_satsuma import csv_bytes, sheet
from src.empirical_isopach.core.fitting import fitting_bytes

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources"
COLUMNS = ["EvidenceID", "Site", "Lon", "Lat", "Thickness", "Vent Lon", "Vent Lat",
           "Kind", "Limit_cm", "Lower_cm", "Upper_cm", "Reference"]
LST = "laacher-see"
CI = "campanian-ignimbrite"
CASES = {
    LST: ("Laacher-See", "Laacher_See", ("7.266666667", "50.41666667"),
          "Laacher See eruption, primary airborne tephra from the lower, middle and upper eruptive sequence."),
    CI: ("Campanian-Ignimbrite", "Campanian_Ignimbrite", ("14.14", "40.83"),
         "Campanian Ignimbrite (Y-5), combined Plinian and co-ignimbrite airborne fallout."),
}
SOURCES = {
    LST: {"LSTbase.xlsx": "64e3fb31de0cd21f05f649cfe62f9fdccd1961bfbd3b57afce38d75d328e6054"},
    CI: {"Marti-S2.csv": "284666b8d82fa1dd88d1004fc70cfd6bc0bd6c49e013216a336f7767d582b0fe",
         "Marti-Table1.csv": "db9ec755a35c362739fc2a5ff8c126a456a893198d81ba7f6234aa5e6a520a3e"},
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def record(key, site, lon, lat, raw, classification, reference, profile=""):
    return dict(id=key, site=site, longitude=lon, latitude=lat, source_value_cm=raw,
                source_class=classification, profile=profile, reference=reference,
                decision="", reading="", kind="", value_cm="", upper_cm="", accepted_id="")


def accept(row, kind, value, reason, upper=""):
    row.update(kind=kind, value_cm=str(value), upper_cm=str(upper), decision=reason, accepted_id=row["id"])


def hold(row, reading, reason, accepted_id=""):
    row.update(reading=reading, decision=reason, accepted_id=accepted_id)


def local_value(row, raw):
    number = r"([0-9]+(?:\.[0-9]+)?)"
    if m := re.fullmatch(number, raw):
        accept(row, "measurement", m[1], "Riede classifies local fallout as primary and reports a numerical thickness.")
    elif m := re.fullmatch(number + r"\s*-\s*" + number, raw):
        accept(row, "interval", m[1], "Published local range in cm. Both endpoints enter the observation.", m[2])
    elif m := re.fullmatch(r"([<>])\s*" + number, raw):
        kind = "upper_limit" if m[1] == "<" else "lower_limit"
        accept(row, kind, m[2], "One-sided local thickness as printed in column G.")
    else:
        raise ValueError(f"Unreviewed local thickness at {row['id']}: {raw}")


def laacher():
    folder = SOURCE / LST
    decisions = {int(r["row"]): r for r in read_csv(folder / "field-review.csv")}
    rows = []
    for i, cells in sheet(folder / "LSTbase.xlsx", 2, expected_sha256=SOURCES[LST]["LSTbase.xlsx"]):
        if i == 1 or not cells.get("A"):
            continue
        c = lambda col: cells.get(col, "").strip()
        raw, condition = c("G"), c("O")
        ref = " / ".join(dict.fromkeys(c(k) for k in ("U","V","W","X","Y","Z","AA","AB") if c(k)))
        row = record(f"LST-{i:03d}", c("A"), c("E"), c("D"), raw, condition,
                     f"Riede (2024), LSTbase row {i}. " + ref, c("F"))
        row.update(phase=c("I"), mode=c("P"), source_note=c("T"))
        if i in decisions:
            d = decisions.pop(i)
            if d["source"]:
                row["reference"] += " / " + d["source"]
            for field in ("site", "latitude", "longitude"):
                if d[field]:
                    row[field] = d[field]
            if d["kind"]:
                accept(row, d["kind"], d["cm"], d["reason"], d["upper_cm"])
            else:
                hold(row, d["reading"], d["reason"], d["accepted_id"])
        elif condition != "Primary" or c("P") != "Fall":
            reading = "attribution_uncertain" if condition in {"-", "", "Primary?"} else "unclear_thickness"
            hold(row, reading, f"Compiler class {condition or 'unassigned'}, emplacement {c('P') or 'unassigned'}. "
                 "No separately quantified primary airborne bed established for this locality.")
        elif raw.lower() in {"", "traces only", "thin layer", "blanket cover in cave complex"}:
            reading = "occurrence_only" if raw else "unclear_thickness"
            hold(row, reading, "Primary occurrence. The reported description gives no local thickness or calibrated recognition threshold.")
        else:
            local_value(row, raw)
        rows.append(row)
    if decisions or len(rows) != 643:
        raise ValueError("Laacher See source addresses or locality count changed")
    return rows


def campanian():
    folder = SOURCE / CI
    reviews = {r["id"]: r for r in read_csv(folder / "field-review.csv")}
    rows = []
    for source in read_csv(folder / "Marti-S2.csv"):
        key = source["Location"]
        row = record("S2-" + key, key, source["lon(E)"], source["lat(N)"], source["Thickness(cm)"],
                     "unimodal thickness" if key != "CI-caldera" else "vent origin",
                     f"Martí et al. (2016), Supplement S2, {key}. https://doi.org/10.1038/srep21220")
        if key == "CI-caldera":
            hold(row, "", "Reference origin. The source gives no deposit reading here.")
        elif row["id"] not in reviews:
            accept(row, "measurement", row["source_value_cm"], "Published site-scale S2 thickness. The original CSV resolves coordinates to 0.01 degree.")
        rows.append(row)
    for s in read_csv(folder / "Marti-Table1.csv"):
        a, b = s["Thickness Plinian (cm)"], s["Thickness Co-ignimbrite (cm)"]
        key = s["Sample"]
        row = record("T1-" + key, key, s["Lon (E)"], s["Lat (N)"], a + " + " + b,
                     "phase-resolved " + s["Depositional Environment"].lower(),
                     f"Martí et al. (2016), Table 1, {key}. https://doi.org/10.1038/srep21220")
        total = Decimal(a) + Decimal(b)
        accept(row, "measurement", format(total.normalize(), "f"), "Sum of the two published phase contributions to this deposit in cm.")
        rows.append(row)
    known = {r["id"]: r for r in rows}
    for key, d in reviews.items():
        row = known.get(key)
        if row is None:
            row = record(key, d["site"], d["longitude"], d["latitude"], d["source_value_cm"],
                         d["source_class"], d["source"])
            rows.append(row)
        else:
            row["reference"] += " / " + d["source"]
            for field in ("site", "longitude", "latitude"):
                if d[field]:
                    row[field] = d[field]
        if d["kind"]:
            accept(row, d["kind"], d["cm"], d["reason"], d["upper_cm"])
        else:
            hold(row, d["reading"], d["reason"], d["accepted_id"])
    if len(known) != 125:
        raise ValueError("Expected 114 S2 observations, one vent and ten Table 1 samples")
    return rows


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def build(slug, revised=False, northern=False, refined=False, black_sea=False, occurrences=False):
    if occurrences and not black_sea:
        raise ValueError("The occurrence review extends the Black Sea edition")
    if black_sea and not refined:
        raise ValueError("The Black Sea review extends the northern bounds edition")
    if refined and not northern:
        raise ValueError("The northern bounds review extends the preceding northern audit")
    if northern and (slug != CI or not revised):
        raise ValueError("The northern field review extends the second Campanian audit")
    audit, stem, vent, definition = CASES[slug]
    folder = SOURCE / slug
    for name, expected in SOURCES[slug].items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Published source differs: {name}")
    rows = laacher() if slug == LST else campanian()
    if revised:
        from benchmarks.european_review import decode_rows, coverage
        audit += "/second-review"
        stem += "_second_review"
        directory = ROOT / "data/audits" / audit
        rows = decode_rows(slug, rows, directory)
        if northern:
            audit = CASES[slug][0] + "/northern-flank"
            stem = CASES[slug][1] + "_northern_flank"
            northern_dir = ROOT / "data/audits" / audit
            rows = decode_rows(slug, rows, northern_dir)
            if refined:
                audit = CASES[slug][0] + "/northern-bounds"
                stem = CASES[slug][1] + "_northern_bounds"
                refined_dir = ROOT / "data/audits" / audit
                rows = decode_rows(slug, rows, refined_dir)
                if black_sea:
                    audit = CASES[slug][0] + "/black-sea"
                    stem = CASES[slug][1] + "_black_sea"
                    black_dir = ROOT / "data/audits" / audit
                    rows = decode_rows(slug, rows, black_dir)
    if occurrences:
        audit = CASES[slug][0] + "/occurrence-review"
        stem = CASES[slug][1] + "_occurrence_review"
        rows = decode_rows(slug, rows, ROOT / "data/audits" / audit, allow_unlocated=True)
    fitted = [r for r in rows if r["kind"]]
    ids = {r["id"] for r in fitted}
    if len({r["id"] for r in rows}) != len(rows) or any(r["accepted_id"] and r["accepted_id"] not in ids for r in rows):
        raise ValueError("Duplicate ID or unresolved cross-reference")
    stations = []
    probes = []
    for r in rows:
        kind = r["kind"]
        if kind:
            v = r["value_cm"]
            stations.append(dict(zip(COLUMNS, (r["id"], r["site"], r["longitude"], r["latitude"],
                v if kind == "measurement" else "", *vent, kind, v if kind.endswith("_limit") else "",
                v if kind == "interval" else "", r["upper_cm"], r["reference"]), strict=True)))
        ceiling = r.get("review_group") == "conditional ceiling"
        interval = refined and r.get("review_group") == "conditional interval"
        if ceiling or interval or (r["reading"] and r["latitude"] and not r["accepted_id"]):
            probes.append(dict(id=r["id"], name=r["site"], latitude=float(r["latitude"]),
                               longitude=float(r["longitude"]), reading=r["reading"] or "unclear_thickness",
                               confidence=r["source_class"] or "see field review", archive=r["profile"] or r["site"],
                               reference=r["reference"], inspection=r["decision"], reported_fallout_limit_cm=None))
            if northern and ceiling:
                probes[-1].update(in_principal_as="interpreted_upper_limit",
                                  interpreted_upper_cm=float(r["value_cm"]))
            if interval:
                probes[-1].update(in_principal_as="interpreted_interval", interpreted_lower_cm=float(r["value_cm"]),
                                  interpreted_upper_cm=float(r["upper_cm"]))
    source_csv = csv_bytes(COLUMNS, stations)
    with TemporaryDirectory() as temp:
        p = Path(temp) / "reported.csv"
        p.write_bytes(source_csv)
        fit_csv = fitting_bytes(p)
    base = Path("data/audits") / audit
    files = {Path("data/eruptions") / (stem + ".csv"): source_csv,
             base / "localities.csv": csv_bytes(list(rows[0]), rows),
             base / "archive-probes.json": json_bytes(dict(schema="tephra-archive-evidence-v1", target=definition,
                                                           sites=probes, scenarios=[]))}
    if fit_csv != source_csv:
        files[Path("data/eruptions") / (stem + "_fit.csv")] = fit_csv
    provenance = dict(cases={"principal": {"definition": definition, "sha256": sha256(source_csv).hexdigest()}},
                      fitting_sha256=sha256(fit_csv).hexdigest(), rows_reviewed=len(rows), rows_fitted=len(fitted),
                      distinct_fitted_coordinates=len({(float(r["longitude"]), float(r["latitude"])) for r in fitted}),
                      reported_events=dict(Counter(r["kind"] for r in fitted)), archive_records=len(probes),
                      vent_lonlat=list(map(float, vent)), source_class_counts=dict(Counter(r["source_class"] for r in rows)),
                      sources=[dict(file=str(p.relative_to(ROOT)), sha256=sha256(p.read_bytes()).hexdigest())
                               for p in sorted(folder.iterdir()) if p.suffix in {".csv", ".xlsx"}])
    if revised:
        inputs = [directory / "field-records.csv", directory / "reset.csv"]
        if slug == CI:
            inputs += [SOURCE/"minoan/pangaea_937486.tsv", directory/"black-sea.csv", directory/"engwell.csv"]
            inputs += [directory/"figures"/n for n in ("fig1.jpg","fig4.png","ohrid.png","profiles.csv","lake.csv")]
        if northern:
            inputs.extend(northern_dir / name for name in ("field-records.csv", "prad-profile.csv"))
        if refined:
            inputs.extend(refined_dir / name for name in ("field-records.csv", "adriatic-profiles.csv", "prad-controls.csv"))
            provenance["principal_intervals_interpreted"] = [
                dict(evidence_id=r["id"], lower_cm=float(r["value_cm"]), upper_cm=float(r["upper_cm"]),
                     interpretation=r["decision"]) for r in fitted if r["review_group"] == "conditional interval"]
        if black_sea:
            inputs.extend(sorted(black_dir.glob("field-*.csv")))
            inputs.extend(sorted((black_dir / "profiles").glob("*")))
            inputs.extend(sorted((SOURCE / CI / "black-sea").glob("*.tsv")))
        if occurrences:
            inputs.extend(sorted((ROOT / base).glob("field-*.csv")))
            inputs.extend((ROOT / base / "aegean" / name) for name in ("figure3.jpg", "selections.csv"))
        provenance["sources"] += [dict(file=str(p.relative_to(ROOT)), sha256=sha256(p.read_bytes()).hexdigest())
                                  for p in inputs]
        provenance["principal_limits"] = [
            dict(evidence_id=r["id"], interpreted_upper_cm=float(r["value_cm"]), interpretation=r["decision"])
            for r in fitted if r["review_group"] == "conditional ceiling"]
        metrics = coverage(slug, rows)
        files[base / "coverage.csv"] = csv_bytes(list(metrics[0]), metrics)
    files[base / "provenance.json"] = json_bytes(provenance)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for slug in CASES:
        files = build(slug) | build(slug, revised=True)
        if slug == CI:
            files.update(build(slug, revised=True, northern=True))
            files.update(build(slug, revised=True, northern=True, refined=True))
            files.update(build(slug, revised=True, northern=True, refined=True, black_sea=True))
            files.update(build(slug, revised=True, northern=True, refined=True, black_sea=True, occurrences=True))
        for path, contents in files.items():
            if args.verify:
                if (ROOT / path).read_bytes() != contents:
                    raise ValueError(f"Published audit differs: {path}")
            else:
                (ROOT / path).write_bytes(contents)


if __name__ == "__main__":
    main()
