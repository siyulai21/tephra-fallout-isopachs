"""Separate site, layer, laboratory label, numerical vector and Table 7 row.

A match to an MP164 description checks catalog lineage. It does not identify
the assayed bag. GDAL is only needed for optional local replay of the ZIP.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess

from .aniakchak_1931_sieve_sources import (
    BASE, KEYS, MASS, SOURCES, check, digest, read, require, verify,
)


def field_ids(key):
    if key in ("ANI-7C", "ANI-9B"):
        key = key.replace("ANI-", "ANI-0")
    return key


def duplicates(rows):
    vectors = defaultdict(list)
    for row in rows:
        vectors[tuple(row[k] for k in MASS)].append(int(row["page"]))
    return sorted(sorted(g) for g in vectors.values() if len(g) > 1)


def concordance(rows):
    """Do the abbreviated IDs carry over to the grain-size summary?"""
    indexed = {r["id"]: r for r in rows}
    require(len(indexed) == len(rows), "Check nonunique Appendix B label")
    summaries = read(BASE/"table7.csv")
    pairs = {"fines_pct": "F", "md_phi": "md", "igsd_phi": "sigma"}
    result = []
    for r in summaries:
        key = "ANI-" + r["short_id"]
        main = indexed[key]
        line = dict(id=key, appendix_B=main["page"], height_cm=r["height_cm"])
        issues = []
        for col, k in pairs.items():
            a, b = r[col], main[k].removesuffix("%")
            line[k+"_table7"] = a
            line[k+"_appendix_B"] = b
            line[k+"_table7_minus_B"] = f"{float(a)-float(b):.2f}"
            if a != b:
                issues.append(k)
        line["unequal"] = " ".join(issues)
        result.append(line)
    require(len(result) == len({r["id"] for r in result}) == 35, "Review Table 7")
    require(set(int(r["appendix_B"]) for r in result) == set(range(170, 198)) | set(range(202, 209)),
            "Review Table 7 coverage")
    return result


def field(rows):
    locations = {row["site"]: row["page"] for row in read(SOURCES.parent/"sections.csv")}
    archive = read(SOURCES.parent/"checks/mp164-samples.csv")
    index = defaultdict(list)
    for r in archive:
        index[r["sampleid"].removesuffix("_dupsampnumb")].append(r)
    matches = defaultdict(list)
    for f in read(BASE/"appendixA.csv"):
        matches[f["page"]].append(f)
        first, *last = map(int, locations[f["site"]].split("-"))
        for page in map(int, f["appendix_A"].split("-")):
            require(first <= page <= (last or [first])[0], f"Check site for page {page}")
    require(set(matches) == {r["page"] for r in rows}, "Field census")
    require(duplicates(rows) == [[174, 196]], "Review repeated distributions")
    out = []
    for row in rows:
        page = row["page"]
        context = matches[page]
        key = field_ids(row["id"])
        status, = {r["status"] for r in context}
        require(len(context) == (2 if status == "ambiguous" else 1), f"Multiplicity {page}")
        require(status in ("missing", "ambiguous", "linked", "duplicate"), f"Status {page}")
        for f in context:
            require(f["field_id"] == ("" if status == "missing" else key), f"ID {key}")
            require((f["unit"] in ("T1", "T2", "T3")) == (status != "missing"), f"Unit {key}")
        unit = context[0]["unit"] if status == "linked" else ""
        # Table 7 covers the repeated label pair, but even a matching median
        # cannot identify which, if either, yielded the vector.
        if status == "duplicate":
            require(int(page) in (174, 196), f"Review repeated vector {page}")
        mp = index[key]
        require(sorted(a["unit"] for a in mp) == (
            [] if key in ("ANI-45A", "ANI-56C", "ANI-78") else
            sorted(a["unit"] for a in context)
        ), f"MP164 unit crosscheck {key}")
        out.append(dict(
            page=page, id=row["id"], site=context[0]["site"], appendix_A=context[0]["appendix_A"],
            status=status, linked_unit=unit,
            mp164=" ".join(a["sampleid"] for a in mp),
            mp164_unit=" ".join(a["unit"] for a in mp),
            mp164_type=" ".join(a["samptype2"] for a in mp if a["samptype2"]),
        ))
    a, b = (next(row for row in rows if int(row["page"]) == p) for p in (174, 196))
    require(all(a[key] == b[key] for key in KEYS if key != "id"),
            "Check non-ID values of 16E and 16EE")
    return out


def archive_rows(path):
    """Retrieve the full matching ID descriptions, including unrelated classes."""
    src, = (r for r in read(SOURCES) if r["source"] == "MP164")
    require(path.stat().st_size == int(src["bytes"]) and digest(path) == src["sha256"],
            "Use the registered MP164 ZIP")
    query = ("sampleid LIKE 'ANI-%' OR sampleid LIKE 'AC-0%' "
             "OR stationid LIKE 'Aniakchak_Site_%'")
    ds = f"/vsizip/{path.resolve()}/arc_gis_pub/mp164.gdb"
    data = subprocess.check_output([
        "ogr2ogr", "-f", "CSV", "/vsistdout/", ds, "table_geodiva_samples_12072017",
        "-where", query,
    ], encoding="utf-8")
    return list(csv.DictReader(io.StringIO(data)))


def archive_check(archive, records):
    """Label / unit / layer and selected distinctions from the exported text."""
    needed = {field_ids(r["id"]) for r in records} | {"ANI-45B", "ANI-76", "ANI-77"}
    out = []
    for row in sorted(archive, key=lambda r: r["sampleid"]):
        key = row["sampleid"]
        if key.split("_")[0] not in needed:
            continue
        text = row["sampdes"]
        layer = re.search(r"\bLayers? ([-A-Z0-9]+(?: (?:and|through) [-A-Z0-9]+)?)", text)
        unit = re.search(r"\bUnit (T[123])\b", text)
        value = re.search(r"\b(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)? (?:cm|mm)) thick", text)
        out.append(dict(
            sampleid=key, stationid=row["stationid"], type=row["samptype2"],
            unit=unit[1] if unit else "", layer=layer[1] if layer else "",
            first_thickness_token=value[1] if value else "",
            description_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ))
    return out


def run(write=False, mp164=None):
    rows = check()
    verify("field", field(rows), write)
    verify("summary-check", concordance(rows), write)
    if mp164:
        verify("archive", archive_check(archive_rows(mp164), rows), write)
    archive = read(BASE/"archive.csv")
    require({r["sampleid"] for r in archive} == {
        label for r in field(rows) for label in r["mp164"].split()
    } | {"ANI-45B", "ANI-76", "ANI-76_bomb", "ANI-77"}, "Archive coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--mp164", type=Path)
    args = parser.parse_args()
    run(args.write, args.mp164)
    print("Site, layer and summary-table links checked")


if __name__ == "__main__":
    main()
