"""Test whether the independently located glass assays concern the Lago Teo bed.

Recover sufficient statistics, not full tables, from the six-table QSR
data archive and cross-check the 2015 summary and chronostratigraphy.
"""
import argparse
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
from subprocess import check_output
from zipfile import ZipFile

from benchmarks.andes_chaiten import AUDIT, FOLDER
from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

OUT = AUDIT/"teo"
SOURCE = FOLDER/"teo"
SEARCH = FOLDER/"search"
OXIDES = "SiO2 Al2O3 TiO2 FeO MgO MnO CaO Na2O K2O".split()
TRACE = "Rb Sr Y Zr Nb Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta Pb Th U".split()
NUMBER = r"-?\d+\.\d+"


def direct(path, key):
    source, = [r for r in read_csv(SEARCH/"originals.csv") if r["id"] == key]
    data = path.read_bytes()
    if len(data) != int(source["bytes"]) or sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"Check source edition {key}")
    return data


def extract_text(data):
    return check_output(["pdftotext", "-layout", "-", "-"], input=data).decode()


def supplement(path):
    direct(path, "QD")
    files = read_csv(SEARCH/"alloway-files.csv")
    texts = {}
    with ZipFile(path) as z:
        if sorted(z.namelist()) != [k["file"] for k in files]:
            raise ValueError("Review Mendeley supplement contents")
        for k, item in enumerate(files, 1):
            b = z.read(item["file"])
            if f"SI Table {k}" not in item["file"] or sha256(b).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed SI Table {k}")
            if k in (1, 2, 4):
                texts[k] = extract_text(b)
    return texts


def ages(pages):
    """Deconvolve the implied first bed, using every dated sample separately."""
    ages = re.findall(r"((?:UCIAMS|CAMS)-\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)", pages[14])
    beds = [tuple(map(int, z)) for z in re.findall(
        r"LTT-(\d+)\s+(\d+)-(\d+)\s+(\d+)", pages[13])]
    if len(ages) != 23 or len(beds) != 26 or beds[0] != (1, 6, 9, 3):
        raise ValueError("Wrong tables or unexpected LTT-1 entry")
    previous = 0
    for index, (k, top, bottom, thick) in enumerate(beds, 1):
        if index != k or bottom-top != thick or thick <= 0 or top < previous:
            raise ValueError("Check order and thickness of tephra entries")
        previous = bottom
    for ref, a, b, x, y in ages:
        top, bottom, without_top, without_bottom = map(int, (a, b, x, y))
        if any(l < bottom and r > top for k, l, r, _ in beds):
            raise ValueError("Dated horizon overlaps a bed")
        if top < beds[0][2] or bottom-top != 1 or without_bottom-without_top != 1:
            raise ValueError("Unexpected sample interval")
        other = [v for k, l, r, v in beds if r <= top and k != 1]
        yield dict(lab=ref, n_other_ash_layers=len(other),
                   all_ash_shift_cm=top-without_top, other_ash_total_cm=sum(other),
                   implied_first_cm=top-without_top-sum(other))


def moments(group, elements, values):
    for j, code in enumerate(elements):
        row = [v[j] for v in values if v[j] is not None]
        if len(row) < 2:
            continue
        x = [int(Decimal(v)*100) for v in row]
        if any(v != Decimal(t)*100 for v, t in zip(x, row, strict=True)):
            raise ValueError("Review composition precision")
        yield dict(group=group, component=code, n=len(x), sum_centipercent=sum(x),
                   sum_squared_centipercent=sum(v*v for v in x))


def trace_crosscheck(texts):
    def table(k):
        rows = re.findall(r"(12-01-[12]-\d+) +([^\n]+)", texts[k])
        lookup = {name: re.findall(NUMBER, raw) for name, raw in rows}
        if len(lookup) != len(rows) or len(rows) != 47:
            raise ValueError("Unexpected LTT-1 trace record count")
        if lookup["12-01-1-01"][0] != "76.00":
            raise ValueError("Changed internal standard")
        lookup["12-01-1-01"].pop(0)
        return lookup

    a, b = table(2), table(4)
    if set(a) != set(b) or any(len(v) != len(TRACE) for v in a.values()):
        raise ValueError("Trace identifiers or widths changed")
    blanks = {}
    for key, row in a.items():
        if row == b[key]:
            continue
        candidates = [TRACE[j] for j, v in enumerate(row)
                      if v == "0.00" and row[:j]+row[j+1:] == b[key]]
        if len(candidates) != 1:
            raise ValueError("Inspect the trace table disagreement")
        blanks[key], = candidates
    return dict(ids=len(a), components=len(TRACE), nonblank_matches=len(a)*len(TRACE)-len(blanks),
                table_2_zero_table_4_blank=blanks)


def reference_material(text):
    """The independent population consists of the published 17 groups."""
    t = text.split("ALL CHAITEN")[0]
    groups = read_csv(SOURCE/"reference-samples.csv")
    material = []
    inventory = []
    for i, group in enumerate(t.split("avg.")[:17]):
        rows = []
        for line in group.splitlines():
            m = re.search(r"(?:08-|10-)\d[ _]\d", line)
            if not m:
                continue
            series = groups[i]["sample_series"]
            if not line[m.start():].startswith(series):
                raise ValueError("Unexpected reference group series")
            raw = re.findall(NUMBER, line[m.start():])
            if len(raw) != 10:
                raise ValueError("Review reference row")
            rows.append(raw)
        summary = t.split("avg.")[i+1].strip().splitlines()[0]
        if summary.split()[-1] != groups[i]["n_printed"]:
            raise ValueError("Check printed n against sample inventory")
        inventory.append(dict(group=groups[i]["id"], n=len(rows), n_printed=groups[i]["n_printed"]))
        material.extend(rows)
    if len(inventory) != 17 or len(material) != 251:
        raise ValueError("Check reference aggregates")
    return inventory, material


def chemistry(text):
    body = text.split("LAGO TEO")[1].split("Pum-2-1")[0]
    if body.count("1101SC1 7-8 cm") != 2 or body.count("1101SC1 8-9 cm") != 2:
        raise ValueError("Check sample windows")
    rows = {}
    for depth, sep, n, raw in re.findall(r"12-01-([12])([/-])(\d+) +([^\n]+)", body):
        key = depth, sep, n
        v = re.findall(NUMBER, raw)
        if key in rows or len(v) != (10 if sep == "/" else 11):
            raise ValueError("Unexpected assay format")
        if sep == "/":
            v.insert(9, None)
        rows[key] = v
    if len(rows) != 70 or len(set(tuple(v) for v in rows.values())) != 70:
        raise ValueError("Unexpected LTT-1 counts")
    result = []
    for depth in ("1", "2"):
        for sep in ("/", "-"):
            subset = [v for (d, s, _), v in rows.items() if d == depth and s == sep]
            group = ("7-8" if depth == "1" else "8-9") + ("-slash" if sep == "/" else "-dash")
            result.extend(moments(group, OXIDES+["Cl", "H2O"], subset))
    inventory, reference = reference_material(text)
    result.extend(moments("reference", OXIDES+["H2O"], reference))
    return result, inventory


def publications(pages):
    """Which printed numbers can the archived assays account for?"""
    lake = pages[15].split("LTT-1 ", 1)[1].split("LTT-2 ", 1)[0].strip().splitlines()
    g = [re.findall(NUMBER, line) for line in lake]
    if len(g) != 2 or len(g[0]) != 11 or len(g[1]) != 11:
        raise ValueError("Review DR3 entries")
    printed = []
    for code, m, s in zip(OXIDES+["Cl", "Total"], *g, strict=True):
        printed.append(dict(population="LTT-1", component=code, printed_mean=m, printed_sd=s))
    both = [re.findall(NUMBER, l)[:4] for l in pages[16].split("Total", 1)[0].splitlines() if "±" in l]
    last = re.findall(NUMBER, pages[16].split("Total", 1)[1].strip().splitlines()[0])[:4]
    for item, code, (m, s, lm, ls) in zip(printed[:9]+printed[-1:], OXIDES+["Total"], both+[last], strict=True):
        if (item["printed_mean"], item["printed_sd"]) != (lm, ls):
            raise ValueError("Review LTT-1 overlap between DR3 and DR4")
        printed.append(dict(population="reference", component=code, printed_mean=m, printed_sd=s))
    return printed


def closure(records, targets):
    for target in targets:
        pool, k = target["population"], target["component"]
        group = [r for r in records if r["component"] == ("H2O" if k == "Total" else k)
                 and (r["group"] == "reference") == (pool == "reference")]
        n, s, q = (sum(int(r[j]) for r in group)
                   for j in ("n", "sum_centipercent", "sum_squared_centipercent"))
        mean = Decimal(s)/n/100
        if k == "Total":
            mean = 100-mean
        sd = (Decimal(n*q-s*s)/(n*(n-1))).sqrt()/100
        tolerance = Decimal(".005")
        delta = max(abs(mean-Decimal(target["printed_mean"])), abs(sd-Decimal(target["printed_sd"])))
        yield dict(**target, n=n, mean=f"{mean:.7f}", sd=f"{sd:.7f}",
                   rounding=("within" if delta < tolerance else "edge" if delta == tolerance else "check"))


def csv(rows):
    return csv_bytes(list(rows[0]), rows)


def recovered(dr, qd):
    pages = extract_text(direct(dr, "LT")).split("\f")
    texts = supplement(qd)
    sufficient, inventory = chemistry(texts[1])
    return {
        SOURCE/"glass-moments.csv": csv(sufficient),
        SOURCE/"glass-targets.csv": csv(publications(pages)),
        OUT/"age-check.csv": csv(list(ages(pages))),
        OUT/"assay-counts.csv": csv(inventory),
        OUT/"trace-overlap.json": json_bytes(trace_crosscheck(texts)),
    }


def run(*, dr=None, qd=None, verify=True):
    if bool(dr) != bool(qd) or (not verify and not dr):
        raise ValueError("Supply both original files to replay or regenerate")
    files = recovered(dr, qd) if dr else {}
    for path, expected in files.items():
        if verify:
            if path.read_bytes() != expected:
                raise ValueError(f"Check assay recovery at {path}")
        else:
            path.write_bytes(expected)
    values = read_csv(SOURCE/"glass-moments.csv")
    reports = read_csv(SOURCE/"glass-targets.csv")
    matches = csv(list(closure(values, reports)))
    path = OUT/"glass-closure.csv"
    if verify:
        if path.read_bytes() != matches:
            raise ValueError("Recheck original composition summaries")
    else:
        path.write_bytes(matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dr", type=Path)
    parser.add_argument("--qd", type=Path)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
