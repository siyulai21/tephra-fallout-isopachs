"""Replay the Holocene Veniaminof field-description audit. No model inputs."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import io
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/veniaminof-holocene"
AUDIT = ROOT / "data/audits/veniaminof-holocene"
PRIMARY = (
    "rdf2020_017_veniaminof-whole-rock-geochemistry.zip",
    "1680d4246d22e8fc6705b91921bc60445e34a34162ab0ea105b864364de923e3",
)
EXTERNAL = (
    "rdf2023_026_comps-large-tephra-eruptions.zip",
    "c9269e4d9c0d02ba9a2402c4e84e20a2cbdaf2f2be61eeca696aaf1379fe9c07",
)
REVIEW = "abd697bcf75548e6c7a2b86758644a64dcb4cae553bd1aee030dc13fe6b9ca45"
SOURCES = "f96cec4ac2a3ced59eb51516321fefe3a43e850767750048cb4e4d6b7d7ed740"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(blob):
    with io.StringIO(blob.decode("utf-8-sig"), newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        named = [x for x in header if x]
        require(len(named) == len(set(named)), "duplicate named field")
        # RDF 2023-26 Laser has two empty separator columns.
        empty = [j for j, x in enumerate(header) if not x]
        result = []
        for values in reader:
            require(len(values) == len(header), "ragged table")
            require(all(not values[j] for j in empty), "data in unnamed column")
            result.append({k: v for k, v in zip(header, values) if k})
        return result


def encode(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def checked(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"unexpected version of {path}")
    return data


def select(row, fields):
    return {col: row[col] for col in fields.split()}


def extract(directory):
    """Retain source text and assigned record numbers without rounding the chemistry."""
    with ZipFile(io.BytesIO(checked(directory / PRIMARY[0], PRIMARY[1]))) as z:
        raw = records(z.read("data/rdf2020-17-veniaminof-tephra-geochem-data.csv"))
        specimens = [
            dict(record=i, **select(r, (
                "SampleID AT-NUM StationID Latitude Longitude Geologist DateVisited Volcano "
                "LocationDescription SampleDescription SampleType FractionSampleWRanalysis "
                "SiO2_xrf_pct Analytical_total"
            ))) for i, r in enumerate(raw, 1)
        ]
    with ZipFile(io.BytesIO(checked(directory / EXTERNAL[0], EXTERNAL[1]))) as z:
        samples = records(z.read("data/rdf2023-26_Samples.csv"))
        stations = records(z.read("data/rdf2023-26_Stations.csv"))
        comparison = []
        for i, r in enumerate(samples, 1):
            if r["Volcano"] != "Veniaminof":
                continue
            matches = [
                (j, s) for j, s in enumerate(stations, 1)
                if r["Station ID"] == s["StationID"] and r["UniqueStnID"] == s["UID"]
            ]
            require(len(matches) == 1, f"RDF 2023-26 Samples {i} missing or duplicate station")
            j, s = matches[0]
            comparison.append(dict(sample_record=i, station_record=j, **r, **s))
        labels = []
        for method in ("EPMA", "Laser"):
            data = records(z.read(f"data/rdf2023-26_{method}.csv"))
            for i, r in enumerate(data, 1):
                if r["Volcano"] != "Veniaminof":
                    continue
                labels.append(dict(
                    method=method, record=i, **select(r, "Volcano Eruption AT_num AT_num_shard"),
                    glass_SiO2=r["SiO2"] if method == "EPMA" else "",
                ))
    return {
        "specimens.csv": encode(specimens), "references.csv": encode(comparison),
        "analytic-identifiers.csv": encode(labels),
    }


# Numeric dimensions in source order. The regular expression locates text only.
# Manual roles are keyed to the fixed one-based data record. The same part key
# in several descriptions refers to one portion of the same local package.
ROLES = {
    1: "clast.maximum clast.average",
    2: "", 3: "",
    4: "bed part.upper part.lower clast.maximum",
    5: "bed part.upper part.lower clast.maximum",
    6: "bed part.upper clast.maximum clast.typical part.lower clast.axes",
    7: "part.upper-zone clast.maximum clast.average bed",
    8: "part.basal-zone clast.maximum bed",
    9: "part.upper-A bed clast.tan-maximum clast.black-maximum clast.lapilli",
    10: "part.lower-C bed bed clast.pumice-maximum clast.black-maximum",
    11: "bed clast.maximum",
    12: "bed clast.tan-maximum clast.tan-average clast.black-maximum clast.black-average",
    13: "bed clast.tan-maximum clast.tan-average clast.black-maximum clast.black-average",
    14: "bed clast.maximum clast.average",
    15: "bed part.upper part.lower",
    16: "bed part.upper clast.brown-maximum part.lower clast.black-maximum",
    17: "bed part.upper part.lower",
    18: "bed",
    19: "bed clast.maximum",
    20: "bed clast.maximum",
    21: "", 22: "", 23: "clast.maximum", 24: "", 25: "",
    26: "part.upper bed",
    27: "part.middle-lower bed",
    28: "part.basal bed part.basal",
    29: "part.coarse bed",
    30: "bed clast.range",
    31: "part.middle bed part.basal part.middle part.dark part.top part.middle",
    32: "part.middle bed part.basal part.middle part.dark part.top part.middle",
    33: "part.dark bed part.basal part.middle part.dark part.top",
    34: "part.top bed part.basal part.middle part.dark part.top part.top",
    35: "part.top bed part.basal part.middle part.dark part.top part.top",
    36: "bed",
    37: "bed part.lower",
    38: "part.upper bed part.upper part.lower",
    39: "bed", 40: "bed", 41: "bed", 42: "bed", 43: "bed",
    44: "bed clast.maximum clast.average part.lower-clean part.upper-reworked",
    45: "bed clast.maximum",
    46: "bed", 47: "bed",
    48: "bed context.basal-zone",
    49: "part.upper bed part.lower part.upper",
    50: "bed clast.range",
    51: "bed clast.a-axis",
    52: "",
    53: "bed clast.maximum",
    54: "bed part.upper part.lower clast.maximum",
    55: "bed context.soil",
    56: "bed context.ambiguous context.parting-maximum",
    57: "bed part.upper",
    58: "bed.up-to",
    59: "",
    60: "bed.at-least clast.maximum",
    61: "",
}

NUMBER = r"\d+(?:\.\d+)?"
SIZE = re.compile(rf"({NUMBER}(?:[–-]{NUMBER}| x {NUMBER} x {NUMBER})?) (cm|mm)\b")


def dimensions(row):
    i = int(row["record"])
    text = row["SampleDescription"]
    hits = list(SIZE.finditer(text))
    labels = ROLES[i].split()
    require(len(labels) == len(hits), f"unmatched dimensions in record {i}")
    # A unit token alone is not a numerical measurement (record 60).
    unmatched = re.findall(r"\b(?:cm|mm)\b", SIZE.sub("", text), re.I)
    require(unmatched == (["cm"] if i == 60 else []), f"unexamined unit in record {i}")
    for j, (hit, role) in enumerate(zip(hits, labels), 1):
        size, unit = hit.groups()
        kind, _, detail = role.partition(".")
        yield dict(record=i, mention=j, offset=hit.start(), literal=hit.group(),
                   role=kind, detail=detail, magnitude=size, units=unit)


def endpoints(d):
    """Literal numeric endpoints in cm. Interpret one-sided wording separately."""
    require(d["units"] == "cm" and d["role"] in {"bed", "part"}, "not a layer")
    parts = [Decimal(x) for x in re.split("[–-]", d["magnitude"])]
    require(len(parts) in {1, 2} and 0 < parts[0] <= parts[-1], "incorrect endpoint order")
    return parts[0], parts[-1]


def unique(values):
    return "|".join(dict.fromkeys(values))


def limits(main):
    if not main:
        return {"form": "none", "reported_cm": "", "lower_cm": "", "upper_cm": ""}
    low, high = endpoints(main)
    if main["detail"] == "up-to":
        # No unique interval. Keep both numbers of the stated maximum together.
        form, low, high = "variable-maximum", "", ""
    elif main["detail"] == "at-least":
        form, high = "minimum", ""
    else:
        require(not main["detail"], "unhandled wording")
        form = "value" if low == high else "range"
    return dict(form=form, reported_cm=main["magnitude"], lower_cm=low, upper_cm=high)


def part_check(main, parts, assumption):
    """Diagnostic sum of deduplicated widths if the author appears to list all parts."""
    require(bool(parts) == (assumption != "none"), "component declaration disagrees")
    result = dict(portions="|".join(f"{k}={d['magnitude']}" for k, d in parts.items()),
                  sum_low_cm="", sum_high_cm="", partition_check=assumption)
    if assumption != "partition":
        return result
    low, high = endpoints(main)
    a = sum(endpoints(x)[0] for x in parts.values())
    b = sum(endpoints(x)[1] for x in parts.values())
    if a > high:
        check = "excess"
    elif b < low:
        check = "shortfall"
    elif (a, b) == (low, high):
        check = "matches"
    else:
        check = "overlap-only"
    result.update(sum_low_cm=a, sum_high_cm=b, partition_check=check)
    return result


def summarize(rows, review):
    first, last = int(review["first"]), int(review["last"])
    key = f"R{first:02}"
    require([int(r["record"]) for r in rows] == list(range(first, last+1)), "record shift")
    require(len({(r["Longitude"], r["Latitude"], r["SampleType"])
                 for r in rows}) == 1, f"mixed material or position in {key}")
    require(review["components"] in {"none", "partial", "partition"}, "unknown partition")
    marks = []
    local = {}
    for row in rows:
        for d in dimensions(row):
            tag = f"{d['record']}.{d['mention']}"
            repeated = ""
            if d["role"] in {"part", "bed"}:
                role = (d["role"], d["detail"])
                if role in local:
                    previous, repeated = local[role]
                    require(endpoints(d) == endpoints(previous), f"differing {role} in {key}")
                else:
                    local[role] = d, tag
            marks.append(dict(package=key, **d, repeats_depth=repeated))
    beds = [d for (k, _), (d, _) in local.items() if k == "bed"]
    parts = {tag: d for (k, tag), (d, _) in local.items() if k == "part"}
    require(len(beds) <= 1, f"multiple depths in {key}")
    main = beds[0] if beds else None
    flow = rows[0]["SampleType"] == "Pyroclastic Flow"
    require(flow == (review["qualification"] == "flow"), f"material inconsistency in {key}")
    require(not flow or not local, "flow in fall list")
    require(all(any(int(r["record"]) == d["record"] and d["role"] == "bed" for d in marks)
                for r in rows) if main else not parts, f"unlinked thickness in {key}")
    silica = [Decimal(x["SiO2_xrf_pct"]) for x in rows]
    sample = rows[0]
    summary = dict(
        package=key, records=unique(r["record"] for r in rows),
        stations=unique(r["StationID"] for r in rows),
        samples=unique(r["SampleID"] for r in rows),
        latitude_nad83=sample["Latitude"], longitude_nad83=sample["Longitude"],
        material=sample["SampleType"], local_unit=review["local_unit"],
        connection=review["connection"], qualification=review["qualification"],
        **limits(main), **part_check(main, parts, review["components"]),
        silica_min_pct=min(silica), silica_max_pct=max(silica),
    )
    return summary, marks


def links(rows, comparison):
    result = []
    for r in comparison:
        same = [q for q in rows if q["StationID"] == r["StationID"]]
        matches = [q for q in rows if q["SampleID"] == r["Sample ID"]]
        by_at = [q for q in rows if q["AT-NUM"] and q["AT-NUM"] == r["AT_num"]]
        require(matches == by_at and len(matches) <= 1 and all(q in same for q in matches),
                "inconsistent sample keys")
        require(r["Datum"] == "NAD83", "unexpected datum")
        for q in same:
            require(all(q[k] == r[k] for k in ("Latitude", "Longitude")),
                    f"conflicting location for {q['StationID']}")
        result.append(dict(
            record_26=r["sample_record"], eruption=r["Eruption"], sample=r["Sample ID"],
            lab_key=r["AT_num"], default_position=r["IsDefault"],
            same_station_20=unique(q["record"] for q in same),
            same_sample_and_lab_key_20=unique(q["record"] for q in matches),
        ))
    return result


def analytical_links(rows, comparison, labels):
    """Exact lab keys only. These are descriptive spot medians, not a source classifier."""
    result = []
    groups = {}
    for r in labels:
        groups.setdefault((r["method"], r["AT_num"], r["Eruption"]), []).append(r)
    for (method, code, eruption), group in groups.items():
        samples = [r for r in comparison if r["AT_num"] == code]
        fields = [r for r in rows if r["AT-NUM"] == code]
        require(code and len(fields) <= 1 and len(samples) <= 1, "ambiguous lab key")
        rec = [int(r["record"]) for r in group]
        require(rec == list(range(min(rec), 1+max(rec))), "noncontiguous analytical group")
        silica = [Decimal(r["glass_SiO2"]) for r in group if r["glass_SiO2"]]
        require(len(silica) == (len(group) if method == "EPMA" else 0), "analytical method mix")
        result.append(dict(
            method=method, first=rec[0], last=rec[-1], n_rows=len(rec), code=code,
            analytical_label=eruption, register_label=unique(r["Eruption"] for r in samples),
            register_record_26=unique(r["sample_record"] for r in samples),
            same_lab_key_record_20=unique(r["record"] for r in fields),
            same_lab_key_sample_20=unique(r["SampleID"] for r in fields),
            whole_rock_SiO2_pct=unique(r["SiO2_xrf_pct"] for r in fields),
            glass_SiO2_min=min(silica) if silica else "",
            glass_SiO2_median=median(silica) if silica else "",
            glass_SiO2_max=max(silica) if silica else "",
        ))
    return result


def inventory(source=SOURCE, audit=AUDIT):
    rows = records((source / "specimens.csv").read_bytes())
    comparison = records((source / "references.csv").read_bytes())
    labels = records((source / "analytic-identifiers.csv").read_bytes())
    groups = records(checked(audit / "review.csv", REVIEW))
    require(len(rows) == len(ROLES) == len({r["SampleID"] for r in rows}) == 61, "sample count")
    require(all(r["Volcano"] == "Veniaminof" for r in rows + comparison), "wrong volcano")
    require(len(comparison) == 4, "comparison coverage")
    selected = [n for r in groups for n in range(int(r["first"]), int(r["last"])+1)]
    require(selected == list(range(1, len(rows)+1)), "gaps, overlaps or reordered reviews")
    packages, dimensions = [], []
    for r in groups:
        unit, marks = summarize(rows[int(r["first"])-1:int(r["last"])], r)
        packages.append(unit)
        dimensions.extend(marks)
    return {
        "dimensions.csv": encode(dimensions),
        "packages.csv": encode(packages),
        "cross-release.csv": encode(links(rows, comparison)),
        "analytical-links.csv": encode(analytical_links(rows, comparison, labels)),
    }


def compare(folder, files, write=False):
    for name, data in files.items():
        path = folder / name
        if write:
            path.write_bytes(data)
        else:
            require(path.read_bytes() == data, f"changed table {path}")


def verify_sources(folder):
    digest = checked(folder / "extracts.sha256", SOURCES).decode().splitlines()
    entries = {line.split()[1]: line.split()[0] for line in digest}
    for key in ("specimens.csv", "references.csv", "analytic-identifiers.csv"):
        checked(folder / key, entries[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path,
                        help="folder with the original two DGGS ZIPs for source-level replay")
    parser.add_argument("--write", action="store_true", help="regenerate instead of verifying")
    args = parser.parse_args()
    if args.archives:
        files = extract(args.archives)
        files["extracts.sha256"] = "".join(
            f"{sha256(data).hexdigest()}  {key}\n" for key, data in files.items()
        ).encode()
        compare(SOURCE, files, args.write)
    verify_sources(SOURCE)
    tables = inventory()
    compare(AUDIT, tables, args.write)
    for name, raw in tables.items():
        print(f"{len(records(raw))} records in {name}")


if __name__ == "__main__":
    main()
