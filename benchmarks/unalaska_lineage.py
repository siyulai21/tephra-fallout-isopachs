"""Audit analytical identities separately from tephra attribution in DGGS RDF 2026-12."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import re

from benchmarks.unalaska_holocene_sources import MANIFEST, csv_bytes, digest, read, verify

OUT = Path(__file__).resolve().parents[1] / "data/audits/unalaska-holocene/identities"
META = "ATNumber Date SampleID PopulationID GroupID PointID MethodID".split()
ELEMENTS = "SiO2 TiO2 Al2O3 FeOT MnO MgO CaO Na2O K2O P2O5 Cl".split() + ["Original Total"]


def compact(x):
    return "".join(x.split()).upper()


def lab(x):
    value = compact(x)
    if not value:
        return ""
    match = re.fullmatch(r"AT-?([0-9]+)", value)
    if not match:
        raise ValueError(f"Unrecognized AT number {x!r}")
    return "AT-" + match.group(1)


def specimen(x):
    # Preserve punctuation and leading zeros, with one separately visible
    # sensitivity for hyphens. Do not guess at prefixes or repair dates.
    return compact(x)


def unhyphenated(x):
    return specimen(x).replace("-", "")


def unique_index(rows, key, convert):
    answer = {}
    for r in rows:
        k = convert(r[key])
        if not k:
            continue
        if k in answer:
            raise ValueError(f"Two register rows normalize to {key} {k!r}")
        answer[k] = r
    return answer


def point(row):
    return tuple((lab if key == "ATNumber" else compact)(row[key]) for key in META)


def chemistry(row):
    # Compare all decimal values at input precision. No tolerance, averaging,
    # censored fills or treating an unreported Cl value as a zero.
    result = tuple(Decimal(row[k]) if row[k].strip() else None for k in ELEMENTS)
    if any(x is not None and not x.is_finite() for x in result) or None in result[:10] or result[-1] is None:
        raise ValueError("Missing or invalid oxide or total")
    return result


def split_rows(rows, func):
    groups = defaultdict(list)
    for r in rows:
        groups[func(r)].append(r)
    return groups


def collisions(rows):
    """Union of two pair sets. Never deduplicate one before computing the other."""
    flags = defaultdict(set)
    for name, func in (("point", point), ("chemistry", chemistry)):
        for peers in split_rows(rows, func).values():
            for a, b in combinations(sorted(int(r["row"]) for r in peers), 2):
                flags[(a, b)].add(name)
    return flags


def classify(field, archive, at):
    if not at:
        return "no AT number"
    if field and archive:
        return "agree" if field["row"] == archive["row"] else "contradiction"
    if field:
        return "field only"
    return "AT only" if archive else "neither"


def metadata(source, field):
    return {(compact(r[field]), r["Date"]) for r in read(source)}


def presence(table, row):
    m = compact(row["MethodID"])
    if (m, row["Date"]) in table:
        return "method and date"
    return "different date" if any(k == m for k, _ in table) else "no method"


def nn(row):
    return int(row["row"]) if row else ""


def ids(rows):
    return " ".join(str(i) for i in sorted(nn(r) for r in rows))


def means(rows):
    counts = Counter(compact(r["PopulationID"]) or "unlabelled" for r in rows)
    average = sum(Fraction(r["SiO2"]) for r in rows) / len(rows)
    return dict(
        n=len(rows), populations=dict(sorted(counts.items())), silica_wt_pct=format(float(average), ".6f")
    )


def consequences(rows, flags):
    # A transparent perturbation at the named specimen level. The first
    # record in worksheet order represents each vector, purely as a control.
    suspect = {i for pair, tags in flags.items() if "chemistry" in tags for i in pair}
    result = []
    for label, group in sorted(split_rows(rows, lambda r: specimen(r["SampleID"])).items()):
        if not any(nn(r) in suspect for r in group):
            continue
        vectors = split_rows(group, chemistry)
        keep = [min(v, key=nn) for v in vectors.values()]
        result.append(
            dict(
                specimen=label,
                all_rows=means(group),
                one_per_vector=means(keep),
                row_ids=ids(group),
                selected_ids=ids(keep),
            )
        )
    return result


def audit(rows, samples, layers, conditions, standards):
    sx = unique_index(samples, "SampleID", specimen)
    hx = unique_index(samples, "SampleID", unhyphenated)
    ax = unique_index(samples, "ATNumber", lab)
    lx = defaultdict(list)
    for r in layers:
        for token in r["stratlayer_sample"].split(","):
            if specimen(token):
                lx[specimen(token)].append(r)
    table = []
    by_row = {nn(r): r for r in rows}
    if len(by_row) != len(rows):
        raise ValueError("Duplicated native row")
    graph = defaultdict(set)
    inverse = defaultdict(set)
    for r in rows:
        s, a = specimen(r["SampleID"]), lab(r["ATNumber"])
        if not s:
            raise ValueError("Empty field identifier")
        if a:
            graph[s].add(a)
            inverse[a].add(s)
        sr, ar, hr = sx.get(s), ax.get(a), hx.get(unhyphenated(s))
        both = bool(a and sr and sr["ATNumber"] == r["ATNumber"] and sr["SampleID"] == r["SampleID"])
        table.append(
            dict(
                epma_row=nn(r),
                sample=r["SampleID"],
                at=r["ATNumber"],
                session=r["MethodID"],
                literal_pair=both,
                relation=classify(sr, ar, a),
                sample_row=nn(sr),
                at_row=nn(ar),
                layers_by_sample=ids(lx[s]),
                layers_by_at=ids(lx[specimen(ar["SampleID"])]) if ar else "",
                unhyphenated_row=nn(hr),
                unhyphenated_relation=classify(hr, ar, a),
                conditions=presence(conditions, r),
                standards=presence(standards, r),
            )
        )
    flags = collisions(rows)
    pairs = []
    for (i, j), tags in sorted(flags.items()):
        a, b = by_row[i], by_row[j]
        keys = [k for k, xa, xb in zip(META, point(a), point(b), strict=True) if xa != xb]
        pairs.append(
            dict(
                row_a=i,
                row_b=j,
                sample_a=a["SampleID"],
                sample_b=b["SampleID"],
                match=" and ".join(sorted(tags)),
                differing_point_fields=" ".join(keys),
                silica_a=a["SiO2"],
                silica_b=b["SiO2"],
            )
        )
    report = dict(
        n_spots=len(rows),
        raw_pairs=sum(r["literal_pair"] for r in table),
        relation=Counter(r["relation"] for r in table),
        without_field_hyphens=Counter(r["unhyphenated_relation"] for r in table),
        field_with_multiple_at={k: sorted(v) for k, v in graph.items() if len(v) > 1},
        at_with_multiple_fields={k: sorted(v) for k, v in inverse.items() if len(v) > 1},
        conditions=Counter(r["conditions"] for r in table),
        standards=Counter(r["standards"] for r in table),
        pairs=Counter(r["match"] for r in pairs),
        repeated_composition_effect=consequences(rows, flags),
    )
    return table, pairs, report


def disputed(rows):
    # Direct comparison within registry g and ag, and within each recorded
    # analytical method. This does not choose either conflicting identifier.
    targets = {"15MKJRS504G", "15MKJRS504AG"}
    subset = [
        r for r in rows if specimen(r["SampleID"]) in targets or lab(r["ATNumber"]) in {"AT-3627", "AT-3634"}
    ]
    groups = split_rows(
        subset, lambda r: (specimen(r["SampleID"]), lab(r["ATNumber"]), r["MethodID"], r["Date"])
    )
    result = []
    for (s, a, m, d), group in sorted(groups.items()):
        values = [Decimal(r["SiO2"]) for r in group]
        result.append(
            dict(
                sample=s,
                at=a,
                method=m,
                serial_day=d,
                n=len(group),
                rows=ids(group),
                low=min(values),
                high=max(values),
            )
        )
    return result


def build():
    verify()
    rows = read("epma")
    table, pairs, report = audit(
        rows,
        read("samples"),
        read("layers"),
        metadata("analytical-conditions", "MethodID"),
        metadata("epma-standards", "Method"),
    )
    files = {
        "spots.csv": csv_bytes(table),
        "pairs.csv": csv_bytes(pairs),
        "horizons.csv": csv_bytes(disputed(rows)),
    }
    report["input_manifest_sha256"] = MANIFEST
    report["sha256"] = {k: digest(v) for k, v in files.items()}
    files["checks.json"] = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--write", action="store_true", help="Rebuild analytical links, leaving source tables intact"
    )
    args = ap.parse_args()
    files = build()
    for name, content in files.items():
        target = OUT / name
        if args.write:
            OUT.mkdir(exist_ok=True, parents=True)
            target.write_bytes(content)
        elif content != target.read_bytes():
            raise SystemExit(f"Unalaska analytical identity check failed for {name}")
    doc = json.loads(files["checks.json"])
    print(doc["n_spots"], "spot records", doc["relation"], doc["pairs"])


if __name__ == "__main__":
    main()
