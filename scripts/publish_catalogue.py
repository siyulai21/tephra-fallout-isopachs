"""Build primary case pages and the volume index from reviewed, signed reconstruction packets."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import pandas as pd

from scripts import phase_catalogue as joint
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.publication import LABELS, MODEL
from src.empirical_isopach.visualization.deposit import read_json

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eruptions"
INDEX = CASES / "README.md"
INPUTS = ROOT / "data/inputs/README.md"
SUMMARY = ROOT / "comparisons/principal-volumes.csv"
GAP_INDEX = ("https://github.com/siyulai21/tephra-fallout-isopachs/blob/"
             "6d05b152351c63cff0a05683373be0679166427b/eruptions/README.md")
TREND_INDEX = ("https://github.com/siyulai21/tephra-fallout-isopachs/blob/"
               "a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/README.md")


def has_wrapped_archive(record):
    """Earlier editions require a wrapped packet, even if its files are missing."""
    archived = record.get("wrapped_archive", True)
    if not isinstance(archived, bool):
        raise ValueError(f"{record['slug']}: wrapped_archive must be a boolean")
    return archived


def input_page(records):
    lines = [
        "# Accepted datasets", "",
        "Use the phase CSV for publication. The reported and fitting CSVs preserve the original survey. "
        "Only the historical fitting table records a minimum as a point. Section SPS fits the lower bound. "
        "The two tables share the same site order. Where one table serves both roles, it appears once.", "",
        "The descriptions identify the source observations. Check the field evidence for "
        "incomplete sections and later beds before combining thicknesses.", "",
        "| Eruption and source observations | Download | Field evidence |", "|---|---|---|",
    ]
    for record in records:
        slug = record["slug"]
        fitting = os.path.relpath(ROOT / "data" / record["file"], INPUTS.parent)
        if source := record.get("reported_file"):
            reported = os.path.relpath(ROOT / "data" / source, INPUTS.parent)
            files = f"[Reported CSV]({Path(reported).as_posix()}) · [Fitting CSV]({Path(fitting).as_posix()})"
        else:
            files = f"[Reported and fitting CSV]({Path(fitting).as_posix()})"
        if phases := record.get("phases_file"):
            phases_path = os.path.relpath(ROOT / "data" / phases, INPUTS.parent)
            files += f" · [Phase CSV]({Path(phases_path).as_posix()})"
        case = f"../../eruptions/{slug}/README.md"
        if audit := record.get("audit"):
            folder = (ROOT / "data" / audit).parent
            audits = ROOT / "data/audits"
            page = next((p / "README.md" for p in (folder, *folder.parents)
                         if p != audits and p.is_relative_to(audits) and (p / "README.md").is_file()),
                        ROOT / "data" / audit)
            if notes := json.loads((ROOT / "data" / audit).read_bytes()).get("accounts"):
                page = ROOT / "data" / notes
            evidence = f"[Field audit](../{page.relative_to(ROOT / 'data').as_posix()})"
        else:
            evidence = f"[Inclusion flags]({case}#principal-thickness-dataset) · Source audit pending"
        info = record["presentation"]
        lines.append(f"| [{info['title']}]({case})<br>{info['target']} | {files} | {evidence} |")
    lines.extend(["", "[CSV format](../README.md#csv-schema) · [Dataset registry](../datasets.json) · "
                  "[Field audits](../audits/README.md) · [Earlier editions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/README.md)"])
    return "\n".join(lines) + "\n"


def publication_row(record, single, phases):
    """Bind downloads and both estimates to the same registered section evidence."""
    observations, meta = audited_data(record["path"])
    row = dict(eruption=record["slug"], model=MODEL, observations=len(observations.row_ids),
               input_sha256=meta["input_sha256"], source_audit_pending=not record.get("audit"),
               phase_digest=phases["digest"] if phases else None,
               contour_screen=single["screen"], terminal_rate_per_km=single["rate"],
               **joint.single_fields(single, phases))
    for score in single["scores"]:
        prefix = score["design"] + "_" + score["kind"]
        for key in ("eligible", "available", "single"):
            row[prefix + "_" + key] = score[key]
    return row


def evidence(record):
    data = "../../data/"
    source = record.get("reported_file")
    links = [f"[Reported CSV]({data}{source})"] if source else []
    label = "Fitting CSV" if source else "Reported and fitting CSV"
    links.append(f"[{label}]({data}{record['file']})")
    links.append(f"[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#{record['slug']})")
    if revision := record.get("transport_trend_revision"):
        url = (f"https://github.com/siyulai21/tephra-fallout-isopachs/tree/{revision}/"
               f"eruptions/{record['slug']}/results/angular-reach+transport-trend")
        links.append(f"[Transport-trend reconstruction]({url})")
    if audit := record.get("audit"):
        links.append(f"[Field provenance]({data}{audit})")
        if notes := read_json(ROOT / "data" / audit).get("accounts"):
            links.append(f"[Field audit and sensitivity]({data}{notes})")
        elif not has_wrapped_archive(record):
            links.append(f"[Field audit and sensitivity]({data}{Path(audit).parent.as_posix()}/README.md)")
    else:
        links.append("**Source audit pending**")
    text = " · ".join(links)
    if phases := record.get("phases_file"):
        sections = {}
        with (ROOT / "data" / phases).open(encoding="utf-8-sig", newline="") as stream:
            for bed in csv.DictReader(stream):
                key, status = bed["SectionID"], bed["SectionCompleteness"]
                if status not in {"complete", "partial"} or sections.setdefault(key, status) != status:
                    raise ValueError(f"Conflicting section coverage in {phases} at {key}")
        counts = Counter(sections.values())
        text += (f"\n\n[Phase observations]({data}{phases}) · "
                 f"[{len(sections)} sections](../../docs/NEW_ERUPTION.md#section-completeness) · "
                 f"{counts['complete']} complete, {counts['partial']} partial")
    return text


def case_page(record, row, phases, single):
    p = record["presentation"]
    slug = record["slug"]
    return f"""# {p['title']}

**{p['age']}** · {p['age_source']}

## Primary reconstruction

{joint.single_page(single, row)}
{joint.case_section(phases)}
[Volume and validation table](results/principal-volumes.csv) · [Whole-deposit contours and site predictions](../../docs/sections/{slug}.json)

## Principal thickness dataset

{evidence(record)}
"""


def index_page(records, frame):
    lines = ["# Eruption catalogue", "", f"## {LABELS[MODEL]}", "",
             f"[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) · "
             "[Download results](../comparisons/principal-volumes.csv) · "
             "[Accepted data](../data/inputs/README.md) · [Method](../docs/methods/steered-single-field.md) · "
             f"[Earlier Regional Reach maps](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c494a31a826e40affeac36cdbec86d88bb882677/eruptions/README.md) · "
             f"[Earlier gap-thinning edition]({GAP_INDEX}) · [Transport-trend edition]({TREND_INDEX})", "",
             f"**{len(frame)} eruptions · {frame.section_count.sum():,} usable sections.** "
             "The [single field](../docs/methods/section-evidence.md) targets the whole sequence. "
             "The atlas opens on the [phase map](../docs/methods/joint-sps.md) when available. If known phases are omitted, it opens the larger estimate. "
             "Never add these two estimates. See [component volumes](../comparisons/joint-volumes.csv) "
             "and [matched predictions](../comparisons/joint-scores.csv). A dash means no supported joint map. "
             "A [conditional pool](../docs/methods/known-beds.md) contributes once. A shared excess already "
             "allows for sparse beds. Unassigned excess alone has no identified sparse contribution.", "",
             "| Eruption | Sections | Minima | Single km³ | Extrapolated | Joint km³ |",
             "|---|---:|---:|---:|---:|---:|"]
    for r, row in zip(records, frame.itertuples(), strict=True):
        title = r["presentation"]["title"]
        notes = ["audit pending"] if row.source_audit_pending else []
        hint = " · **" + ", ".join(notes) + "**" if notes else ""
        root = joint.ATLAS + "#" + row.eruption
        combined = f"[{row.joint_km3:.4g}]({root}/Joint)" if pd.notna(row.joint_km3) else "—"
        if row.joint_scope:
            combined += "<br>" + row.joint_scope
        lines.append(f"| [{title} · {r['presentation']['age']}]({row.eruption}/README.md){hint} "
                     f"| {row.section_count} | {row.section_minima} | [{row.principal_volume_km3:.4g}]({root}/Single) "
                     f"| {row.section_tail_km3/row.principal_volume_km3:.1%} | {combined} |")
    return "\n".join(lines) + "\n\n"


def check_results(record, page):
    """An ignored historical replay must never become a second primary product."""
    if has_wrapped_archive(record):
        return
    results = page.parent / "results"
    other_packets = [p.parent.name for p in results.glob("*/artifacts.json") if p.parent.name != MODEL]
    other_tables = any(p.name != SUMMARY.name for p in results.glob("*-volumes.csv"))
    if other_packets or other_tables or (results / "wrapped-angular-covariance").exists():
        raise ValueError(f"Unexpected archived results for primary-only case {record['slug']}")


def build():
    """Validate the current catalogue before returning any writes."""
    records = sorted(datasets(), key=lambda r: r["slug"])
    rows, outputs = [], {}
    layers, scores = [], []
    for record in records:
        page = CASES / record["slug"] / "README.md"
        check_results(record, page)
        single = joint.load_single(record)
        phases = joint.load(record)
        row = publication_row(record, single, phases)
        rows.append(row)
        if phases:
            layers.extend(joint.field_rows(phases))
            scores.extend(dict(eruption=record["slug"], **r) for r in phases["scores"])
        primary = case_page(record, row, phases, single)
        outputs[page] = primary.rstrip() + "\n"
    frame = pd.DataFrame(rows)
    for i, record in enumerate(records):
        result = CASES / record["slug"] / "results" / SUMMARY.name
        outputs[result] = frame.iloc[[i]].to_csv(index=False, lineterminator="\n")
    outputs[SUMMARY] = frame.to_csv(index=False, lineterminator="\n")
    for name, table in (("volumes", layers), ("scores", scores)):
        outputs[SUMMARY.with_name(f"joint-{name}.csv")] = pd.DataFrame(table).to_csv(index=False, lineterminator="\n")
    outputs[INPUTS] = input_page(records)
    outputs[INDEX] = index_page(records, frame).rstrip() + "\n"
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with using_numerics("accelerated"):
        outputs = build()
    for path, content in outputs.items():
        if args.verify:
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Stale primary publication {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Checked {(len(outputs) - 5)//2} section reconstructions and their phase coverage")


if __name__ == "__main__":
    main()
