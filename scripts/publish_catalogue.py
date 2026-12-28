"""Build primary case pages and the volume index from reviewed, signed reconstruction packets."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.release_artifacts import RELEASE
from scripts import phase_catalogue as joint
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.publication import LABELS, MODEL
from src.empirical_isopach.publication.packet import identity, verified, verified_volumes
from src.empirical_isopach.publication.pages import bends, caution, fmt, performance, volume_note
from src.empirical_isopach.publication.validation import folds, summarize
from src.empirical_isopach.thickness_area.estimates import FAMILIES
from src.empirical_isopach.visualization.deposit import direction_note, read_json
from src.empirical_isopach.visualization.deposit_field import digest
from src.empirical_isopach.visualization.style import case_summary

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eruptions"
INDEX = CASES / "README.md"
INPUTS = ROOT / "data/inputs/README.md"
ARCHIVE_HEADING = "## Wrapped angular covariance archive"
SUMMARY = ROOT / "comparisons/principal-volumes.csv"
ATLAS_URL = RELEASE + "three-scale-atlas.pdf"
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


def split_archive(page):
    """Require an unambiguous boundary before changing a mixed-edition page."""
    before, after = page.split(f"\n{ARCHIVE_HEADING}\n")
    return before + "\n", ARCHIVE_HEADING + "\n" + after


def input_page(records):
    lines = [
        "# Accepted datasets", "",
        "Use the phase register for the [primary single and joint SPS fits]"
        "(../../docs/methods/section-evidence.md). Minima initialize the shape at threshold and "
        "contribute an exceedance probability in the conditional update.", "",
        "Reported and fitting CSVs reproduce the signed source survey. Only this survey keeps "
        "the point convention for minima throughout fitting. "
        "The two tables share the same site order. Where one table serves both roles, it appears once.", "",
        "The mapped fallout identifies the source survey target. Check the field evidence for "
        "incomplete sections and later beds before combining thicknesses.", "",
        "| Eruption and mapped fallout | Download | Field evidence |", "|---|---|---|",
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


def folder_for(record):
    return CASES / record["slug"] / "results" / MODEL


def reviewed_identity(folder, record, meta, review):
    # A later implementation can replay an unchanged, explicitly reviewed packet.
    # Resuming a fit still requires the current engine and matching observations.
    if digest(folder / "artifacts.json") != review["artifacts_sha256"]:
        raise ValueError(f"Unreviewed reconstruction for {record['slug']}")
    edition = identity(record["path"], meta, record["name"])
    edition["engine_sha256"] = read_json(folder / "artifacts.json")["identity"]["engine_sha256"]
    return edition


def read_reviews(records):
    with (CASES / "map-reviews.csv").open(encoding="utf-8") as stream:
        notes = list(csv.DictReader(stream))
    reviews = {r["eruption"]: r for r in notes}
    if len(reviews) != len(notes) or set(reviews) != {r["slug"] for r in records}:
        raise ValueError("Expected one signed review per eruption")
    return reviews


def checked(record, review):
    """Reject stale maps, changed survey rows, wrong test sets and unreviewed grids."""
    slug, path = record["slug"], record["path"]
    folder = folder_for(record)
    data, meta = audited_data(path)
    edition = reviewed_identity(folder, record, meta, review)
    if not verified(folder, edition) or not verified_volumes(folder, folder / "volume-methods"):
        raise ValueError(f"Primary receipt mismatch for {slug}")
    report, deposit, support = (read_json(folder / f"{k}.json") for k in ("report", "deposit", "support"))
    if (deposit["presentation"] != record["presentation"] or report["training_rows"] != data.row_ids.tolist()
            or report["observations"] != len(data.xy) or report["conditional_interval95_km3"] is not None
            or support["model"] != MODEL or review["eruption"] != slug or not review["review"].strip()
            or any(deposit[k] != src[k] for src in (support, review)
                   for k in ("input_sha256", "median_grid_sha256"))):
        raise ValueError(f"Check observations, map scope and geological review for {slug}")
    check_folds(folder, path, data, meta, slug, report)
    return report, deposit, support


def check_folds(folder, path, data, meta, slug, report):
    scores = pd.read_csv(folder / "folds.csv")
    frame, groups = folds(path, data, meta, slug, signed=scores)
    if groups != read_json(folder / "partitions.json"):
        raise ValueError(f"Training or withheld IDs changed for {slug}")
    summary = summarize(frame)
    if summary.keys() != report["validation"].keys():
        raise ValueError(f"Missing prediction design for {slug}")
    for design, stats in summary.items():
        for k, value in stats.items():
            saved = report["validation"][design][k]
            if saved != value and (None in (saved, value) or not np.isclose(saved, value, rtol=1e-8, atol=1e-10)):
                raise ValueError(f"Fold summary mismatch for {slug} {design} {k}")


def row_for(record, report, deposit, support, review):
    table = pd.read_csv(folder_for(record) / "volume-methods/volume-methods.csv")
    volume = table.query("selected_band").set_index("method")
    t = deposit["terminal"]
    primary = table.query("principal")
    if t and (t["method"] != joint.SEGMENTED or list(primary.method) != [t["method"]]
              or t["screen"] != primary.screen.iloc[0]
              or not np.isclose(t["volume_km3"], primary.volume_km3.iloc[0], rtol=1e-10, atol=0)):
        raise ValueError(f"Missing or stale segmented estimate for {record['slug']}")
    q25, centre, q75 = deposit["thickness_band"]["volumes_km3"]
    if (not volume.index.is_unique or not (q25 <= centre <= q75 and centre == deposit["median_map_volume_km3"])
            or not np.isclose(volume.loc["whole-Earth integration", "volume_km3"], centre, rtol=1e-9, atol=0)
            or not (volume.input_sha256 == deposit["input_sha256"]).all()):
        raise ValueError(f"Inconsistent volumes for {record['slug']}")
    gap = support["largest_gap"]
    row = dict(eruption=record["slug"], model=MODEL, observations=report["observations"],
               input_sha256=deposit["input_sha256"], median_grid_sha256=deposit["median_grid_sha256"],
               survey_volume_km3=t["volume_km3"] if t else None,
               terminal_cm=t["outer_cm"] if t else None, terminal_ranks=t["ranks"] if t else None,
               terminal_rate_per_km=t["rate_per_km"] if t else None,
               mapped_core_km3=t["mapped_core_km3"] if t else None, tail_km3=t["distal_km3"] if t else None,
               one_octave_km3=t["one_octave_km3"] if t else None,
               median_map_km3=centre, q25_map_km3=q25, q75_map_km3=q75,
               contour_screen=volume.loc[FAMILIES[0], "screen"], gap_start_deg=gap["start_deg"],
               gap_width_deg=gap["width_deg"], gap_km3=gap["gap_km3"], gap_volume_fraction=gap["fraction"],
               mapped_fallout=record["presentation"]["target"], source_audit_pending=not record.get("audit"),
               review=review, warnings=caution(deposit, report),
               map_numerics_passed=deposit["integration_passed"] and deposit["thickness_band"]["passed"],
               fit_checks_passed=report["fit"]["numerical_checks_passed"] and
               all(block["checks"] for block in report["validation"].values()))
    row.update({f"grid_peak_{k}": v for k, v in support["grid_peak"].items()})
    for law in FAMILIES:
        row[law.lower().replace("-", "_").replace(" ", "_") + "_km3"] = volume.loc[law, "volume_km3"]
    row.update(phase_steering=report["fit"]["steered"]["transport"],
               narrow_crest=report["fit"]["steered"]["narrow_crest"],
               steered_minimum_support=report["fit"]["steered"]["minimum_support"])
    for design in ("geographic", "quadrants", "distal"):
        block = report["validation"].get(design, {})
        for group in ("measured", "minimum", "upper", "interval"):
            row[f"{design}_{group}_n"] = block.get(group)
            row[f"{design}_{group}_negative_log_score"] = block.get(group + "_nll")
        row[f"{design}_measured_coverage95"] = block.get("coverage95")
        row[f"{design}_measured_absolute_log_error"] = block.get("measured_absolute_log_error")
        row[f"{design}_radial_folds"] = block.get("radial_folds")
    for prefix, key in (("displayed", "geometry"), ("thin", "thin_geometry")):
        geometry = support[key]
        for k in ("levels", "resolved_levels", "loops", "multi_loop_levels"):
            row[f"{prefix}_{k}"] = geometry[k]
        for flag, counts in geometry["by_scale"]["2pct"].items():
            for k in ("bends", "levels"):
                row[f"{prefix}_{flag}_{k}"] = counts[k]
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


def case_page(record, row, report, deposit, support, phases, single):
    p = record["presentation"]
    screen = row["contour_screen"]
    law_note = ("There are too few consecutive supported contours for the three extrapolations."
                if screen == "insufficient evidence" else
                f"The three alternatives use the **{screen}** contour selection. "
                "They illustrate sensitivity to assumptions beyond the survey.")
    home = f"results/{MODEL}"
    volumes = home + "/volume-methods"
    outer = deposit["outer_contour"]
    peak = support["grid_peak"]
    location = ("at the vent" if not peak["radius_km"] else
                f"{peak['radius_km']:.3g} km from the vent at {peak['bearing_deg']:.1f}° clockwise from north")
    warning = (" **" + row["warnings"] + "**") if row["warnings"] else ""
    return f"""# {p['title']}

{case_summary(p)}

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

{joint.single_page(single, row)}
{joint.case_section(phases)}
## Source survey comparison

[Open the survey map]({joint.ATLAS}#{record['slug']}/Survey) · {row['mapped_fallout']}

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[{LABELS[MODEL]}](../../docs/methods/steered-single-field.md)** · {row['observations']} observations · {volume_note(deposit).rstrip()}

{evidence(record)}

{row['review']}{warning}

![{p['title']} at full, proximal and intermediate scales]({home}/deposit.png)

The {outer['level_cm']:g} cm outer contour encloses {outer['inside']} of {outer['accepted_rows']} accepted records. {direction_note(support).splitlines()[0]}

### Geometry and prediction

The median grid peaks at {peak['cm']:.3g} cm {location}. The nearest accepted site is {peak['nearest_km']:.3g} km from this peak. Check the [station predictions]({home}/sites.csv) before interpreting a maximum between sites.

{bends(support)}

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts]({home}/support.json) · [Each contour and its field support]({home}/README.md#shape-and-field-support)

{performance(report)}

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions]({home}/folds.csv) · [Fit diagnostics]({home}/report.json) · [Map checks]({home}/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| {fmt(row['median_map_km3'], '.4g')} | {fmt(row['multi_segment_exponential_km3'], '.4g')} | {fmt(row['power_law_km3'], '.4g')} | {fmt(row['weibull_km3'], '.4g')} |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to {fmt(row['q25_map_km3'])} and {fmt(row['q75_map_km3'])} km³. The model supplies no joint volume interval. {law_note}

![Thickness and square root of area for the primary reconstruction]({volumes}/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens]({volumes}/volume-methods.csv) · [Native median grid]({home}/median-grid.npz) · [Reconstruction files]({home}/README.md)

"""


def index_page(records, frame):
    geo_absolute = frame.geographic_measured_absolute_log_error.mean()
    distal_absolute = frame.distal_measured_absolute_log_error.mean()
    lines = ["# Eruption catalogue", "", f"## {LABELS[MODEL]}", "",
             f"[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) · "
             f"[Source surveys (PDF)]({ATLAS_URL}) · [Download results](../comparisons/principal-volumes.csv) · "
             "[Accepted data](../data/inputs/README.md) · [Method](../docs/methods/steered-single-field.md) · "
             f"[Earlier Regional Reach maps](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c494a31a826e40affeac36cdbec86d88bb882677/eruptions/README.md) · "
             f"[Earlier gap-thinning edition]({GAP_INDEX}) · [Transport-trend edition]({TREND_INDEX})", "",
             f"**{len(frame)} eruptions · {frame.section_count.sum():,} usable sections.** "
             "The [single field](../docs/methods/section-evidence.md) targets the whole sequence. "
             "The atlas opens on the joint map for multiple components. A named subtotal may omit fallout. "
             "Never add these two estimates. See [component volumes](../comparisons/joint-volumes.csv) "
             "and [matched predictions](../comparisons/joint-scores.csv). A dash means no supported joint map.", "",
             "Each case also preserves the source survey with its own target, static figure, 95% coverage, "
             "geological review and sensitivity tests. Its average absolute log errors are "
             f"{geo_absolute:.3f} in spatial blocks and {distal_absolute:.3f} in the outer band.", "",
             "| Eruption | Sections | Minima | Single km³ | Extrapolated | Joint km³ |",
             "|---|---:|---:|---:|---:|---:|"]
    for r, row in zip(records, frame.itertuples(), strict=True):
        title = r["presentation"]["title"]
        notes = [s for s, show in (("audit pending", row.source_audit_pending),
                                   ("check warnings", row.warnings)) if show]
        hint = " · **" + ", ".join(notes) + "**" if notes else ""
        root = joint.ATLAS + "#" + row.eruption
        combined = f"[{row.joint_km3:.4g}]({root}/Joint)" if pd.notna(row.joint_km3) else "—"
        lines.append(f"| [{title} · {r['presentation']['age']}]({row.eruption}/README.md){hint} "
                     f"| {row.section_count} | {row.section_minima} | [{row.principal_volume_km3:.4g}]({root}/Single) "
                     f"| {row.section_tail_km3/row.principal_volume_km3:.1%} | {combined} |")
    return "\n".join(lines) + "\n\n"


def case_archive(record, page):
    """Preserve historical sections and allow new cases to start without a page."""
    if has_wrapped_archive(record):
        return split_archive(page.read_text(encoding="utf-8"))[1]
    if page.exists() and ARCHIVE_HEADING in page.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"Refusing to remove the wrapped archive for {record['slug']}")
    # A missing page must not conceal a second result packet on disk.
    results = page.parent / "results"
    other_packets = [p.parent.name for p in results.glob("*/artifacts.json") if p.parent.name != MODEL]
    if other_packets or (results / "wrapped-volumes.csv").exists() or (results / "wrapped-angular-covariance").exists():
        raise ValueError(f"Unexpected archived results for primary-only case {record['slug']}")
    return ""


def build():
    """Validate all inputs before returning any writes. Keep the historical edition intact."""
    records = sorted(datasets(), key=lambda r: r["slug"])
    reviews = read_reviews(records)
    rows, outputs = [], {}
    layers, scores = [], []
    for record in records:
        folder = folder_for(record)
        page = folder.parents[1] / "README.md"
        archive = case_archive(record, page)
        review = reviews[record["slug"]]
        report, deposit, support = checked(record, review)
        row = row_for(record, report, deposit, support, review["review"])
        single = joint.load_single(record)
        phases = joint.load(record)
        row.update(joint.single_fields(single, phases))
        rows.append(row)
        if phases:
            layers.extend(joint.field_rows(phases))
            scores.extend(dict(eruption=record["slug"], **r) for r in phases["scores"])
        primary = case_page(record, row, report, deposit, support, phases, single)
        outputs[page] = primary + archive if archive else primary.rstrip() + "\n"
    frame = pd.DataFrame(rows)
    # A missing outer band must leave a blank without changing earlier integer counts.
    for column in frame:
        if column.startswith("distal_") and column.endswith(("_n", "_radial_folds")):
            frame[column] = frame[column].astype("Int64")
    for i, record in enumerate(records):
        outputs[folder_for(record).parent / SUMMARY.name] = frame.iloc[[i]].to_csv(index=False, lineterminator="\n")
    outputs[SUMMARY] = frame.to_csv(index=False, lineterminator="\n")
    for name, table in (("volumes", layers), ("scores", scores)):
        outputs[SUMMARY.with_name(f"joint-{name}.csv")] = pd.DataFrame(table).to_csv(index=False, lineterminator="\n")
    outputs[INPUTS] = input_page(records)
    outputs[INDEX] = index_page(records, frame) + split_archive(INDEX.read_text(encoding="utf-8"))[1]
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
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Checked {(len(outputs) - 5)//2} primary reconstructions and their reviews")


if __name__ == "__main__":
    main()
