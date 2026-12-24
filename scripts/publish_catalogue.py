"""Build primary case pages and the volume index from reviewed, signed reconstruction packets."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular import has_wrapped_archive
from benchmarks.wrapped_angular.catalogue import ARCHIVE_HEADING, INPUTS, input_page, split_archive
from scripts.release_artifacts import RELEASE
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.publication import LABELS, MODEL
from src.empirical_isopach.publication.packet import FILES, identity, verified, verified_volumes
from src.empirical_isopach.publication.pages import bends, caution, fmt, packet_page, performance
from src.empirical_isopach.publication.validation import folds, summarize
from src.empirical_isopach.thickness_area.estimates import FAMILIES
from src.empirical_isopach.visualization.deposit import direction_note, publish_plate, read_json, write_json
from src.empirical_isopach.visualization.deposit_field import digest
from src.empirical_isopach.visualization.style import case_summary

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eruptions"
INDEX = CASES / "README.md"
SUMMARY = ROOT / "comparisons/principal-volumes.csv"
ATLAS_URL = RELEASE + "three-scale-atlas.pdf"
GAP_INDEX = ("https://github.com/siyulai21/tephra-fallout-isopachs/blob/"
             "6d05b152351c63cff0a05683373be0679166427b/eruptions/README.md")
TREND_INDEX = ("https://github.com/siyulai21/tephra-fallout-isopachs/blob/"
               "a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/README.md")


def folder_for(record):
    return CASES / record["slug"] / "results" / MODEL


def expanded_folder(record):
    return CASES / record["slug"] / "results" / "expanded" / MODEL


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


def expanded_fit(record, folder, *, published=False):
    """Verify the refined CSV edition and its primary fit without fitting any folds."""
    survey = record["expanded_survey"]
    path = ROOT / "data" / survey["file"]
    source = ROOT / "data" / survey["reported_file"]
    data, meta = audited_data(path)
    if fitting_bytes(source) != path.read_bytes() or meta["input_sha256"] != survey["input_sha256"]:
        raise ValueError(f"Expanded input mismatch for {source.stem}")
    meta["reported_source_sha256"] = digest(source)
    with using_numerics("accelerated"):
        expected = identity(path, meta, source.stem)
    if published:
        if survey.get("model") != MODEL or digest(folder / "artifacts.json") != survey.get("artifacts_sha256"):
            raise ValueError(f"Unreviewed expanded publication for {source.stem}")
        expected["engine_sha256"] = read_json(folder / "artifacts.json")["identity"]["engine_sha256"]
    if not verified(folder, expected) or not verified_volumes(folder, folder / "volume-methods"):
        raise ValueError(f"Expected a verified {MODEL} fit for {source.stem}")
    report, receipt, support = (read_json(folder / f"{k}.json") for k in ("report", "deposit", "support"))
    volumes = read_json(folder / "volume-methods/volume-methods.json")
    if (volumes["input_sha256"] != meta["input_sha256"] or volumes["training_rows"] != report["training_rows"]
            or not np.isclose(volumes["direct_km3"], receipt["median_map_volume_km3"], rtol=1e-10, atol=0)):
        raise ValueError(f"Expanded volume mismatch for {source.stem}")
    meta.update(catalogue_name=record["name"],
                presentation={**record["presentation"], **survey.get("presentation", {})})
    if (report["training_rows"] != data.row_ids.tolist() or report["observations"] != len(data.xy)
            or report["conditional_interval95_km3"] is not None
            or not receipt["integration_passed"] or not receipt["thickness_band"]["passed"]
            or any(receipt[k] != support[k] for k in ("model", "input_sha256", "median_grid_sha256"))
            or (published and (receipt["presentation"] != meta["presentation"]
                               or receipt["figure_sha256"] != survey["map_sha256"]))):
        raise ValueError(f"Expanded map mismatch for {source.stem}")
    check_folds(folder, path, data, meta, source.stem, report)
    return data, meta, report, receipt, support


def stage_expanded(record, fit, output):
    """Caption a verified CSV fit from its grid, retaining the numerical files verbatim."""
    data, meta, report, receipt, support = expanded_fit(record, fit)
    manifest = read_json(fit / "artifacts.json")
    volumes = read_json(fit / "volume-methods/volume-methods.json")
    output.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        if name not in ("deposit.png", "deposit.json", "README.md"):
            shutil.copyfile(fit / name, output / name)
    publish_plate(output, data, meta, record["name"], receipt, wrapped_page=False)
    title = meta["presentation"]["title"] + " · Expanded field survey"
    page = packet_page(report, receipt, support).split("\n", 1)[1]
    (output / "README.md").write_text(f"# {title}\n{page}", encoding="utf-8")
    for name in ("deposit.png", "deposit.json", "README.md"):
        manifest["artifacts_sha256"][name] = digest(output / name)
    write_json(output / "artifacts.json", manifest)
    (output / "volume-methods").mkdir()
    for name in volumes["artifacts_sha256"]:
        shutil.copyfile(fit / "volume-methods" / name, output / "volume-methods" / name)
    volumes["native_manifest_sha256"] = digest(output / "artifacts.json")
    write_json(output / "volume-methods/volume-methods.json", volumes)
    if not verified(output, manifest["identity"]) or not verified_volumes(output, output / "volume-methods"):
        raise ValueError("Expanded publication failed verification")
    print(record["slug"], MODEL, receipt["figure_sha256"], volumes["native_manifest_sha256"])


def row_for(record, report, deposit, support, review):
    table = pd.read_csv(folder_for(record) / "volume-methods/volume-methods.csv")
    volume = table.query("principal").set_index("method")
    q25, centre, q75 = deposit["thickness_band"]["volumes_km3"]
    if (not volume.index.is_unique or not (q25 <= centre <= q75 and centre == deposit["median_map_volume_km3"])
            or not np.isclose(volume.loc["whole-Earth integration", "volume_km3"], centre, rtol=1e-12, atol=0)
            or not (volume.input_sha256 == deposit["input_sha256"]).all()):
        raise ValueError(f"Inconsistent volumes for {record['slug']}")
    gap = support["largest_gap"]
    row = dict(eruption=record["slug"], model=MODEL, observations=report["observations"],
               input_sha256=deposit["input_sha256"], median_grid_sha256=deposit["median_grid_sha256"],
               median_map_km3=centre, q25_map_km3=q25, q75_map_km3=q75,
               contour_screen=volume.loc[FAMILIES[0], "screen"], gap_start_deg=gap["start_deg"],
               gap_width_deg=gap["width_deg"], gap_km3=gap["gap_km3"], gap_volume_fraction=gap["fraction"],
               gap_thinning_active=report["fit"]["gap_thinning"] is not None,
               flank_bands=len(report["fit"]["regional_flanks"]),
               gradual_transport=report["fit"]["branch"] == "crosswind",
               mapped_fallout=record["presentation"]["target"], source_audit_pending=not record.get("audit"),
               review=review, warnings=caution(deposit, report),
               map_numerics_passed=deposit["integration_passed"] and deposit["thickness_band"]["passed"],
               fit_checks_passed=report["fit"]["numerical_checks_passed"] and
               all(block["checks"] for block in report["validation"].values()))
    row.update({f"grid_peak_{k}": v for k, v in support["grid_peak"].items()})
    for law in FAMILIES:
        row[law.lower().replace("-", "_").replace(" ", "_") + "_km3"] = volume.loc[law, "volume_km3"]
    for design in ("geographic", "quadrants", "distal"):
        block = report["validation"].get(design, {})
        for group in ("measured", "minimum", "upper", "interval"):
            row[f"{design}_{group}_n"] = block.get(group)
            row[f"{design}_{group}_negative_log_score"] = block.get(group + "_nll")
        row[f"{design}_measured_coverage95"] = block.get("coverage95")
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
    links.extend([f"[{label}]({data}{record['file']})", "[Observation atlas and site index](observations/README.md)"])
    if revision := record.get("transport_trend_revision"):
        url = (f"https://github.com/siyulai21/tephra-fallout-isopachs/tree/{revision}/"
               f"eruptions/{record['slug']}/results/angular-reach+transport-trend")
        links.append(f"[Transport-trend reconstruction]({url})")
    if audit := record.get("audit"):
        links.append(f"[Field provenance]({data}{audit})")
        if not has_wrapped_archive(record):
            links.append(f"[Field audit and sensitivity]({data}{Path(audit).parent.as_posix()}/README.md)")
    else:
        links.append("**Source audit pending**")
    text = " · ".join(links)
    if phases := record.get("phases_file"):
        sections = {}
        with (ROOT / "data" / phases).open(encoding="utf-8-sig", newline="") as stream:
            for bed in csv.DictReader(stream):
                key, status = bed["SectionID"], bed["SectionCompleteness"]
                if sections.setdefault(key, status) != status:
                    raise ValueError(f"Conflicting section coverage in {phases} at {key}")
        counts = Counter(sections.values())
        text += (f"\n\n[Phase observations]({data}{phases}) · "
                 f"[{len(sections)} sections](../../docs/NEW_ERUPTION.md#section-completeness) · "
                 f"{counts['complete']} complete, {counts['partial']} partial, {counts['unknown']} unknown")
    if survey := record.get("expanded_survey"):
        text += (f"\n\n**Expanded field survey** · [Reported CSV]({data}{survey['reported_file']})"
                 f" · [Fitting CSV]({data}{survey['file']})")
        if "model" in survey:
            folder = expanded_folder(record)
            _, _, report, receipt, _ = expanded_fit(record, folder, published=True)
            home = folder.relative_to(CASES / record["slug"]).as_posix()
            text += (f" · [Phase assignments]({data}{survey['audit']})\n\n"
                     f"[{LABELS[MODEL]}]({home}/README.md) · {report['observations']} observations · "
                     f"**{fmt(receipt['median_map_volume_km3'], '.4g')} km³** on the "
                     f"[expanded map]({home}/deposit.png) · "
                     f"[Holdouts]({home}/README.md#withheld-field-observations) · "
                     f"[Thickness–area estimates]({home}/volume-methods/volume-methods.csv)")
        else:
            # Pre-#340 comparisons have only a signed image.
            text += (" · [Transport-trend isopachs](results/expanded-transport-trend.png)"
                     f" · [Phase assignments and holdout results]({data}{survey['audit']})")
        if note := survey.get("revision_note"):
            text += f"\n\n{note}"
    return text


def case_page(record, row, report, deposit, support):
    p = record["presentation"]
    screen = row["contour_screen"]
    law_note = ("There are too few consecutive supported contours for the three extrapolations."
                if screen == "insufficient evidence" else
                f"The three extrapolations use the **{screen}** contour selection. "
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

## Primary reconstruction

**[{LABELS[MODEL]}](../../docs/methods/regional-flanks.md)** · {row['observations']} observations · **{fmt(row['median_map_km3'], '.4g')} km³** of bulk fallout on the median map.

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

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| {fmt(row['median_map_km3'], '.4g')} | {fmt(row['multi_segment_exponential_km3'], '.4g')} | {fmt(row['power_law_km3'], '.4g')} | {fmt(row['weibull_km3'], '.4g')} |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to {fmt(row['q25_map_km3'])} and {fmt(row['q75_map_km3'])} km³. The model supplies no joint volume interval. {law_note}

![Thickness and square root of area for the primary reconstruction]({volumes}/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens]({volumes}/volume-methods.csv) · [Median grid]({home}/median-grid.npz) · [Reconstruction files]({home}/README.md)

"""


def index_page(records, frame):
    geo = frame.geographic_measured_negative_log_score.mean()
    distal = frame.distal_measured_negative_log_score.mean()
    lines = ["# Eruption catalogue", "", f"## {LABELS[MODEL]}", "",
             f"[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) · "
             f"[Three-scale atlas (PDF)]({ATLAS_URL}) · [Download results](../comparisons/principal-volumes.csv) · "
             "[Accepted data](../data/inputs/README.md) · [Method](../docs/methods/regional-flanks.md) · "
             f"[Earlier gap-thinning edition]({GAP_INDEX}) · [Transport-trend edition]({TREND_INDEX})", "",
             f"**{len(frame)} eruptions · {frame.observations.sum():,} accepted records.** "
             "Each volume integrates the median thickness map over Earth. Read the named unit before comparing "
             "eruptions. A single layer can cover only part of the fallout. Open a case for the three map scales, "
             "field conflicts, quartile maps, thinning laws and [shape checks](../docs/ADDING_METHOD.md#quantifying-contour-shape).", "",
             "Field audits retain the sensitivity estimates for their original models. "
             "Gap volume is the share between the two most widely separated adjacent station bearings. "
             "It measures extrapolation. The two coverage columns test nominal 95% intervals for measured beds "
             "in geographic blocks and in the outer distance band. Each populated fold and then each eruption "
             f"gets equal weight. Mean log losses are {geo:.3f} and {distal:.3f} respectively. "
             "These are development scores. A dash indicates no eligible measurements. "
             "[Smooth narrow](../docs/methods/angular-reach.md#second-choice-smooth-narrow) is the second choice.", "",
             "| Eruption and mapped fallout | Sites | Median km³ | Gap volume | Geographic coverage | Distal coverage |",
             "|---|---:|---:|---:|---:|---:|"]
    for r, row in zip(records, frame.itertuples(), strict=True):
        title = r["presentation"]["title"]
        notes = [s for s, show in (("audit pending", row.source_audit_pending),
                                   ("check warnings", row.warnings)) if show]
        hint = " · **" + ", ".join(notes) + "**" if notes else ""
        lines.append(f"| [{title} · {r['presentation']['age']}]({row.eruption}/README.md)<br>{row.mapped_fallout}{hint} "
                     f"| {row.observations} | {row.median_map_km3:.4g} | {row.gap_volume_fraction:.1%} | "
                     f"{fmt(row.geographic_measured_coverage95, '.1%')} | {fmt(row.distal_measured_coverage95, '.1%')} |")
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
    for record in records:
        folder = folder_for(record)
        page = folder.parents[1] / "README.md"
        archive = case_archive(record, page)
        review = reviews[record["slug"]]
        report, deposit, support = checked(record, review)
        row = row_for(record, report, deposit, support, review["review"])
        rows.append(row)
        primary = case_page(record, row, report, deposit, support)
        outputs[page] = primary + archive if archive else primary.rstrip() + "\n"
    frame = pd.DataFrame(rows)
    for i, record in enumerate(records):
        outputs[folder_for(record).parent / SUMMARY.name] = frame.iloc[[i]].to_csv(index=False, lineterminator="\n")
    outputs[SUMMARY] = frame.to_csv(index=False, lineterminator="\n")
    outputs[INPUTS] = input_page(records)
    outputs[INDEX] = index_page(records, frame) + split_archive(INDEX.read_text(encoding="utf-8"))[1]
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--stage-expanded", nargs=3, metavar=("SLUG", "FIT", "OUTPUT"),
                      help="Stage a primary expanded survey from a signed CSV fit in a new directory")
    args = parser.parse_args()
    if args.stage_expanded:
        slug, fit, output = args.stage_expanded
        record = {r["slug"]: r for r in datasets()}[slug]
        return stage_expanded(record, Path(fit), Path(output))
    with using_numerics("accelerated"):
        outputs = build()
    for path, content in outputs.items():
        if args.verify:
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Stale primary publication {path.relative_to(ROOT)}")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Checked {(len(outputs) - 3)//2} primary reconstructions and their reviews")


if __name__ == "__main__":
    main()
