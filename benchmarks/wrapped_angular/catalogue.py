"""Refresh the archived wrapped tables without changing the primary reconstruction."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from benchmarks.wrapped_angular import wrapped_records
from benchmarks.wrapped_angular.field_validation import REPORT as FIELD_VALIDATION, case_rows, render as field_validation

from scripts.release_artifacts import ARCHIVE_RELEASE as ATLAS_RELEASE
from scripts.wrapped_archive import archive_url
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.visualization.deposit import direction_note, directional_summary
from src.empirical_isopach.visualization.deposit_field import digest, read_grid
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.thickness_area.estimates import FAMILIES

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "comparisons/wrapped-volumes.csv"
CASE_INDEX = ROOT / "eruptions/README.md"
ATLAS = ROOT / "comparisons/wrapped-angular-covariance/three-scale-atlas.pdf"
INPUTS = ROOT / "data/inputs/README.md"
COMPARISONS = ROOT / "comparisons/README.md"
ARCHIVE_HEADING = "## Wrapped angular covariance archive"


def result_home(record):
    return ROOT / "eruptions" / record["slug"] / "results" / FAMILY


def split_archive(page):
    """Require an unambiguous boundary before changing a mixed-edition page."""
    before, after = page.split(f"\n{ARCHIVE_HEADING}\n")
    return before + "\n", ARCHIVE_HEADING + "\n" + after


def comparison_page(page, rows):
    """Replace only the opening paragraph in the archived results section."""
    heading = "\n## Catalogue results\n\n"
    before, section = page.split(heading)
    _, after = section.split("\n\n", 1)
    return before + heading + comparison_summary(rows) + "\n" + after


def case_directions(record):
    folder = result_home(record)
    receipt = json.loads((folder / "deposit.json").read_text())
    data, meta = audited_data(record["path"])
    grid = folder / "median-grid.npz"
    if receipt["input_sha256"] != meta["input_sha256"] or digest(grid) != receipt["median_grid_sha256"]:
        raise ValueError(f"{record['slug']}: station or grid edition mismatch")
    return directional_summary(read_grid(grid), data, receipt["map_views"])


def support_page(home, summary):
    """Refresh only the generated contour table, keeping each geological reading."""
    marker = "### Direction and field support\n"
    heading = "## Thickness–√area extrapolations\n"
    end = "<!-- end of generated contour table -->"
    block = marker + "\n" + direction_note(summary) + "\n\n" + end
    if marker in home:
        before, rest = home.split(marker)
        _, after = rest.split(end)
        return before + block + after
    before, after = home.split(heading, 1)
    return before.rstrip() + "\n\n" + block + "\n\n" + heading + after


def catalogue_row(record, directions=None):
    folder = result_home(record)
    report = json.loads((folder / "report.json").read_text())
    deposit = json.loads((folder / "deposit.json").read_text())
    if deposit["presentation"] != record["presentation"]:
        raise ValueError(f"{record['slug']} map and registry describe different releases")
    volume = pd.read_csv(folder / "volume-methods/volume-methods.csv").query("principal").set_index("method")
    q25, centre, q75 = deposit["thickness_band"]["volumes_km3"]
    lo, hi = report["conditional_interval95_km3"]
    validation = report["validation"]["geographic"]
    field = next(row for row in case_rows(record, ROOT / "data", folder)
                 if row["design"] == "geographic" and row["fold"] == "mean")

    gap = (directions or case_directions(record))["largest_gap"] or {}

    def numeric(key):
        # Keep empty strata missing and numeric even in a one-case CSV.
        return float("nan") if field[key] is None else field[key]

    return {
        "eruption": record["slug"],
        "observations": report["observations"]["sites"],
        "input_sha256": report["input_sha256"],
        "median_map_km3": centre,
        "q25_map_km3": q25,
        "q75_map_km3": q75,
        "draw_lower95_km3": lo,
        "draw_upper95_km3": hi,
        **{law.lower().replace("-", "_").replace(" ", "_") + "_km3": volume.loc[law, "volume_km3"]
           for law in FAMILIES},
        "contour_screen": volume.loc[FAMILIES[0], "screen"],
        "geographic_negative_log_score": validation["negative_log_score"],
        "geographic_point_coverage95": validation["coverage95_exact"],
        "geographic_measured_n": field["measured"],
        "geographic_measured_negative_log_score": numeric("measured_negative_log_score"),
        "geographic_measured_coverage95": numeric("measured_coverage95"),
        "geographic_minimum_n": field["minima"],
        "geographic_minimum_negative_log_score": numeric("minimum_negative_log_score"),
        "map_numerics_passed": deposit["integration_passed"] and deposit["thickness_band"]["passed"],
        "draw_numerics_passed": report["draw_checks_passed"],
        "all_geographic_folds_passed": validation["all_folds_passed"],
        "outer_contour_cm": deposit["outer_contour"]["level_cm"],
        "outer_records_inside": deposit["outer_contour"]["inside"],
        "outer_target_met": deposit["outer_contour"]["target_met"],
        "innermost_contour_cm": deposit["inner_contour"]["level_cm"],
        "inner_records_in_vent_footprint": deposit["inner_contour"]["inside"],
        "gap_start_deg": gap.get("start_deg", float("nan")),
        "gap_width_deg": gap.get("width_deg", float("nan")),
        "gap_km3": gap.get("gap_km3", float("nan")),
        "gap_volume_fraction": gap.get("fraction", float("nan")),
        "mapped_fallout": record["presentation"]["target"],
        "source_audit_pending": not record.get("audit"),
    }


def catalogue_page(records, rows):
    def volume(value):
        return f"{value:,.0f}" if value >= 1000 else f"{value:,.3g}"

    lines = [
        ARCHIVE_HEADING, "",
        "These earlier reconstructions use wrapped angular covariance. "
        "The pinned edition retains the wrapped isopachs, geographic holdouts and four bulk-volume calculations. "
        f"[Three-scale isopach atlas (PDF)]({ATLAS_RELEASE}{ATLAS.name}) · "
        "[Posterior files](../README.md#restore-the-published-files) · "
        "[Volume and validation table](../comparisons/wrapped-volumes.csv) · "
        "[Accepted datasets](../data/inputs/README.md) · [Map and volume conventions](../docs/OUTPUTS.md)", "",
        "**What fell?** Read the named unit beside each estimate. Whole-Earth integration refers to the "
        "map area. A volume for one layer covers only that part of the eruption. Even a combined target "
        "can include partial sections. [Which phases are represented?](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/sources/README.md)", "",
        "[Survey extent](../comparisons/survey-extent.md) shows how much volume lies beyond the field sites "
        "and where [beds thinner than 1 cm](../comparisons/survey-extent.md#is-thin-fallout-always-far-away) contribute most. "
        "A [distal field test](../comparisons/distal-tails/README.md) compares the direct map with exponential "
        "thinning at the same sites after withholding the farthest quarter of each survey. "
        "Gap volume is the share in the widest sector between fitted bearings. Blank sectors imply unknown "
        "deposition. Open the gap link for the geological reading and station conflicts at each level. "
        "The last two columns test geographic predictions at points classified as measurements. "
        "These include thicknesses converted from mass loading in some surveys. "
        "[Separate scores for minima](../comparisons/field-validation.csv) use exceedance probabilities. "
        "Each populated block has equal weight. See [coverage counts and the effect of different weights]"
        "(../comparisons/coverage.md). Case packets retain their original scores across fitted event types.", "",
        "| Eruption and mapped fallout | Age | Observations | Maps | Whole-Earth median map (km³) | "
        "Q25–Q75 map integrals (km³) | Gap volume | Measured negative log score ↓ | Measured 95% coverage |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for record, row in zip(records, rows, strict=True):
        slug = record["slug"]
        info = record["presentation"]
        coverage = row["geographic_measured_coverage95"]
        score = row["geographic_measured_negative_log_score"]
        gap = row["gap_volume_fraction"]
        gap_label = f"{gap:.1%}" if pd.notna(gap) else "—"
        score_label = f"{score:.3f}" if pd.notna(score) else "—"
        coverage_label = f"{coverage:.1%}" if pd.notna(coverage) else "—"
        status = " (source audit pending)" if row["source_audit_pending"] else ""
        lines.append(
            f"| [{info['title']}]({slug}/README.md){status}<br>{row['mapped_fallout']} | "
            f"{info['age']} | {row['observations']} | "
            f"[Isopachs]({archive_url(f'eruptions/{slug}/results/{FAMILY}/deposit.png')}) · "
            f"[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#{slug}) | {volume(row['median_map_km3'])} | "
            f"{volume(row['q25_map_km3'])}–{volume(row['q75_map_km3'])} | "
            f"[{gap_label}]({slug}/README.md#isopachs-at-three-scales) | "
            f"{score_label} | {coverage_label} |"
        )
    lines.extend(["", "Ages in ka are in thousands of years. Calibrated BP ages use 1950 as their reference year. "
                  "Each case links its dating reference."])
    return "\n".join(lines) + "\n"


def input_page(records):
    lines = [
        "# Accepted datasets", "",
        "Download the observations as reported in the field or as used in the fit. "
        "The fitting table treats a reported minimum as a point at that value. "
        "The two tables share the same site order. Where one table serves both roles, it appears once.", "",
        "The mapped fallout identifies the reconstruction target. Check the field evidence for "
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


def comparison_summary(rows):
    frame = pd.DataFrame(rows)
    count = len(frame)
    passed = frame[["map_numerics_passed", "draw_numerics_passed", "all_geographic_folds_passed"]].all(axis=1)
    pending = frame.loc[frame.source_audit_pending, "geographic_measured_n"].sum()
    note = (f"Of the records scored as measurements, {pending:,} come from surveys awaiting a source audit. "
            if pending else "")
    return (
        f"The wrapped archive covers **{count} eruptions and {frame.observations.sum():,} accepted observations**. "
        f"The geographic tests include {frame.geographic_measured_n.sum():,} records scored as measurements and "
        f"{frame.geographic_minimum_n.sum():,} reported minima. {note}For the measurement group, the mean negative log "
        f"score is {frame.geographic_measured_negative_log_score.mean():.3f} and nominal 95% intervals cover "
        f"{frame.geographic_measured_coverage95.mean():.1%}. Each populated fold and then each eruption "
        "receives equal weight. Minima are scored separately as exceedances. "
        f"{passed.sum()} of {count} fits pass their map-integration, volume-draw and geographic-fold checks. "
        "[Volume and validation table](wrapped-volumes.csv)\n"
    )


def write_atlas(records):
    with TemporaryDirectory(dir=ATLAS.parent) as tmp:
        staged = Path(tmp) / ATLAS.name
        render_atlas(records, staged)
        staged.replace(ATLAS)


def render_atlas(records, destination, *, replacement=None, primary=False):
    """Render one edition from its own plates, with an optional newly fitted case."""
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if primary:
        from scripts.publish_catalogue import folder_for
        from src.empirical_isopach.publication import LABELS, MODEL

        title = f"{LABELS[MODEL]} isopach atlas"
    else:
        folder_for = result_home
        title = "All-site wrapped angular covariance isopach atlas"
    with PdfPages(destination, metadata={"Title": title, "CreationDate": None, "ModDate": None}) as pdf:
        for record in records:
            folder = replacement[1] if replacement and record["slug"] == replacement[0] else folder_for(record)
            receipt = json.loads((folder / "deposit.json").read_text())
            outer, inner = receipt["outer_contour"], receipt["inner_contour"]
            caption = f"{outer['level_cm']:g} cm outer level covers {outer['inside']} of {outer['accepted_rows']} modeled records"
            if not outer["target_met"]:
                caption += " (below the 90% target)"
            if inner["level_cm"] is not None:
                noun = "record" if inner["inside"] == 1 else "records"
                caption += f"  ·  {inner['level_cm']:g} cm inner level contains the vent and {inner['inside']} modeled {noun}"
            raster = plt.imread(folder / "deposit.png")
            height, width = raster.shape[:2]
            page_height = height / 170 + 0.30
            margin = 0.30 / page_height
            fig = plt.figure(figsize=(width / 170, page_height))
            try:
                ax = fig.add_axes((0, margin, 1, 1 - margin))
                ax.imshow(raster, interpolation="none")
                ax.set_axis_off()
                fig.text(0.075, margin * 0.62, caption, fontsize=8, color="#203d47", va="center")
                pdf.savefig(fig)
            finally:
                plt.close(fig)


def write_tables(*, atlas=True):
    from .survey_extent import table, write_report

    registered = sorted(datasets(), key=lambda r: r["slug"])
    records = wrapped_records(registered)
    # Reject mismatched release descriptions before replacing any case table.
    summaries = [case_directions(record) for record in records]
    all_rows = [catalogue_row(r, s) for r, s in zip(records, summaries, strict=True)]
    homes = [result_home(record).parents[1] / "README.md" for record in records]
    sections = [split_archive(p.read_text(encoding="utf-8")) for p in homes]
    pages = [prefix + support_page(archive, s)
             for (prefix, archive), s in zip(sections, summaries, strict=True)]
    index_prefix, _ = split_archive(CASE_INDEX.read_text(encoding="utf-8"))
    comparisons = comparison_page(COMPARISONS.read_text(encoding="utf-8"), all_rows)
    for path, page in zip(homes, pages, strict=True):
        path.write_text(page, encoding="utf-8")
    for record, row in zip(records, all_rows, strict=True):
        pd.DataFrame([row]).to_csv(result_home(record).parent / "wrapped-volumes.csv", index=False)
    pd.DataFrame(all_rows).to_csv(SUMMARY, index=False)
    CASE_INDEX.write_text(index_prefix + catalogue_page(records, all_rows), encoding="utf-8")
    INPUTS.write_text(input_page(registered), encoding="utf-8")
    COMPARISONS.write_text(comparisons, encoding="utf-8")
    (ROOT / FIELD_VALIDATION).write_text(field_validation(ROOT), encoding="utf-8", newline="\n")
    write_report(table())
    if atlas:
        write_atlas(records)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Reuse an unchanged three-scale map atlas")
    write_tables(atlas=not parser.parse_args().tables_only)
