"""Render the matched source-continuation fields at the same three physical scales."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from benchmarks.publication import result_home
from benchmarks.wrapped_angular.source_continuation import NATIVE_CASES, STUDY, study_input, study_record
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_maps import colours, panel


def load_grid(path):
    with np.load(path) as grid:
        return PolarField(grid["radii_km"], grid["log10_cm"], float(grid["axis"]))


def grid_for(record, work, mode):
    record = study_record(record)
    slug = record["slug"]
    if work is not None:
        return work / slug / mode / "grid.npz"
    if mode == "original" and slug != "ytt":
        return result_home(record) / FAMILY / "median-grid.npz"
    if mode == "upwind-continuation" and slug in NATIVE_CASES:
        return Path("eruptions") / slug / "results/wrapped-source-continuation/median-grid.npz"
    return STUDY / "grids" / f"{slug}-{mode}.npz"


def render(record, work, out, candidate):
    record = study_record(record)
    full = json.loads((result_home(record) / FAMILY / "deposit.json").read_text())
    fields = [(label, grid_for(record, work, mode)) for mode, label in (("original", "Original"), (candidate, "Revised"))]
    render_pair(record, study_input(record), full, fields, out)


def render_pair(record, path, full, fields, out, site_labels=None):
    """Use identical windows, geographic evidence, levels and colors for both fields."""
    data, meta = audited_data(path)
    near = np.asarray(full["near_bounds_km"])
    far = np.asarray(full["full_bounds_km"])
    half = np.sqrt(near[2] * np.max(np.abs(far)))
    windows = [near, np.array([-half, -half, half, half]), far]
    levels = np.asarray(full["levels_cm"])
    palette = colours(len(levels))
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2))
    handles = []
    for row, (label, grid) in enumerate(fields):
        field = load_grid(grid)
        for j, (ax, win, scale) in enumerate(
            zip(axes[row], windows, ["Proximal", "Intermediate", "Full deposit"])
        ):
            handles, n = panel(
                ax,
                field,
                data,
                meta,
                FAMILY,
                None,
                win,
                levels,
                palette,
                j == 2,
                full["outer_contour"]["level_cm"] if j == 2 else 0.5,
                full["inner_contour"]["level_cm"],
            )
            for row_id, text in (site_labels or {}).items():
                x, y = data.xy[np.flatnonzero(data.row_ids == row_id).item()]
                # Label a section in its smallest visible window, leaving the matching
                # overview free of labels that would overlap at lower resolution.
                first = next((k for k, box in enumerate(windows)
                              if box[0] < x < box[2] and box[1] < y < box[3]), None)
                if j == first:
                    left = x > (win[0] + win[2]) / 2
                    ax.annotate(text, (x, y), xytext=(-5 if left else 5, 4),
                                textcoords="offset points", ha="right" if left else "left",
                                fontsize=6.5, color="#342e27", bbox=dict(facecolor="white", alpha=0.87,
                                edgecolor="none", pad=0.7), zorder=8, clip_on=True)
            ax.set_title(f"{label} · {scale} · {n} sites", loc="left", fontsize=9)
    fig.suptitle(record["name"], fontsize=14, fontweight="bold")
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{record['slug']}.png", dpi=125, bbox_inches="tight")
    plt.close(fig)


def booklet(records, maps, path, title="Wrapped angular source continuation across eruptions"):
    """Bind the exact reviewed PNG plates, one case per page, at their native resolution."""
    with PdfPages(path, metadata={"Title": title}) as pdf:
        for record in sorted(records, key=lambda r: r["slug"]):
            raster = plt.imread(maps / f"{record['slug']}.png")
            height, width = raster.shape[:2]
            fig = plt.figure(figsize=(width / 125, height / 125), dpi=125)
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(raster, interpolation="none", aspect="auto")
            ax.set_axis_off()
            pdf.savefig(fig, dpi=125)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Paired refit directory. Omit to use the published grids.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate", default="upwind-continuation")
    parser.add_argument("--pdf", type=Path, help="Bind the same reviewed plates into one PDF")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    records = [r for r in datasets() if not args.case or r["slug"] in args.case]
    for record in records:
        render(record, args.work, args.output, args.candidate)
    if args.pdf:
        booklet(records, args.output, args.pdf)
