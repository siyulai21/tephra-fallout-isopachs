"""Replace the superseded Toba plate in the three-scale atlas while preserving the other eight vector pages."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from benchmarks.publication import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_maps import draw_land, regular_axes

MAPS = Path("comparisons/wrapped-angular-covariance/maps")
ORIGINAL = MAPS / "nine-eruptions-first-edition.pdf"


def toba(folder, path):
    rec = next(r for r in datasets() if r["slug"] == "ytt")
    data, meta = audited_data(rec["path"])
    root = result_home(rec) / "wrapped-angular-covariance"
    receipt = json.loads((root / "deposit.json").read_text())
    with np.load(root / "median-grid.npz") as f:
        field = PolarField(f["radii_km"], f["log10_cm"], float(f["axis"]))
    near = np.asarray(receipt["near_bounds_km"])
    full = np.asarray(receipt["full_bounds_km"])
    full = np.r_[
        np.minimum(full[:2], data.xy.min(axis=0) * 1.05), np.maximum(full[2:], data.xy.max(axis=0) * 1.05)
    ]
    half = np.sqrt(near[2] * np.max(abs(full)))
    spans = (near, np.array([-half, -half, half, half]), full)
    records = pd.read_csv(rec["path"], keep_default_na=False)
    source_rows = json.loads((root / "report.json").read_text())["fit"]["source_rows"]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.15))
    levels = np.asarray(receipt["levels_cm"])
    palette = plt.get_cmap("viridis_r")(np.linspace(0.15, 0.88, len(levels)))
    for ax, bounds, title in zip(axes, spans, ("Proximal", "Intermediate", "Full deposit"), strict=True):
        x, y = regular_axes(bounds, 540)
        z = field.on_grid(x, y)
        draw_land(ax, bounds, meta["vent_lonlat"], 700)
        which = (np.log10(levels) > np.nanmin(z)) & (np.log10(levels) < np.nanmax(z))
        lines = ax.contour(x, y, z, levels=np.log10(levels[which]), colors=palette[which], linewidths=1.02)
        ax.clabel(lines, fmt={np.log10(v): f"{v:g}" for v in levels}, fontsize=7, inline=True)
        for mask, mark, label in (
            (~data.censored, "o", "Measurement or reported minimum"),
            (data.interval, "s", "Range"),
            (data.censored & ~data.interval, "v", "Upper limit"),
        ):
            ax.scatter(
                *data.xy[mask].T,
                s=12,
                marker=mark,
                facecolors="white" if mark != "o" else "#435461",
                edgecolors="#435461",
                lw=0.7,
                label=label,
                zorder=5,
            )
        ax.scatter(0, 0, marker="*", s=80, facecolor="white", edgecolor="#233744", lw=1, zorder=7)
        if title == "Proximal":
            for i in source_rows:
                j = np.flatnonzero(data.row_ids == i).item()
                ax.annotate(
                    records.iloc[i - 2]["Site"],
                    data.xy[j],
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=7,
                )
        inside = np.all((data.xy >= bounds[:2]) & (data.xy <= bounds[2:]), axis=1)
        ax.set(
            xlim=bounds[[0, 2]],
            ylim=bounds[[1, 3]],
            aspect="equal",
            xlabel="East of vent (km)",
            ylabel="North of vent (km)",
            title=f"{title}  ·  {inside.sum()} of {len(inside)} sites",
        )
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.86)
    fig.suptitle("Youngest Toba Tuff  |  wrapped angular covariance", fontsize=16, fontweight="bold")
    fig.text(
        0.5,
        0.023,
        "Median primary thickness in cm    ·    WGS84 equal-area coordinates    ·    Star marks the registered vent",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(folder / "ytt-three-scales.png", dpi=160)
    fig.savefig(path)
    plt.close(fig)


def rebuild():
    if not ORIGINAL.exists():
        raise FileNotFoundError("The retained original nine-page atlas is required")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        subprocess.run(["pdfseparate", str(ORIGINAL), str(root / "page-%d.pdf")], check=True)
        toba(MAPS, root / "page-4.pdf")
        subprocess.run(
            ["pdfunite", *[str(root / f"page-{i}.pdf") for i in range(1, 10)], str(root / "atlas.pdf")],
            check=True,
        )
        shutil.copyfile(root / "atlas.pdf", MAPS / "nine-eruptions.pdf")


if __name__ == "__main__":
    rebuild()
