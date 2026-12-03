"""Overlay both fitted median fields in the four user-reported problem areas."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.continuation_atlas import grid_for, load_grid
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets


def render(work, out):
    cases = {r["slug"]: r for r in datasets()}
    panels = [
        ("pinatubo-1991-layer-c", "Pinatubo · 13 cm", (-13, 4, -8, 9), (13,)),
        ("sakurajima-bunmei", "Bunmei · 64 and 128 cm", (-5.5, 5.5, -4.5, 5.5), (64, 128)),
        ("sakurajima-anei", "An-ei · 64 and 128 cm", (-4.6, 5, -4.4, 4.6), (64, 128)),
        ("sakurajima-anei", "An-ei · western continuation", (-34, 29, -24, 24), (2, 4, 8, 16)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), layout="constrained")
    for ax, (slug, title, (xmin, xmax, ymin, ymax), levels) in zip(axes.flat, panels):
        record = cases[slug]
        data, _ = audited_data(record["path"])
        x, y = np.meshgrid(np.linspace(xmin, xmax, 380), np.linspace(ymin, ymax, 330))
        for mode, colour, style in [
            ("original", "#aa5a32", "dashed"),
            ("upwind-continuation", "#08647a", "solid"),
        ]:
            field = load_grid(grid_for(record, work, mode))
            cs = ax.contour(
                x,
                y,
                field.at_xy(x, y),
                levels=np.log10(levels),
                colors=colour,
                linewidths=1.7,
                linestyles=style,
            )
            if mode == "upwind-continuation" and len(levels) > 1:
                ax.clabel(cs, fmt={np.log10(a): f"{a:g}" for a in levels}, fontsize=8)
        ax.scatter(*data.xy.T, s=12, facecolor="#5f6568", edgecolor="white", linewidth=0.4, zorder=4)
        ax.scatter(0, 0, marker="*", s=110, facecolor="white", edgecolor="#242831", linewidth=1.2, zorder=5)
        if "western" in title:
            tab = pd.read_csv(record["path"]).iloc[data.row_ids - 2]
            xy = data.xy[tab.EvidenceID.to_numpy() == "P2-L26"][0]
            ax.annotate(
                "P2-L26 · 85 cm",
                xy,
                (3, -21),
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                arrowprops={"arrowstyle": "-", "color": "#414a50"},
            )
        ax.set(
            xlim=(xmin, xmax),
            ylim=(ymin, ymax),
            aspect="equal",
            xlabel="Easting from vent (km)",
            ylabel="Northing (km)",
        )
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.grid(color="#dce2e3", linewidth=0.5)
    handles = [
        Line2D([], [], color="#aa5a32", linestyle="--", label="Original"),
        Line2D([], [], color="#08647a", label="Revised"),
        Line2D([], [], marker="o", linestyle="", color="#5f6568", markersize=5, label="Fitted site"),
        Line2D(
            [], [], marker="*", linestyle="", markerfacecolor="white", markeredgecolor="#242831", label="Vent"
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(out, dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    render(a.work, a.output)
