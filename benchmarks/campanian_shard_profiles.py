"""Draw the audited Adriatic glass counts at their native depth resolution."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.northern_bounds import AUDIT


def draw(output):
    prad = pd.read_csv(AUDIT.parent / "northern-flank/prad-profile.csv")
    cores = pd.read_csv(AUDIT / "adriatic-profiles.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.4), layout="constrained")
    blue, pale = "#1c5778", "#c9c2b9"
    ax = axes[0]
    for row in prad.itertuples():
        color = blue if row.role != "background" else pale
        ax.scatter(row.clear_shards_per_g, row.depth_label_m * 100, color=color,
                   marker=">" if row.qualifier == "counting cutoff" else "o", s=45)
    ax.set_title("PRAD1-2\n5 cm samples")
    ax.set_ylabel("Published sample depth label (cm)")
    ax.text(.04, .05, "▷  Count capped at 10,000", transform=ax.transAxes, fontsize=9)
    for ax, (core, frame) in zip(axes[1:], cores.groupby("core", sort=False), strict=True):
        for row in frame.itertuples():
            is_ci = row.role != "adjacent eruption or background"
            ax.barh((row.top_cm + row.base_cm) / 2, row.clear_shards_per_g, height=row.base_cm-row.top_cm,
                    color=blue if is_ci else pale, linewidth=.35, edgecolor="white")
        ax.set_ylabel("Core depth (cm)")
        if core == "SA03-03":
            ax.axhspan(412.5, 419.5, facecolor="#efb43f", alpha=.27)
            for boundary in (390, 427):
                ax.axhline(boundary, color="#714026", lw=.8, ls="--")
            ax.set_title("SA03-03\n1 cm samples")
            ax.text(.03, .02, "Gold band = logged 7 cm bed", transform=ax.transAxes, fontsize=8)
        else:
            ax.set_title("RF93-77\n6 cm composite samples")
            for depth in (364, 384):
                ax.axhline(depth, color="#714026", lw=.9, ls=":")
            ax.text(.03, .02, "Dotted lines = scattered horizons", transform=ax.transAxes, fontsize=8)
    for ax in axes:
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(left=-.3)
        ax.invert_yaxis()
        ax.set_xlabel("Clear glass shards / g dry sediment")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.16)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(AUDIT, "shard-profiles.png"))
