"""Plot the inner survey, buffered forecasts and H transfer from the archived tables."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from benchmarks import novarupta_triplet as study

INK, TEXT, GRID = "#162f40", "#445b69", "#dce5e8"
ASH, WARM, BASE = "#00776f", "#b84922", "#6a5c97"


def axes(ax, title, subtitle):
    ax.text(0, 1.035 + .02 / ax.get_position().height, title, transform=ax.transAxes, weight="bold", fontsize=14, color=INK)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=10, color=TEXT)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)


def locations(ax):
    sites = study.sites()
    xy = study.geometry(sites)[2]
    axes(ax, "01    Sites near the vent", "Working positions within 20 km   ·   north up")
    ax.set_facecolor("#f4f7f8")
    ax.axvspan(-20, 0, ymin=12/30, color="#e1f1ed")
    ax.axvline(0, color="#aabdc6", lw=.8)
    ax.axhline(0, color="#aabdc6", lw=.8)
    ax.set(xlim=(-20, 16), ylim=(-12, 18), aspect="equal",
           xlabel="East of vent  (km)", ylabel="North of vent  (km)")
    for s, (x, y) in zip(sites, xy, strict=True):
        if s.km > 20 or s.name == "99-P-2":
            continue
        if s.total:
            ax.scatter(x, y, s=62, marker="o", facecolor="white" if s.minimum else INK,
                       edgecolor=INK, lw=1.5, zorder=3)
        if s.total is None:
            if s.e:
                ax.scatter(x, y, s=95, marker="D", facecolor="none", edgecolor=WARM, lw=1.7, zorder=4)
            if s.h:
                ax.scatter(x, y, s=46, marker="s", color=ASH, edgecolor="white", lw=.6, zorder=5)
    ax.scatter(0, 0, marker="*", color=INK, s=154, zorder=8)
    labels = {"S64": (-19, 13.1), "S106": (-16.4, 15.2), "S71": (-15.5, 7.4), "S84": (-15.5, 9.3),
              "S70": (-1, 10.2), "S5": (2.3, -10.5), "S6": (6.3, -5.5), "S7": (11.3, -8.4),
              "S37": (-6.8, -7.), "S78": (5.3, 1.6)}
    for s, pos in zip(sites, xy, strict=True):
        if s.name in labels:
            name = "S4 / S37" if s.name == "S37" else s.name
            ax.annotate(name, xy=pos, xytext=labels[s.name], color=INK, fontsize=9.5, va="center",
                        arrowprops=dict(arrowstyle="-", lw=.7, color=TEXT, shrinkB=5))
    ax.text(-19, 3.8, "7 of 10 H samples", fontsize=10, weight="bold", color=ASH)
    ax.text(-19, 2.4, "in this quadrant", fontsize=10, color=ASH)
    ax.text(14.6, -11.4, "S8 lies farther SE", ha="right", color=TEXT, fontsize=9)
    keys = [("o", INK, INK, "Total"), ("o", "white", INK, "Minimum"),
            ("D", "none", WARM, "Isolated E"), ("s", ASH, ASH, "Isolated H")]
    handles = [Line2D([], [], marker=m, mec=c, mfc=f, ms=7, mew=1.3, linestyle="", label=t)
               for m, f, c, t in keys]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.175), ncol=4, frameon=False,
              fontsize=9.5, handletextpad=.2, columnspacing=1., labelcolor=INK)


def gap(ax):
    frame = pd.read_csv(study.OUT / "forecasts.csv")
    g = frame.query("setting == 'main' and rho == .5 and group == 'gap'")
    values = g.pivot(index="site", columns="method", values="predicted_cm")
    actual = g.groupby("site").observed_cm.first()
    axes(ax, "02    Four sections withheld together", "All four predicted totals fall below half the measured depth.")
    y = np.arange(4)
    ax.set(xlim=(0, 720), ylim=(3.5, -.6), yticks=y, yticklabels=values.index, xticks=[0, 200, 400, 600])
    ax.grid(axis="x", color=GRID)
    ax.barh(y, actual, height=.56, color=GRID, label="Measured")
    ax.scatter(values.layers, y, color=ASH, s=69, zorder=3, label="Added layers")
    ax.scatter(values.paired, y, color=BASE, s=67, marker="|", lw=2.5, zorder=4, label="Paired")
    for j, (a, b) in enumerate(zip(actual, values.layers, strict=True)):
        ax.text(a + 11, j, str(int(a)), va="center", color=INK, fontsize=10)
        ax.text(b - 8, j-.33, f"{b:.0f}", color=ASH, va="center", ha="center", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, frameon=False, fontsize=9.5,
              handletextpad=.3, columnspacing=1.4, labelcolor=TEXT)
    ax.text(1., -.15, "cm", transform=ax.transAxes, ha="right", color=TEXT, fontsize=10)


def transfer(ax):
    frame = pd.read_csv(study.OUT / "sectors.csv")
    h = frame.query("group == 'H' and rho == .5 and ranges == '3a'")
    errors = abs(np.log(h[["paired", "layers", "constant"]].div(h.observed, axis=0)))
    means = errors.groupby(h.exclusion).mean().loc[["local", "quadrant", "rotated"]]
    axes(ax, "03    Can the model predict Layer H?", "Mean absolute log error at 10 sites   ·   smaller is better")
    y = np.arange(3)
    ax.set(xlim=(.29, .70), ylim=(2.5, -.6), yticks=y, yticklabels=["Local", "Quadrant", "Rotated"],
           xticks=[.3, .4, .5, .6, .7])
    ax.grid(axis="x", color=GRID)
    ax.hlines(y, means.layers, means.paired, color="#b6c4c9", lw=2)
    ax.axvline(means.constant.iloc[0], color=WARM, ls="--", lw=1.4)
    for x, color, marker, dx, side in [(means.layers, ASH, "o", -.012, "right"),
                                       (means.paired, BASE, "|", .012, "left")]:
        ax.scatter(x, y, s=70, marker=marker, color=color, zorder=3, lw=2)
        for j, v in enumerate(x):
            if v > means.constant.iloc[0] and abs(v-means.constant.iloc[0]) < .04 and side == "right":
                ax.text(v, j+.32, f"{v:.2f}", va="center", ha="center", fontsize=9.5, color=color)
            elif abs(v - means.constant.iloc[0]) < .04 and side == "left":
                ax.text(v + .016, j + .24, f"{v:.2f}", va="center", ha="left", fontsize=9.5, color=color)
            else:
                ax.text(v+dx, j, f"{v:.2f}", va="center", ha=side, fontsize=9.5, color=color)
    ax.text(.51, -.39, "Fixed 8 cm", va="center", fontsize=9.5, color=WARM)


def draw(path):
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.labelcolor": TEXT, "axes.labelsize": 10}):
        fig = plt.figure(figsize=(14, 8.5), facecolor="white")
        fig.text(.055, .944, "NOVARUPTA    /    ALASKA    /    1912", fontsize=11, weight="bold", color=ASH)
        fig.text(.055, .878, "How much can an ash layer tell us about the full deposit?",
                 fontsize=19, weight="bold", color=INK)
        locations(fig.add_axes([.065, .238, .415, .544]))
        gap(fig.add_axes([.574, .578, .375, .209]))
        transfer(fig.add_axes([.574, .162, .375, .196]))
        fig.add_artist(Line2D([.055, .945], [.089, .089], transform=fig.transFigure, color=GRID))
        fig.text(.055, .053, "Development test    /    ρ = 0.5    /    spatial length 8 km    /    Local removes sites within 2 km. Quadrants add a 90° exclusion, rotated by 45° in the last row.",
                 color=TEXT, fontsize=9.6)
        fig.text(.055, .023, "Paired uses cumulative readings and their resolved layers. The added layers come from 13 further locations. The study extends to 60 km from the vent.",
                 color=TEXT, fontsize=9.6)
        fig.savefig(path, dpi=144, metadata={"Title": "Novarupta 1912 • Testing isolated ash layers"})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
