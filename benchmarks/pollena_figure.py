"""Summarize the Pollena follow-up and draw its geographic comparison."""

import argparse
from io import BytesIO

import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import numpy as np
import pandas as pd

from benchmarks.pollena_study import OUT

INK, SLATE, TEAL, ORANGE, GRID = "#192e40", "#486276", "#007970", "#bd521c", "#d8e1e5"


def summary():
    data = pd.read_csv(OUT / "challenge.csv")
    data = data[(data.assignment == "mixture") & (data.target == "total")]
    keys = ["block", "source_id", "model", "panel"]
    records = []
    for distance in (1, 2):
        rows = data[~data.wider] if distance == 1 else data.sort_values("wider").drop_duplicates(keys, keep="last")
        if len(rows) != 37*2*3 or rows.duplicated(keys).any():
            raise ValueError("Unexpected second calculation")
        for model, selection in rows.groupby("model"):
            raw = selection.pivot(index=keys[:2], columns="panel", values="crps")
            groups = raw.groupby("block").mean()
            for panel in ("main", "ash"):
                gains = groups.omit - groups[panel]
                records.append(dict(km=distance, model=model, visible=panel,
                                    omit=groups.omit.mean(), include=groups[panel].mean(),
                                    gain=gains.mean(), groups_improved=(gains > 0).sum(),
                                    section_gain=(raw.omit-raw[panel]).mean(),
                                    gain_without_south=gains.drop([108, 121]).mean(),
                                    **{f"group_{k}": v for k, v in gains.items()}))
    return pd.DataFrame(records)


def figure(table):
    sites = pd.read_csv(OUT / "sites.csv")
    focus = table[(table.model == "joint") & (table.visible == "main")]
    gain = focus.filter(regex="^group_").T
    gain.columns = ["original", "wider"]
    gain.index = gain.index.str.removeprefix("group_").astype(int)
    gain = gain.sort_values("original", ascending=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": SLATE,
                         "xtick.color": SLATE, "ytick.color": SLATE, "font.size": 10})
    fig = plt.figure(figsize=(13, 7.25))
    fig.text(.055, .933, "Two southern sites account for most of the gain", fontsize=21, weight="bold")
    fig.text(.055, .884, "Pollena, 472 CE    /    Predicting the whole fall with the main sequence visible "
             "at other sites inside 13 km", fontsize=12, color=SLATE)
    fig.text(.055, .803, "Where the sections were recorded", weight="bold", fontsize=13)
    fig.text(.546, .803, "Gain from including the main sequence", weight="bold", fontsize=13)
    left = fig.add_axes([.06, .222, .40, .493])
    right = fig.add_axes([.65, .199, .313, .52])
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.65, color=GRID)
    left.grid(axis="y", linewidth=.65, color=GRID)
    left.set_aspect("equal")
    left.set_xlim(-6, 23)
    left.set_ylim(-4, 15.6)
    left.set_yticks([0, 5, 10, 15])
    left.set_xlabel("East of summit (km)")
    left.set_ylabel("North of summit (km)")
    left.add_patch(Arc((0, 0), 26., 26., theta1=-25, theta2=125, ls="--", color=SLATE, lw=1.1))
    left.text(-4.3, 13.7, "13 km", color=SLATE)
    left.scatter(0, 0, marker="^", s=85, color=INK)
    left.text(0, -1.65, "Summit", ha="center", color=SLATE)
    for near, label, color in [(True, "One unit", TEAL), (False, "Sum only", SLATE)]:
        pts = sites[sites.paired & (sites.near == near)]
        left.scatter(pts.x, pts.y, s=55, label=label, linewidth=1.5,
                     facecolors=color if near else "white", edgecolors=color, zorder=3)
    left.legend(loc="lower left", bbox_to_anchor=(-.03, 1.01), ncol=2, frameon=False,
                handletextpad=.3, borderaxespad=0.)
    for title, end, start in [("Nola group · 23", (6.7, 12), (-.15, 9.25)),
                              ("Striano", (12.44, -.49), (16.6, .05)),
                              ("Poggiomarino", (11.64, -2.13), (14.8, -2.95))]:
        left.annotate(title, xy=end, xytext=start, va="center", weight="bold", fontsize=9.4,
                      arrowprops=dict(arrowstyle="-", color=SLATE, shrinkB=5))
    left.text(.0, -.28, "Ariano (group 307), 63 km away, falls outside this view.",
              color=SLATE, transform=left.transAxes, fontsize=9.5)

    y = np.arange(len(gain))
    right.set_xlim(-.14, .55)
    right.set_ylim(14.65, -.75)
    right.axvline(0., color=SLATE, lw=1.)
    right.axhspan(-.65, 1.55, facecolor="#e9f5f2", zorder=-3)
    right.hlines(y, gain.original, gain.wider, color=SLATE, lw=1.5)
    right.scatter(gain.original, y, s=52, label="Original groups", color=TEAL, zorder=3)
    right.scatter(gain.wider, y, s=23, marker="s", label="2 km exclusion", color=ORANGE,
                  edgecolors="white", linewidth=.7, zorder=4)
    names = {108: "Poggiomarino", 121: "Striano", 94: "Nola", 307: "Ariano"}
    right.set_yticks(y, [f"{names.get(k, '')}  {k}" for k in gain.index])
    right.legend(loc="lower left", bbox_to_anchor=(-.04, 1.0), frameon=False, ncol=2,
                 handletextpad=.35, columnspacing=1., borderaxespad=0.)
    right.set_xlabel("Reduction in log-total CRPS by group")
    fig.text(.546, .091, "Right of zero means a better forecast than omitting the", fontsize=9.5, color=SLATE)
    fig.text(.546, .065, "proximal readings. Each group receives equal weight.", fontsize=9.5, color=SLATE)
    output = BytesIO()
    fig.savefig(output, format="png", dpi=140, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    table = summary()
    csv = table.to_csv(index=False, lineterminator="\n", float_format="%.8f").encode()
    for filename, payload in [("gains.csv", csv), ("geography.png", figure(table))]:
        path = OUT / filename
        if args.write:
            path.write_bytes(payload)
        elif path.read_bytes() != payload:
            raise ValueError(f"Check {filename} and the pinned rendering environment")
