"""Show which parts of the published median-map volume require extrapolation."""

from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from src.empirical_isopach.core.catalog import datasets


def short_name(title):
    return (title.split(" (")[0].removesuffix(" eruption").removesuffix(" caldera-forming")
            .removesuffix(" climactic")
            .replace("Mocho-Choshuenco, ", "Mocho · ").replace("Somma–Vesuvius, ", "Vesuvius · "))


def plot(frame, destination: Path):
    titles = {r["slug"]: short_name(r["presentation"]["title"]) for r in datasets()}
    ordered = frame.sort_values("outside_hull_fraction", ascending=False)
    dark, accent, mid = "#152F42", "#B64E26", "#89B8C2"
    colors = ("#126566", mid, accent)
    n = len(frame)
    fig = plt.figure(figsize=(11, 2.1 + .295 * n), facecolor="white")
    height = fig.get_figheight()
    fig.text(.035, 1 - .37 / height, "How much modeled fallout lies beyond the survey?", color=dark,
             fontsize=19, weight="bold")
    fig.text(.035, 1 - .66 / height,
             "Share of each case’s bulk volume by location relative to accepted field observations.",
             fontsize=11, color=dark)
    labels = ["Inside the survey hull", "Outside the hull, within survey radius", "Beyond the farthest site"]
    fig.legend([Patch(facecolor=c) for c in colors], labels, frameon=False, ncol=3, loc="upper left",
               bbox_to_anchor=(.025, 1 - .75 / height), fontsize=10, labelcolor=dark,
               columnspacing=2.3, handlelength=1.25)
    ax = fig.add_axes([.31, .49 / height, .50, .295 * n / height])
    y = np.arange(n)
    outside = ordered.outside_hull_fraction.to_numpy()
    far = ordered.beyond_farthest_fraction.to_numpy()
    for left, width, color in zip((y * 0., 1 - outside, 1 - far),
                                  (1 - outside, outside - far, far), colors, strict=True):
        ax.barh(y, width, left=left, height=.71, color=color, linewidth=0)
    ax.set_yticks(y, [titles[k] for k in ordered.eruption], fontsize=10)
    ax.set_ylim(n - .5, -.5)
    ax.set_xlim(0., 1.)
    ax.set_xticks(np.linspace(0., 1., 5), ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.tick_params(axis="both", length=0, colors=dark, pad=7)
    ax.xaxis.tick_top()
    ax.set_axisbelow(False)
    for x in (.25, .5, .75):
        ax.axvline(x, color="white", alpha=.62, linewidth=.8)
    for x, label, values, color in ((1.165, "Outside\nhull", outside, dark),
                                    (1.32, "Beyond\nradius", far, accent)):
        ax.text(x, -.95, label, fontsize=9, ha="right", va="bottom", color=color, weight="bold")
        for k, value in enumerate(values):
            ax.text(x, k, f"{value:.1%}", fontsize=9.5, ha="right", va="center", color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.035, .17 / height,
             "The hull can span large gaps. The share beyond the survey radius is included in the share outside the hull.",
             color=dark, fontsize=9.5)
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)
