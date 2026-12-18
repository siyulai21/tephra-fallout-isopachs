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


def plot(frame, destination: Path, *, thin=False):
    titles = {r["slug"]: short_name(r["presentation"]["title"]) for r in datasets()}
    # Keep the narrower stratigraphic targets visible beside the estimates.
    titles.update({
        "aira-osumi": "Aira · Ōsumi", "askja-1875": "Askja · D", "calbuco-2015": "Calbuco · first two pulses",
        "cordon-caulle-2011": "Cordón Caulle · Unit I", "el-chichon-1982": "El Chichón · B",
        "fuji-1707": "Fuji Hōei · A", "hudson-1991": "Cerro Hudson · Phase II SE",
        "kikai-akahoya": "Kikai–Akahoya · A", "pinatubo-1991-layer-c": "Pinatubo · Layer C",
        "sakurajima-anei": "Sakurajima An-ei · P2", "sakurajima-bunmei": "Sakurajima Bunmei · P3",
        "shikotsu-1": "Shikotsu · Spfa-1", "taupo-232": "Taupō · Rn-C", "toya": "Tōya · co-ignimbrite",
    })
    key = "thin_fraction" if thin else "outside_hull_fraction"
    ordered = frame.sort_values(key, ascending=False)
    if thin:
        title = "Where does the map put fallout thinner than 1 cm?"
        subtitle = "Each bar shows the share of the mapped deposit’s bulk volume where the bed is below 1 cm."
        notes = "Orange is the part of the thin volume beyond the farthest site. All percentages use the whole map as denominator."
        first, second = "All thin", "Thin and\ndistant"
        extent = ordered.thin_fraction.to_numpy()
        far = ordered.thin_beyond_farthest_fraction.to_numpy()
        outside = far + (ordered.thin_between_km3 / ordered.grid_km3).to_numpy()
        primary = extent
    else:
        title = "How much modeled fallout lies beyond the survey?"
        subtitle = "Share of each case’s bulk volume by location relative to accepted field observations."
        notes = "The hull can span large gaps. The share beyond the survey radius is included in the share outside the hull."
        first, second = "Outside\nhull", "Beyond\nradius"
        extent = np.ones(len(ordered))
        far = ordered.beyond_farthest_fraction.to_numpy()
        primary = outside = ordered.outside_hull_fraction.to_numpy()
    dark, accent, mid = "#152F42", "#B64E26", "#89B8C2"
    colors = ("#126566", mid, accent)
    n = len(frame)
    fig = plt.figure(figsize=(11, 2.1 + .295 * n), facecolor="white")
    height = fig.get_figheight()
    fig.text(.035, 1 - .37 / height, title, color=dark, fontsize=19, weight="bold")
    fig.text(.035, 1 - .66 / height, subtitle, fontsize=11, color=dark)
    labels = ["Inside the survey hull", "Outside the hull, within survey radius", "Beyond the farthest site"]
    fig.legend([Patch(facecolor=c) for c in colors], labels, frameon=False, ncol=3, loc="upper left",
               bbox_to_anchor=(.025, 1 - .75 / height), fontsize=10, labelcolor=dark,
               columnspacing=2.3, handlelength=1.25)
    ax = fig.add_axes([.31, .49 / height, .50, .295 * n / height])
    y = np.arange(n)
    if thin:
        ax.barh(y, np.ones(n), height=.71, color="#f1f4f5", linewidth=0)
    for left, width, color in zip((y * 0., extent - outside, extent - far),
                                  (extent - outside, outside - far, far), colors, strict=True):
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
    for x, label, values, color in ((1.165, first, primary, dark), (1.32, second, far, accent)):
        ax.text(x, -.95, label, fontsize=9, ha="right", va="bottom", color=color, weight="bold")
        for k, value in enumerate(values):
            ax.text(x, k, f"{value:.1%}", fontsize=9.5, ha="right", va="center", color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.035, .17 / height, notes, color=dark, fontsize=9.5)
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)
