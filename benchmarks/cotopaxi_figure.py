"""Original section and transect comparison from the two Cotopaxi readings."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from benchmarks.cotopaxi import HERE, read_csv

INK, ASH, PUMICE, GRID = "#193951", "#C1441A", "#007B74", "#D7E1E7"


def plot(path):
    depths = {(r["figure_id"], int(r["layer"])): int(r["cm"])
              for r in read_csv(HERE/"marks.csv") if r["cm"]}
    names = sorted((k for k, layer in depths if layer == 3 and (k, 5) in depths),
                   key=lambda k: -depths[k, 3])
    rows = sorted((r for r in read_csv(HERE/"transect-check.csv") if r["axis"]),
                  key=lambda r: (r["axis"], float(r["table_km"])))
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(12.6, 7.85))
    a = fig.add_axes([.105, .199, .365, .555])
    b = fig.add_axes([.64, .199, .326, .555])
    fig.text(.036, .926, "Cotopaxi   /   Two eruptions at the same outcrops", fontsize=21, weight="bold")
    fig.text(.036, .878, "The pumice is thicker at 13 of 14 paired sections. A later map reveals two more candidate scoria depths.", fontsize=13)
    fig.text(.036, .804, "A     Thickness by section", fontsize=14, weight="bold")
    fig.text(.54, .804, "B     Layer 5 distance checks", fontsize=14, weight="bold")
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color=GRID, lw=.75)
        ax.set_axisbelow(True)
    a.set_xscale("log")
    a.set_xlim(4, 285)
    ticks = [5, 10, 20, 50, 100, 200]
    a.set_xticks(ticks, ticks)
    a.minorticks_off()
    a.set_yticks(range(len(names)), names)
    a.set_ylim(len(names)-.45, -.55)
    for n, k in enumerate(names):
        left, right = sorted((depths[k, 3], depths[k, 5]))
        if depths[k, 3] < depths[k, 5]:
            a.axhspan(n-.46, n+.46, color="#FFF1D5", zorder=-1)
        a.hlines(n, left, right, color="#899FAB")
        for layer, color, marker in ((3, PUMICE, "o"), (5, ASH, "s")):
            t = depths[k, layer]
            a.plot(t, n, marker, color=color, ms=7)
            a.annotate(str(t), (t, n), (9 if t == right else -9, 0), textcoords="offset points",
                       ha="left" if t == right else "right", va="center", fontsize=10, color=color)
    a.set_xlabel("Observed thickness (cm, logarithmic scale)", labelpad=8)
    keys = [Line2D([], [], color=color, marker=mark, linestyle="", label=label)
            for color, mark, label in ((PUMICE, "o", "Layer 3 pumice"), (ASH, "s", "Layer 5 scoria"))]
    a.legend(handles=keys, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.48, -.155))
    y = [i + .8*(i >= 7) for i in range(len(rows))]
    b.set_yticks(y, [r["earlier_id"] or f'{r["cm"]} cm *' for r in rows])
    b.set_ylim(12.4, -.6)
    b.set_xticks([-1, -.5, 0, .5, 1])
    b.set_xlim(-1.25, 1.28)
    b.axvline(0, color=INK, lw=1)
    b.axhline(6.9, color=GRID, lw=1.4)
    for start, end, label in ((0, 6, "Downwind"), (7, 11, "Crosswind")):
        b.text(-.24, np.mean([y[start], y[end]]), label, transform=b.get_yaxis_transform(),
               ha="center", va="center", rotation=90, weight="bold", fontsize=10)
    for r, n in zip(rows, y, strict=True):
        x1 = float(r["summit_km"])-float(r["table_km"])
        x2 = float(r["withheld_minus_table_km"])
        b.hlines(n, x1, x2, lw=1, color="#899FAB")
        b.plot(x1, n, "o", color=INK, ms=7)
        b.plot(x2, n, "D", mfc="white", mec=ASH, mew=1.8, ms=6)
    b.set_xlabel("Reconstructed minus reported distance (km)", labelpad=8)
    b.legend(handles=[Line2D([], [], marker="o", color=INK, linestyle="", label="GVP summit"),
                      Line2D([], [], marker="D", color=ASH, mfc="white", mew=1.8, linestyle="",
                             label="Refit without target")],
             loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.155))
    fig.text(.036, .041, "A   Biass & Bonadonna (2011), Figs. 2–3.     B   Biass et al. (2019), Fig. 1 and Table 2.     *   Assigned by elimination within each transect.", fontsize=10)
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
