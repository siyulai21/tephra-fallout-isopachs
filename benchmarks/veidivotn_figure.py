"""Draw the V1477 field and contour comparisons from the released tables."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from benchmarks.veidivotn import AUDIT, REPORTED, read_csv

INK, TEAL, OCHRE, GREY = "#193241", "#007971", "#bb4a14", "#647c87"


def panel(ax, labels, ticks, limits, caption):
    ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.tick_params(length=0, pad=9, labelsize=11, colors=INK)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d6e1e3", lw=.8)
    for i in range(0, len(labels), 2):
        ax.axhspan(i - .49, i + .49, color="#eff5f5", zorder=-1)
    ax.set_xlabel(caption, labelpad=10, size=11, color=INK)


def draw(path):
    rows = read_csv(REPORTED)[-8:]
    checks = {(r["run"], r["id"]): r for r in read_csv(AUDIT / "site-checks.csv")}
    bands = read_csv(AUDIT / "bands.csv")[1:-1]
    fig = plt.figure(figsize=(13, 7.3))
    left, right = [fig.add_axes([x, .22, .337, .548]) for x in (.131, .625)]
    fig.text(.032, .935, "Veiðivötn 1477   /   Where does the reconstructed fall disagree?",
             size=19, weight="bold", color=INK)
    for x, title in [(.032, "Eight profiles beyond the main survey"),
                     (.536, "Bulk volume between contour levels")]:
        fig.text(x, .855, title, size=14, weight="bold", color=INK)

    panel(left, [r["Site"] for r in rows], [.5, 1, 2, 4, 8, 12], (.4, 14), "Thickness (cm)  ·  log scale")
    for i, row in enumerate(rows):
        for key, offset, color, marker in [("survey", -.24, OCHRE, "o"), ("principal", 0., TEAL, "s")]:
            p = checks[key, row["EvidenceID"]]
            lo, mid, hi = (float(p[k + "_cm"]) for k in ("q25", "median", "q75"))
            left.plot([lo, hi], [i + offset]*2, color=color, lw=2)
            left.plot(mid, i + offset, marker, color=color, ms=6)
        y = i + .24
        if row["Kind"] == "interval":
            left.plot([float(row["Lower_cm"]), float(row["Upper_cm"])], [y]*2, "|-", color=INK, lw=2, ms=8)
        elif row["Kind"] == "measurement":
            left.plot(float(row["Thickness"]), y, "D", ms=6, color=INK)
        elif row["Kind"] == "upper_limit":
            end = float(row["Limit_cm"])
            left.plot([.45, end], [y, y], color=INK, lw=1.8)
            left.plot(.45, y, "<", color=INK)
            left.plot(end, y, "|", color=INK, ms=8)
        else:
            raise ValueError("Unexpected field constraint")
    left.legend(handles=[Line2D([], [], marker=m, color=c, label=l, lw=2) for m, c, l in
                         [("o", OCHRE, "35 sites"), ("s", TEAL, "43 sites"), ("D", INK, "Field")]],
                bbox_to_anchor=(.5, 1.10), loc="upper center", frameon=False, ncol=3, labelcolor=INK)

    labels = [f'{float(r["lower_cm"]):g}–{float(r["upper_cm"]):g} cm' for r in bands]
    panel(right, labels, [.2, .5, 1, 2, 5, 10], (.135, 14), "Bulk volume (km³)  ·  log scale")
    for i, row in enumerate(bands):
        lo, hi = (float(row[k + "_published_km3"]) for k in ("min", "max"))
        right.plot([lo, hi], [i]*2, "|-", lw=4, ms=12, color=GREY)
        right.plot(float(row["refined_km3"]), i, "s", ms=8, color=TEAL, mec="white")
    right.legend(handles=[Line2D([], [], color=GREY, lw=4, label="Bounds from Table S.3"),
                          Line2D([], [], color=TEAL, marker="s", ls="", label="Median map")],
                 bbox_to_anchor=(.5, 1.10), loc="upper center", frameon=False, ncol=2, labelcolor=INK)
    fig.text(.032, .074, "Coloured marks show field medians and middle 50% intervals.\n"
                         "Black marks show readings, ranges and upper limits (←).",
             color=INK, fontsize=10, linespacing=1.5)
    fig.text(.536, .074, "Each band counts a thickness increment across the whole map.\n"
                         "Grey bars use only the nesting of Payet–Clerc et al. (2026) contours.",
             color=INK, fontsize=10, linespacing=1.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
