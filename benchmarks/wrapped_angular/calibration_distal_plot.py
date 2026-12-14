"""Survey influence and conditional reporting ranges beyond the last training radius."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .calibration_distal import require
from .calibration_distal_report import report
from .calibration_distal_weights import WEIGHTS


NAMES = {
    "aira-osumi": "Aira-Osumi", "askja-1875": "Askja 1875", "aso-4": "Aso-4", "b-tm": "B-Tm",
    "campanian-ignimbrite": "Campanian Ignimbrite", "cordon-caulle-2011": "Cordón Caulle 2011",
    "el-chichon-1982": "El Chichón 1982", "fuji-1707": "Fuji 1707",
    "kikai-akahoya": "Kikai–Akahoya", "laacher-see": "Laacher See", "mazama": "Mazama",
    "minoan": "Minoan", "mocho": "Mocho-Choshuenco", "mount-st-helens-1980": "Mount St Helens 1980",
    "pinatubo-1991-layer-c": "Pinatubo 1991, layer C", "sakurajima": "Sakurajima",
    "shikotsu-1": "Shikotsu", "tambora": "Tambora", "taupo-232": "Taupō", "toya": "Tōya",
    "vesuvius-pollena-472": "Vesuvius, Pollena 472", "ytt": "Youngest Toba Tuff",
}
HEADINGS = {
    "measurement": "267 measurements",
    "points": "Including 23 reported minima",
    "all": "All 377 reports, including upper limits and intervals",
}
WEIGHT_LABELS = ("Rows", "Surveys", "Named groups", "Broader groups")
INK, MID, PALE = "#132f40", "#597584", "#edf3f6"
RED, BLUE, GREEN = "#a83a19", "#006d7d", "#157960"


def selected(tables):
    profiles = [r for r in tables["profiles"] if r["weight"] == "named" and r["population"] == "measurement"
                and not r["margin"] and r["target"]]
    require(len(profiles) == len(NAMES) and {r["group"] for r in profiles} == set(NAMES)
            and sum(r["target"] for r in profiles) == 267, "Incomplete geographic profiles")
    profiles.sort(key=lambda r: (-r["imbalance_lo"], NAMES[r["group"]]))
    rows = {}
    for row in tables["summaries"]:
        if row["margin"] or row["population"] not in HEADINGS:
            continue
        key = row["population"], row["weight"]
        group = [r for r in tables["omissions"] if not r["margin"] and r["removed"]
                 and (r["population"], r["weight"]) == key]
        require(key not in rows and group and all(r["units"] for r in group), "Missing influence summary")
        rows[key] = (row["imbalance_lo"], row["imbalance_hi"],
                     min(r["imbalance_lo"] for r in group), max(r["imbalance_hi"] for r in group))
    require(len(rows) == len(HEADINGS)*len(WEIGHTS), "Unmatched geographic weightings")
    return profiles, rows


def style(ax, ticks, limits, count):
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(ticks, [str(x).replace("-", "−") for x in ticks])
    ax.tick_params(axis="x", labelsize=9.5, colors=INK, length=0., pad=5)
    ax.set_xlim(*limits)
    ax.set_ylim(count-.5, -.5)
    for j in range(0, count, 2):
        ax.axhspan(j-.5, j+.5, color=PALE, lw=0.)
    for x in ticks:
        ax.axvline(x, color=MID if x == 0 else "#cfdae0", lw=.9 if x == 0 else .55)


def figure(tables):
    profiles, values = selected(tables)
    fig = plt.figure(figsize=(13.8, 10.1))
    fig.text(.035, .945, "Bed thickness beyond the farthest training station",
             weight="bold", size=19., color=INK)
    fig.text(.035, .91, "Readings above minus readings below the forecast 95% interval, in percentage points. "
             "Positive means more misses on the high side.", size=11.1, color=INK)
    fig.text(.035, .853, "Named group", weight="bold", size=11., color=INK)
    fig.text(.218, .853, "Beds", weight="bold", size=11., color=INK, ha="right")
    fig.text(.376, .853, "Measured imbalance", ha="center", weight="bold", size=11., color=INK)
    ax = fig.add_axes([.236, .146, .28, .687])
    style(ax, (-50, -25, 0, 25, 50, 75, 100), (-56, 103), len(profiles))
    for i, row in enumerate(profiles):
        y = .833-.687*(i+.5)/len(profiles)
        fig.text(.035, y, NAMES[row["group"]], va="center", size=10.1, color=INK)
        fig.text(.218, y, str(row["target"]), ha="right", va="center", size=10.1, color=INK)
        x = 100*row["imbalance_lo"]
        require(-56. <= x <= 103., "Measured value outside chart")
        color = RED if x > 0 else BLUE if x < 0 else MID
        ax.plot([0., x], [i, i], color=color, lw=2., zorder=3)
        ax.plot(x, i, marker="o", ms=5.4, color=color, zorder=4)
    for i, (label, heading) in enumerate(HEADINGS.items()):
        top = .833-.252*i
        fig.text(.553, top+.02, heading, color=INK, size=11., weight="bold")
        right = fig.add_axes([.676, top-.175, .289, .175])
        style(right, (-5, 0, 5, 10, 15, 20, 25, 30), (-7., 31.), len(WEIGHTS))
        for j, rule in enumerate(WEIGHTS):
            y = top-.175*(j+.5)/len(WEIGHTS)
            fig.text(.553, y, WEIGHT_LABELS[j], va="center", size=10.1, color=INK)
            a, b, c, d = (100*v for v in values[label, rule])
            require(-7. < min(a, c) and max(b, d) < 31., "Range outside chart")
            right.plot([c, d], [j+.125]*2, color=MID, lw=1.7, marker="|", ms=7., zorder=3)
            right.plot([a, b], [j-.09]*2, color=GREEN, lw=3.5, marker="o", ms=4.3, zorder=4)
    handles = [
        Line2D([], [], color=GREEN, lw=3.5, marker="o", ms=4.3, label="Full sample or admissible range"),
        Line2D([], [], color=MID, lw=1.7, marker="|", ms=7., label="Extremes after a single group omission"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .044),
               frameon=False, ncols=2, fontsize=10.3, labelcolor=INK)
    fig.text(.5, .023, "Ranges allow report values consistent with each stated bound. Each omission changes the scoring weights only.",
             ha="center", color=MID, size=10.)
    return fig


def plot(output):
    fig = figure(report(output))
    try:
        fig.savefig(output/"imbalance.png", dpi=150, facecolor="white", metadata={"Software": "Matplotlib"})
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
