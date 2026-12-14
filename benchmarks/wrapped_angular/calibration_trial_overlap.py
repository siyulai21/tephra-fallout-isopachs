"""Show the predeclared footprint scores against the primary point error at every cutoff."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from . import calibration_crosscheck, calibration_summary
from .calibration_design import ARMS, MODES, SEEDS
from .calibration_metrics import LEVELS_CM
from .calibration_private_cli import private_call
from .calibration_receipts import require
from .calibration_runs import STUDY
from .calibration_trial_plot import BORDER, FAMILIES, INK, MODE, MUTED

COLORS = ("#276395", "#b3481c", "#784c91", "#198167")
MARKERS = ("o", "s", "^", "D")


def scatter_data(trials):
    """For two scrambles, the endpoints are the mean plus or minus half their spread."""
    columns = [f"iou_{t:g}" for t in LEVELS_CM]
    rows = {}
    for row in trials.to_dict(orient="records"):
        key = tuple(row[k] for k in ("mode", "shape", "seed", "arm"))
        pair = np.array([[row[k], row[k+"_spread"]*.5] for k in columns])
        error = row["abs_log_error"]
        require(key not in rows and row["passed"] in (0, 1) and np.isfinite(error) and error >= 0.
                and abs(error-abs(np.log(row["map_km3"]/row["truth_km3"]))) <= 1.e-9*(1.+error),
                "Invalid point error or duplicate survey")
        centre, half = pair.T
        require((half >= 0.).all() and (centre-half >= -1.e-10).all()
                and (centre+half <= 1.+1.e-10).all(), "Invalid overlap score or spread")
        rows[key] = np.column_stack((centre, half, np.full(4, error), np.full(4, row["passed"])))
    require(set(rows) == set(product(MODES, FAMILIES, SEEDS, ARMS)), "Incomplete footprint design")
    return {(m, s): np.stack([rows[m, s, seed, arm] for seed, arm in product(SEEDS, ARMS)])
            for m, s in product(MODES, FAMILIES)}


def plot(data, *, manufactured=False):
    """Each survey contributes one point to each of four levels for its fitted transport."""
    fig, panels = plt.subplots(4, 3, figsize=(13.4, 12.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.977, bottom=.115, top=.83, wspace=.13, hspace=.18)
    title = "Manufactured display check" if manufactured else "Footprint agreement and volume error"
    fig.text(.043, .946, title, fontsize=21., weight="bold", color=INK)
    fig.text(.043, .912, "Each panel shows 84 surveys. Higher points have larger volume errors. "
             "Farther right means greater overlap.", color=MUTED, fontsize=12.)
    markers = [Line2D([], [], ls="", marker=kind, color=tone, ms=7., label=label)
               for label, tone, kind in zip(FAMILIES.values(), COLORS, MARKERS, strict=True)]
    markers += [Line2D([], [], ls="", marker="o", markeredgecolor=INK, markerfacecolor="white",
                       markeredgewidth=1.3, ms=7., label="Provisional"),
                Line2D([], [], color=MUTED, lw=1., label="Two grid scores")]
    fig.legend(handles=markers, ncols=6, loc="center", bbox_to_anchor=(.504, .877),
               frameon=False, fontsize=11., labelcolor=INK, handletextpad=.3, columnspacing=1.7)
    top = max(.1, *(a[:, 0, 2].max() for a in data.values()))
    for i, level in enumerate(LEVELS_CM):
        for j, mode in enumerate(MODES):
            ax = panels[i, j]
            if i == 0:
                ax.set_title(MODE[mode], loc="left", color=INK, fontweight="bold", fontsize=12., pad=10.)
            if j == 0:
                ax.text(-.21, .5, f"{level:g} cm", transform=ax.transAxes, ha="center", va="center",
                        color=INK, fontsize=12., rotation=90, fontweight="bold")
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=10., length=0., pad=5.)
            ax.set(xlim=(-.025, 1.025), ylim=(-.045*top, 1.05*top))
            ax.set_xticks([0., .25, .5, .75, 1.])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(color=BORDER, linewidth=.65)
            for name, tone, kind in zip(FAMILIES, COLORS, MARKERS, strict=True):
                x, dx, y, accepted = data[mode, name][:, i, :].T
                ax.hlines(y, x-dx, x+dx, color=tone, alpha=.55, linewidth=.9)
                for flag in (1, 0):
                    keep = accepted == flag
                    ax.scatter(x[keep], y[keep], color=tone if flag else "white", alpha=.72 if flag else 1.,
                               edgecolors="white" if flag else tone, linewidths=.4 if flag else 1.3,
                               marker=kind, s=29, zorder=3+(not flag))
    fig.text(.026, .47, "Absolute log volume error", ha="center", rotation=90, color=MUTED, fontsize=12.)
    fig.text(.535, .067, "Area of overlap divided by area of union", color=INK, ha="center", fontsize=12.)
    fig.text(.042, .032, "Scores average two integration grids. Shared surveys and fields recur across panels. "
             "Volume uses the median map, independent of the footprint grids.", color=MUTED, fontsize=10.3)
    return fig


def reviewed(release):
    trial = calibration_summary.tables(release)["trials"]
    calibration_crosscheck.report(release, release/"score-check", verify=True)
    return scatter_data(trial)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=STUDY/"synthetic")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = private_call(parser, reviewed, args.release)
    args.output.mkdir(parents=True, exist_ok=True)
    fig = plot(data)
    fig.savefig(args.output/"overlap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
