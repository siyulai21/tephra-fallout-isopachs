"""Show every registered volume interval and paired contrast after both score checks."""

import argparse
from itertools import product
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from . import calibration_crosscheck, calibration_summary
from .calibration_design import ARMS, CONTRASTS, FIELDS, MODES, SEEDS
from .calibration_private_cli import private_call
from .calibration_receipts import require
from .calibration_runs import STUDY


FAMILIES = {"single": "Single pulse", "fork": "Forked fan", "secondary": "Secondary peak", "diffuse": "Diffuse tail"}
LABELS = dict(zip(ARMS, ("Inspected", "Detected", "Count\ncontrol", "Capped", "Random", "Sector", "Truncated"),
                  strict=True))
MODE = dict(zip(MODES, ("Local direction", "Normalized transport", "Tapered advection"), strict=True))
INK, MUTED, BLUE, WARM, BORDER = "#112b40", "#415f73", "#145f97", "#bc481f", "#d9e4e9"
METRICS = ("delta_abs_log_error", "delta_interval_score", "delta_iou_1")


def ratio_data(trials):
    """A point estimate from the map and three quantiles from coherent fields."""
    require(len(trials) == 252 and set(FIELDS) == set(FAMILIES), "Incomplete study")
    values = {}
    for row in trials.itertuples(index=False):
        tag = (row.shape, row.seed, row.arm, row.mode)
        volumes = np.array([row.map_km3, row.draw_q025, row.draw_q50, row.draw_q975, row.truth_km3])
        require(tag not in values and row.passed in (0, 1) and row.covered in (0, 1)
                and np.isfinite(volumes).all() and np.all(volumes > 0.)
                and row.draw_q025 <= row.draw_q50 <= row.draw_q975
                and int(row.draw_q025 <= row.truth_km3 <= row.draw_q975) == row.covered,
                "Invalid or duplicate interval")
        values[tag] = np.r_[np.log10(volumes[:-1])-np.log10(row.truth_km3), row.passed, row.covered]
    require(set(values) == set(product(FAMILIES, SEEDS, ARMS, MODES)), "Unmatched trial identity")
    return {shape: np.array([values[shape, seed, arm, mode]
                            for mode, arm, seed in product(MODES, ARMS, SEEDS)]).reshape(3, 21, 6)
            for shape in FAMILIES}


def ticks(panel):
    """Choose log-ratio ticks once across the three versions for each field."""
    lo, hi = panel[:, :, :4].min(), panel[:, :, :4].max()
    lo, hi = min(lo, -.15), max(hi, .15)
    pad = .09*(hi-lo)
    lo, hi = lo-pad, hi+pad
    step = next(k for k in (.1, .2, .25, .5, 1., 2., 3., 5., 10., 20., 50., 100., 200., 500.)
                if (hi-lo)/k <= 5.5)
    grid = step*np.arange(np.ceil(lo/step), np.floor(hi/step)+1.)
    labels = [f"{10**x:.3g}" if -2. < x < 3. else rf"$10^{{{x:g}}}$" for x in grid]
    return lo, hi, grid, labels


def intervals(groups, *, manufactured=False):
    warning = int(sum((group[:, :, 4] == 0.).sum() for group in groups.values()))
    fig, panels = plt.subplots(4, 3, figsize=(15., 11.25))
    fig.subplots_adjust(left=.066, right=.982, top=.805, bottom=.084, wspace=.075, hspace=.40)
    title = "Manufactured display check" if manufactured else "Which volume estimates recover the known total?"
    fig.text(.034, .945, title, fontsize=21., weight="bold", color=INK)
    fig.text(.034, .91, "Each value is a multiple of the true total. The three positions in each group follow the "
             "same layout order across the figure.", color=MUTED, fontsize=12.)
    legend = [
        Line2D([], [], color=BLUE, ls="", marker="o", ms=6., label="Integral of the median map"),
        Line2D([], [], color=INK, lw=1.5, marker="|", ms=11., mew=1.6, label="Coherent fields, median and central 95%"),
        Line2D([], [], color=WARM, lw=1.4, ls="--", label="Known total"),
        Line2D([], [], color=WARM, marker="s", ls="", markerfacecolor="white", ms=6., mew=1.5,
               label=f"Provisional map estimate ({warning} fits)"),
    ]
    fig.legend(handles=legend, ncols=4, loc="center", bbox_to_anchor=(.515, .867), frameon=False,
               labelcolor=INK, fontsize=11.)
    x = np.repeat(np.arange(7.), 3)+np.tile([-.24, 0., .24], 7)
    for i, (shape, field) in enumerate(groups.items()):
        lo, hi, grid, labels = ticks(field)
        for j, (mode, cells) in enumerate(zip(MODES, field, strict=True)):
            axis = panels[i, j]
            axis.spines[:].set_visible(False)
            axis.set_xlim(-.5, 6.5)
            axis.set_ylim(lo, hi)
            axis.set_xticks(range(7), list(LABELS.values()) if i == 3 else [""]*7, rotation=27., ha="right")
            axis.set_yticks(grid, labels if j == 0 else [""]*len(grid))
            axis.tick_params(length=0, colors=INK, labelsize=9., pad=4.)
            for k in (1, 3, 5):
                axis.axvspan(k-.5, k+.5, color="#f1f5f7", zorder=-2)
            for height in grid:
                if height:
                    axis.axhline(height, color=BORDER, lw=.7, zorder=-1)
            axis.axhline(0., color=WARM, linestyle="--", lw=1.2, zorder=1)
            point, low, middle, high, ok, included = cells.T
            passed = ok.astype(bool)
            axis.vlines(x, low, high, lw=1.15, color=INK, zorder=2)
            axis.hlines(middle, x-.082, x+.082, lw=1.4, color=INK, zorder=3)
            axis.scatter(x[passed], point[passed], color=BLUE, edgecolors="white", lw=.55, s=25., zorder=4)
            axis.scatter(x[~passed], point[~passed], marker="s", facecolors="white",
                         edgecolors=WARM, lw=1.5, s=23., zorder=5)
            axis.text(0., 1.036, FAMILIES[shape], transform=axis.transAxes, color=INK,
                      fontsize=11.2, weight="bold", ha="left")
            axis.text(1., 1.036, f"{int(included.sum())} of 21 include truth", transform=axis.transAxes,
                      color=MUTED, fontsize=9.8, ha="right")
            if not i:
                axis.text(.5, 1.20, MODE[mode], transform=axis.transAxes, color=BLUE,
                          ha="center", weight="bold", fontsize=13.)
    fig.text(.034, .018, "The vertical scale is logarithmic and may differ by field. Layout seeds from left to right "
             "are 72437, 191411 and 333667. A warning marks the entire fit.", color=MUTED, fontsize=10.2)
    return fig


def contrasts(contrasts):
    """Fixed roster of 14 model contrasts and 18 matched survey contrasts."""
    by = ["effect", "mode", "arm", "control", "subset"]
    table = contrasts.set_index(by)
    require(len(table) == 64 and table.index.is_unique, "Incomplete or duplicate pair summaries")
    groups = []
    for effect, current in (("transport", MODES[1:]), ("sampling", MODES)):
        for mode in current:
            items = []
            keys = [(arm, MODES[0]) for arm in ARMS] if effect == "transport" else CONTRASTS
            for arm, control in keys:
                def label(v):
                    return LABELS[v].replace("\n", " ")

                name = label(arm) if effect == "transport" else f"{label(arm)} − {label(control).lower()}"
                rows = [table.loc[effect, mode, arm, control, part] for part in ("all", "converged")]
                values = np.array([np.asarray(r[list(METRICS)], float) for r in rows]).T
                count = rows[1]["blocks"]
                require(rows[0]["blocks"] == 12 and 0 <= count <= 12 and count == int(count)
                        and np.isfinite(values[:, 0]).all()
                        and (np.isfinite(values[:, 1]).all() if count else np.isnan(values[:, 1]).all()),
                        "Invalid paired summaries")
                items.append((name, int(count), values))
            heading = (MODE[mode]+" − local direction" if effect == "transport"
                       else "Survey contrasts under "+MODE[mode].lower())
            groups.append((heading, items))
    return groups


def formatted(value):
    if np.isnan(value):
        return "—"
    if 0. < abs(value) < 1.e-12:
        return "≈0"
    return "0" if not value else f"{value:+.3g}".replace("-", "−")


def paired(groups, *, manufactured=False):
    palette = np.array([[.86, .39, .16], [.03, .54, .48]])
    values = np.array([m for _, items in groups for _, _, m in items])
    maximum = np.nanmax(np.abs(values), axis=(0, 2))
    fig = plt.figure(figsize=(13.6, 15.))
    title = "Manufactured display check" if manufactured else "What changed on the same survey layouts?"
    fig.text(.039, .958, title, color=INK, weight="bold", size=21.)
    fig.text(.039, .929, "Means subtract the named comparator within each field and layout. All includes 12 tests. "
             "Passed keeps only pairs in which both fits passed.", fontsize=11.4, color=MUTED)
    axis = fig.add_axes([.039, .062, .922, .837])
    axis.set(xlim=(0., 1.), ylim=(38.75, 0.))
    axis.axis("off")

    def text(x, y, value, *, align="center", color=INK, size=10.6, weight="normal"):
        axis.text(x, y, value, ha=align, va="center", color=color, fontsize=size, weight=weight)

    start, width = .344, .109
    for i, metric in enumerate(("Absolute log error", "Interval score", "Overlap at 1 cm")):
        text(start+(1+2*i)*width, .34, metric, weight="bold", size=11.8)
        for k, name in enumerate(("All", "Passed")):
            text(start+(k+.5+2*i)*width, 1.1, name, size=10., color=MUTED)
    text(.005, 1.1, "Survey or contrast", align="left", size=10., color=MUTED)
    text(.30, 1.1, "Passed", size=10., color=MUTED)
    y = 1.55
    for heading, group in groups:
        axis.add_patch(Rectangle((0., y), .998, .98, facecolor="#e6eef3", lw=0.))
        text(.006, y+.49, heading, align="left", weight="bold", size=11.5)
        y += 1.03
        for row, (name, count, matrix) in enumerate(group):
            text(.006, y+.47, name, align="left")
            text(.30, y+.47, str(count), weight="bold" if count < 12 else "normal")
            for j, pair in enumerate(matrix):
                for k, delta in enumerate(pair):
                    if np.isfinite(delta) and delta != 0.:
                        better = (delta < 0.) if j < 2 else (delta > 0.)
                        opacity = .36*np.sqrt(abs(delta)/maximum[j])
                        shade = 1.+opacity*(palette[int(better)]-1.)
                    else:
                        shade = "#f0f1f1" if np.isnan(delta) else "white"
                    x = start+(2*j+k)*width
                    axis.add_patch(Rectangle((x+.001, y), width-.002, .95, facecolor=shade, lw=0.))
                    text(x+.5*width, y+.47, formatted(delta))
            y += .993
        y += .025
    fig.text(.039, .034, "Teal favors the first condition, orange the comparator. Tint is scaled separately for each "
             "metric. A dash means no pair passed.", color=INK, fontsize=10.6)
    fig.text(.039, .016, "The 12 tests share layouts, readings and fields. These descriptive contrasts do not "
             "measure uncertainty across real eruptions.", color=MUTED, fontsize=10.6)
    return fig


def reviewed(release):
    output = calibration_summary.tables(release)
    calibration_crosscheck.report(release, release/"score-check", verify=True)
    return ratio_data(output["trials"]), contrasts(output["contrasts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=STUDY/"synthetic")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ratios, comparisons = private_call(parser, reviewed, args.release)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, draw, data in (("volume-ratios", intervals, ratios), ("pairs", paired, comparisons)):
        fig = draw(data)
        fig.savefig(args.output/(name+".png"), dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
