"""Display the seven-point and 22-bounded comparisons without pooling the two laws."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from .calibration_marginal_sites import ROLES
from .calibration_marginal_update import report
from .calibration_receipts import require


INK = "#142F43"
MUTED = "#425D6D"
POINT = "#BA4C14"
BOUNDED = "#006D72"
LABELS = ("Nearest measurement", "Farthest measurement", "Vent", "Angular gap", "Exterior gap")
KINDS = {"fixed": "Four fixed thicknesses", "quantile": "Three packet quantiles"}
METRICS = {"mean": "Survey-weighted mean", "maximum": "Largest difference"}


def inventory(summary):
    """Require sensitivity limits around each estimate, including on point-only surveys."""
    rows = {}
    for record in summary.to_dict("records"):
        flags = record["bounded"]
        kind, role = record["kind"], record["role"]
        n = 22 if flags else 7
        q = 4 if kind == "fixed" else 3
        require(kind in KINDS and role in ROLES and record["surveys"] == n
                and record["comparisons"] == n*q, "Wrong probe or threshold count")
        for label in METRICS:
            key = (flags, kind, role, label)
            a = record[label+"_lower"]
            b = record[label]
            c = record[label+"_upper"]
            require(key not in rows and 0. <= a <= b <= c <= 1.,
                    "Repeated or crossed probe measurement")
            rows[key] = np.array([a, b, c])*100
    require(len(rows) == 40, "Missing role comparisons")
    return rows


def draw(rows):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0))
    fig.subplots_adjust(left=.205, right=.976, top=.732, bottom=.165, wspace=.087, hspace=.36)
    fig.text(.032, .936, "How much probability changes at a single location", fontsize=19.5,
             color=INK, weight="bold")
    fig.text(.032, .887, "Absolute differences in latent thickness probabilities  ·  "
             "Initial estimates compared with the archived packet", fontsize=11.8, color=MUTED)
    handles = [
        Line2D([], [], color=POINT, marker="D", lw=1.6, label="7 surveys with point measurements only"),
        Line2D([], [], color=BOUNDED, marker="o", lw=1.6, label="22 surveys with bounded readings"),
        Line2D([], [], color=MUTED, ls="--", lw=1.15, label="One percentage point"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.026, .827), ncol=3,
               fontsize=10.8, frameon=False, labelcolor=INK, handlelength=2.0, columnspacing=2.)
    end = max(v[-1] for v in rows.values())
    ticks = [0, .00001, .0001, .001, .01, .1, 1, 10, 100]
    labels = ["0", "10⁻⁵", "10⁻⁴", "0.001", "0.01", "0.1", "1", "10", "100"]
    cap = next(x for x in (1.35, 10.8, 110.) if x >= end*1.05)
    select = [i for i, tick in enumerate(ticks) if tick < cap]
    for i, kind in enumerate(KINDS):
        for j, label in enumerate(METRICS):
            axis = axes[i, j]
            axis.set_title(f"{KINDS[kind]}   /   {METRICS[label]}", fontsize=11.3, color=INK,
                           weight="bold", pad=9)
            axis.spines[:].set_visible(False)
            axis.set_xscale("symlog", linthresh=1.e-5, linscale=.72)
            axis.set_xlim(-2.e-6, cap)
            axis.set_xticks([ticks[k] for k in select], [labels[k] for k in select])
            axis.set_ylim(4.5, -.5)
            axis.set_yticks(np.arange(5), LABELS if j == 0 else [])
            axis.tick_params(axis="both", labelsize=10.2, colors=INK, length=0, pad=6)
            axis.xaxis.set_minor_locator(NullLocator())
            axis.set_axisbelow(True)
            axis.grid(True, axis="x", color="#DBE3E5", lw=.8)
            for y in (1, 3):
                axis.axhspan(y-.5, y+.5, color="#F4F7F8", zorder=-3)
            axis.axvline(1., color=MUTED, ls="--", lw=1.05)
            for y, role in enumerate(ROLES):
                low, mid, high = rows[True, kind, role, label]
                axis.plot([low, high], [y+.13]*2, lw=2., color=BOUNDED, zorder=2)
                axis.scatter(mid, y+.13, marker="o", s=43, c=BOUNDED, edgecolors="white", lw=.7, zorder=3)
                low, mid, high = rows[False, kind, role, label]
                axis.plot([low, high], [y-.13]*2, lw=2., color=POINT, zorder=2)
                axis.scatter(mid, y-.13, marker="D", s=29, c=POINT, edgecolors="white", lw=.65, zorder=3)
    fig.text(.592, .085, "Percentage points  ·  Log scale above 0.00001", color=INK,
             fontsize=11.7, weight="bold", ha="center")
    fig.text(.032, .028, "Bars allow for geometry and numerical sensitivity. Surveys with bounded readings "
             "also include simultaneous 95% simulation limits.", fontsize=10.3, color=MUTED)
    return fig


def plot(output):
    tables = report(output/"adjusted")
    figure = draw(inventory(tables["summary"]))
    figure.savefig(output/"probes.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
