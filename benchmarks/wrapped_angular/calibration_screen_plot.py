"""Show screening loss in the analytic one-coordinate stress test."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import pandas as pd

from .calibration_receipts import require

SHAPES = (("single", "#116e82", "o"), ("secondary", "#674399", "D"),
          ("diffuse", "#7d8730", "s"), ("fork", "#c04818", "o"))


def plot(folder):
    table = pd.read_csv(folder / "results.csv")
    rows = table[(table.context == "cluster") & (table.dependence == "conditional")]
    ink = "#13293d"
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.5, 6.8))
    fig.subplots_adjust(top=.74, left=.10, right=.962, wspace=.09, bottom=.21)
    fig.text(.025, .935, "Posterior probability lost at the first screening step",
             fontsize=18, weight="bold", color=ink)
    fig.text(.025, .881, "Hypothetical readings below 0.2 cm at one synthetic coordinate, with fitted dependence",
             color=ink, fontsize=11.8)
    items = [("nearest-vent", "Closest upper limit to vent"), ("most-isolated", "Most isolated upper limit")]
    for ax, (location, title) in zip(axes, items, strict=True):
        for shape, color, marker in SHAPES:
            part = rows.loc[(rows.location == location) & rows.survey.str.startswith(shape)].sort_values("readings")
            require(len(part) == 6 and part.resolved.all(), "Missing fitted cluster series")
            ax.plot(part.readings, part.actual_loss, color=color, marker=marker, lw=2, ms=5.5,
                    markeredgecolor="white", markeredgewidth=.5)
            if shape == "fork":
                endpoint = part.iloc[-1]
                label = f"Row {endpoint.bounded_ids}   {endpoint.actual_loss:.1%}"
                ax.annotate(label, (32, endpoint.actual_loss), xytext=(-10, 1), textcoords="offset points",
                            ha="right", va="bottom", color=color, weight="bold", fontsize=10.3,
                            bbox=dict(facecolor="white", edgecolor="none", pad=2.))
        ax.set_title(title, fontsize=12, color=ink, weight="bold", pad=10)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(.86, 39)
        ax.set_ylim(6.e-6, 2.1)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=ink)
        ax.set_xticks([1, 2, 4, 8, 16, 32], [1, 2, 4, 8, 16, 32])
        ax.set_yticks([1.e-5, 1.e-4, .001, .01, .1, 1.], ["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color="#d5dee4", lw=.8)
        ax.axhline(2.e-5, color="#45596d", ls=(0, (4, 3)), lw=1.3)
    handles = [Line2D([], [], color=c, lw=2, marker=m, label=s.capitalize()) for s, c, m in SHAPES]
    handles.append(Line2D([], [], color="#45596d", lw=1.3, ls=(0, (4, 3)), label="0.002% comparison level"))
    fig.legend(handles=handles, ncols=len(handles), loc="lower left", bbox_to_anchor=(.015, .783),
               frameon=False, fontsize=10.6)
    fig.text(.53, .108, "Readings at the same location", color=ink, fontsize=11.4, ha="center")
    fig.text(.025, .034, "The product screen reports loss below 0.001% in all cases. Both annotated rows lie on the 522 km ring.",
             color=ink, fontsize=10.3)
    fig.savefig(folder / "screen-loss.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
