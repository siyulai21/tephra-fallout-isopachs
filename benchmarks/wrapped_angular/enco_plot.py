"""Show where archived draw counts can and cannot resolve very rare volumes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from .enco_tail import archived, cases, exceedance_bounds, tangent


TITLES = {"mocho-enco": "Enco", "vesuvius-pollena-472": "Vesuvius–Pollena"}
INK, LINE, FILL, PLANET = "#192f42", "#0d6472", "#c6e8e4", "#97430d"


def survival(root):
    for slug in TITLES:
        folder = cases(root)[slug]["folder"]
        regional, domain, edges, report, draws = archived(folder)
        planet = 4.*np.pi/3.*domain.authalic_radius_km**3
        table = tangent(regional, domain, edges, RULES[-1])
        # Resolve individual jumps in the rare tail. The plot uses the
        # left limit 1/n at a unique sample maximum on logarithmic axes.
        top = np.sort(draws.ravel())[-64:]
        if top[-1] == top[-2]:
            raise ValueError("Plot annotation requires a unique sample maximum")
        thresholds = np.unique(np.r_[np.logspace(-1., 20., 421), planet, top])
        for v in thresholds:
            lo, hi = exceedance_bounds(table, v)
            yield dict(slug=slug, volume_km3=v, planet=v == planet,
                       exceedances=(draws > v).sum(), draws=draws.size, sample_max_km3=draws.max(),
                       lower=lo @ table.weight, upper=hi @ table.weight,
                       posterior_sha256=report["artifacts_sha256"]["posterior.npz"])


def draw(frame, output):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.5, 5.7), dpi=165)
    fig.subplots_adjust(left=.086, right=.982, top=.72, bottom=.20, wspace=.095)
    fig.text(.035, .925, "How much of the volume tail appears in a finite sample?",
             color=INK, fontsize=17, weight="bold")
    legend = [
        Patch(facecolor=FILL, label="Bounds from the retained posterior"),
        Line2D([], [], color=LINE, linewidth=2., label="Fraction of archived draws above threshold"),
        Line2D([], [], color=PLANET, linewidth=1.3, linestyle="--", label="Earth-sized sphere"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.026, .902), ncol=3, frameon=False,
               fontsize=10.5, labelcolor=INK)
    for ax, (slug, title) in zip(axes, TITLES.items(), strict=True):
        sub = frame[frame.slug == slug]
        planet = sub[sub.planet].iloc[0]
        empirical = sub.exceedances / sub.draws
        valid = empirical > 0.
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(.1, 1.e20)
        ax.set_ylim(1.e-7, 1.2)
        ax.set_xticks(10.**np.arange(0, 21, 4))
        ax.set_yticks(10.**np.arange(-6, 1, 2))
        ax.tick_params(length=0, pad=6., labelsize=10, colors=INK)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ("bottom", "left"):
            ax.spines[s].set_color("#afc0c5")
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="#e5edef", linewidth=.7)
        ax.fill_between(sub.volume_km3, np.maximum(sub.lower, 1.e-10), sub.upper, color=FILL)
        ax.axvline(planet.volume_km3, color=PLANET, ls="--", lw=1.3)
        ax.step(np.r_[sub.volume_km3[valid], planet.sample_max_km3],
                np.r_[empirical[valid], 1./planet.draws], where="post", color=LINE, lw=1.9)
        ax.plot(planet.sample_max_km3, 1./planet.draws, marker="o", markersize=4.5, color=LINE)
        ax.set_title(title, color=INK, fontsize=13, weight="bold", loc="left", pad=12)
        ax.set_title(f"{int(planet.exceedances):,} of {int(planet.draws):,} exceed Earth",
                     color=PLANET, fontsize=10, loc="right", pad=12)
        ax.set_xlabel("Volume threshold (km³)", color=INK, labelpad=8, fontsize=10.5)
        ax.annotate("Sample maximum", xy=(planet.sample_max_km3, 1./planet.draws),
                    xytext=(-4, -13) if slug == "mocho-enco" else (4, -13),
                    textcoords="offset points", ha="right" if slug == "mocho-enco" else "left",
                    va="top", color=LINE, fontsize=9)
    axes[0].set_ylabel("Probability of exceedance", color=INK, labelpad=7, fontsize=10.5)
    fig.text(.035, .035, "Shading shows mathematical bounds on the 20 × 144 Earth grid. "
             "Dots mark the largest archived draws. Both axes are logarithmic.", color=INK, fontsize=9.5)
    fig.savefig(output / "survival.png", metadata={"Software": "tephra-fallout-isopachs"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--redraw", action="store_true", help="Use the existing numerical table")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "survival.csv"
    if not args.redraw:
        pd.DataFrame(survival(args.root)).to_csv(path, index=False, float_format="%.12g")
    draw(pd.read_csv(path), args.output)


if __name__ == "__main__":
    main()
