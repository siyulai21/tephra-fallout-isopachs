"""Illustrate a ceiling and distinguish its numerical interval from actual probabilities."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri


INK = "#192f42"
TEAL = "#046b67"
RUST = "#a34815"
SLATE = "#4e6175"


def draw(table, output):
    modes = ["one_normal", "independent", "opposed"]
    sample = table[(table.threshold_km3 == 10.) & (table.step == .25)].set_index("law").loc[modes]
    keys = ["log_secant", "log_limit", "log_tangent", "log_moment"]
    if len(sample) != 3 or (sample[keys].nunique() != 1).any():
        raise ValueError("Expected the three dependence laws with identical marginal distributions")
    left, crossing, line, best = np.exp(sample[keys].iloc[0].to_numpy())
    actual = np.exp(sample.log_truth.to_numpy())
    if not actual.max() < left <= crossing <= line <= best:
        raise ValueError("Different pair-control experiment")
    q = np.sort(np.r_[np.linspace(0., .18, 1001), crossing])
    sd = np.array([.6, 1.1])
    mass = np.exp(np.array([.2, -.4])+.5*sd**2)
    h = ndtr(ndtri(q[:, None])+sd) @ mass
    np.testing.assert_allclose(h[q == crossing], 10.*crossing, rtol=1.e-11)

    fig = plt.figure(figsize=(12.6, 6.), dpi=150)
    a = fig.add_axes([.097, .244, .382, .49])
    b = fig.add_axes([.673, .244, .291, .49])
    fig.text(.048, .91, "What the marginal distributions leave unresolved", fontsize=19,
             color=INK, weight="bold")
    fig.text(.048, .846, "Two lognormal contributions have the same individual distributions in each example. "
             "Only their dependence changes.", color=INK, fontsize=11.)
    for panel in (a, b):
        for side in ("left", "top", "right"):
            panel.spines[side].set_visible(False)
        panel.spines["bottom"].set_color("#a2b1bb")
        panel.tick_params(axis="both", colors=INK, labelsize=10., length=0., pad=6.)
        panel.set_xlim(0., .18)
        panel.set_xticks(np.arange(0., .17, .04), [f"{x}%" for x in (0, 4, 8, 12, 16)])
        panel.grid(axis="x", color="#e5eaed", lw=.8)
        panel.set_axisbelow(True)
    a.set_title("Where the two curves cross", fontsize=12., color=INK, weight="bold", loc="left", pad=13)
    a.fill_between(q, 10.*q, h, where=q <= crossing, color="#d4efeb")
    a.plot(q, h, color=TEAL, lw=2.5, label="Sum of marginal tail integrals")
    a.plot(q, 10.*q, color=SLATE, lw=1.9, label="10 km³ × probability")
    a.plot([crossing, crossing], [0., 10.*crossing], ls="--", lw=1.1, color=RUST)
    a.scatter([crossing], [10.*crossing], facecolor=RUST, edgecolor="white", s=74., zorder=5)
    a.annotate(f"{crossing:.2%}", xy=(crossing, 10.*crossing), xytext=(.10, .42),
               fontsize=11., weight="bold", color=RUST, va="center",
               arrowprops=dict(arrowstyle="-", color=RUST, lw=1.))
    a.set_ylim(0., 1.85)
    a.set_yticks([0., .5, 1., 1.5])
    a.set_ylabel("Contribution to expected volume (km³)", color=INK, fontsize=10., labelpad=8.)
    a.legend(frameon=False, loc="upper left", fontsize=9., labelcolor=INK, handlelength=2.)
    b.set_title("Probability of exceeding 10 km³", fontsize=12., color=INK, weight="bold",
                loc="left", pad=13)
    b.set_ylim(-.55, 4.85)
    b.set_yticks([4., 3., 2., .73, -.17],
                 ["Aligned", "Independent", "Opposed", "Crossing", "Seven orders"])
    b.axhline(1.4, color="#d3dbe1", lw=.8)
    for y, value in zip((4., 3., 2.), actual, strict=True):
        b.plot([0., value], [y, y], color=TEAL, linewidth=2.)
        b.plot(value, y, "o", color=TEAL, markersize=7.)
        b.text(value+.008, y, f"{value:.2%}", va="center", fontsize=10., color=TEAL, weight="bold")
    for y, value in ((.73, crossing), (-.17, best)):
        b.plot([0., value], [y, y], color=RUST, lw=2., alpha=.8)
        b.plot(value, y, "|", color=RUST, markersize=13., markeredgewidth=2.)
        past = value > .13
        b.text(value+(-.006 if past else .007), y+(.24 if past else 0.), f"{value:.2%}",
               va="center", ha="right" if past else "left", fontsize=10., color=RUST, weight="bold")
    fig.text(.048, .125, "The numerical bracket from 7.25% to 7.37% encloses the crossing. "
             "All three actual probabilities are smaller.", fontsize=11., color=INK, weight="bold")
    fig.text(.048, .062, "The shaded region shows probabilities compatible with the marginal inequality. "
             "This synthetic example uses no field data.", color=INK, fontsize=10.)
    fig.savefig(output, facecolor="white", metadata={"Software": "tephra-fallout-isopachs"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(pd.read_csv(args.paired), args.output)


if __name__ == "__main__":
    main()
