"""Plot paired changes in core odds and mapped volume from the PP 1250 reinspection."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .helens_influence import ROOT

RESULTS = ROOT / "comparisons/wrapped-angular-covariance/field-identity/helens"
INK, PALE, WARM, COOL, DEEP = "#172e41", "#dce4eb", "#b64523", "#006f79", "#284f77"


def increments(data, minima, scheme="subset"):
    """All paired insertions of A1, ordered by number of other graphical logs."""
    table = data[(data.include_minima == minima) & (data.bearing_prior == scheme)]
    table = table.set_index("subset").reindex(range(64))
    values = table.loc[:, ["log_odds_48_12_lo", "log_odds_48_12_hi"]].to_numpy()
    if not np.all(np.isfinite(values)) or (values[:, 1] < values[:, 0]).any():
        raise ValueError("Missing or invalid log-odds bounds")
    deltas = values[1::2] - values[::2, ::-1]
    counts = np.array([i.bit_count() for i in range(32)])
    return counts, deltas


def figure(folder=RESULTS):
    data = pd.read_csv(folder / "subsets.csv")
    radii = pd.read_csv(folder / "profile-annuli.csv")
    fig, (bars, dots) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.subplots_adjust(top=0.765, left=0.146, right=0.965, bottom=0.198, wspace=0.27)
    fig.text(
        0.029,
        0.919,
        "Mount St. Helens  •  The influence of the nearest logged section",
        fontsize=17,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.029,
        0.85,
        "All comparisons retain the same 180 sites. Section A1 brackets 17.7–18.0 cm at 2.59 km.",
        fontsize=11,
        color=INK,
    )
    for ax in (bars, dots):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelcolor=INK, labelsize=10)
        ax.set_axisbelow(True)
    bars.grid(axis="x", color=PALE)
    cases = [
        "first",
        "only-A1-added",
        "intervals-without-A1",
        "intervals",
        "minima",
        "revised-without-A1",
        "revised",
    ]
    labels = [
        "Original 180",
        "+ A1",
        "+ other five",
        "+ all six",
        "Add 20 minima",
        "+ other five",
        "+ all six",
    ]
    y = [7, 6, 5, 4, 2.35, 1.35, 0.35]
    # Separate cases without and with the 20 partial sections.
    bars.axhline(3.19, color=PALE)
    bars.set_yticks(y, labels)
    shells = radii[radii.order == 20].pivot(index="case", columns="low_km", values="volume_km3").loc[cases]
    total = np.zeros(len(cases))
    for name, value, color in (
        ("0–3 km", shells[0.0], WARM),
        ("3–30", shells[3.0], "#edb550"),
        ("Beyond 30", shells.loc[:, 30.0:].sum(axis=1), DEEP),
    ):
        bars.barh(y, value, left=total, color=color, height=0.61, label=name)
        total += value.to_numpy()
    for pos, volume in zip(y, total, strict=True):
        bars.text(volume + 0.06, pos, f"{volume:.3f}", va="center", color=INK, fontsize=10)
    bars.legend(
        loc="upper left",
        bbox_to_anchor=(0, 1.12),
        borderaxespad=0,
        ncol=3,
        frameon=False,
        handlelength=1.4,
        labelcolor=INK,
        columnspacing=1.2,
        fontsize=9.8,
    )
    bars.set(xlim=(0, 4.78), xticks=range(5), ylim=(-0.23, 7.62))
    bars.set_xlabel("Integral of the median map (km³)", color=INK, fontsize=11, labelpad=9)

    dots.grid(axis="y", color=PALE)
    dots.axhline(0, color=INK, lw=0.9)
    for use, color, marker in ((False, WARM, "o"), (True, COOL, "s")):
        k, changes = increments(data, use)
        for i in range(6):
            pairs = changes[k == i]
            x = i + (np.linspace(-0.28, 0.28, len(pairs)) if len(pairs) > 1 else np.zeros(1))
            dots.vlines(x, pairs[:, 0], pairs[:, 1], lw=1.55, color=color)
            dots.scatter(x, pairs.mean(axis=1), color=color, s=13, marker=marker)
        label = "With 20 minima" if use else "Without minima"
        dots.text(-0.20, -1.22 if use else 6.76, label, color=color, fontsize=10.8, weight="bold")
    dots.set(ylim=(-2.7, 7.73), xlim=(-0.45, 5.45), yticks=[-2, 0, 2, 4, 6], xticks=range(6))
    dots.set_title("Change in log odds after adding A1  •  48 vs 12 km", color=INK, pad=9, fontsize=10.7)
    dots.set_xlabel("Number of other graphical sections", color=INK, fontsize=11, labelpad=9)
    fig.text(
        0.029,
        0.03,
        "Each dot pairs two fits of the same subset. The bounds on each change are narrower than the markers.",
        fontsize=9.7,
        color=INK,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "profile.png")
    args = parser.parse_args()
    plot = figure()
    plot.savefig(args.output, dpi=180, metadata={"Software": "tephra-fallout-isopachs"})
    plt.close(plot)
