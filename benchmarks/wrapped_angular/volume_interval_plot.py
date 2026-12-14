"""Draw simultaneous Enco simulation intervals from the released records."""

import argparse
from math import exp
from pathlib import Path

from .volume_plot import BLUE, FONT, GREY, LINE, MODES, ORDER, PURPLE, ROOT, RUST, TAGS, TEAL, rows
from .volume_records import audit

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter


def plot():
    audit(ROOT)
    data = {
        (r["shape"], r["prior"], r["target"]): r
        for r in rows(ROOT / "replication" / "intervals.csv")
        if r["case"] == "enco"
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 7.5), width_ratios=[1, 1.3, 1.05])
    fig.subplots_adjust(0.185, 0.194, 0.97, 0.78, 0.18)
    fig.text(
        0.035,
        0.924,
        "Enco’s median and upper tail can move in opposite directions",
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.036,
        0.865,
        "Each bar shows 95% simultaneous uncertainty from simulation. Dots pool four streams of 16,384 draws per shape.",
        color=GREY,
        fontsize=12.3,
    )
    positions = [1, 2, 3, 4, 5, 7, 8, 9, 10]
    for i, (ax, target, title, ticks, limits) in enumerate(
        zip(
            axes,
            ("log_q500", "log_q975", "gt100"),
            ("Median  ·  km³", "97.5th percentile  ·  km³", "Chance above 100 km³  ·  %"),
            ([1.5, 1.7, 1.9, 2.1], [10, 30, 100, 300, 1000, 3000], [0, 1, 2, 3, 4, 5, 6]),
            ((1.42, 2.25), (9.0, 5300.0), (-0.15, 6.95)),
            strict=True,
        )
    ):
        ax.set_title(title, pad=12)
        if i == 1:
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xticks(ticks)
        ax.set_xlim(*limits)
        ax.set_yticks(positions, TAGS if i == 0 else [""] * len(TAGS))
        ax.set_ylim(10.58, -0.45)
        ax.grid(axis="x", color=LINE, lw=0.95)
        ax.tick_params(length=0, pad=6)
        for y, name, bg, colour in (
            (0, "Original shape", "#e2f0ee", TEAL),
            (6, "Tapered shape", "#eeeaf6", PURPLE),
        ):
            ax.axhspan(y - 0.43, y + 0.42, color=bg, zorder=-3)
            if i == 0:
                ax.text(
                    0.032,
                    y,
                    name,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=colour,
                    weight="bold",
                )
        if i > 0:
            cut, label = (100, "100 km³") if i == 1 else (2.5, "2.5%")
            ax.axvline(cut, 0, 0.922, color=RUST, ls=(0, (3, 3)), lw=1.4, zorder=2)
            ax.text(cut, 0, label, va="center", ha="center", color=RUST, weight="bold", fontsize=10.6)
        for y, (j, prior) in zip(positions, ORDER, strict=True):
            r = data[(MODES[j], prior, target)]
            values = [float(r[k]) for k in ("lower", "estimate", "upper")]
            a, x, b = [exp(v) if i < 2 else v * 100 for v in values]
            if not limits[0] < a <= x <= b < limits[1]:
                raise ValueError("Clipped interval")
            color = RUST if r["side"] == "unresolved" else (TEAL, PURPLE)[j]
            ax.plot([a, b], [y, y], lw=3, color=color, zorder=3, solid_capstyle="round")
            ax.scatter([x], [y], s=58, facecolor=BLUE, edgecolor="white", linewidths=1.15, zorder=4)
    fig.text(
        0.036,
        0.09,
        "Orange bars cross the decision threshold. The middle panel uses a log scale. The other two use linear scales.",
        color=GREY,
        fontsize=11.5,
    )
    fig.text(
        0.036,
        0.046,
        "The × and ÷ rows shift the prior volume scale. All estimates are conditional on the model, observations and spatial integration rule.",
        color=GREY,
        fontsize=11.5,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    with plt.rc_context(FONT):
        fig = plot()
        fig.savefig(output, dpi=153, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
