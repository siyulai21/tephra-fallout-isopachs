"""Compare typical and average radial thickness in the registered still-air example."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator


INK = "#192f42"
TEAL = "#006861"
RUST = "#a74415"
PURPLE = "#5f4a91"
SLATE = "#586d7c"


def draw(source, output):
    table = pd.read_csv(source)
    x = table[(table.scale_km == 192.) & (table.reach_km == 10000.)
              & (table.amplitude == 2.) & (table.power == 1.) & (table.arc_km > 0.)]
    if len(x) != 13 or not x.arc_km.is_monotonic_increasing:
        raise ValueError("Expected the fixed stress example at the 13 positive distances")
    median, mean, centered, mixture = (np.exp(x[c]) for c in (
        "log_median_ratio", "log_mean_of_ratio", "centered_ratio_log_median", "mix_log_mean_of_ratio"))
    arc = x.arc_km
    fig = plt.figure(figsize=(12.6, 6.7), dpi=144)
    fig.text(.047, .915, "Median and mean thickness can move in opposite directions",
             fontsize=18., color=INK, weight="bold")
    fig.text(.047, .856, "Still air, 192 km source scale and 10,000 km reach. Each ratio compares a location "
             "to the vent in the same prior field.", fontsize=11., color=INK)
    a = fig.add_axes([.106, .267, .385, .465])
    b = fig.add_axes([.566, .267, .385, .465])
    for i, panel in enumerate((a, b)):
        panel.set_yscale("log")
        panel.set_xscale("log")
        panel.set_xlim(.7, 30700.)
        panel.set_ylim(4.e-10, 500.)
        panel.set_xticks([1., 10., 100., 1000., 10000.], ["1", "10", "100", "1,000", "10,000"])
        panel.set_yticks([1.e-9, 1.e-6, 1.e-3, 1., 100.],
                         [r"$10^{-9}$", r"$10^{-6}$", "0.001", "1", "100"])
        panel.xaxis.set_minor_locator(NullLocator())
        panel.yaxis.set_minor_locator(NullLocator())
        for side in ("left", "top", "right"):
            panel.spines[side].set_visible(False)
        panel.spines["bottom"].set_color("#a2b1bb")
        panel.tick_params(axis="both", colors=INK, labelsize=10., length=0., pad=6.)
        panel.set_xlabel("Authalic surface distance from vent (km)", fontsize=10., color=INK, labelpad=8.)
        panel.grid(axis="y", lw=.8, color="#e0e7eb")
        panel.set_axisbelow(True)
        panel.axhline(1., color=SLATE, lw=1.1, ls=":")
        panel.plot(arc, median, lw=2.3, color=TEAL, marker="o", ms=4.5,
                   label="Original median" if not i else "Median under both regularity levels")
        if not i:
            panel.set_ylabel("Thickness ratio", fontsize=10., color=INK, labelpad=6.)
    a.plot(arc, mean, lw=2.1, marker="D", ms=4., color=RUST, label="Original mean")
    a.plot(arc, centered, lw=1.8, marker="s", ms=4., ls="--", color=PURPLE, label="Median after centering")
    b.plot(arc, mean, lw=1.6, color=RUST, alpha=.7, ls="--", label="Original mean")
    b.plot(arc, mixture, lw=2.1, marker="D", ms=4., color=PURPLE, label="Mean under the regularity mixture")
    a.set_title("Center the mean on the transport ratio", fontsize=12., color=INK,
                weight="bold", loc="left", pad=14.)
    b.set_title("Limit residual variation from the vent", fontsize=12., color=INK,
                weight="bold", loc="left", pad=14.)
    for panel in (a, b):
        panel.legend(loc="lower left", frameon=False, fontsize=9., labelcolor=INK,
                     handlelength=2., borderaxespad=.2, bbox_to_anchor=(0., .055))
    fig.text(.047, .115, "Centering brings the mean down to the original median. "
             "Regularizing the residual leaves the median unchanged.", fontsize=10.6,
             weight="bold", color=INK)
    fig.text(.047, .059, "Amplitude 2, power 1, zero inner radius and local support. "
             "Lines connect the prespecified distances on log scales. No observations enter.", fontsize=10.,
             color=INK)
    fig.savefig(output, facecolor="white", metadata={"Software": "tephra-fallout-isopachs"})
    plt.close(fig)


def summarize(profiles):
    """Descriptive medians of physical-scale multipliers by residual amplitude."""
    table = pd.read_csv(profiles)
    sites = table[table.slug != "zero-inner-zero-support"]
    rows = []
    for (where, amplitude), group in sites.groupby(["location", "amplitude"], sort=False):
        if (len(group) != 232 or group.slug.nunique() != 29
                or group.duplicated(["slug", "scale_km", "power"]).any()
                or group.outside_radial_span_km.isna().any()):
            raise ValueError("Each survey and geometry must be included exactly once")
        inside = group.loc[group.outside_radial_span_km == 0., "slug"].nunique()
        row = dict(location=where, amplitude=amplitude, combinations=len(group), inside_surveys=inside)
        for field in ("log_mean_over_median", "log_ratio_of_means", "log_mean_of_ratio",
                      "log_ratio_halfwidth95"):
            for prefix in ("", "cap2_", "cap10_", "mix_"):
                row[prefix+field[4:]] = np.median(np.exp(group[prefix+field]))
        for field in ("log_ratio_of_means", "log_mean_of_ratio"):
            logfactor = group[field]
            for threshold in (2, 10):
                row[f"{field[4:]}_over_{threshold}"] = int((logfactor > np.log(threshold)).sum())
                row[f"{field[4:]}_under_1_{threshold}"] = int((logfactor < -np.log(threshold)).sum())
        row["delta_negative"] = int((group.log_ratio_of_means < -1.e-9).sum())
        rows.append(row)
    if len(rows) != 34:
        raise ValueError("Missing distance level")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.profiles).to_csv(args.summary, float_format="%.15g", index=False)
    draw(args.source, args.output)


if __name__ == "__main__":
    main()
