"""Illustrate one complete-ring example from the twenty matched slope guarantees."""

import argparse
from fractions import Fraction as Q
import json
from math import log
from pathlib import Path
from zipfile import ZipFile

from matplotlib import pyplot as plt
import numpy as np
from scipy.special import exprel, gammainc

from . import calibration_slope_report as driver
from .calibration_slopes import Problem, verify
from .calibration_tangent import DISK, check, read_number


KEY = "twelve-L10000-e0.05-a0"
INK = "#122E43"
MUTED = "#415C6E"
LOW = "#08736B"
HIGH = "#B44D22"


def logarithm(x):
    check(x > 0, "Missing positive display value")
    return log(x.numerator)-log(x.denominator)


def radial_sum(r, heights):
    """Integrate each linear segment in log thickness between consecutive switch locations."""
    length = np.diff(r)
    step = -np.diff(np.asarray(heights, dtype=float))
    check(np.all(length > 0) and min(step) >= -1.e-10, "Expected a decreasing mean")
    step = np.maximum(0., step)
    rel = exprel(-step)
    second = np.divide(gammainc(2., step), step**2, where=step > 1.e-5,
                       out=.5-step/3.+step**2/8.)
    mass = length*np.exp(heights[:-1])*(r[:-1]*rel+length*second)
    return np.r_[0., np.cumsum(mass)*2.e-5*np.pi]


def paths(problem, switches, resolution=800):
    """Evaluate pointwise min/max profiles from the shared reports and check their integrals."""
    result = verify(problem, switches)
    check(result["summary"]["target"], "Incomplete slope witness")
    marks = []
    for row in result["weights"]:
        lo, hi = map(read_number, (row["report_low"], row["report_high"]))
        marks.append(logarithm((lo+hi)/2))
    sites = np.array(problem.radii, dtype=float)
    y = np.array(marks)
    u = np.array(list(map(Q, switches)), dtype=float)
    knots = np.r_[sites[:-1]+u, sites[1:]-u]
    grid = np.unique(np.r_[0., np.geomspace(1., float(DISK), resolution), sites, knots])
    delta = grid[:, None]-sites
    a, b = float(problem.slow), float(problem.fast)
    eps = float(problem.relative)
    trajectories = []
    for sign, left, right, best in ((-1, a, b, np.max), (1, b, a, np.min)):
        base = y+np.log1p(sign*eps)
        height = best(base-np.where(delta < 0., left, right)*delta, axis=1)
        np.testing.assert_allclose(height[np.searchsorted(grid, sites)], base, atol=1.e-10, rtol=0.)
        volume = radial_sum(grid, height)
        target = (float(problem.minimum) if sign < 0
                  else float(result["summary"]["larger_volume_lower"]))
        check(np.isclose(volume[-1], target, rtol=1.e-9, atol=1.e-10),
              "Plotted cumulative volume differs from outward check")
        trajectories.append((height, volume))
    return grid, sites, y, trajectories


def example(output):
    receipt = json.loads((output/"receipt.json").read_text())
    archive = output/driver.ARCHIVE
    check(driver.primary.digest(archive) == receipt["files"][archive.name],
          "Changed slope archive")
    with ZipFile(archive) as bundle:
        row = json.loads(bundle.read(KEY+".json"))
    survey = driver.designs()[KEY]
    driver.replay(survey, row)
    return paths(Problem.from_survey(survey), row["history"][-1]["switches"])


def draw(grid, sites, y, trajectories):
    fig, (means, totals) = plt.subplots(1, 2, figsize=(12.5, 6.5))
    fig.subplots_adjust(left=.077, right=.964, bottom=.229, top=.731, wspace=.225)
    fig.text(.025, .924, "Twelve circles still leave room for different thinning curves",
             fontsize=18.8, weight="bold", color=INK)
    fig.text(.025, .863, "5% tolerance on full-circle mean reports  ·  Local thinning lengths from "
             "3 to 10,000 km  ·  Minimum volume 25 km³", fontsize=11.25, color=MUTED)
    ticks = [4, 16, 64, 256, 1024, 4096, 12742]
    for panel, label in ((means, "Mean thickness (cm)"), (totals, "Cumulative volume (km³)")):
        panel.set_title(label, fontsize=12.4, weight="bold", pad=12, color=INK, loc="left")
        panel.set(xscale="log", xlim=(2., 14500.))
        panel.set_xticks(ticks, [f"{x:,d}" for x in ticks])
        panel.set_xlabel("Equal-area radius (km)", color=MUTED, labelpad=10)
        panel.tick_params(labelsize=9.1, colors=MUTED, length=3, pad=5)
        panel.minorticks_off()
        panel.vlines(sites, 0., 1., transform=panel.get_xaxis_transform(),
                     colors="#D4E1E7", linewidth=.75)
        panel.grid(axis="y", color="#E2E8EB", lw=.75)
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
        panel.spines[["bottom", "left"]].set_color("#BACAD3")
    # Plot log values directly, keeping the distal log curve finite even when
    # centimetres would underflow. Display all reports and clip only below them.
    lo = int(np.floor(y.min()/np.log(10.)))-1
    hi = int(np.ceil(max(t[0][0] for t in trajectories)/np.log(10.)))
    labels = np.arange(hi, lo-1, -max(1, round((hi-lo)/6)))
    means.set_yticks(labels, [rf"$10^{{{j}}}$" for j in labels])
    means.set_ylim(lo, hi+.5)
    totals.set_ylim(0., trajectories[1][1][-1]*1.17)
    for (profile, volume), color in zip(trajectories, [LOW, HIGH], strict=True):
        means.plot(grid, profile/np.log(10.), c=color, lw=2.4)
        totals.plot(grid, volume, c=color, lw=2.5)
        totals.annotate(f"{volume[-1]:,.1f} km³", (grid[-1], volume[-1]), color=color, size=10.7,
                        weight="bold", ha="right", xytext=(0, 8), textcoords="offset points")
    means.plot(sites, y/np.log(10.), "o", ms=5., mfc="white", mec=INK, mew=1.3, zorder=5)
    fig.text(.025, .078, "Vertical lines mark the 12 radii. The dots are shared reports. "
             "Radius and thickness use log scales.", color=INK, size=10.2)
    fig.text(.025, .034, "The volume includes the whole disk, even where the thinning curve "
             "falls below the plotted range.", color=MUTED, size=10.)
    return fig


def plot(output):
    fig = draw(*example(output))
    fig.savefig(output/"slopes.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=driver.ROOT/"slopes")
    plot(parser.parse_args().output)
