"""Show every annular-mean range and two pairs of explicitly feasible exponential mixtures."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from zipfile import ZipFile

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np
from scipy.special import gammainc

from .calibration_mixture_bounds import DISK, require
from .calibration_mixture_inputs import LENGTHS, OUTPUT, RINGS, SEEDS, TOLERANCES
from .calibration_mixture_report import ARCHIVE
from .calibration_runs import digest


INK = "#162C3A"
MUTED = "#415D6D"
GRID = "#DBE3E5"
TEAL = "#057272"
RUST = "#B54A15"
SHAPES = {"single": "Single", "fork": "Fork", "secondary": "Secondary", "diffuse": "Diffuse"}


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", labelsize=9.5, colors=INK, length=0., pad=5)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=.7, zorder=0)


def inventory(rows):
    """Turn saved scenarios into an indexed grid, preserving every exclusion."""
    data = {}
    bounds = []
    for row in rows:
        key = (row["shape"], int(row["seed"]), int(row["rings"]), row["tolerance"], int(row["longest_km"]))
        require(key not in data, "Duplicate comparison")
        if row["status"] == "excluded":
            item = "excluded"
        elif row["status"] == "feasible" and row["minimum"] == row["maximum"] == "True":
            total = float(row["true_km3"])
            low, high = float(row["min_dual"])/total, float(row["max_dual"])/total
            require(0. < low <= high < np.inf, "Cannot show nonpositive or reversed volume")
            item = (low, high)
            bounds.extend(item)
        else:
            item = "open"
        data[key] = item
    require(len(data) == 288 and len(bounds) > 0, "No complete annular inventory")
    return data, min(bounds), max(bounds)


def ticks(low, high):
    lo = np.log10(min(low, 1.))
    hi = np.log10(max(high, 1.))
    width = max(1., hi-lo)
    a, b = 10.**(lo-.15*width), 10.**(hi+.06*width)
    marks = 10.**np.arange(np.ceil(np.log10(a)), np.floor(np.log10(b))+1)
    return a, b, marks


def ranges(rows, path):
    data, low, high = inventory(rows)
    a, b, marks = ticks(low, high)
    fig, axes = plt.subplots(len(SHAPES), len(TOLERANCES), figsize=(12.1, 11.7))
    fig.subplots_adjust(left=.118, right=.979, bottom=.103, top=.842, wspace=.1, hspace=.25)
    fig.text(.037, .958, "Volumes consistent with complete annular means", weight="bold",
             fontsize=21, color=INK)
    fig.text(.037, .927, "Bounds on bulk volume divided by the analytical total  ·  "
             "Each coloured line represents one of three layouts.", fontsize=11.4, color=MUTED)
    handles = [Line2D([], [], color=color, lw=2.4, label=label) for color, label in
               ((RUST, "Six rings"), (TEAL, "Eight rings"))]
    handles.extend([Line2D([], [], color=INK, linestyle="--", lw=1.2, label="Analytical total"),
                    Line2D([], [], color=INK, ls="", marker="x", markersize=6., label="Incompatible")])
    if "open" in data.values():
        handles.append(Line2D([], [], color=INK, ls="", marker="$?$", markersize=7., label="Unresolved"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.025, .899), ncol=len(handles),
               frameon=False, fontsize=10.6, labelcolor=INK, handlelength=2.7)
    for i, (shape, title) in enumerate(SHAPES.items()):
        for j, tolerance in enumerate(TOLERANCES):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"±{100*float(tolerance):g}% per ring", size=12., color=INK, weight="bold", pad=9)
            ax.set_xscale("log")
            ax.set_xlim(a, b)
            ax.set_xticks(marks, [f"{v:g}" for v in marks] if i == len(SHAPES)-1 else [])
            ax.set_ylim(3.5, -.5)
            ax.set_yticks(np.arange(4), ("300", "3,000", "10,000", "∞") if j == 0 else [])
            if j == 0:
                ax.set_ylabel(title, labelpad=12, fontsize=12., color=INK, fontweight="bold")
            style(ax)
            ax.grid(False, axis="y")
            ax.axvline(1., lw=1.05, ls="--", color=INK)
            for k, length in enumerate(LENGTHS):
                ax.axhspan(k-.47, k+.47, color="#F1F5F5" if k % 2 == 0 else "#FAFAF9", zorder=-2)
                for count, center, color in ((6, -.185, RUST), (8, .185, TEAL)):
                    for offset, seed in zip((-.095, 0., .095), SEEDS, strict=True):
                        result = data[shape, seed, count, tolerance, length]
                        y = k+center+offset
                        if isinstance(result, str):
                            marker = "x" if result == "excluded" else "$?$"
                            ax.plot(.05, y, marker=marker, ms=3.4, mew=.85, color=color,
                                    transform=ax.get_yaxis_transform())
                        else:
                            ax.plot(result, [y]*2, color=color, lw=1.35, solid_capstyle="round")
                            ax.plot(result, [y]*2, color=color, marker=".", markersize=2.5, linestyle="")
    fig.text(.555, .057, "Bulk volume / analytical total  ·  logarithmic scale", color=INK,
             ha="center", weight="bold", fontsize=11.4)
    fig.text(.037, .021, "Rows within each panel give the longest allowed exponential length in km. "
             "The ∞ row permits zero decay on the finite disk.", color=MUTED, fontsize=10.1)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def curves(atoms, radii):
    r = np.asarray(radii)
    thickness, bulk = np.zeros_like(r, dtype=float), np.zeros_like(r, dtype=float)
    for value, amplitude in atoms:
        beta, w = float(Fraction(value)), float(amplitude)
        thickness += w*np.exp(-beta*r)
        area = np.pi*r*r if beta == 0. else 2.*np.pi*gammainc(2., beta*r)/beta**2
        bulk += 1.e-5*w*area
    return thickness, bulk


def diffuse(r):
    """Two analytical constituent means, normalized separately on the finite disk."""
    profiles = []
    for length in (28., 1250.):
        full = 2.*np.pi*1.e-5*length**2*gammainc(2., float(DISK)/length)
        profiles.append((f"1/{int(length)}", 25./full))
    return curves(profiles, r)


def select(archive, count):
    """One fixed diffuse layout, with a finite scale cap and a common tolerance."""
    item = json.loads(archive.read(f"diffuse-191411-{count}-0.05-10000.json"))
    body = json.loads(archive.read("inputs.json"))
    case, = [x for x in body["tests"]["cases"] if x["shape"] == "diffuse" and x["seed"] == 191411]
    header = item["header"]
    require(header["rings"] == count and item["check"]["minimum"] and item["check"]["maximum"],
            "Illustrative extrema unresolved")
    examples = [x["history"][-1] for x in item["trace"]]
    return (np.array(case["radii_km"][:count], float), np.array(case["targets_cm"][:count], float),
            [row["atoms"] for row in examples])


def examples(archive, path):
    r = np.geomspace(1., float(DISK), 1000)
    truth, total = diffuse(r)
    lines = (("Minimum", TEAL), ("Maximum", RUST))
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.6))
    fig.subplots_adjust(left=.092, right=.974, top=.801, bottom=.119, wspace=.19, hspace=.25)
    fig.text(.034, .945, "Different volumes can satisfy every ring constraint", fontsize=20.3,
             color=INK, weight="bold")
    fig.text(.034, .902, "Diffuse field  ·  Each annular mean known within ±5%  ·  "
             "Permitted exponential lengths from 3 to 10,000 km", fontsize=11.3, color=MUTED)
    handles = [Line2D([], [], color=color, label=title, lw=2.) for title, color in lines]
    handles.extend((Line2D([], [], color=INK, ls="--", label="Analytical field"),
                    Line2D([], [], color=INK, marker="o", ls="", mfc="white", label="Reported ring")))
    fig.legend(handles=handles, frameon=False, fontsize=10.5, labelcolor=INK,
               loc="center left", bbox_to_anchor=(.025, .861), ncol=4)
    panels = [select(archive, n) for n in RINGS]
    bulk_limit = 1.18*max(max(curves(atoms, r)[1][-1] for atoms in values) for _, _, values in panels)
    for j, (positions, targets, values) in enumerate(panels):
        ax, bottom = axes[:, j]
        for axis in (ax, bottom):
            axis.set_xscale("log")
            axis.set_xlim(1., float(DISK))
            axis.set_xticks([1., 10., 100., 1000., 10000.], ("1", "10", "100", "1,000", "10,000"))
            axis.axvline(positions[-1], color="#A8B5BA", lw=1.)
            axis.axvspan(positions[-1], float(DISK), color="#F1F5F5", zorder=-2)
        ax.set_yscale("log")
        ax.set_ylim(1.e-8, 1.e3)
        ax.set_yticks(10.**np.arange(-8., 3., 2.))
        ax.set_title(f"{RINGS[j]} rings  ·  surveyed to {positions[-1]:.0f} km", color=INK,
                     weight="bold", fontsize=12.5)
        bottom.set_yscale("log")
        bottom.set_ylim(.01, bulk_limit)
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        bottom.set_xlabel("Equal-area radius (km)", color=INK, labelpad=6)
        if j == 0:
            ax.set_ylabel("Annular mean (cm)", color=INK)
            bottom.set_ylabel("Cumulative bulk volume (km³)", color=INK)
        for axis in (ax, bottom):
            style(axis)
        annotations = []
        for (title, color), atoms in zip(lines, values, strict=True):
            fitted, cumulative = curves(atoms, r)
            residual = curves(atoms, positions)[0]/targets-1.
            require(np.abs(residual).max() < .05+1.e-10, "Displayed mixture violates its intervals")
            ax.plot(r, fitted, color=color, lw=2.)
            bottom.plot(r, cumulative, color=color, lw=2.)
            annotations.append(f"{title} {cumulative[-1]:,.2f} km³")
        ax.plot(r, truth, color=INK, lw=1.35, ls="--")
        bottom.plot(r, total, color=INK, lw=1.35, ls="--")
        ax.plot(positions, targets, "o", ms=4.5, mec=INK, mew=1.05, mfc="white", zorder=6)
        bottom.set_title("   ·   ".join(annotations), color=INK, fontsize=11.4, weight="bold", pad=6)
    fig.text(.034, .034, "Shading begins at the last ring. Cumulative volumes include all radii out to the "
             "edge of the disk. The analytical total is 50 km³.", color=MUTED, fontsize=10.3)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def plot(output):
    marker = json.loads((output/"receipt.json").read_text())
    require(not marker["failed"], "Outstanding mixture checks")
    for name, expected in marker["files"].items():
        require(digest(output/name) == expected, "Changed annular archive")
    with (output/"conditions.csv").open() as stream:
        ranges(list(csv.DictReader(stream)), output/"ranges.png")
    with ZipFile(output/ARCHIVE) as archive:
        examples(archive, output/"examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    plot(parser.parse_args().output)
