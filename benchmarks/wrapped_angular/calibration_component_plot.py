"""Display all 21 fixed sites, including open classifications and numerical limits."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


STUDY = (Path(__file__).resolve().parents[2]/"comparisons"/"wrapped-angular-covariance"/
         "calibration"/"component-fraction")
ORDER = ("high", "covered", "low", "open")
NAMES = ("Above", "Inside", "Below", "Open")
COLORS = ("#BD5428", "#167767", "#754C97", "#DAE1E8")
DOTS = ("#134568", "#996611", "#993754")
ANCHORS = (0, 32, 64)
INK, MUTED, GRID = "#163047", "#425D74", "#DFE5EA"


def load(folder):
    hashes = json.loads((folder/"receipt.json").read_text())["files"]

    def rows(name):
        file = folder/name
        if sha256(file.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("Changed table")
        with file.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    sites, grid = rows("sites.csv"), rows("nodes.csv")
    return arrays(sites, grid)


def arrays(sites, grid):
    names = [row["evidence_id"] for row in sites]
    nodes = {(r["evidence_id"], int(r["node"])): r for r in grid}
    if (len(names) != 21 or len(set(names)) != 21 or len(grid) != len(nodes) or
            set(nodes) != {(name, k) for name in names for k in range(65)}
            or [s["trace"] for s in sites] != ["compiler"]*18+["named"]*3):
        raise ValueError("Changed site roster")
    status, limits = [], []
    for site, name in zip(sites, names, strict=True):
        readings = [nodes[name, j] for j in range(65)]
        marks = [site["archived_status"], *(v["status"] for v in readings), site["intercept"]]
        status.append([ORDER.index(mark) for mark in marks])
        intervals = []
        for k, key in zip(ANCHORS, ("baseline", "half", "quarter"), strict=True):
            row = readings[k]
            lo, hi = float(row["lower"]), float(row["upper"])
            if not (0 <= lo <= hi <= 1 and row["status"] == site[key]):
                raise ValueError("Unknown fixed classification or interval")
            intervals.append([lo*100., hi*100.])
        limits.append(intervals)
    return names, np.asarray(status), np.asarray(limits)


def draw(data):
    names, status, limits = data
    fig = plt.figure(figsize=(13., 9.9))
    left = fig.add_axes([.146, .172, .497, .609])
    right = fig.add_axes([.693, .172, .275, .609])
    fig.text(.035, .947, "Does a shared component correction change a distal miss?",
             fontsize=18., fontweight="bold", color=INK)
    fig.text(.035, .912, "The same multiplier applies to 25 Plinian component readings. "
             "Each row is a separate prediction in one held-out fold.", fontsize=11.5, color=MUTED)
    fig.text(.035, .849, "Report relative to the central 95% interval",
             fontsize=12.5, color=INK, fontweight="bold")
    fig.text(.69, .849, "Chance of a bed at least this thick",
             fontsize=12.2, color=INK, fontweight="bold")
    categorical = [Patch(color=color, label=label) for color, label in zip(COLORS, NAMES, strict=True)]
    fig.legend(handles=categorical, loc="center left", bbox_to_anchor=(.027, .816), frameon=False,
               ncols=4, handlelength=1.1, columnspacing=2., labelcolor=INK)
    markers = [Line2D([], [], color=c, linewidth=2.9, marker="|", markersize=6., label=f"×{m}")
               for c, m in zip(DOTS, (1, 2, 4), strict=True)]
    fig.legend(handles=markers, loc="center left", bbox_to_anchor=(.681, .816), frameon=False,
               ncols=3, handlelength=1.8, columnspacing=1.3, labelcolor=INK)

    indices = np.arange(len(names))
    for panel in (left, right):
        panel.set_ylim(20.5, -.5)
        panel.spines[:].set_visible(False)
        panel.tick_params(labelsize=9., colors=INK, length=0., pad=5.)
        panel.axhline(17.5, color=INK, linewidth=1.1, zorder=4)
    cmap = ListedColormap(COLORS)
    for data, a, b in ((status[:, :1], -9, -4), (status[:, 1:-1], -.5, 64.5), (status[:, -1:], 68, 73)):
        left.imshow(data, extent=(a, b, 20.5, -.5), origin="upper", aspect="auto",
                    interpolation="nearest", cmap=cmap, vmin=-.5, vmax=3.5)
    left.set_yticks(indices, names)
    left.set_xlim(-9., 73.)
    left.set_xticks([-6.5, 0., 16., 32., 48., 64., 70.5], ["Archive", "1", "1.41", "2", "2.83", "4", "All"])
    for y in indices[:-1]+.5:
        left.axhline(y, color="white", linewidth=1.2)
    left.set_xlabel("Common multiplier on the 65-point grid (log scale)", color=INK, labelpad=10.)

    # Arcsinh spacing keeps the complete 0–100% support visible, including zero.
    def position(x):
        return np.arcsinh(np.asarray(x)/.5)

    values = [0., .5, 1., 2.5, 5., 10., 25., 50., 100.]
    right.set_xlim(-.02, position(100.)+.02)
    right.set_xticks(position(values), [f"{v:g}" for v in values])
    right.set_yticks([])
    right.set_xlabel("Exceedance probability (%)", color=INK, labelpad=10.)
    right.grid(axis="x", color=GRID, linewidth=.6)
    right.set_axisbelow(True)
    for j in range(1, len(names), 2):
        right.axhspan(j-.5, j+.5, color="#F2F5F8", zorder=-2)
    right.axvline(position(2.5), color=INK, linestyle="--", linewidth=1.1)
    for j, color in enumerate(DOTS):
        y = indices+(j-1)*.24
        lo, hi = position(limits[:, j, :].T)
        right.hlines(y, lo, hi, color=color, lw=2.3)
        for value in (lo, hi):
            right.plot(value, y, marker="|", markersize=4., linewidth=0., color=color, clip_on=False)
    lines = (
        "Archive uses the historical approximation. The grid uses the full model. All requires support over "
        "the entire multiplier range.",
        "Open means unresolved. Right-hand bars show simultaneous numerical limits at three grid settings. "
        "The dashed line marks 2.5%.",
        "The last three rows have named sources. The remaining records share a compilation. "
        "Probability ticks use an inverse hyperbolic sine scale.",
    )
    for i, line in enumerate(lines):
        fig.text(.035, .085-.024*i, line, fontsize=10., color=MUTED)
    return fig


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    figure = draw(load(args.input))
    figure.savefig(args.output, dpi=170)
    plt.close(figure)
