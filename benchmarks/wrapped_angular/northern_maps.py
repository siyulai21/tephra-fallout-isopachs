"""Plot the two common-method fields and their actual site evidence at matched levels."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from benchmarks.campanian_figure1 import coastline, geographic_frame
from src.Laea import make_laea_transform
from src.empirical_isopach.visualization.deposit_field import read_grid
from .northern_evidence import AUDIT, NEW, PUBLISHED, REFERENCE, STATION


def run(coast, output):
    lines = coastline(coast)
    prior = read_grid(REFERENCE / "median-grid.npz")
    current = read_grid(PUBLISHED / "median-grid.npz")
    transform = make_laea_transform(14.14, 40.83)[0]
    stations = pd.read_csv(NEW)
    archive = pd.read_csv(AUDIT / "field-records.csv").set_index("id")
    new = stations[stations.EvidenceID == STATION].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.25), layout="constrained")
    for i, (ax, bounds, title) in enumerate(zip(axes, [(5, 45, 33, 58.2), (9, 20.2, 39.7, 46.9)],
                                                ["European flank", "Italy and the central Adriatic"], strict=True)):
        geographic_frame(ax, lines, bounds)
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ll = np.meshgrid(np.linspace(*bounds[:2], 500), np.linspace(*bounds[2:], 420))
        xy = transform.transform(*ll)
        levels = np.log10([1, 4, 16])
        for grid, color, style in [(prior, "#ac6243", "--"), (current, "#006575", "-")]:
            contours = ax.contour(*ll, grid.at_xy(*xy), levels=levels, colors=color, linewidths=1.5,
                                  linestyles=style, zorder=3)
            if style == "-":
                ax.clabel(contours, fmt=dict(zip(levels, ["1", "4", "16"])), fontsize=8, inline_spacing=3)
        for kind, shape in [("measurement", "o"), ("interval", "s"), ("upper_limit", "v")]:
            rows = stations[(stations.Kind == kind) & (stations.EvidenceID != STATION)]
            ax.scatter(rows.Lon, rows.Lat, marker=shape, s=10 if i == 0 else 16, color="#516677",
                       edgecolors="white", linewidths=.3, zorder=4)
        other = archive.drop(STATION)
        ax.scatter(other.longitude, other.latitude, marker="+", s=37, c="#3d4651", zorder=5, linewidths=1)
        ax.scatter(6.5951, 50.2825, marker="+", s=37, c="#3d4651", linewidths=1)
        ax.scatter(new.Lon, new.Lat, marker="v", s=82, facecolor="#f3b434", edgecolor="#4d3a19", zorder=7)
        ax.scatter(14.14, 40.83, marker="*", s=70, edgecolor="#293641", facecolor="white", zorder=6)
        if i == 0:
            for name, lon, lat in [("Eifel maars", 6.6, 50.28), ("Vienna", 16.37, 48.21), ("Central Baltic", 18, 56)]:
                if name != "Eifel maars":
                    ax.scatter(lon, lat, s=14, facecolors="white", edgecolors="#242424", zorder=8)
                ax.annotate(name, (lon, lat), xytext=(5, 3), textcoords="offset points", fontsize=8)
        else:
            ax.annotate("PRAD1-2", (new.Lon, new.Lat), xytext=(7, 13), textcoords="offset points", fontsize=9,
                        weight="bold", arrowprops=dict(arrowstyle="-", color="#67542e", lw=.8), zorder=8)
            ax.annotate("Fucino", (13.56, 42.0), xytext=(-32, 8), textcoords="offset points", fontsize=8)
            ax.annotate("Campi Flegrei", (14.14, 40.83), xytext=(-68, -10), textcoords="offset points", fontsize=8)
    handles = [Line2D([], [], c="#006575", label="With PRAD1-2"),
               Line2D([], [], c="#ac6243", ls="--", label="Without PRAD1-2"),
               Line2D([], [], marker="v", color="#806029", markerfacecolor="#f3b434", ls="", label="20 cm conditional upper limit"),
               Line2D([], [], marker="+", c="#3d4651", ls="", label="Archive occurrence")]
    axes[0].legend(handles=handles, loc="lower left", framealpha=.96, fontsize=8)
    fig.suptitle("Campanian Ignimbrite    |    1, 4 and 16 cm median isopachs", weight="bold", fontsize=14)
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coastline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.coastline, args.output)
