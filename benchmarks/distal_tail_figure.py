"""Plot the paired errors and the same distant Novarupta beds in two holdout designs."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pyproj import Geod

from benchmarks.distal_maps import NOVARUPTA, ROOT, STUDY
from benchmarks.wrapped_angular.survey_extent_figure import short_name
from src.empirical_isopach.core.catalog import datasets

INK, MUTED, DIRECT, EXP = "#142f43", "#486075", "#007473", "#be4919"
RULE, PAPER = "#d2dfe3", "#f1f6f7"


def header(fig, title, description):
    height = fig.get_figheight()
    fig.text(.035, 1 - .42 / height, title, fontsize=20, weight="bold", color=INK)
    fig.text(.035, 1 - .73 / height, description, fontsize=11, color=MUTED)
    keys = [Line2D([], [], color=DIRECT, marker="o", lw=0, ms=8, label="Direct map"),
            Line2D([], [], color=EXP, marker="D", lw=0, ms=6, label="Exponential at the same area rank")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(.023, 1 - .8 / height),
               ncol=2, frameon=False, labelcolor=INK, handletextpad=.4)


def pair(ax, i, direct, rival):
    if np.isfinite(rival):
        ax.plot([direct, rival], [i - .1, i + .1], lw=1.6, color="#809ba4", zorder=2)
        ax.scatter(rival, i + .1, color=EXP, marker="D", s=26, ec="white", lw=.45, zorder=4)
    ax.scatter(direct, i - .1, color=DIRECT, s=36, ec="white", lw=.45, zorder=3)


def format_rows(ax, count):
    for i in range(0, count, 2):
        ax.axhspan(i - .5, i + .5, facecolor=PAPER, zorder=0)
    ax.spines[:].set_visible(False)
    ax.set_ylim(count - .5, -.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=MUTED, length=0, pad=7)
    ax.grid(axis="x", color=RULE, lw=.7, zorder=1)
    return ax.get_yaxis_transform()


def catalogue(folder):
    frame = pd.read_csv(folder / "surveys.csv").sort_values("delta", ascending=False)
    titles = {r["slug"]: short_name(r["presentation"]["title"]) for r in datasets()}
    titles.update({"aira-osumi": "Aira · Ōsumi", "askja-1875": "Askja · D", "b-tm": "Millennium · B-Tm",
                   "calbuco-2015": "Calbuco · first two pulses", "cordon-caulle-2011": "Cordón Caulle · Unit I",
                   "el-chichon-1982": "El Chichón · B", "fuji-1707": "Fuji Hōei · A",
                   "hudson-1991": "Hudson · Phase II SE", "ilopango-tbj": "Ilopango · TBJ",
                   "kikai-akahoya": "Kikai–Akahoya · A", "pinatubo-1991-layer-c": "Pinatubo · Layer C",
                   "shikotsu-1": "Shikotsu · Spfa-1", "taupo-232": "Taupō · Rn-C", "toya": "Tōya · co-ignimbrite"})
    fig = plt.figure(figsize=(11.5, 13.2))
    header(fig, "How well do the maps predict distant beds?",
           "Lower error is better. Each pair uses the same measured beds in the farthest quarter of the survey.")
    ax = fig.add_axes([.315, .084, .465, .79])
    trans = format_rows(ax, len(frame))
    for x, title in [(-.58, "Mapped deposit"), (1.13, "Change"), (1.32, "Below / all")]:
        ax.text(x, -1., title, ha="left" if x < 0 else "center", transform=trans,
                color=MUTED, fontsize=10, weight="bold")
    for i, r in enumerate(frame.itertuples()):
        pair(ax, i, r.direct_mae, r.exponential_mae)
        weight = "bold" if r.eruption == NOVARUPTA else "normal"
        kwargs = dict(va="center", fontsize=10, weight=weight, transform=trans)
        ax.text(-.58, i, titles[r.eruption], color=INK, **kwargs)
        change = "—" if pd.isna(r.delta) else f"{r.delta:+.2f}" if abs(r.delta) >= .005 else "≈ 0"
        ax.text(1.13, i, change, color=INK, ha="center", **kwargs)
        tail = "—" if pd.isna(r.tail_measured) else str(int(r.tail_measured))
        ax.text(1.32, i, f"{tail} / {r.measured}", color=MUTED, ha="center", **kwargs)
    errors = frame[["direct_mae", "exponential_mae"]].to_numpy()
    low, high = np.nanmin(errors) * .84, np.nanmax(errors) * 1.12
    ax.set_xscale("log")
    ticks = [x for x in (.05, .1, .2, .4, .7, 1, 2, 4, 7, 10, 20, 40, 70, 100, 200) if low < x < high]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(low, high)
    ax.set_xlabel("Mean absolute log error  •  log-spaced scale", color=INK, labelpad=8)
    fig.text(.045, .023, "Change is exponential minus direct. Below counts sites under the fitted anchor. "
             "A dash marks an unavailable curve.", color=MUTED, fontsize=9.4)
    fig.savefig(folder / "surveys.png", dpi=150)
    plt.close(fig)


def novarupta(folder):
    source = pd.read_csv(ROOT / "data/inputs/novarupta-1912-airfall-fitting.csv")
    source.index = source.index + 2
    distal = pd.read_csv(folder / "sites.csv").query("eruption == @NOVARUPTA and kind == 'measured'")
    sites = source.loc[distal.row_id].copy()
    sites["km"] = Geod(ellps="WGS84").inv(sites["Vent Lon"], sites["Vent Lat"], sites.Lon, sites.Lat)[2] / 1000
    sites = sites.sort_values("km")
    geographic = pd.read_csv(folder / "geographic-sites.csv")
    fig = plt.figure(figsize=(12, 8.8))
    header(fig, "Novarupta • Two forecasts for the same 17 beds",
           "Each point shows predicted thickness divided by measured thickness. A value of 1 matches the bed.")
    for side, (data, label) in enumerate([(distal, "All distant sites withheld"),
                                           (geographic, "One geographic block withheld")]):
        ax = fig.add_axes([.245 + .38 * side, .126, .342, .663])
        table = data.set_index("row_id").loc[sites.index]
        trans = format_rows(ax, len(sites))
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_title(label, fontsize=12, color=INK, weight="bold", pad=12)
        if not side:
            for x, text in [(-.62, "Site ID"), (-.302, "km"), (-.085, "Bed (cm)")]:
                ax.text(x, -1., text, ha="left" if x < -.5 else "right", color=MUTED,
                        weight="bold", fontsize=10, transform=trans)
        for i, (rid, site) in enumerate(sites.iterrows()):
            pair(ax, i, table.at[rid, "direct_signed_error"], table.at[rid, "exponential_signed_error"])
            if not side:
                kwargs = dict(va="center", transform=trans, color=INK, fontsize=10)
                ax.text(-.62, i, site.EvidenceID, **kwargs)
                ax.text(-.302, i, f"{site.km:.0f}", ha="right", **kwargs)
                ax.text(-.085, i, f"{site.Thickness:g}", ha="right", **kwargs)
        ticks = [.003, .01, .03, .1, .3, 1, 3, 10]
        ax.set_xticks(np.log(ticks), [str(t) for t in ticks])
        ax.set_xlim(np.log(.002), np.log(13))
        ax.set_xlabel("Predicted / measured", color=INK, labelpad=7)
    fig.text(.033, .027, "Sites are ordered by distance from the vent. Each panel uses only the retained training sites. "
             "The Seldovia minimum is assessed separately.", fontsize=9.5, color=MUTED)
    fig.savefig(folder / "novarupta.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=STUDY)
    args = parser.parse_args()
    catalogue(args.folder)
    novarupta(args.folder)
