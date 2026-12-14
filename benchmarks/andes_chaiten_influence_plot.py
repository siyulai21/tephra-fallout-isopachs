"""Compare the central coastal profile and the regional change in median-map integrals."""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from benchmarks import andes_chaiten_influence as study


def figure(folder=study.OUT):
    rows = study.verify(folder).set_index("scenario")
    curves = pd.read_csv(folder/"profiles.csv.gz")
    ray = curves[curves.ray == "centre"]
    report = pd.read_csv(folder/"sites.csv").query("site == 'village'").set_index("scenario")
    village = study.point(study.west.index("places")["village"])
    bearing, _, metres = study.GEOD.inv(*study.VENT, *map(float, village))
    km = metres/1000
    np.testing.assert_allclose(ray.bearing_deg, bearing % 360)
    labels = ["Coastal 2 mm", "Locality label", "1 mm", "4 mm", "Interval 1–4 mm", "Added log error"]
    cases = list(study.CASES[1:])
    volume = rows.median_map_km3
    increase = 100*(volume/volume["omit"]-1)
    ink, sea, pale, rust, muted = "#142D47", "#177979", "#BDDFDF", "#B44824", "#526B80"
    style = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
             "xtick.color": muted, "ytick.color": ink, "axes.labelcolor": ink,
             "axes.edgecolor": "#97AAB7", "axes.spines.top": False, "axes.spines.right": False}
    out = BytesIO()
    with mpl.rc_context(style):
        fig = Figure(figsize=(11.3, 5.9), dpi=160)
        FigureCanvasAgg(fig)
        fig.text(.025, .928, "How one coastal estimate changes the Chaitén reconstruction",
                 weight="bold", fontsize=16)
        fig.text(.025, .875, f"Chaitén 2008    /    328 sites before inclusion    /    "
                 f"Chumildén at {km:.1f} km, bearing {bearing%360:.1f}°", color=muted, fontsize=10)
        fig.text(.025, .785, "A   Median thickness toward Chumildén", weight="bold", fontsize=11)
        fig.text(.545, .785, "B   Change in the median-map integral", weight="bold", fontsize=11)

        ax = fig.add_axes([.106, .259, .367, .472])
        ax.set_yscale("log")
        ax.set(xlim=(0, 150), ylim=(.00006, 500))
        ax.set_xticks(range(0, 151, 25))
        ax.set_yticks([.0001, .001, .01, .1, 1, 10, 100],
                      ["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"])
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("Geodesic distance from vent (km)")
        ax.set_ylabel("Latent thickness (mm)")
        ax.grid(axis="y", color="#E3EAF0", lw=.65)
        ax.axvline(km, color="#9AACB9", lw=.8, zorder=1)
        alt = ray[cases[1:]].to_numpy()
        band = ax.fill_between(ray.km, alt.min(axis=1), alt.max(axis=1), color=pale, zorder=2,
                               label="Five alternatives")
        l1, = ax.plot(ray.km, ray["omit"], color=ink, ls="--", lw=1.7, label="Before inclusion")
        l2, = ax.plot(ray.km, ray["coastal"], color=sea, lw=1.9, label="With 2 mm")
        for scenario, col in (("omit", ink), ("coastal", sea)):
            ax.scatter(km, report.loc[scenario, "median_mm"], color=col, s=37,
                       edgecolor="white", linewidth=.8, zorder=5)
        ax.scatter(km, 2, color=rust, marker="D", s=42, zorder=6, edgecolor="white", linewidth=.65)
        ax.annotate("2 mm report", (km, 2), (km+11, 12), fontsize=9, color=rust,
                    arrowprops=dict(arrowstyle="-", lw=.85, color=rust), va="center")
        ax.legend(handles=[l1, l2, band], loc="upper right", frameon=False, fontsize=8.5, borderpad=.08)

        ax = fig.add_axes([.685, .259, .255, .472])
        y = np.arange(len(cases))
        base = np.zeros(len(y))
        for key, title, color in (("W", "West", "#B86039"), ("NE", "NE", sea), ("SE", "SE", ink)):
            shares = 1e3*(rows.loc[cases, key+"_km3"].to_numpy()-rows.loc["omit", key+"_km3"])
            ax.barh(y, shares, height=.6, left=base, label=title, color=color)
            base += shares
        np.testing.assert_allclose(base, 1e3*(volume.loc[cases].to_numpy()-volume["omit"]))
        for i, (z, name) in enumerate(zip(base, cases, strict=True)):
            ax.text(z+.9, i, f"+{increase[name]:.1f}%", fontsize=8.8, va="center", color=ink)
        ax.set_yticks(y, labels, fontsize=9)
        ax.get_yticklabels()[0].set_weight("bold")
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set(xlim=(0, 65), ylim=(5.63, -1.0))
        ax.set_xlabel("Increase (million m³)")
        ax.tick_params(axis="y", length=0, pad=7)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.04), frameon=False, ncols=3, fontsize=8.6,
                  handlelength=1.3, handletextpad=.4, columnspacing=1.1, borderpad=.1)
        fig.text(.025, .103, "Lines connect estimates every 0.5 km. The shaded range covers",
                 fontsize=9, color=muted)
        fig.text(.025, .063, "five readings, locations or likelihoods for the same observation.",
                 fontsize=9, color=muted)
        fig.text(.545, .103, "Colors divide the change by vent-centered equal-area sectors.",
                 fontsize=9, color=muted)
        fig.text(.545, .063, f"Percentages use the earlier integral of {volume['omit']:.4f} km³.",
                 fontsize=9, color=muted)
        fig.savefig(out, format="png", dpi=160, metadata={"Software": "tephra-fallout-isopachs"})
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.OUT/"influence.png")
    args = parser.parse_args()
    args.output.write_bytes(figure())
