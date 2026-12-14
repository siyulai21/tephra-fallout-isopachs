"""Largest absolute changes in paired regional probabilities, by threshold group."""
import argparse
import csv
from math import ceil, isfinite
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


INK = "#132F3D"
SOFT = "#496573"
TEAL = "#067D71"
BLUE = "#305E9F"
CASES = {"mocho-enco": "Enco", "mocho-huilo": "Huilo", "sakurajima-satsuma": "Satsuma"}


def grouped(folder, stage):
    with (folder/(stage+"-summary.csv")).open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] in ("fixed", "quantile") and float(r["cutoff"]) == .01]
    result = {}
    for row in rows:
        key = (row["slug"], row["group"], row["quantity"])
        low, high = 100.*float(row["max_low"]), 100.*float(row["max_high"])
        if not (0. <= low <= high <= 100. and isfinite(high)) or key in result:
            raise ValueError("Bad interval or duplicate summary")
        result[key] = max(0.,low-1.e-6), high+1.e-6
    if len(result) != 12:
        raise ValueError("Missing pair group")
    return result


def plot(folder, output):
    values = grouped(folder, "pairs")
    upper = max(x[1] for x in values.values())
    # Both panels share probability-difference units and scale. Leave
    # room for the numerical upper limits even when intervals are narrow.
    extent = max(.05, ceil(128.*upper)/100.)
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 5.6))
    fig.subplots_adjust(left=.228, right=.961, bottom=.224, top=.737, wspace=.12)
    fig.text(.041,.918,"Paired thickness predictions in three archived surveys", fontsize=18,
             weight="bold", color=INK)
    fig.text(.041,.851,"Largest absolute difference between full and stored predictions, in percentage points",
             fontsize=12.3, color=SOFT)
    for j,(name, title, color) in enumerate((
            ("j","Joint exceedance probability",TEAL), ("d","Covariance of exceedance indicators", BLUE))):
        ax = axes[j]
        ax.set_xlim(-.025*extent, extent)
        ax.set_ylim(-.56, 6.16)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(6, min_n_ticks=4, steps=[1,2,2.5,5,10]))
        ax.tick_params(axis="x", length=0, labelsize=10, pad=6, colors=SOFT)
        ax.grid(axis="x", lw=.8, color="#DCE4E8")
        ax.set_title(title, color=INK, weight="bold", fontsize=11.5, loc="left", pad=10.)
        for i,(case,label) in enumerate(CASES.items()):
            for k,(group, desc) in enumerate((("fixed","Fixed"), ("quantile","Percentile"))):
                y = 5.56-2.35*i-.84*k
                if j == 0:
                    ax.text(-.04,y,desc,transform=ax.get_yaxis_transform(),ha="right",va="center",
                            color=SOFT,fontsize=10.5)
                    if k == 0:
                        ax.text(-.54,y-.42,label,transform=ax.get_yaxis_transform(),ha="left",va="center",
                                color=INK, weight="bold",fontsize=11.4)
                a,b = values[case,group,name]
                ax.plot([0.,a],[y,y],color=color,lw=2.,alpha=.34,solid_capstyle="butt")
                ax.plot([a,b],[y,y],color=color,lw=3.5,marker="|",ms=10.,mew=1.6)
                ax.text(b+.034*extent,y, f"{ceil(10000.*b)/10000.:.4f}", color=INK, weight="bold",
                        fontsize=10.,ha="left", va="center",
                        bbox={"fc":"white", "ec":"none", "pad":1.2})
            if i < 2:
                ax.axhline(3.96-2.35*i,color="#E5EBEE",lw=.8,zorder=0)
    fig.text(.041,.089,"Each survey combines ten site pairs with four fixed depths or three site-specific percentiles.",
             fontsize=10.4, color=SOFT)
    fig.text(.041,.039,"Upper limits are rounded up. The comparison threshold of one percentage point lies beyond the scale.",
             fontsize=10.4, color=SOFT)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
