"""Plot the reported CI peak, conservative shoulder envelopes and local shell bracket."""
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.campanian_black_sea_profiles import AUDIT, calculate


def main():
    summary = calculate()
    fig, (profile, shell) = plt.subplots(1, 2, figsize=(10.1, 5.0), gridspec_kw={"width_ratios":[1.45, 1]})
    fig.subplots_adjust(top=.79, bottom=.20, left=.10, right=.97, wspace=.36)
    fig.text(.07,.94,"Campanian Ignimbrite in the southeastern Black Sea",fontsize=16,weight="bold")
    fig.text(.07,.875,"M72/5-25-GC1  ·  shard concentrations",fontsize=11,weight="bold")
    fig.text(.62,.875,"M72/5-24-GC3  ·  core stratigraphy",fontsize=11,weight="bold")
    ink, blue, orange = "#25384a", "#17667a", "#a54922"
    peak = summary["peak_paper_shards_g"]
    cap = summary["shoulder_ceiling_shards_g"]
    profile.set(xscale="log",xlim=(35,160000),ylim=(726.35,718.65),ylabel="Depth below core top (cm)",
                xlabel="Glass shards per gram of dry sediment")
    for base in range(720,727):
        depth=base-.5
        if base == 721:
            profile.plot(peak,depth,"o",color=orange,ms=7)
            profile.annotate("66,467/g", (peak,depth),xytext=(-8,7),textcoords="offset points",ha="right",color=orange)
        else:
            profile.plot(cap,depth,"<",color=blue,ms=7)
    profile.text(210,724.0,"≤150/g in each\nnonpeak sample",fontsize=10,color=blue,va="center")
    profile.set_yticks(np.arange(719,727))
    profile.grid(which="major",axis="both",color="#e1e6e9",lw=.65)
    profile.set_axisbelow(True)
    shell.set(xlim=(0,1),ylim=(888,838),ylabel="Depth below core top (cm)", xticks=[])
    shell.axhspan(842,885,facecolor="#edf2f3")
    for y,name in ((842,"Dated bivalve"),(882,"Visible CI sample"),(885,"Bivalve at core end")):
        color=orange if y==882 else ink
        shell.hlines(y,.02,.25,color=color,lw=2)
        shell.text(.29,y,name,va="center",color=color,fontsize=10)
    shell.text(.12,862,"43 cm between shell samples\n44 cm conditional ceiling\nwith depth rounding",fontsize=10,va="center")
    shell.set_yticks([842,850,860,870,882,885])
    for ax in (profile,shell):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(colors=ink,labelsize=9)
    fig.text(.07,.035,"25-GC1 has a 0.1 cm visible bed inside the 1 cm peak sample. The 24-GC3 shell bracket assumes intact enclosing sediment.",fontsize=9,color=ink)
    fig.savefig(AUDIT/"core-sections.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
