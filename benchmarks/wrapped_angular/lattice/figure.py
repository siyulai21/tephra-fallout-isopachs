"""Draw the two primary overlap comparisons from three released CSV files."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import io
import math
import os
import struct
import tempfile

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "comparisons/wrapped-angular-covariance/calibration/instrument/lattice/tables"
BLOCKS = [(s,n) for s in ("single","fork","secondary","diffuse") for n in ("72437","191411","333667")]
COLORS = ("#a04b16", "#05627d")
INK = "#182c38"
GREY = "#49616d"
FILES = {
    "pair_changes": "9a757c520e879ddeafeaf3433f0c4761c8cfabe8308ee480846eb725b5bc261f",
    "mean_changes": "0abc7f628f485bf2623a45f08770c4a16a0eac00546a46a08a1400afe5d72d21",
    "persistence": "1765b9f3d0124b40e5d6421fc4d73fbf68ada7f51987c8d2c7cd0176559f1885",
}


def read(folder, name):
    raw = (folder/(name+".csv")).read_bytes()
    if sha256(raw).hexdigest() != FILES[name]:
        raise ValueError("Different score table " + name)
    return [r for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))) if r["comparator"]=="capped"]


def values(folder):
    pairs = read(folder, "pair_changes")
    means = read(folder, "mean_changes")
    kind = read(folder, "persistence")
    payload = {}
    for label in ("1.0","32.0"):
        summary, = [r for r in kind if r["level_cm"]==label]
        for size in (2048,8192):
            scheme = f"lattice{size}"
            def active(rows):
                return [r for r in rows if r["scheme"]==scheme and r["level_cm"]==label]
            raw = active(pairs)
            table = active(means)
            results = []
            for name, s in BLOCKS:
                selected = [r for r in raw if r["shape"]==name and r["layout"]==s]
                selected.sort(key=lambda r: int(r["pair"]))
                mean, = [r for r in table if r["shape"]==name and r["layout"]==s]
                if [int(r["pair"]) for r in selected] != list(range(4)):
                    raise ValueError("Broken pairing")
                x = [float(r["change"]) for r in selected]
                if any(float(r["floor"]) != y or float(r["ceiling"]) != y or y==0
                       for r,y in zip(selected,x,strict=True)):
                    raise ValueError("Inspect ambiguous or tied pairs separately")
                reference = [float(mean[key]) for key in ("minimum_pair","change","maximum_pair")]
                if [min(x), math.fsum(x)/4, max(x)] != reference:
                    raise ValueError("Mismatched case means")
                results.append(x)
            overall = [math.fsum(z)/12 for z in zip(*results, strict=True)]
            expected = [float(summary[scheme+suffix]) for suffix in ("_pair_min","_change","_pair_max")]
            computed = [min(overall), math.fsum(overall)/4, max(overall)]
            if max(abs(a-b) for a,b in zip(expected,computed,strict=True)) > 1e-14:
                raise ValueError("Mismatched aggregate")
            payload[label,size] = results + [overall]
    return payload


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def draw(folder):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib
    matplotlib.rcdefaults()
    matplotlib.rcParams.update({"font.family":"DejaVu Sans","text.usetex":False})
    series = values(folder)
    fig = Figure(figsize=(14.3,10.7),dpi=140,facecolor="white")
    FigureCanvasAgg(fig)
    base = fig.add_axes((0,0,1,1), frameon=False)
    base.set(xlim=(0,1),ylim=(0,1))
    base.set_axis_off()

    def label(x,y,txt,size=11,color=INK,weight="normal",align="left"):
        return base.text(x,y,txt,fontsize=size,va="center",ha=align,color=color,weight=weight)

    label(.035,.961,"Average overlap falls at 1 cm and rises at 32 cm",20,weight="bold")
    label(.035,.920,"Change in overlap with the true synthetic footprint, in percentage points, when a saturated reading is fitted as ≥100 cm instead of exactly 100 cm.",11.4,GREY)
    for i, (size, position) in enumerate(((2048,.04),(8192,.212))):
        base.plot(position,.870,"os"[i],ms=8,color=COLORS[i])
        label(position+.013,.870,f"{size:,} points per grid",10.7,COLORS[i],"bold")
    label(.392,.870,"Markers show means. Bars span four pair means at each grid size.",10.7,GREY)
    base.axhline(.839,xmin=.035,xmax=.97,color="#cad4d9",lw=.9)

    top=.712
    h=.0455
    lines=[top-i*h for i in range(12)] + [top-12.28*h]
    floor=lines[-1]-.028
    for k in [2,5,8]:
        base.axhline(lines[k]-.5*h,xmin=.035,xmax=.97,color="#d1dce0",lw=.75)
    base.axhspan(floor,lines[-1]+.028,xmin=.028,xmax=.973,color="#e8f0f3",lw=0)
    label(.035,.764,"DEPOSIT",9.4,GREY,"bold")
    label(.151,.764,"LAYOUT",9.4,GREY,"bold","right")
    for i,(shape,seed) in enumerate(BLOCKS):
        if i%3 == 0:
            label(.035,lines[i],shape.title(),10.9,INK,"bold")
        label(.151,lines[i],seed,10.5,GREY,"normal","right")
    label(.035,lines[-1],"All 12 cases",11.9,INK,"bold")

    for j,(level,L,R,nums,last,ext,ticks,note) in enumerate([
        ("1.0", .179,.425,.483,.543,(-12,4),(-12,-8,-4,0,4),"Seven cases switch direction across pairs."),
        ("32.0",.594,.840,.898,.958,(-9,36),(-8,0,8,16,24,32),"The same eleven cases gain in every pair."),
    ]):
        label(L,.807,f"{int(float(level))} cm footprint",15.5,INK,"bold")
        label(L,.766,note,9.5,GREY)
        label(nums,.773,"MEAN",9.3,GREY,"bold","right")
        label(last,.786,"PAIRS",9.3,GREY,"bold","right")
        label(last,.766,"IMPROVED",9.3,GREY,"bold","right")
        ax = fig.add_axes([L,floor,R-L,top+.024-floor],facecolor="none")
        ax.set(xlim=ext,ylim=(floor,top+.024))
        ax.set_yticks([])
        ax.set_xticks(ticks, [f"{x:+d}".replace("-","−") if x else "0" for x in ticks])
        ax.tick_params(axis="x",length=0,pad=6,labelsize=10,colors=GREY)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for tick in ticks:
            ax.axvline(tick,color="#dce4e8" if tick else "#263e4c",lw=.65 if tick else 1.3,zorder=0)
        for item, tick in zip(ax.get_xticklabels(),ticks,strict=True):
            if tick==0:
                item.set_weight("bold")
                item.set_color(INK)
        label(L,floor-.049,"Less overlap",10.3,GREY)
        label(R,floor-.049,"More overlap",10.3,GREY,"normal","right")
        for i,y in enumerate(lines):
            gains = 0
            for k,size in enumerate((2048,8192)):
                x = series[level,size][i]
                gains += sum(v>0 for v in x)
                low,mean,high = (100*min(x),100*math.fsum(x)/4,100*max(x))
                if not ext[0]<low<=mean<=high<ext[1]:
                    raise ValueError("Unexpected chart range")
                offset = (.0096,-.0096)[k]
                pos=y+offset
                ax.plot([low,high],[pos,pos],lw=1.7,color=COLORS[k],solid_capstyle="butt")
                ax.vlines([low,high],pos-.0045,pos+.0045,lw=1.3,color=COLORS[k])
                ax.plot(mean,pos,"os"[k],ms=6.0,mec="white",mew=.6,color=COLORS[k])
                label(nums,pos,signed(mean),9.6,COLORS[k],"bold" if i==12 else "normal","right")
            mixed = gains not in (0,8)
            label(last,y,f"{gains} / 8",10.7,"#693780" if mixed else GREY,
                  "bold" if mixed or i==12 else "normal","right")
    base.axvline(.568,ymin=.124,ymax=.824,lw=.8,color="#cad4d9")
    label(.035,.040,"Pairs improved",10.5,"#693780","bold")
    label(.135,.040,"counts how often the lower bound improved overlap. Purple marks mixed directions. Each pair uses two shifted grids.",10.5,GREY)
    data=io.BytesIO()
    fig.savefig(data,format="png",dpi=fig.dpi,metadata={"Software":None})
    return data.getvalue()


def clean_png(blob):
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Need PNG")
    i = 8
    while i < len(blob):
        length, kind = struct.unpack_from(">I4s",blob,i)
        if kind not in {b"IHDR",b"IDAT",b"IEND",b"pHYs"}:
            raise ValueError("Unexpected PNG metadata")
        i += length+12
    if i != len(blob):
        raise ValueError("Truncated output")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--tables",type=Path,default=DEFAULT)
    opts=parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        os.environ["MPLCONFIGDIR"]=d
        data=draw(opts.tables)
    clean_png(data)
    with opts.output.open("xb") as fp:
        fp.write(data)
