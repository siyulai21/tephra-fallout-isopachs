"""Verify the 2019 Orange Tuff radiocarbon transcription and independently calibrate each sample."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data/sources/salak-orange-tuff/table-4.csv"
OUT = ROOT / "data/audits/salak-orange-tuff/dates"
TABLE_HASH = "d6463d58df764a7cda5b5a487a4e069944e0a759ba9d9c9ff5a5c86f01901c44"
PAPER = "715b197d720872717b30fe035cd17a1061850d61825b42b561861bc5d3570746"
CURVES = {
    "intcal13": ("0af281d2b559143ea9230c45e3c709137d868b8dbc09abf1ad16739fdb424cbd",
                 "10.2458/azu_js_rc.55.16947"),
    "shcal13": ("86281560cdcf58765fc11fc2bc8dccacea471b4693afd81ab1e63fb23c527cb2",
                "10.2458/azu_js_rc.55.16783"),
    "intcal20": ("974a66649f2ac8a53e6c99e256b019ac6982f999b12dcf7193162d4c1c09168e",
                 "10.1017/RDC.2020.41"),
    "shcal20": ("e214d987bc4dbddfbc91c0aca4573a71db22a17c93d8bc55fa609bb58ae39b0d",
                "10.1017/RDC.2020.59"),
}
FILES = ("calibrations.csv", "comparison.csv")
COVERAGE = .9545


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source():
    require(digest(TABLE) == TABLE_HASH, "Table 4 edition")
    rows = list(csv.DictReader(StringIO(TABLE.read_text(encoding="utf8"))))
    require(len({r["lab"] for r in rows}) == len(rows) == 8, "Lab inventory")
    for r in rows:
        windows = []
        for span in r["reported_cal_bp_old_to_young"].split():
            old, young = map(int, span.split("–"))
            require(old >= young and (not windows or windows[-1][0] > old), "Reported spans")
            windows.append((young, old))
        percentages = list(map(float, r["probabilities_percent"].split()))
        require(len(windows) == len(percentages) and abs(math.fsum(percentages)-95.4) < 1.e-9,
                "Reported masses")
        require(int(r["age_bp"]) > 0 and int(r["printed_plus_minus"]) > 0, "Radiocarbon age")
        r["spans"] = windows
    return rows


def csv_bytes(rows):
    fp = StringIO()
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return fp.getvalue().encode()


def metadata(products):
    return dict(paper_sha256=PAPER, table_sha256=TABLE_HASH, method_sha256=digest(Path(__file__)),
                curves={k:dict(sha256=sha, doi=doi, url=f"https://intcal.org/curves/{k}.14c")
                        for k, (sha, doi) in CURVES.items()},
                target_mass=COVERAGE, calendar_bp=[0, 50000], step_years=[1, .25],
                files={k:sha256(v).hexdigest() for k,v in products.items()})


def inputs(path, key):
    require(digest(path) == CURVES[key][0], f"Curve edition {key}")
    t,mu,sigma = np.loadtxt(path, delimiter=",", usecols=(0,1,2), encoding="latin1")[::-1].T
    require(np.isfinite(t+mu+sigma).all() and np.all(np.diff(t)>0) and np.all(sigma>0)
            and t[0] == 0 and t[-1]>=50000, f"Curve support {key}")
    return t,mu,sigma


def clock(knots, per_year):
    t,mu,sigma = knots
    u = np.arange(50000 * per_year + 1)/per_year
    return u, np.interp(u,t,mu), np.interp(u,t,sigma)


def density(grid, age, sd):
    """Uniform age weights. Combine reported and curve errors in 14C BP units."""
    u,mu,sigma = grid
    var = sigma**2 + sd**2
    logp = -.5*((age-mu)**2/var+np.log(var))
    p = np.exp(logp-np.max(logp))
    p /= np.sum(p)
    require(np.isfinite(p).all() and p[0]+p[-1] < 1.e-15, "Check posterior grid boundary")
    return p


def hpd(u,p,coverage=COVERAGE):
    """Use all cells tied at the density threshold, ordered young to old."""
    ranks = np.argsort(-p, kind="stable")
    last = np.searchsorted(np.cumsum(p[ranks]), coverage)
    keep = np.flatnonzero(p >= p[ranks[last]])
    blocks = np.split(keep,1+np.flatnonzero(np.diff(keep) > 1))
    return [(float(u[r[0]]),float(u[r[-1]]),float(np.sum(p[r]))) for r in blocks]


def within(u, p, spans):
    return [float(p[np.searchsorted(u,a):np.searchsorted(u,b,side="right")].sum())
            for a,b in spans]


def sample(rows, knots, key, divisor):
    grid, fine = (clock(knots,n) for n in (1,4))
    output = []
    for r in rows:
        age,sd = int(r["age_bp"]),int(r["printed_plus_minus"])/divisor
        p,q = density(grid,age,sd),density(fine,age,sd)
        coarse = hpd(grid[0],p)
        refined = hpd(fine[0],q)
        # The primary output has calendar-year resolution. Retain unmerged disjoint spans.
        mass = within(grid[0],p,r["spans"])
        total = math.fsum(c[2] for c in coarse)
        require(total+1.e-12>=COVERAGE and total<=COVERAGE+2*np.max(p), "HPD mass")
        output.append(dict(lab=r["lab"],curve=key,printed_sd_divisor=divisor,sd_bp=f"{sd:g}",
                           hpd_young_to_old=" ".join(f"{a:g}–{b:g}" for a,b,_ in coarse),
                           masses=" ".join(f"{v:.8f}" for _,_,v in coarse),mass=f"{total:.8f}",
                           median_bp=int(np.searchsorted(np.cumsum(p),.5)),
                           reported_mass=" ".join(f"{v:.8f}" for v in mass),
                           young_delta=int(coarse[0][0])-r["spans"][-1][0],
                           old_delta=int(coarse[-1][1])-r["spans"][0][1],
                           refined_young=f"{refined[0][0]:.10g}",refined_old=f"{refined[-1][1]:.10g}",
                           refined_blocks=len(refined)))
    return output


def summarise(rows, originals):
    source_by_lab = {r["lab"]:r for r in originals}
    groups = defaultdict(dict)
    for r in rows:
        group = groups[(r["curve"],int(r["printed_sd_divisor"]))]
        lab = r["lab"]
        require(lab in source_by_lab and lab not in group, "Duplicate or unknown determination")
        group[lab] = r
    require(set(groups)=={(k,n) for k in CURVES for n in (1,2)}, "Curve inventory")
    out = []
    for (key,n),group in groups.items():
        require(group.keys() == source_by_lab.keys(), "Missing determination")
        delta, mesh, support = [],[],[]
        for lab,r in group.items():
            o = source_by_lab[lab]
            require(float(r["sd_bp"]) == int(o["printed_plus_minus"])/n,"SD mismatch")
            windows = [tuple(map(int,x.split("–"))) for x in r["hpd_young_to_old"].split()]
            weights = list(map(float,r["masses"].split()))
            mass = float(r["mass"])
            require(len(windows)==len(weights) and abs(math.fsum(weights)-mass) < 1.e-7
                    and COVERAGE-1.e-8 <= mass <= 1, "HPD partition")
            require(all(a<=b for a,b in windows) and
                    all(b+1 < c for (_,b),(c,_) in zip(windows,windows[1:])), "Disconnected regions")
            m = [float(v) for v in r["reported_mass"].split()]
            require(len(m) == len(o["spans"]) and math.fsum(m)<=1.0000001 and min(m)>=0.,
                    "Reported probability")
            support.append(math.fsum(m))
            for name,end,ref in (("young",windows[0][0],o["spans"][-1][0]),
                                 ("old",windows[-1][1],o["spans"][0][1])):
                require(int(r[name+"_delta"]) == end-ref,"Outer endpoint mismatch")
                delta.append(abs(end-ref))
                mesh.append(abs(float(r["refined_"+name])-end))
        out.append(dict(curve=key,printed_sd_divisor=n,dates=len(group),
                        mean_absolute_delta=f"{math.fsum(delta)/len(delta):.4f}",
                        max_absolute_delta=max(delta),
                        max_mesh_change=f"{max(mesh):g}",
                        min_reported_mass=f"{min(support):.8f}",max_reported_mass=f"{max(support):.8f}"))
    return out


def calculate(curves):
    readings = source()
    rows = []
    for key in CURVES:
        knots = inputs(curves/(key+".14c"),key)
        for divisor in (1,2):
            rows.extend(sample(readings,knots,key,divisor))
    return dict(zip(FILES,(csv_bytes(rows),csv_bytes(summarise(rows,readings))),strict=True))


def verify(folder=OUT):
    readings = source()
    products = {f:(folder/f).read_bytes() for f in FILES}
    require(json.loads((folder/"receipt.json").read_bytes())==metadata(products),"Changed date receipt")
    table = list(csv.DictReader(StringIO(products[FILES[0]].decode())))
    require(csv_bytes(summarise(table,readings))==products[FILES[1]], "Date comparison")
    return products


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--curves",type=Path,help="Directory with the four original .14c files")
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if not (args.verify or args.curves):
        parser.error("Supply --curves for calibration or --verify for offline checks")
    if args.verify:
        published = verify(args.out)
    if args.curves:
        tables = calculate(args.curves)
        if args.verify:
            require(tables==published,"Curve replay mismatch")
        else:
            args.out.mkdir(parents=True,exist_ok=True)
            for key,payload in tables.items():
                (args.out/key).write_bytes(payload)
            (args.out/"receipt.json").write_text(json.dumps(metadata(tables),indent=2)+"\n")
            published = verify(args.out)
    print(published[FILES[1]].decode(),end="")


if __name__ == "__main__":
    main()
