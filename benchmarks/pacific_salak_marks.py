"""Reconcile paired readings of Harpel et al. (2019) Figure 5 and test map alignment without using depth."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from benchmarks import pacific_salak_registration as reg
from benchmarks.pacific_salak_dates import source as date_table


SOURCE, AUDIT = reg.SOURCE, reg.AUDIT
OUT = AUDIT/"marks"
READINGS = {
    "reading-a.csv":"4acfb559ddd413abd3e840d1bae1a5d6c0ef2c18a24093267aca7663f0b29168",
    "reading-b.csv":"c9d3670330c46d9859644a3a325ed34be46e38bfba30dc9a09f68d12d64e739c",
    "review-a.csv":"95a4492edb4a5556d06e902c9a62f96894f60dda45b7ee7a71dff708f8372da3",
    "review-b.csv":"52ea4c90224b9de09f382aac781147f93c2213a1b4a1202278fd52982da55bb5",
}
# Reorder the second transcript to the first. The digits here are one-based data rows.
REVIEW = {
    "a":{22:24,23:22,24:23},
    "b":{13:14,14:15,15:16,16:17,17:13,38:39,39:38,47:48,48:47},
}
BOUND = (106.473681,106.881380,-6.857380,-6.549463)
INELIGIBLE = {"A001","A004","A046","B017","B020"}
RULES = {
    "A001":"Cilebut. Historical estimate of about 10 cm from Mohr (1944) at an approximate location.",
    "A004":"Bogor. A historical symbol marked 25 cm within the broad 15–30 cm account. The 2–3 m translation is disputed.",
    "A005":"Urban Bogor. The printed pr establishes occurrence alone. The city-scale accounts cannot supply a site thickness.",
    "A026":"The printed zero has no documented detection threshold or explanation. Do not infer an absent deposit.",
    "A045":"The >230 and 300 flank one resolvable centre. Retain a single conditional minimum. Test 300 or neither.",
    "A046":"No independent marker resolved for 300. Possible separate exposure under A045. Keep the inscription without adding a second site.",
    "A051":"Rotated 100 touches an isolated dot. Contour labels have different type and include cm. Test omission.",
    "A055":"At the West Java and Banten border. The pr gives no primary thickness.",
    "A061":"Upper 500. The dark extension and the vertically paired lithic marks support separate exposures. Test one only.",
    "A062":"Lower 500. The dark extension and the vertically paired lithic marks support separate exposures. Test one only.",
    "A063":"Read 15 at the western of two marks below 82. No following zero visible. Check omission.",
    "B012":"The numeral 2 is east of this dot. A second mark for the 1.8 to the west is unresolved.",
    "B016":"Tentative 1.5 association at the top of the cluster. The neighbouring 1.8 remains unplaced.",
    "B017":"The 1.8 may be west of B012 or in the B016 group. No secure independent centre.",
    "B019":"4.8 is the larger numeral at the east edge of the cluster. Keep the crowded placement provisional.",
    "B020":"A possible lobe of B022. The earlier 0.7 assignment moves to B026 for review. No separate value secure.",
    "B021":"Tentative 4 association below 4.8. Contours cross this cluster.",
    "B022":"Provisional 2 to the west of this group. Possible shared marker with B020.",
    "B025":"Use 1 for the west and 0.7 for the east lobe provisionally. Labels cannot establish the unique assignment.",
    "B026":"Earlier transcription repeated 1. The 0.7 moved from B020 may belong to this pair. Keep this tentative.",
    "B031":"This >1 lithic label is distinct from the five <1 inscriptions. No sign reversal.",
    "B035":"The upper 2 beside a double-height cluster has a corresponding thickness candidate nearby.",
    "B036":"The lower 2.7 beside a double-height cluster has a corresponding thickness candidate nearby.",
    "B038":"Open or pale circle with 1.5. Inconsistent with the solid symbol in the key. Keep as a candidate only.",
}
CLUSTERS = (
    ("A009","A010"), ("A023","A024","A025"), ("A028","A029"),
    ("A030","A031"), ("A036","A037"), ("A043","A045","A046"),
    ("A044","A048"), ("A049","A050"), ("A061","A062"), ("A063","A064"),
    ("A079","A080"), ("A082","A084"), ("A086","A089","A091","A093"),
    ("A090","A095"), ("A097","A098","A099"),
    ("B008","B009"), ("B012","B016","B017","B019","B020","B021","B022","B025","B026"),
    ("B015","B018"), ("B023","B027"), ("B029","B032"), ("B030","B033"),
    ("B035","B036"), ("B046","B048"),
)


def point(row):
    return tuple(int(row[k]) for k in ("x","y"))


def classify(key,label):
    if key in {"A001","A004"}:
        return "historical"
    if key in {"A046","B017","B020"}:
        return "unplaced"
    if key[0]=="B":
        return "lithic"
    if label=="pr":
        return "occurrence"
    if label=="0":
        return "printed_zero"
    reg.require(re.fullmatch(r"[<>]?[1-9]\d*",label),"Unexpected thickness label")
    return {">":"lower_limit","<":"upper_limit"}.get(label[0],"measurement")


def marker(key):
    if key in {"A001","A004"}:
        return "square"
    if key=="B038":
        return "pale circle"
    if key in {"A046","B017","B020"}:
        return "candidate overprint"
    return "dot"


def decisions(panel):
    primary,check = [reg.read_csv(SOURCE/f"{edition}-{panel}.csv") for edition in ("reading","review")]
    n = 108 if panel=="a" else 48
    reg.require(len(primary)==len(check)==n,"Reading count")
    used = set()
    output = []
    for i,first in enumerate(primary,1):
        j = REVIEW[panel].get(i,i)
        reg.require(j not in used,"Repeated reviewer mark")
        used.add(j)
        other = check[j-1]
        key = f"{panel.upper()}{i:03d}"
        original = first["reading"]
        label = other["label"]
        reg.require((original!=label) == (key in {"B020","B026"}),"Reader conflict")
        if other["x"]:
            gap = math.dist(point(first),point(other))
            reg.require(gap<=2.5,"Reader position check")
        else:
            reg.require(key in {"A046","B017"} and not other["y"],"Unlocated mark")
            gap = None
        cluster = next((" ".join(ids) for ids in CLUSTERS if key in ids),"")
        record = classify(key,label)
        reason = RULES.get(key)
        if reason is None and cluster:
            reason = "Crowded marks. Distinct centres and agreeing readings. Review the neighbouring assignments together."
        if reason is None:
            reason = ("Diameter label. No measured thickness follows." if panel=="b"
                      else "Field dot with its printed thickness or bound. Measurement versus photographic estimate unspecified.")
        output.append(dict(candidate=key,panel=panel,first=original,review=other["label"],
                           review_row=j,review_screen=other["screen"],review_index=other["index"],
                           review_x=other["x"],review_y=other["y"],
                           pick_difference_px=f"{gap:.3f}" if gap is not None else "",
                           x=first["x"],y=first["y"],symbol=marker(key),inscription=label,
                           quantity="deposit" if panel=="a" else "maximum lithic",unit="cm",
                           relation=label[0] if label[0] in "<>" else "",
                           magnitude=label.lstrip("<>") if label not in {"pr","?"} else "",
                           decision=record,cluster=cluster,reason=reason))
    return output


def read_all():
    for f,sha in READINGS.items():
        reg.require(reg.digest(SOURCE/f)==sha,"Changed reading "+f)
    return {d["candidate"]:d for p in "ab" for d in decisions(p)}


def registered():
    fields = ("east0","east_x","east_y","north0","north_x","north_y")
    log = json.loads((reg.OUT/"receipt.json").read_bytes())
    path = reg.OUT/"coefficients.csv"
    reg.require(reg.digest(path)==log["outputs"][path.name],"Registration identity")
    return {(r["panel"],r["method"]):np.array([float(r[k]) for k in fields]).reshape(2,3)
            for r in reg.read_csv(path)}


def inside(ll):
    return BOUND[0] <= ll[0] <= BOUND[1] and BOUND[2] <= ll[1] <= BOUND[3]


def locations(marks,transforms):
    output = []
    for key,r in marks.items():
        xy = point(r)
        p = r["panel"]
        t = transforms[p,"terrain"]
        base = reg.ll(transforms[p,"graticule"],xy)
        corrected = reg.ll(t,xy)
        reg.require(math.dist(xy,reg.pixel(t,corrected))<1.e-6,"Round trip")
        u,v = corrected
        gx,gy = zip(*reg.windows(p))
        hull = min(gx)<=xy[0]<=max(gx) and min(gy)<=xy[1]<=max(gy)
        output.append(dict(candidate=key,panel=p,x=r["x"],y=r["y"],
                           role="annotation anchor" if r["decision"]=="unplaced" else "mark",
                           outside_window_centers=not hull,
                           graticule_lon=f"{base[0]:.7f}",graticule_lat=f"{base[1]:.7f}",
                           longitude=f"{u:.7f}",latitude=f"{v:.7f}",
                           change_m=f"{reg.separation(base,corrected):.1f}",
                           inside_release_bounds=inside(corrected)))
    return output


def distance_matrix(a,b):
    """All distances in UTM metres, rounded to millimetres for deterministic ties."""
    return np.rint(1000*np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)).astype(np.int64)


def assignment(distance,threshold_m):
    """Maximise cardinality inside a radius, then minimise total rounded distance."""
    limit = round(threshold_m*1000)
    n,k = distance.shape
    # Any single lost pair costs more than the sum for every feasible pair.
    penalty = (n+1)*(limit+1)
    real = np.where(distance<=limit,distance,2*penalty)
    cost = np.column_stack([real,np.full((n,n),penalty,dtype=np.int64)])
    a,b = linear_sum_assignment(cost)
    pairs = [(i,j) for i,j in zip(a,b,strict=True) if j<k]
    reg.require(all(distance[i,j]<=limit for i,j in pairs),"Matching limit")
    return dict(pairs)


def matching(marks,transforms):
    out,summary = [],[]
    plans = [("all-anchors",set()), ("placed",INELIGIBLE), ("solid",INELIGIBLE|{"B038"})]
    for subset,omit in plans:
        a,b = [[k for k,r in marks.items() if r["panel"]==p and k not in omit] for p in "ab"]
        for method in ("all-ticks","graticule","terrain","west","central","east","north","middle","south"):
            apos,bpos = [reg.projected(transforms[p,method],[point(marks[k]) for k in keys])
                         for keys,p in zip((a,b),"ab",strict=True)]
            d = distance_matrix(bpos,apos)
            e = np.argsort(d,axis=1,kind="stable")
            for threshold in (75,150):
                paired = assignment(d,threshold)
                nearest = np.min(d,axis=1)
                summary.append(dict(subset=subset,method=method,threshold_m=threshold,
                    n_a=len(a),n_b=len(b),median_nearest_m=f"{median(nearest.tolist())/1000:.2f}",
                    nearest_count=int(np.sum(nearest<=threshold*1000)),distinct_count=len(paired),
                    total_distinct_m=f"{sum(int(d[i,j]) for i,j in paired.items())/1000:.2f}"))
                for i,key in enumerate(b):
                    j,k = e[i,:2]
                    tie = d[i,j]==d[i,k]
                    x,y = reg.pixel(transforms["a",method],reg.INV.transform(*bpos[i]))
                    out.append(dict(subset=subset,method=method,threshold_m=threshold,candidate=key,
                                    projected_a_x=f"{x:.2f}",projected_a_y=f"{y:.2f}",
                                    closest=a[j],nearest_m=f"{d[i,j]/1000:.3f}",equal_nearest=tie,
                                    second=a[k],second_m=f"{d[i,k]/1000:.3f}",
                                    paired_to=a[paired[i]] if i in paired else "",
                                    paired_m=f"{d[i,paired[i]]/1000:.3f}" if i in paired else ""))
    return out,summary


def soil_locations(marks,transforms):
    output = []
    for d in date_table():
        if not d["latitude_s"]:
            continue
        loc = float(d["longitude_e"]),-float(d["latitude_s"])
        en = np.asarray(reg.FWD.transform(*loc))
        for method in ("graticule","terrain"):
            for panel in "ab":
                t = transforms[panel,method]
                x,y = reg.pixel(t,loc)
                distances = sorted((float(np.linalg.norm(reg.projected(t,point(r))-en)),k)
                                   for k,r in marks.items() if r["panel"]==panel and k not in INELIGIBLE)
                output.append(dict(sample=d["sample"],method=method,panel=panel,
                                   longitude=loc[0],latitude=loc[1],x=f"{x:.2f}",y=f"{y:.2f}",
                                   nearest=distances[0][1],distance_m=f"{distances[0][0]:.2f}",
                                   next_candidate=distances[1][1],next_distance_m=f"{distances[1][0]:.2f}"))
    return output


def core(mono,points,radius,cutoff):
    xs,ys = zip(*points)
    region = [(x,y) for x in range(min(xs)-radius,max(xs)+radius+1)
              for y in range(min(ys)-radius,max(ys)+radius+1)
              if min((x-u)**2+(y-v)**2 for u,v in points)<=radius**2 and mono.getpixel((x,y))<cutoff]
    xx,yy = zip(*region)
    return len(region),max(xx)-min(xx)+1,max(yy)-min(yy)+1


def screen(marks):
    """Recheck the dark-circle search over both map interiors. It misses pale ink and merged peaks."""
    from scipy.ndimage import distance_transform_edt, label, maximum_filter

    output = []
    with Image.open(reg.PLATE) as image:
        mono = np.asarray(image.convert("L"))
        for panel,x0,x1,y0,y1 in (("a",20,1645,18,1256),("b",55,1620,1625,2716)):
            z = np.pad(mono[y0:y1,x0:x1]<85,1)
            distance = distance_transform_edt(z)
            maxima = (distance>=4.35)&(maximum_filter(distance,size=7)==distance)
            groups,n = label(maxima,structure=np.ones((3,3)))
            yy,xx = np.where(maxima)
            keys = [k for k,r in marks.items() if r["panel"]==panel]
            for i in range(1,n+1):
                select = groups[maxima]==i
                x,y = round(x0-1+xx[select].mean()),round(y0-1+yy[select].mean())
                if (x>1175 and 1160<y<1240) or (x>1050 and y>2570):
                    continue
                support = [k for k in keys if math.dist(point(marks[k]),(x,y))<=7.]
                if support:
                    reason = "candidate group"
                elif (panel=="a" and x<170 and y<160) or (panel=="b" and x<200 and y<1780):
                    reason = "panel letter"
                elif panel=="a" and 893<x<913 and 725<y<748:
                    reason = "Kawah Ratu colour"
                elif ((panel=="a" and 745<x<798 and 832<y<870)
                      or (panel=="b" and 762<x<822 and 2280<y<2335)):
                    reason = "Cibeureum colour"
                else:
                    raise ValueError(f"Unreviewed peak {panel} {x} {y}")
                output.append(dict(panel=panel,x=x,y=y,
                    radius_px=f"{distance[yy[select],xx[select]].max():.3f}",
                    interpretation=reason,within_7_px=" ".join(support)))
    return output


def ink(marks):
    output = []
    with Image.open(reg.PLATE) as image:
        mono = image.convert("L")
        for panel,cutoff,radius,controls,clusters in (
            ("a",16,7,[2,6,7,11,13,19,25,34,58,71],
                [(9,10),(23,24),(28,29),(30,31),(36,37),(45,46),(49,50),(61,62),
                 (82,84),(86,89,91),(97,98,99)]),
            ("b",65,6,[1,2,4,5,7,10,11,13,24],
                [(35,36),(12,),(16,17,19,20,21,22),(25,26),(46,48)]),
        ):
            for n,ids in enumerate([*( (i,) for i in controls),*clusters]):
                keys = [f"{panel.upper()}{i:03d}" for i in ids]
                count,width,height = core(mono,[point(marks[k]) for k in keys],radius,cutoff)
                output.append(dict(panel=panel,members=" ".join(keys),
                                   check="reference" if n<len(controls) else "cluster",
                                   below=cutoff,radius_px=radius,pixels=count,width=width,height=height))
    return output


def output():
    marks,t = read_all(),registered()
    nearby,pairs = matching(marks,t)
    datasets = dict(localities=list(marks.values()),positions=locations(marks,t),matches=nearby,
                    alignment=pairs,soils=soil_locations(marks,t),ink=ink(marks),screen=screen(marks))
    products = {f"{k}.csv":reg.csv_bytes(v) for k,v in datasets.items()}
    totals = {q:dict(Counter(r["decision"] for r in marks.values() if r["panel"]==q)) for q in "ab"}
    receipt = dict(readings=READINGS,registration=reg.digest(reg.OUT/"receipt.json"),
                   table_4=reg.digest(SOURCE/"table-4.csv"),method=reg.digest(Path(__file__)),
                   counts=totals,files={k:sha256(v).hexdigest() for k,v in products.items()})
    products["receipt.json"] = (json.dumps(receipt,indent=2)+"\n").encode()
    return products


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    products = output()
    reg.save(args.out,products,args.verify)
    print(json.loads(products["receipt.json"])["counts"])


if __name__=="__main__":
    main()
