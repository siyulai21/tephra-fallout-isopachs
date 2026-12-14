"""Register the two Orange Tuff maps to their graticules and independently to terrain."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer

from benchmarks.pacific_salak_dates import PAPER, ROOT, csv_bytes, digest, require


SOURCE = ROOT / "data/sources/salak-orange-tuff"
AUDIT = ROOT / "data/audits/salak-orange-tuff"
OUT = AUDIT / "registration"
TILE = "Copernicus_DSM_COG_10_S07_00_E106_00_DEM"
URL = f"https://copernicus-dem-30m.s3.amazonaws.com/{TILE}/{TILE}.tif"
TILE_HASH = "4ef7f2d546047858ca149c5888c3217de61d7610edb2acbbf7e35f44697be82a"
PLATE = SOURCE/"figure-5.png"
RAW_HASH = "28ef751138ce0e49658ec81428bf2eb2c152e15f12f6df8a22e49d8c62052ba7"
HASHES = {
    "figure-5.png": "b1dbaae0b860fbadca012f0749cae6747d07f04539ef34ddbf4818d99051c737",
    "frame.csv": "8f310d2f655518a07ba616e87286c527616a201ac4db56944870be8656c4e975",
    "relief-windows.csv": "b7cbe5c96ac3b34ec1b1e6b4e91604881c74fc1822ebafd5b51749864874a734",
}
FWD = Transformer.from_crs(4326,32748,always_xy=True)
INV = Transformer.from_crs(32748,4326,always_xy=True)
GEOD = Geod(ellps="WGS84")
BARS = {"a":((1196.5,1220.),(1508.5,1220.)), "b":((1067.,2675.),(1522.,2675.))}
PATCH = 78
SEARCH = 39


def read_csv(path):
    return list(csv.DictReader(StringIO(path.read_text(encoding="utf8"))))


def raw_pixels(path):
    with Image.open(path) as im:
        require(im.mode=="RGB" and im.size==(1775,2777) and sha256(im.tobytes()).hexdigest()==RAW_HASH,
                "Wrong edition, dimensions or pixel values in Figure 5")


def source_paper(path):
    require(digest(path)==PAPER,"Orange Tuff paper edition")
    with TemporaryDirectory() as wd:
        subprocess.run(["pdfimages","-f","10","-l","10","-png",str(path),str(Path(wd)/"plate")],check=True)
        raw_pixels(Path(wd)/"plate-000.png")


def frame(rows,im):
    """Measure each black tick transverse to its length, with frame intersections read separately."""
    controls,removed = [],[]
    for r in rows:
        xy = [float(r[k]) for k in ("x","y")]
        kind = ("longitude","latitude").index(r["axis"])
        pos = xy[kind]
        depth = int(r["row_or_column"])
        indices = [i for i in range(round(pos)-5,round(pos)+6)
                   if im.getpixel((i,depth) if not kind else (depth,i))<130]
        require(indices and len(indices)<=5 and .5*(indices[-1]+indices[0])==pos,
                f"Tick mismatch {r['panel']} {r['control']}")
        deg = int(r["degrees"])+int(r["minutes"])/60.
        if r["used"]=="no":
            removed.append(r["control"])
        controls.append((r["control"],kind,deg,*xy))
    return controls,removed


def ll(transform,points):
    east,north = np.asarray(points) @ transform[:,1:].T + transform[:,0]
    return INV.transform(float(east),float(north))


def projected(transform,xy):
    a = np.asarray(xy)
    return a @ transform[:,1:].T + transform[:,0]


def pixel(transform,pair):
    return np.linalg.solve(transform[:,1:],np.asarray(FWD.transform(*pair))-transform[:,0])


def separation(a,b):
    return GEOD.inv(*a,*b)[2]


def residuals(transform,controls):
    """Signed cross-graticule discrepancy using a common 110.6 km per degree for the fit."""
    xy = np.array([r[3:] for r in controls])
    axis = np.array([r[1] for r in controls])
    expected = np.array([r[2] for r in controls])
    degrees = np.asarray(INV.transform(*projected(transform,xy).T)).T
    return (degrees[np.arange(len(xy)),axis]-expected)*110600.


def graticule(panel,controls,omit=()):
    used = [z for z in controls if z[0] not in omit]
    transform = np.array([[620000.,31.,0],[9310000. if panel=="a" else 9359000.,0,-31.]])
    # Central differences on the scale of one to two map pixels avoid magnifying
    # roundoff in inverse projection. Only two translations and two scales vary.
    idx = (0,1,3,5)
    steps = [(step,step*np.eye(6)[i].reshape(2,3)) for i,step in zip(idx,(50.,.02,50.,.02),strict=True)]
    for _ in range(5):
        err = residuals(transform,used)
        jac = np.array([(residuals(transform+d,used)-residuals(transform-d,used))/(2*step)
                        for step,d in steps]).T
        change,_,rank,_ = np.linalg.lstsq(jac,err,rcond=None)
        require(rank==4, "Graticule rank")
        transform.flat[list(idx)] -= change
    require(np.max(np.abs(change))<1.e-4, "Graticule convergence")
    # Fixed precision isolates downstream pixel registration from irrelevant solver digits.
    transform[:,0] = np.round(transform[:,0],3)
    transform[:,1:] = np.round(transform[:,1:],7)
    return transform


def initial(panel,im):
    data = [r for r in read_csv(SOURCE/"frame.csv") if r["panel"]==panel]
    controls,omit = frame(data,im)
    require(omit==(["S1"] if panel=="a" else []),"Check gross tick discrepancy")
    raw = graticule(panel,controls)
    correction = graticule(panel,controls,omit)
    before,after = (residuals(t,controls) for t in (raw,correction))
    output = []
    for i,r in enumerate(data):
        name = r["control"]
        out = graticule(panel,controls,omit+[name])
        error = residuals(out,controls)[i]
        output.append(dict(**r,all_m=f"{before[i]:.2f}",screened_m=f"{after[i]:.2f}",
                           withheld_m=f"{error:.2f}"))
    return output,raw,correction


def windows(panel):
    """Deterministic raster windows including low contrast or poorly matching cells."""
    yy = range(159,1200,166) if panel=="a" else range(1750,2662,166)
    return [(x,y) for x in range(160,1520,166) for y in yy]


def image_texture(image):
    from scipy.ndimage import gaussian_filter

    rgb = np.asarray(image)
    mono = np.asarray(image.convert("L"),dtype=np.float32)
    valid = (mono>=100)&(mono<252)&(np.ptp(rgb.astype(float),axis=2)<12)
    residual = np.where(valid,mono-209.,0.)
    def smooth(sigma):
        denominator = gaussian_filter(valid.astype(float),sigma)
        return gaussian_filter(residual,sigma)/np.maximum(denominator,1.e-4)
    return np.clip(smooth(.65)-smooth(8.),-30.,30.)*(gaussian_filter(valid.astype(float),.7)>.98)


def shift(screen,relief,transform,x,y):
    """Locate the terrain under a printed window. Neither site coordinates nor values enter."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.signal import fftconvolve

    raw = screen[y-PATCH:y+PATCH+1,x-PATCH:x+PATCH+1]
    points = projected(transform,[(x,y),(x+100,y),(x,y+100)])
    xy = np.array(INV.transform(*points.T)).T
    ctr = (xy[0]-[106.,-6.])*[3600,-3600]
    uv = (xy[1:]-xy[0])*[36,-36]
    h = PATCH+SEARCH
    b,a = np.mgrid[-h:h+1,-h:h+1]
    i,j = ctr[:,None,None]+a*uv[0,:,None,None]+b*uv[1,:,None,None]
    require(i.min()>0 and j.min()>0 and max(i.max(),j.max())<3599., "DEM coverage")
    dem = map_coordinates(relief,[j,i],order=1)
    gy,gx = np.gradient(gaussian_filter(dem,1.25))
    sun = (gx+gy+30.)/np.sqrt(30.**2+gx**2+gy**2)
    model = sun-gaussian_filter(sun,8.)
    num = fftconvolve(model,raw[::-1,::-1],mode="valid")
    den = np.sqrt(fftconvolve(model**2,np.ones_like(raw),mode="valid")*(raw**2).sum())
    require(np.all(den>0),"Uninformative window")
    cc = num/den
    iy,ix = np.unravel_index(np.argmax(cc),cc.shape)
    require(0<ix<2*SEARCH and 0<iy<2*SEARCH,"Peak at search boundary")
    return (int(ix)-SEARCH,int(iy)-SEARCH,float(cc[iy,ix]),float(cc[SEARCH,SEARCH]),float(raw.std()))


def dsm(path):
    require(digest(path)==TILE_HASH,"Different DSM")
    with Image.open(path) as im:
        require(im.size==(3600,3600) and tuple(im.tag_v2[33922])==(0,0,0,106,-6,0)
                and tuple(im.tag_v2[33550])==(1/3600,1/3600,0)
                and tuple(im.tag_v2[34735][8:12])==(1025,0,1,2),"DEM posting")
        result = np.asarray(im,dtype=np.float32)
        require(np.isfinite(result).all() and result.min()>-1000,"DEM coverage")
        return result


def relief_observations(panel,transform,source=None):
    observations = [r for r in read_csv(SOURCE/"relief-windows.csv") if r["panel"]==panel]
    require([(int(r["x"]),int(r["y"])) for r in observations]==windows(panel),"Window coverage")
    for r in observations:
        require(max(abs(int(r["dx"])),abs(int(r["dy"])))<SEARCH,"Search boundary")
        if source is not None:
            result = shift(*source,transform,int(r["x"]),int(r["y"]))
            require(result[:2]==(int(r["dx"]),int(r["dy"])),"Peak changed")
            for val,k in zip(result[2:],("aligned_score","unshifted_score","sd"),strict=True):
                require(abs(val-float(r[k]))<1.e-5, f"Window discrepancy {panel} {r['x']} {r['y']} {k}")
    return observations


def positions(observations):
    return np.array([[float(r[k]) for k in ("x","y","dx","dy")] for r in observations])


def aligned(grid,training):
    z = positions(training)
    design = np.column_stack([np.ones(len(z)),z[:,:2]])
    off,_,rank,_ = np.linalg.lstsq(design,z[:,2:],rcond=None)
    require(rank==3,"Insufficiently distributed calibration windows")
    transform = grid + grid[:,1:] @ off.T
    transform[:,0] = np.round(transform[:,0],3)
    transform[:,1:] = np.round(transform[:,1:],7)
    transform[transform==0.] = 0.
    return transform


def blocks(observations):
    """Three longitudinal and three latitudinal blocks. Guard one full neighbouring strip."""
    for axis,names in [("x",("west","central","east")),("y",("north","middle","south"))]:
        centers = sorted({int(r[axis]) for r in observations})
        for name,indices in zip(names,np.array_split(np.arange(len(centers)),3),strict=True):
            test = [i for i,r in enumerate(observations) if centers.index(int(r[axis])) in indices]
            train = [i for i,r in enumerate(observations)
                     if min(abs(centers.index(int(r[axis]))-indices))>1]
            yield name,train,test


def rms(vals):
    return math.sqrt(math.fsum(float(v)**2 for v in vals)/len(vals))


def cross_validation(panel,grid,obs,transforms):
    records,statistics = [],[]
    for name,training,testing in [("all",list(range(len(obs))),list(range(len(obs)))),*blocks(obs)]:
        reduced = aligned(grid,[obs[i] for i in training])
        transforms[name] = reduced
        measured,baseline = [],[]
        for idx in testing:
            r = obs[idx]
            xy = np.array([int(r["x"]),int(r["y"])])
            offset = np.array([int(r["dx"]),int(r["dy"])])
            target = projected(grid,xy+offset)
            before = float(np.linalg.norm(projected(grid,xy)-target))
            delta = projected(reduced,xy)-target
            after = float(np.linalg.norm(delta))
            baseline.append(before)
            measured.append(after)
            records.append(dict(**r,block=name,grid_m=f"{before:.2f}",
                                residual_e=f"{delta[0]:.2f}",residual_n=f"{delta[1]:.2f}",
                                error_m=f"{after:.2f}"))
        statistics.append(dict(panel=panel,block=name,training=len(training),evaluated=len(testing),
                               guard=0 if name=="all" else len(obs)-len(training)-len(testing),
                               grid_rms_m=f"{rms(baseline):.2f}",aligned_rms_m=f"{rms(measured):.2f}",
                               max_m=f"{max(measured):.2f}"))
    return records,statistics


def transforms(panel):
    with Image.open(PLATE) as image:
        _,raw,grid = initial(panel,image.convert("L"))
    obs = relief_observations(panel,grid)
    return {"graticule":grid,"all-ticks":raw,"terrain":aligned(grid,obs)}


def features(panel,image):
    """Centres of interior colour areas. These are hypotheses about the source region."""
    y0,y1 = (540,940) if panel=="a" else (2070,2500)
    x0,x1 = 670,1080
    red,green,blue = np.moveaxis(np.asarray(image.crop((x0,y0,x1,y1)),dtype=int),-1,0)
    labels = {
        "southwest-crater":(red-green>=35)&(green-blue>=40)&(green>=75),
        "cibeureum":(blue-red>=28)&(blue-green>=28)&(green>15),
    }
    if panel=="a":
        labels["kawah-ratu"] = (red-green>110)&(blue-green>10)&(green<75)
    for name,mask in labels.items():
        yy,xx = np.where(mask)
        xx,yy = xx+x0,yy+y0
        require(len(xx)>30 and min(xx)>x0 and max(xx)<x1-1 and min(yy)>y0
                and max(yy)<y1-1,"Feature extent")
        center = (float(np.mean(xx)),float(np.mean(yy)))
        yield name,"center",center,len(xx)
        if name=="southwest-crater":
            for direction,array,z in (("north",yy,np.min),("south",yy,np.max),
                                      ("west",xx,np.min),("east",xx,np.max)):
                match = array==z(array)
                yield name,direction,(float(np.mean(xx[match])),float(np.mean(yy[match]))),len(xx)


def output(source=None):
    for name,sha in HASHES.items():
        require(digest(SOURCE/name)==sha,f"Changed source {name}")
    raw_pixels(PLATE)
    controls,rows,metrics,coefficients,bars,marks = [],[],[],[],[],[]
    with Image.open(PLATE) as image:
        data = (image_texture(image),dsm(source)) if source else None
        for panel in "ab":
            stats,raw,grid = initial(panel,image.convert("L"))
            controls.extend(stats)
            obs = relief_observations(panel,grid,data)
            calibration = {"all-ticks":raw,"graticule":grid}
            sites,tests = cross_validation(panel,grid,obs,calibration)
            calibration["terrain"] = calibration.pop("all")
            rows.extend(sites)
            metrics.extend(tests)
            for method,transform in calibration.items():
                require(np.linalg.det(transform[:,1:])<0,"Orientation")
                coefficients.append(dict(panel=panel,method=method,
                    **{key:f"{float(v):.7f}" for key,v in zip(
                       ("east0","east_x","east_y","north0","north_x","north_y"),transform.flat,strict=True)}))
                if method not in ("terrain","graticule","all-ticks"):
                    continue
                a,b = BARS[panel]
                length = separation(ll(transform,a),ll(transform,b))
                bars.append(dict(panel=panel,method=method,x1=a[0],y1=a[1],x2=b[0],y2=b[1],
                                 printed_km=10,calculated_m=f"{length:.2f}"))
                for feature,part,center,count in features(panel,image):
                    longitude,latitude = ll(transform,center)
                    marks.append(dict(panel=panel,method=method,feature=feature,part=part,n=count,
                                      x=f"{center[0]:.3f}",y=f"{center[1]:.3f}",
                                      longitude=f"{longitude:.7f}",latitude=f"{latitude:.7f}"))
    results = {k+".csv":csv_bytes(v) for k,v in (
        ("graticule",controls),("coefficients",coefficients),("bars",bars),("features",marks),
        ("windows",rows),("validation",metrics))}
    receipt = dict(paper=PAPER,figure_pixels=RAW_HASH,source=HASHES,dsm_url=URL,dsm_sha256=TILE_HASH,
                   method_sha256=digest(Path(__file__)),
                   outputs={k:sha256(v).hexdigest() for k,v in results.items()})
    results["receipt.json"] = (json.dumps(receipt,indent=2)+"\n").encode()
    return results


def save(folder,files,verify):
    if not verify:
        folder.mkdir(exist_ok=True,parents=True)
    for name,body in files.items():
        path = folder/name
        if verify:
            require(path.read_bytes()==body,f"Reproduction mismatch {path}")
        else:
            path.write_bytes(body)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paper",type=Path,help="Optional 2019 PDF for Poppler extraction check")
    parser.add_argument("--dsm",type=Path,help="Optional original GLO-30 GeoTIFF for terrain replay")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    if args.paper:
        source_paper(args.paper)
    files = output(args.dsm)
    save(args.out,files,args.verify)
    print(files["validation.csv"].decode(),end="")


if __name__=="__main__":
    main()
