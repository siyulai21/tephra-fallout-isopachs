"""Render the numbered Fig. 5 and reading sheets directly from Harpel et al. (2019)."""
from argparse import ArgumentParser
import base64
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re
from textwrap import wrap

import numpy as np
from PIL import Image

from benchmarks import pacific_salak_marks as marks
from benchmarks.pacific_salak_marks import reg
from benchmarks.pacific_salak_registration import require


OUT = reg.AUDIT/"visual"
LAYOUT = OUT/"labels.csv"
NAVY = "#15334B"
LIGHT = "#DDE8ED"
SHEET = 10
W, H = 149, 97
BORDER = 27
CELL = 300
DOI = "10.1007/s00445-019-1292-y"
LABELS = {
    "measurement":"Point thickness", "lower_limit":"Minimum thickness",
    "upper_limit":"Maximum thickness", "historical":"Earlier account",
    "occurrence":"Presence only", "printed_zero":"Zero, no threshold",
    "unplaced":"Anchor only", "lithic":"Lithic diameter",
}
REVIEW = {"A045","A046","A051","A061","A062","A063","B012","B016","B017",
          "B019","B020","B021","B022","B025","B026","B035","B036","B038"}
# Fixed 5 × 7 glyphs avoid platform fonts in the raster overlay.
GLYPHS = {
    "0":(14,17,19,21,25,17,14), "1":(4,12,4,4,4,4,14), "2":(14,17,1,2,4,8,31),
    "3":(30,1,1,14,1,1,30), "4":(2,6,10,18,31,2,2), "5":(31,16,16,30,1,1,30),
    "6":(14,16,16,30,17,17,14), "7":(31,1,2,4,8,8,8), "8":(14,17,17,14,17,17,14),
    "9":(14,17,17,15,1,1,14), "A":(14,17,17,31,17,17,17), "B":(30,17,17,30,17,17,30),
    "C":(14,17,16,16,16,17,14), "D":(30,17,17,17,17,17,30),
    "E":(31,16,16,30,16,16,31), "F":(31,16,16,30,16,16,16),
}


def cell(row):
    x,y = marks.point(row)
    return chr(ord("A")+x//CELL)+str(y//CELL+1)


def colour(row):
    if row["candidate"] in REVIEW:
        return "#AC420D"
    if row["candidate"] in {"A049","A081","A088"}:
        return "#16538B"
    if row["decision"] in {"measurement","lower_limit","upper_limit"}:
        return "#006C60"
    if row["panel"]=="b":
        return "#43459B"
    return "#824076"


def members():
    data = json.loads((marks.OUT/"receipt.json").read_text())
    products = {}
    for key in ("localities","positions"):
        path = marks.OUT/f"{key}.csv"
        require(reg.digest(path)==data["files"][path.name],"Changed ledger "+key)
        products[key] = {z["candidate"]:z for z in reg.read_csv(path)}
    rows = products["localities"]
    require(list(rows)==list(products["positions"])==list(marks.read_all()),"Candidate order")
    for k,r in rows.items():
        z = products["positions"][k]
        require(marks.point(z)==marks.point(r),"Changed anchor")
        r.update(longitude=z["longitude"],latitude=z["latitude"])
    reg.raw_pixels(reg.PLATE)
    return list(rows.values())


def boxes(raw,rows):
    """Check designer-selected label positions and unobstructed leaders, independently of layout software."""
    require(reg.digest(LAYOUT)=="c5fada10a96d7b156fd06ac4ce1e4ca4cf9fa5dcedcfd8565c049b5350151359",
            "Changed annotation plan")
    labels = reg.read_csv(LAYOUT)
    require([r["candidate"] for r in rows]==[z["candidate"] for z in labels],"Incomplete annotation plan")
    chosen = np.array([[int(z[k]) for k in ("label_x","label_y")] for z in labels])
    coords = np.array([marks.point(r) for r in rows])
    require(np.all(chosen>=[26,11]) and np.all(chosen<[raw.width-26,raw.height-11]),"Label clipped")
    overlap = np.all(abs(chosen[:,None,:]-chosen[None,:,:])<[52,22],axis=-1)
    require(overlap.sum()==len(rows),"Labels overlap")
    for start,stop in zip(coords,chosen,strict=True):
        walk = path(start,stop)
        blocked = np.any(np.all(abs(walk[:,None,:]-chosen)<=[25,10],axis=-1),axis=0)
        require(blocked.sum()==1,"Leader passes behind another label")
    return chosen


def text_pixels(array,key,x,y,colour):
    """Centre an ID at x, y. Each glyph covers 10 × 14 pixels."""
    for i,letter in enumerate(key):
        origin = x-len(key)*6+1+i*12
        unit = np.array(GLYPHS[letter])[:,None] >> np.arange(4,-1,-1) & 1
        mask = np.repeat(np.repeat(unit,2,axis=0),2,axis=1).astype(bool)
        array[y-7:y+7,origin:origin+10][mask] = colour


def path(p,q):
    delta = np.asarray(q)-p
    steps = int(np.max(np.abs(delta)))
    points = np.array(p)+(np.arange(steps+1)[:,None]*delta+steps//2)//steps
    return points[np.sum((points-p)**2,axis=1)>=8**2]


def rgb(value):
    return tuple(bytes.fromhex(value[1:]))


def chart(raw,rows,labels):
    plate = np.array(raw,dtype=np.uint8)
    light = np.asarray(raw.convert("L"))>=98
    dy,dx = np.mgrid[-10:11,-10:11]
    ring = ((dx*dx+dy*dy>=7**2)&(dx*dx+dy*dy<=9**2))
    for row,(u,v) in zip(rows,labels,strict=True):
        x,y = marks.point(row)
        col = rgb(colour(row))
        px,py = path((x,y),(u,v)).T
        for i,j in ((1,0),(0,1),(0,0)):
            xx,yy = px+i,py+j
            visible = light[yy,xx]
            plate[yy[visible],xx[visible]] = col
        xx,yy = x+dx[ring],y+dy[ring]
        visible = light[yy,xx]
        plate[yy[visible],xx[visible]] = col
    for row,(x,y) in zip(rows,labels,strict=True):
        col = rgb(colour(row))
        require(light[y-10:y+11,x-25:x+26].all(),"Label would mask printed ink")
        plate[y-10:y+11,x-25:x+26] = col
        plate[y-9:y+10,x-24:x+25] = (255,255,255)
        text_pixels(plate,row["candidate"],x,y,col)
    require(np.array_equal(plate[~light],np.asarray(raw)[~light]),"Dark source ink changed")
    output = np.empty((raw.height+2*BORDER,raw.width+2*BORDER,3),dtype=np.uint8)
    output[:,:] = rgb(NAVY)
    output[BORDER:-BORDER,BORDER:-BORDER] = plate
    for x in range(0,raw.width,CELL):
        mid = BORDER+(x+min(x+CELL,raw.width))//2
        output[:BORDER,x+BORDER-1:x+BORDER+1] = rgb(LIGHT)
        output[-BORDER:,x+BORDER-1:x+BORDER+1] = rgb(LIGHT)
        for y in (BORDER//2,raw.height+3*BORDER//2):
            text_pixels(output,chr(65+x//CELL),mid,y,(255,255,255))
    for y in range(0,raw.height,CELL):
        mid = BORDER+(y+min(y+CELL,raw.height))//2
        output[y+BORDER-1:y+BORDER+1,:BORDER] = rgb(LIGHT)
        output[y+BORDER-1:y+BORDER+1,-BORDER:] = rgb(LIGHT)
        for x in (BORDER//2,raw.width+3*BORDER//2):
            text_pixels(output,str(1+y//CELL),x,mid,(255,255,255))
    return Image.fromarray(output)


def png(image):
    stream = BytesIO()
    image.save(stream,format="PNG",compress_level=6)
    return stream.getvalue()


def window(row):
    x,y = marks.point(row)
    return x-W//2,y-H//2,x+W//2+1,y+H//2+1



def title(row):
    value = row["inscription"]
    return value if value in {"pr","?"} else value+" cm"


def card(raw,row,x,y):
    box = window(row)
    require(box[0]>=0 and box[1]>=0 and box[2]<raw.width and box[3]<raw.height,"Image boundary")
    chip = raw.crop(box)
    pixels = base64.b64encode(png(chip)).decode("ascii")
    key = row["candidate"]
    col = colour(row)
    hold = row["decision"]=="unplaced"
    note = "inspection only" if hold else f'{float(row["longitude"]):.5f}°, {float(row["latitude"]):.5f}°'
    status = str(LABELS[row["decision"]])
    px,py = marks.point(row)
    defs = [
        f'<g transform="translate({x} {y})">',
        f'<title>{key} · {escape(title(row))} · {escape(status)} · {escape(row["reason"])}</title>',
        f'<rect x="0" y="0" width="682" height="407" rx="5" fill="#FFFFFF" stroke="{LIGHT}"/>',
        f'<rect width="6" height="407" fill="{col}"/>',
        f'<text x="25" y="38" font-size="25" font-weight="700" fill="{col}">{key}</text>',
        f'<text x="104" y="37" font-size="16">grid {cell(row)}</text>',
        f'<text x="215" y="37" font-size="21" font-weight="700">{escape(title(row))}</text>',
        f'<text x="345" y="37" font-size="19">{escape(status)}</text>',
        f'<defs><image id="i{key}" width="{W}" height="{H}" style="image-rendering:pixelated" xlink:href="data:image/png;base64,{pixels}"/></defs>',
        f'<use xlink:href="#i{key}" x="27" y="75"/>',
        f'<use xlink:href="#i{key}" transform="translate(215 62) scale(3)" style="image-rendering:pixelated"/>',
        f'<path d="M438.5 52v9 M438.5 354v9 M205 207.5h9 M663 207.5h9" stroke="{col}" stroke-width="3"/>',
        f'<text x="25" y="196" font-size="14" fill="#46647B">Original pixels</text>',
        f'<text x="25" y="227" font-size="16">{px}, {py} px</text>',
        f'<text x="25" y="249" font-size="14">{escape(row["symbol"])}</text>',
        f'<text x="25" y="284" font-size="13" fill="#46647B">First / second</text>',
        f'<text x="25" y="305" font-size="17">{escape(row["first"])} / {escape(row["review"])}</text>',
        f'<text x="25" y="335" font-size="13">{note}</text>',
    ]
    lines = wrap(row["reason"],86)
    require(len(lines)<=2,"Long card text "+key)
    for i,line in enumerate(lines):
        defs.append(f'<text x="26" y="{375+19*i}" font-size="14">{escape(line)}</text>')
    defs.append('</g>')
    return defs


def sheet(raw,rows):
    panel = rows[0]["panel"]
    quantity = "Deposit thickness" if panel=="a" else "Maximum lithic diameter"
    subtitle = "Small image at native scale · 3× at right · marginal ticks locate the inspection centre"
    height = 164+421*((len(rows)+1)//2)
    markup = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1420" height="{height}" viewBox="0 0 1420 {height}">',
        f'<title>Orange Tuff · Figure 5{panel} · {quantity} · {rows[0]["candidate"]}–{rows[-1]["candidate"]}</title>',
        '<rect width="100%" height="100%" fill="#F1F5F7"/>',
        f'<g font-family="DejaVu Sans, Arial, sans-serif" fill="{NAVY}">',
        f'<text x="22" y="42" font-size="26" font-weight="700">Figure 5{panel} · {quantity} · cm</text>',
        f'<text x="1397" y="40" text-anchor="end" font-size="22">{rows[0]["candidate"]} – {rows[-1]["candidate"]}</text>',
        f'<text x="23" y="74" font-size="18">{subtitle}</text>',
    ]
    for i,row in enumerate(rows):
        markup += card(raw,row,22+694*(i%2),98+421*(i//2))
    markup += [
        f'<text x="23" y="{height-39}" font-size="16">Figure 5 crops from Harpel et al. (2019) · {DOI} · CC BY 4.0 · field interpretations and annotations added here</text>',
        f'<text x="23" y="{height-15}" font-size="15" fill="#46647B">Native x, y from upper left pixel centre · WGS84 longitude and latitude are chart estimates · shared map key in the complete figure</text>',
        '</g></svg>',
    ]
    return ("\n".join(markup)+"\n").encode("utf8")


def crop_hash(image):
    return sha256(image.tobytes()).hexdigest()


def labels_table(raw,rows,positions):
    data = []
    for (lx,ly),row in zip(positions,rows,strict=True):
        key = row["candidate"]
        n = int(key[1:])
        panel = row["panel"]
        file = f"{panel}-{1+(n-1)//SHEET:02d}.svg"
        x0,y0,x1,y1 = window(row)
        data.append(dict(candidate=key,grid=cell(row),sheet=file,panel=panel,
                         x=row["x"],y=row["y"],label_x=int(lx),label_y=int(ly),
                         left=x0,top=y0,width=x1-x0,height=y1-y0,
                         rgb_sha256=crop_hash(raw.crop(window(row)))))
    return data


def canonical(path,body):
    """Compare uncompressed RGB chips and exact markup, independent of PNG encoder differences."""
    def decode(png_data,dimensions):
        with Image.open(BytesIO(png_data)) as im:
            require(im.mode=="RGB" and im.size==dimensions,"Image geometry "+path)
            return crop_hash(im).encode("ascii")
    if path.endswith(".png"):
        return decode(body,(1775+2*BORDER,2777+2*BORDER))
    if path.endswith(".svg"):
        return re.sub(b"data:image/png;base64,([A-Za-z0-9+/=]+)",
                      lambda m:decode(base64.b64decode(m.group(1),validate=True),(W,H)),body)
    return body


def lookup(rows):
    lines = [
        "# Figure 5 reading index",
        "",
        "Find a local candidate ID or [grid square](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive). Each link opens the corresponding reading sheet. The grid uses the centre of the mark or inspection anchor, even where the annotation is in a neighbouring square.",
        "",
        "[How to read the sheets](README.md) · [Unmarked plate](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [All coordinates and windows](cards.csv) · [Review ledger](../marks/localities.csv)",
    ]
    for panel,label in (("a","Deposit thickness"),("b","Maximum lithic diameter")):
        entries = [z for z in rows if z["panel"]==panel]
        lines.extend(("",f"## Figure 5{panel} · {label}","",
                      "| Sheet | Candidate and grid |","|---|---|"))
        for name in sorted({z["sheet"] for z in entries}):
            group = [z for z in entries if z["sheet"]==name]
            links = " · ".join(f'[{z["candidate"]}]({name}) {z["grid"]}' for z in group)
            lines.append(f'| [{name[:-4]}]({name}) | {links} |')
    return ("\n".join(lines)+"\n").encode("utf8")


def build(out,verify):
    rows = members()
    if not verify:
        out.mkdir(exist_ok=True,parents=True)
    hashes = {}

    def store(path,body):
        fingerprint = canonical(path,body)
        target = out/path
        if verify:
            require(canonical(path,target.read_bytes())==fingerprint,"Changed visual evidence "+path)
        else:
            target.write_bytes(body)
        hashes[path] = sha256(fingerprint).hexdigest()

    with Image.open(reg.PLATE) as raw:
        positions = boxes(raw,rows)
        indexed = chart(raw,rows,positions)
        store("figure-5-indexed.png",png(indexed))
        table = labels_table(raw,rows,positions)
        store("cards.csv",reg.csv_bytes(table))
        store("index.md",lookup(table))
        for file in sorted({r["sheet"] for r in table}):
            subset = [r for z,r in zip(table,rows,strict=True) if z["sheet"]==file]
            store(file,sheet(raw,subset))
    receipt = dict(plate=reg.digest(reg.PLATE),ledger=reg.digest(marks.OUT/"receipt.json"),
                   labels=reg.digest(LAYOUT),method=reg.digest(Path(__file__)),
                   sheet_size=SHEET,grid_cell_pixels=CELL,index_margin=BORDER,
                   hashes_after_png_normalization=hashes.copy())
    store("receipt.json",(json.dumps(receipt,indent=2)+"\n").encode("utf8"))
    print(len(rows),"cards in",sum(k.endswith(".svg") for k in hashes),"sheets")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    build(args.out,args.verify)


if __name__=="__main__":
    main()
