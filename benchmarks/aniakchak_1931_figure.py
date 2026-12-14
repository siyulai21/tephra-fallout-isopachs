"""Redraw the station facts in native page pixels. Optional local overlays need the cited pages."""
import argparse
from collections import defaultdict
from hashlib import sha256
from html import escape
from math import ceil, cos, floor, hypot, sin, tau
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.european_airfall import ROOT, read_csv

FIGURES = geo.AUDIT/"figures"
TITLES = {
    "10": "Opening fall · T1",
    "11": "Later deposits · T2 near the vent",
    "12": "Later deposits · T2 outlying labels",
    "A1": "Regional field stations",
    "A2": "Caldera field stations",
    "A2a": "Main Crater inset",
    "A2b": "Southern vents inset",
}
NOTE = {
    "10": ("Six underlined values are minima. A bare mark means the author did not identify T1 there.",
           "At site 62 the local 0–2 cm range includes zero. The 1 cm label describes an incomplete unit. Site 79 is disputed."),
    "11": ("The caption identifies minima everywhere except site 38 at Main Crater.",
           "The T2 logs include uncertain sums and incomplete beds. All readings remain outside the fit."),
    "12": ("Five outlying labels and an unresolved spot. The near-vent marks repeat Fig. 11.",
           "The 6.8 cm total matches the site 53 log. Its plotted position lies near site 52."),
    "A1": ("Regional labels match Appendix A headings. The caldera group appears in Fig. A2.",
           "Use the field register for reported coordinates. Page pixels identify the check locations."),
    "A2": ("The shared NA02-10A/B mark represents two headings at one position.",
           "N abbreviates NA02- in map labels. The two inset diagrams have separate scales."),
    "A2a": ("Schematic inset in Fig. A2. Positions of merged symbols at sites 5 and 6 are approximate.",
            "The inset lacks its own tick grid. No field position is inferred from these pixels."),
    "A2b": ("Schematic inset in Fig. A2 showing Doublet, Slag Heap and nearby stations.",
            "The inset lacks its own tick grid. No field position is inferred from these pixels."),
}
INK = "#153449"
SOFT = "#476476"
BG = "#f6f9fa"
GRID = "#d5e0e4"
COLORS = {"complete": "#00675a", "interval": "#1756a3", "minimum": "#a04011",
          "nonfind": "#566574", "unspecified": "#566574", "station": "#1f5377"}
# The ordinate increases down the original raster.
LEFT = 92.
TOP = 190.
WIDTH = 1100.
MARGIN = 55.
# Native windows picked by hand. Inclusive, zero-based. See READING-CHECK.md.
STROKES = {
    "46": (1724, 1795, 1720, 1725),
    "47": (2018, 2090, 1592, 1598),
    "52": (3824, 3851, 3614, 3620),
    "53": (3349, 3381, 3948, 3955),
    "62": (2487, 2517, 2760, 2766),
    "66": (3162, 3187, 2244, 2251),
    "43": (2251, 2292, 2345, 2361),
    "42": (2342, 2387, 2330, 2347),
    "41": (2401, 2450, 2315, 2337),
    "60": (2266, 2335, 2717, 2731),
    "14": (2144, 2214, 2930, 2940),
    "AC-04": (1146, 1172, 3460, 3469),
}


def stroke_rows(original, marks):
    """Summarize selected ink. Do not infer thickness or apply a classifier."""
    with Image.open(original) as im:
        raster = im.convert("L")
    for k,(left,right,top,bottom) in STROKES.items():
        values = [[raster.getpixel((x,y)) for x in range(left,right+1)] for y in range(top,bottom+1)]
        for threshold in (95, 127, 159):
            lines = ["".join("x" if v <= threshold else " " for v in row) for row in values]
            heights = [sum(v <= threshold for v in col) for col in zip(*values)]
            # Enlarging each strip to the same vertical extent avoids comparing
            # a thin clipping rectangle with a deliberately taller one at the rim.
            runs = [max([len(r) for r in line.split()] or [0]) for line in lines]
            width = max(runs)
            center = top+runs.index(width)
            vertical = []
            for x in range(left,right+1):
                column = [raster.getpixel((x,y)) <= threshold for y in range(center-12,center+13)]
                above = next((n for n,hit in enumerate(column[11::-1]) if not hit),12)
                below = next((n for n,hit in enumerate(column[13:]) if not hit),12)
                vertical.append(above+below+1 if column[12] else 0)
            yield dict(site=k, label_cm=marks[k]["label"], decision=marks[k]["symbol"],
                       x_first=left, x_last=right, y_first=top, y_last=bottom,
                       max_gray=threshold, width_px=right-left+1, median_dark_px_per_column=median(heights),
                       longest_horizontal_px=width, first_longest_y=center,
                       median_crossing_height_25px=median(vertical))


def group_marks(marks):
    grouped = defaultdict(list)
    for r in marks.values():
        grouped[geo.pixel(r)].append(r)
    result = []
    for point, rows in grouped.items():
        item = rows[0]
        key = item["site"]
        if len(rows) != 1:
            if [r["site"] for r in rows] != ["NA02-10A", "NA02-10B"]:
                raise ValueError("Unexpected overlap")
            key = "NA02-10A/B"
        result.append((key, point, item))
    return result


def sidecar(panel):
    filename = ("T1" if panel == "10" else "T2")+".csv"
    return {r["site"]: r for r in read_csv(geo.AUDIT/filename)}


def layer_range(r):
    a, b = r.get("lower_cm"), r.get("upper_cm")
    if not a:
        return "?"
    if a == b:
        return ("≈" if r.get("qualifier") == "approximate" else "")+a
    return a+"–"+("<" if r.get("qualifier") == "open upper" else "")+b


def label(key):
    return key.replace("NA02-", "N") if key != "unresolved" else "?"


def color_class(item, ledger):
    if item["panel"] == "10" and ledger[item["site"]]["fitted_kind"] == "interval":
        return "interval"
    return item["symbol"]


def bounds(panel, data):
    values = list(geo.FRAME.get(panel, [p for _, p, _ in data]))
    dx, dy = (500, 500) if panel in geo.FRAME else (200, 200)
    xs, ys = zip(*values)
    return min(xs), min(ys), max(xs), max(ys), dx, dy


def layout(panel, data):
    x0, y0, x1, y1, dx, dy = bounds(panel, data)
    s = min((WIDTH-2*MARGIN)/(x1-x0), 950./(y1-y0))
    h = max((y1-y0)*s+2*MARGIN, len(data)*21+37)
    a = LEFT+(WIDTH-s*(x1+x0))/2
    b = TOP+(h-s*(y1+y0))/2

    def forward(p):
        return a+s*p[0], b+s*p[1]

    def reverse(q):
        return (q[0]-a)/s, (q[1]-b)/s

    ticks = [[(x, a+s*x) for x in range(dx*ceil(x0/dx), floor(x1)+1, dx)],
             [(y, b+s*y) for y in range(dy*ceil(y0/dy), floor(y1)+1, dy)]]
    positions = {k: forward(p) for k, p, _ in data}
    return h, positions, place(positions, h), forward, reverse, ticks


def overlap(a, b):
    x, y, X, Y = a
    l, t, r, u = b
    return x <= r and l <= X and y <= u and t <= Y


def crosses(a, b, c, d):
    def side(u, v, p):
        return (v[0]-u[0])*(p[1]-u[1])-(p[0]-u[0])*(v[1]-u[1])
    return side(a,b,c)*side(a,b,d) < 0 and side(c,d,a)*side(c,d,b) < 0


def intersects(a, b, box):
    x, y, X, Y = box
    if max(a[0], b[0]) < x or min(a[0], b[0]) > X or max(a[1], b[1]) < y or min(a[1], b[1]) > Y:
        return False
    if x <= a[0] <= X and y <= a[1] <= Y or x <= b[0] <= X and y <= b[1] <= Y:
        return True
    corners = [(x,y), (X,y), (X,Y), (x,Y), (x,y)]
    return any(crosses(a,b,c,d) for c,d in zip(corners, corners[1:]))


def place(points, height):
    """Finite, deterministic label search. Preserve all point centres and disjoint type boxes."""
    def crowd(k):
        x, y = points[k]
        return -sum(1./(10+hypot(x-u,y-v)) for u,v in points.values()), k

    placements, occupied, leaders = {}, [], []
    obstacles = {k:(x-6,y-6,x+6,y+6) for k,(x,y) in points.items()}
    for k in sorted(points, key=crowd):
        x, y = points[k]
        hw = 5.+5.6*len(label(k))
        hh = 11.2
        best = None
        for radius in (8, 15, 22, 30, 41, 54, 69, 90, 114, 148, 185):
            for i in range(16):
                u, v = cos(i*tau/16), sin(i*tau/16)
                extent = min(hw/max(abs(u),1e-5), hh/max(abs(v),1e-5))
                cx, cy = x+(radius+extent)*u, y+(radius+extent)*v
                box = cx-hw, cy-hh, cx+hw, cy+hh
                if not (LEFT+2 < box[0] and box[2] < LEFT+WIDTH-2 and TOP+2 < box[1] and box[3] < TOP+height-2):
                    continue
                if any(overlap(box,t) for t in obstacles.values()) or any(overlap(box,t) for t in occupied):
                    continue
                end = (x+radius*u, y+radius*v)
                start = (x+min(radius,6)*u, y+min(radius,6)*v)
                cost = radius + .2*extent + .01*i
                cost += 150*sum(crosses(start,end,p,q) for p,q in leaders)
                cost += 500*sum(intersects(p,q,box) for p,q in leaders)
                cost += 500*sum(intersects(start,end,t) for t in occupied)
                cost += 60*sum(j != k and intersects(start,end,t) for j,t in obstacles.items())
                if best is None or cost < best[0]:
                    best = cost, (cx,cy), box, (start,end)
            if best is not None and best[0] < radius+7:
                break
        if best is None:
            raise ValueError(f"Review label layout for {k}")
        cost, center, box, leader = best
        occupied.append(box)
        leaders.append(leader)
        placements[k] = center, box, leader
    return placements


class Svg:
    def __init__(self, w, h, title, about):
        self.rows = [f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {w} {h}" '
                     f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
                     f'<title>{escape(title)}</title>', f'<desc>{escape(about)}</desc>']
        self.rect(0,0,w,h,"#ffffff")

    def rect(self, x,y,w,h,c, edge="none"):
        self.rows.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" stroke="{edge}"/>')

    def dot(self, x,y,r,c,edge="none",width=1.):
        self.rows.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{c}" '
                         f'stroke="{edge}" stroke-width="{width}"/>')

    def text(self, x,y,content,size=16,c=INK,weight=400,align="start"):
        self.rows.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{c}" font-size="{size}" '
                         f'font-weight="{weight}" text-anchor="{align}">{escape(str(content))}</text>')

    def line(self, start, end, color, w=1.):
        (a,b), (c,d) = start, end
        self.rows.append(f'<path d="M{a:.2f},{b:.2f} L{c:.2f},{d:.2f}" stroke="{color}" stroke-width="{w}"/>')

    def symbol(self, x,y,kind):
        color = COLORS[kind]
        if kind == "minimum":
            self.rows.append(f'<path d="M{x:.2f},{y-7:.2f} l6.5,12 h-13 Z" fill="{color}" stroke="white"/>')
        elif kind == "interval":
            self.rect(x-5,y-5,10,10,color,"white")
        elif kind in ("nonfind", "unspecified"):
            self.dot(x,y,4.4,"white",color,1.9)
        else:
            self.dot(x,y,5.5,color,"white",1.3)

    def save(self):
        return ("\n".join([*self.rows, "</svg>"])+"\n").encode("utf-8")


def page(panel):
    leaf = "A2" if panel.startswith("A2") else panel
    info, = [r for r in read_csv(geo.SOURCE/"native-plates.csv") if r["figure"] == leaf]
    return info


def overview(panel, records, data):
    h, points, labels, forward, _, ticks = layout(panel, data)
    bottom = TOP+h
    right = LEFT+WIDTH
    ledger = sidecar(panel)
    p = page(panel)
    table_x, table_w = right+42, 416
    full = int(table_x+table_w+44)
    title = f"Aniakchak 1931 · {TITLES[panel]}"
    doc = Svg(full, ceil(bottom+162), title, " ".join(NOTE[panel]))
    doc.text(44,38, f"ANIAKCHAK   /   1931     •     NICHOLSON 2003     /     FIGURE {panel}", 17, SOFT, 700)
    doc.text(44,94,TITLES[panel],42,INK,700)
    doc.text(full-44,45,f"Printed p. {p['printed_page']}    /    PDF p. {p['pdf_page']}",19,INK,700,"end")
    doc.text(full-44,82,f"{p['width']} × {p['height']} px     •     x right, y down from top left",17,SOFT,400,"end")
    if panel == "10":
        keys = [(104, "complete", "Complete"), (296, "interval", "Complete, field range"),
                (615, "minimum", "Incomplete minimum"), (920, "nonfind", "No T1 value")]
    elif panel in ("11", "12"):
        keys = [(104,"minimum","Minimum"), (328,"complete","Main Crater estimate")] if panel == "11" else [
            (104,"minimum","Minimum"), (328,"unspecified","Unresolved spot")]
    else:
        keys = [(104,"station","Appendix A station")]
    for x,kind,t in keys:
        doc.symbol(x,145,kind)
        doc.text(x+17,151,t,18,COLORS[kind],600)
    doc.rect(LEFT,TOP,WIDTH,h,BG,GRID)
    for value,x in ticks[0]:
        doc.line((x, TOP),(x,bottom),GRID)
        doc.text(x,bottom+26,value,16,SOFT,400,"middle")
    for value,y in ticks[1]:
        doc.line((LEFT, y),(right,y),GRID)
        doc.text(LEFT-13,y+5,value,16,SOFT,400,"end")
    if panel in geo.FRAME:
        corners = [forward(r) for r in geo.FRAME[panel]]
        for a,b in zip(corners,corners[1:]+corners[:1]):
            doc.line(a,b,"#a6b8c0",1.3)
    for r in read_csv(geo.SOURCE/"rim.csv"):
        if r["panel"] == panel:
            doc.dot(*forward(geo.pixel(r)),1.6,"#73919a")
    for k, (cx,cy) in points.items():
        center, box, (a,b) = labels[k]
        color = COLORS[color_class(records[k],ledger)]
        doc.line((cx,cy), center, color, 1.2)
        x,y,X,Y = box
        doc.rect(x+1,y+1,X-x-2,Y-y-2,BG)
        doc.text(center[0],center[1]+5,label(k),15.5,color,700,"middle")
    for k, xy in points.items():
        doc.rows.append(f'<g data-site="{escape(k)}"><title>{escape(k)}</title>')
        doc.symbol(*xy,color_class(records[k],ledger))
        doc.rows.append("</g>")
    is_station = panel.startswith("A")
    doc.text(table_x,151,"APPENDIX A   /   STATIONS" if is_station else "LABEL AND FIELD LOG   /   cm",17,SOFT,700)
    columns = (("Site", 16, "start"), ("x", 210, "end"), ("y", 345, "end")) if is_station else (
        ("Site",16,"start"), ("x",133,"end"), ("y",194,"end"), ("Map",267,"end"), ("Log",404,"end"))
    doc.rect(table_x, TOP, table_w, 32, INK)
    for name,offset,align in columns:
        doc.text(table_x+offset,TOP+22,name,16,"white",700,align)
    for i,(key, point, item) in enumerate(data):
        y = TOP+35+i*21
        if i % 2 == 0:
            doc.rect(table_x, y, table_w, 21, BG)
        status = color_class(item,ledger)
        val = [("?" if key == "unresolved" else key),int(point[0]),int(point[1])]
        if not is_station:
            logged = layer_range(ledger.get(key,{}))
            if status == "nonfind" and not ledger.get(key,{}).get("components"):
                logged = "—"
            if panel == "10" and key == "79":
                logged += "?"
            val.extend([item["label"] or "—", logged])
        for j,((_,offset,align),value) in enumerate(zip(columns,val,strict=True)):
            x = table_x+offset
            ink = COLORS[status] if j in (0,3) else (SOFT if j in (1,2) else INK)
            doc.text(x,y+16,value,15,ink,700 if j in (0,3) else 400,align)
            if panel == "10" and status == "minimum" and j == 3:
                doc.line((x-10.5*len(str(value)),y+18.7),(x,y+18.7),ink,1.55)
    doc.text(LEFT,bottom+65,NOTE[panel][0],20,INK,700)
    doc.text(LEFT,bottom+97,NOTE[panel][1],18,SOFT)
    detail = "Replotted in page pixels. Nearby symbols may overlap."
    if panel in ("10", "11", "A2"):
        detail += " Small dots trace the Main Crater rim."
    if panel in ("12", "A1"):
        detail += " N abbreviates NA02- in map labels."
    doc.text(LEFT,bottom+131,detail,16,SOFT)
    doc.text(full-44,bottom+131,f"{len(data)} plotted positions",16,SOFT,700,"end")
    return doc.save()


def overlay(panel, data, native, output):
    """Build a local review copy. Keep the full-page original and its checksum intact."""
    p = page(panel)
    original = native/f"native-{p['pdf_page']}.jpg"
    path = output/f"figure-{panel}-overlay.png"
    if sha256(original.read_bytes()).hexdigest() != p["image_sha256"]:
        raise ValueError(f"Unexpected source plate {original}")
    if path.resolve().is_relative_to((ROOT/"data").resolve()):
        raise ValueError("Keep thesis overlays outside published data")
    output.mkdir(parents=True, exist_ok=True)
    _, positions, labels, _, reverse, _ = layout(panel,data)
    with Image.open(original) as im:
        if im.size != (int(p["width"]), int(p["height"])):
            raise ValueError(f"Recheck native dimensions at {original}")
        full = im.convert("RGB")
    graphics = ImageDraw.Draw(full, "RGBA")
    step = max(1., reverse((1,0))[0]-reverse((0,0))[0])
    size = round(min(38, step*13))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    radius, line = min(18., step*5), max(2, round(step))
    for k,point in positions.items():
        x,y = reverse(point)
        tx,ty = reverse(labels[k][0])
        color = (203, 21, 91, 220)
        dx,dy = tx-x,ty-y
        length = hypot(dx,dy)
        start = x+dx*radius/length, y+dy*radius/length
        graphics.line([start, (tx,ty)], fill=(*color[:3],140), width=line)
        graphics.ellipse([x-radius, y-radius, x+radius, y+radius], outline=color,width=line)
        graphics.text((tx,ty), label(k), anchor="mm", font=font, fill=color,
                      stroke_width=max(1,line//2), stroke_fill=(255,255,255,183))
    full.save(path,compress_level=2)


def local_index(panel, data, native, output):
    """Make one local, numbered link per candidate. Never export the original pages to the repository."""
    p = page(panel)
    original = native/f"native-{p['pdf_page']}.jpg"
    heading = f"Figure {panel} · {TITLES[panel]}"
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>'+escape(heading)+'</title>',
            '<style>body{font:18px sans-serif;color:#153449;margin:2rem}img{display:block}nav{line-height:2}</style>',
            '<h1>'+escape(heading)+'</h1><p>Local copy for source inspection. Nicholson (2003), printed p. '+
            p["printed_page"]+'. Left image shows original ink. Right image includes the station ring.</p>',
            f'<nav id="links"><a href="figure-{panel}-overlay.png">Full overlay</a> · '+
            " · ".join(f'<a href="#s-{k}">{k}</a>' for k,_,_ in data)+'</nav>']
    details = output/f"crops-{panel}"
    details.mkdir(exist_ok=True)
    with Image.open(original) as page_image:
        monochrome = page_image.convert("L")
    for k,(x,y),r in data:
        rect = (int(x)-174,int(y)-108,int(x)+174,int(y)+108)
        crop = monochrome.crop(rect)
        panel_img = Image.new("RGB",(700,216),"#d5e0e4")
        panel_img.paste(crop)
        panel_img.paste(crop,(352,0))
        draw = ImageDraw.Draw(panel_img)
        draw.ellipse((512,94,540,122),outline="#ce1d5f",width=2)
        file = details/(k.replace("/","-")+".png")
        panel_img.save(file,compress_level=2)
        html.extend([f'<h2 id="s-{k}">Site {k} · ({x:.0f}, {y:.0f})</h2>',
                     f'<img src="{file.relative_to(output).as_posix()}" alt="Site {k}, original and annotated">',
                     f'<p>{escape(r["comment"])} <a href="#links">Index</a></p>'])
    html.append("</html>")
    (output/f"figure-{panel}.html").write_text("\n".join(html),encoding="utf-8")


def build(native=None, output=None, panels=None):
    marks = geo.marks()
    if (native is None) != (output is None):
        raise ValueError("Specify both --native-dir and --overlay-dir for local overlays")
    for panel in panels or TITLES:
        data = group_marks(marks[panel])
        records = {k:item for k,_,item in data}
        yield FIGURES/f"figure-{panel}.svg", overview(panel,records,data)
        if native is not None:
            overlay(panel,data,native,output)
            local_index(panel,data,native,output)
            if panel == "10":
                values = stroke_rows(native/"native-40.jpg",marks[panel])
                yield FIGURES/"underline-check.csv",geo.table(values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--native-dir",type=Path)
    p.add_argument("--overlay-dir",type=Path)
    p.add_argument("--panels",nargs="+",choices=tuple(TITLES))
    args = p.parse_args()
    for path, data in build(args.native_dir,args.overlay_dir,args.panels):
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Replot changed at {path.name}")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        print(path.relative_to(ROOT),flush=True)


if __name__ == "__main__":
    main()
