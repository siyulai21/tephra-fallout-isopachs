"""Public numerical finder charts and private native-pixel reading sheets for Miyaji (1984)."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import ROOT, csv_bytes, json_bytes, read_csv
from benchmarks.pacific_hoei_miyaji import (
    BASE, PAPER, REVIEW, density_marks, require, tables, xy,
)
from benchmarks.pacific_hoei_visual import CROPS, MY84, pages, verify_marks


OUT = REVIEW/"miyaji-visual"
SOURCE = BASE/"miyaji-visual"
WINDOWS = SOURCE/"native-windows.csv"
WINDOW_SHA = "d335a48f9756a2ee4473bb9098ec80a642c7d300db9bb16668e9842fd90402c9"
LEDGER = REVIEW/"opening-candidate/localities.csv"
PANEL = {
    "R": ("Fig. 1", "Regional Ho-Ia", "cm, + or open"),
    "A": ("Fig. 4A", "Whole preserved Hōei", "cm"),
    "B": ("Fig. 4B", "Basal Ho-Ia", "cm"),
    "M": ("Fig. 5A", "Maximum pumice length", "mm"),
    "L": ("Fig. 5B", "Maximum lithic length", "mm"),
    "D": ("Fig. 5C", "Median grain size", "φ"),
    "V": ("Fig. 6", "Regional maximum pumice length", "mm"),
    "T": ("Fig. 10A", "Apparent particle density", "g/cm³"),
    "U": ("Fig. 10B", "Pulverized pumice density", "g/cm³"),
    "P": ("Fig. 10C", "Pumice porosity", "%"),
}
COLORS = {"add":"#006B5B", "repeat":"#2F58A5", "review":"#AD3A11",
          "context":"#594581", "rejected":"#666E78"}
LABELS = {"add":"Additional A", "repeat":"Likely repeat", "review":"Disputed",
          "context":"Other evidence", "rejected":"Screen only"}
NAVY = "#162D42"
WIDTH, HEIGHT = 169, 105


def raw_marks():
    marks, grains, links, _ = tables()
    rows = marks+grains+density_marks()
    require(len(rows) == len({r["mark"] for r in rows}) == 470, "Candidate coverage")
    return rows, links


def window(row):
    x, y = (round(v) for v in xy(row))
    return x-WIDTH//2, y-HEIGHT//2, x+1+WIDTH//2, y+1+HEIGHT//2


def capture(paper, local=None):
    """Read the five original images. Write no publisher pixels unless a local output is requested."""
    transcript, _ = raw_marks()
    measurements = {}
    for n, native in pages(paper, PAPER["sha256"], {n:MY84[n] for n in (2, 5, 6, 7, 9)}):
        if local:
            native.convert("1").save(local/f"page-{n}.png")
        for panel, (number, x0, y0, x1, y1) in CROPS.items():
            if number != n:
                continue
            marks = [r for r in transcript if r["mark"].startswith(panel)]
            verify_marks(native.crop((x0,y0,x1,y1)), x0, y0, marks)
            for row in marks:
                box = window(row)
                chip = native.crop(box)
                require(chip.size == (WIDTH, HEIGHT) and chip.getextrema() == (0, 255),
                        "Empty window "+row["mark"])
                measurements[row["mark"]] = dict(mark=row["mark"], page=n, left=box[0], top=box[1],
                                                  width=WIDTH, height=HEIGHT,
                                                  sha256=sha256(chip.tobytes()).hexdigest())
    result = [measurements[r["mark"]] for r in transcript]
    return csv_bytes(list(result[0]), result)


def pdf_anchor(key, left, top):
    page = CROPS[key][0]
    width, height = MY84[page][0]
    # Top-left coordinates of the embedded image in PDF points, measured from page top.
    page_height = 842.1400146484375 if page != 9 else 841.9581298828125
    x = left*594.9823608398438/width
    y = 842.-page_height+top*page_height/height
    return PAPER["url"]+f"#page={page}&zoom=900,{x:.2f},{y:.2f}"


def markers():
    require(sha256(WINDOWS.read_bytes()).hexdigest() == WINDOW_SHA, "Changed native-image windows")
    receipt = json.loads((LEDGER.parent/"receipt.json").read_text(encoding="utf-8"))
    require(sha256(LEDGER.read_bytes()).hexdigest() ==
            receipt["outputs"][LEDGER.relative_to(ROOT).as_posix()], "Candidate receipt mismatch")
    data = {r["mark"]:r for r in read_csv(WINDOWS)}
    records, ties = raw_marks()
    ledger = {r["id"][5:]:r for r in read_csv(LEDGER) if r["id"].startswith("MY84-")}
    require(len(data) == len(records), "Missing native windows")
    paired = defaultdict(set)
    reprint = {}
    for item in ties:
        k, v = item["whole"], item["basal"]
        reprint[k] = (item["reprint"], item["note"])
        if v:
            paired[k].add(v)
            paired[v].add(k)
    for row in records:
        key = row["mark"]
        for link in {row.get("linked"), row.get("paired")}-{key, "", None}:
            require(link in data, f"Missing linked mark {link}")
            paired[link].add(key)
            paired[key].add(link)
    for row in records:
        key = row["mark"]
        tag = key[0]
        n, x0, y0, x1, y1 = CROPS[tag]
        x, y = xy(row)
        left, top = window(row)[:2]
        witness = data[key]
        require([int(witness[k]) for k in ("page","left","top","width","height")] ==
                [n,left,top,WIDTH,HEIGHT] and x0 <= x < x1 and y0 <= y < y1, "Wrong native position")
        rec = ledger.get(key, {})
        reading = row.get("reviewed", row.get("reading", ""))
        disposition = rec.get("outcome") or ("grain" if tag in "MLDV" else "density") if reading else "rejected"
        if tag in "RAB":
            require(bool(reading) == bool(rec), f"Station ledger assignment for {key}")
        label = "rejected"
        if reading:
            if disposition in ("cluster","reassigned","conflict"):
                label = "review"
            elif disposition in ("repeat","add"):
                label = disposition
            else:
                label = "context"
        comment = row.get("note", "")
        if key == "B067":
            comment = ("Original candidate rationale follows. The later Makuiwa assignment test "
                       "leaves both the proposed MK-2 identity and A attribution unresolved.")
        if tag in "MLDV" and reading:
            comment = "Grain size, no depth constraint."
        if key == "D050":
            comment = "Left edges faint. Keep −4.3 as a possible reading."
        if key in ("T009","T011"):
            comment = "Porosity and density disagree. See particle-density.csv."
        earlier, comparison = reprint.get(key, ("",""))
        if comparison:
            comment = " ".join(filter(bool, (comment,comparison)))
        yield dict(mark=key, figure=PANEL[tag][0], page=n, x_px=x, y_px=y,
                   cell=chr(65+int((x-x0)//200))+str(1+int((y-y0)//180)),
                   method=row["method"], first=row.get("first", ""), independent=row.get("second", ""),
                   read=reading, alternative=row.get("alternative", ""), unit=PANEL[tag][2],
                   outcome=disposition, palette=label, accepted_id=rec.get("accepted_id",""),
                   compare=rec.get("compare",""), reprint=earlier,
                   linked=" ".join(sorted(paired[key])), note=comment, decision=rec.get("decision",""),
                   pdf=pdf_anchor(tag, left, top))


def clear_leaders(centres, labels, fixed, target):
    """Check label overlap and the two directed leader-to-label tests."""
    separate = (np.abs(labels-target) >= np.array([55,25])).any(axis=1)
    delta = labels-centres
    step = target-fixed

    def pierces(origin, direction):
        half = np.array([27.,12.])
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (origin-half)/direction, (origin+half)/direction
        inside = np.abs(origin) <= half
        lo = np.where(direction != 0, np.minimum(a,b), np.where(inside, -np.inf, np.inf))
        hi = np.where(direction != 0, np.maximum(a,b), np.where(inside, np.inf, -np.inf))
        return np.maximum(lo.max(axis=1),0.) <= np.minimum(hi.min(axis=1),1.)

    def turn(pair, direction):
        return pair[...,1]*direction[...,0]-pair[...,0]*direction[...,1]

    crosses = ((turn(target-centres,delta)*turn(fixed-centres,delta) < 0.) &
               (turn(centres-fixed,step)*turn(labels-fixed,step) < 0.))
    return separate & ~pierces(target-centres,delta) & ~pierces(labels-fixed,step) & ~crosses


def layout(panel, marks):
    """Choose short leaders and non-overlapping ID labels clear of every printed point."""
    _, left, top, right, bottom = CROPS[panel]
    width, height = right-left, bottom-top
    center = np.array([[m["x_px"]-left+.5, m["y_px"]-top+.5] for m in marks])
    radius = np.array([min(7., round(.35*min(math.hypot(a-x,b-y)
                                              for j,(a,b) in enumerate(center) if j != i), 2))
                       for i,(x,y) in enumerate(center)])
    offsets = sorted(((x,y) for x in range(-132,133,12) for y in range(-112,113,8)
                      if x*x+y*y < 130**2), key=lambda p:p[0]**2+p[1]**2)
    slots = {}
    for i, p in enumerate(center):
        choices = np.rint(p).astype(int)+offsets
        in_frame = ((choices >= [27,12]) & (choices < [width-27,height-12])).all(axis=1)
        span = np.abs(choices[:,None]-center)
        clear = np.all((span[:,:,0] >= 36) | (span[:,:,1] >= 21), axis=1)
        choices = choices[in_frame & clear]
        d, r = choices-p, center-p
        near = np.clip(np.sum(d[:,None]*r,axis=2)/np.sum(d*d,axis=1)[:,None], 0., 1.)
        square = np.sum((near[:,:,None]*d[:,None]-r)**2, axis=2)
        blocked = square <= (radius+2.)**2
        blocked[:,i] = False
        slots[i] = choices[~blocked.any(axis=1)]
    chosen = {}
    distance = np.sum((center[None]-center[:,None])**2,axis=2)

    # Resolve crowded locations first, retaining source order for ties. Try shorter
    # feasible lines first. Backtrack if a remaining label would have no clear position.
    def solve(pending):
        if not pending:
            return True
        def priority(k):
            near = np.sum((pending[k]-center[k])**2,axis=1) <= 72**2+1e-8
            return np.count_nonzero(near),len(pending[k]),k

        i = min(pending, key=priority)
        for target in pending[i]:
            remaining = pending.copy()
            del remaining[i]
            for j, options in remaining.items():
                if distance[i,j] > 330**2:
                    continue
                allowed = clear_leaders(center[j], options, center[i], target)
                if not allowed.any():
                    break
                remaining[j] = options[allowed]
            else:
                if solve(remaining):
                    chosen[i] = target
                    return True
        return False

    require(solve(slots), "Unable to position all labels on "+panel)
    for i, (x, y) in enumerate(center):
        u, v = chosen[i]
        yield marks[i], float(x), float(y), int(u), int(v), float(radius[i])


def drawing(panel, marks, *, overlay=False):
    number, left, top, right, bottom = CROPS[panel]
    width, height = right-left, bottom-top
    fignum, name, _ = PANEL[panel]
    unit = f"PDF {number}   /   p. {number+16}   /   {len(marks)} candidates"
    extent = f"0 0 {width} {height}" if overlay else f"-76 -111 {width+133} {height+201}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{extent.split()[2]}" height="{extent.split()[3]}" '
        f'viewBox="{extent}" font-family="DejaVu Sans,Arial,sans-serif" fill="{NAVY}">',
        f"<title>{fignum} · {name}. Candidate locations from Miyaji (1984).</title>",
    ]
    if not overlay:
        parts += [
            f'<rect x="-76" y="-111" width="{width+133}" height="{height+201}" fill="#FFF"/>',
            f'<text x="-25" y="-51" font-size="32" font-weight="bold">{fignum} · {name}</text>',
            f'<text x="{width}" y="-51" font-size="19" text-anchor="end">{unit}</text>',
            f'<rect width="{width}" height="{height}" fill="#F4F8FB" stroke="#9AAEBC"/>',
        ]
        for i, u in enumerate(range(0, width, 200)):
            center = (u+min(u+200,width))*.5
            parts += [
                f'<path d="M{u} 0 v{height}" stroke="#BDC8D3"/>',
                f'<text x="{center}" y="-12" font-size="18" text-anchor="middle">{chr(i+65)}</text>',
            ]
        for i, v in enumerate(range(0, height, 180)):
            center = (v+min(v+180,height))*.5
            parts += [
                f'<path d="M0 {v} h{width}" stroke="#BDC8D3"/>',
                f'<text x="-21" y="{center+6}" font-size="18" text-anchor="middle">{i+1}</text>',
            ]
        counts = Counter(m["palette"] for m in marks)
        x = 0
        for key in COLORS:
            if counts[key]:
                parts += [
                    f'<rect x="{x}" y="{height+26}" width="18" height="18" rx="4" fill="{COLORS[key]}"/>',
                    f'<text x="{x+27}" y="{height+42}" font-size="18">{LABELS[key]} ({counts[key]})</text>',
                ]
                x += 233
        parts += [
            f'<text x="{width}" y="{height+42}" text-anchor="end" font-size="16">Miyaji 1984 · '
            f'crop origin {left}, {top} px</text>',
        ]
    plan = list(layout(panel, marks))
    for m, x, y, u, v, radius in plan:
        color = COLORS[m["palette"]]
        length = math.hypot(u-x, v-y)
        a, b = x+(u-x)*radius/length, y+(v-y)*radius/length
        edge = f'M{a:.2f} {b:.2f} L{u} {v}'
        parts += [
            f'<path stroke="#FFF" stroke-width="3" d="{edge}"/>',
            f'<path stroke="{color}" stroke-width="1.7" d="{edge}"/>',
        ]
    for m, x, y, u, v, radius in plan:
        mark = m["mark"]
        desc = m["read"] or "screen only"
        color = COLORS[m["palette"]]
        if overlay:
            parts.append(f'<a href="#{mark}">')
        parts += [
            f'<g id="spot-{mark}"><title>{mark} · {escape(desc)} · {escape(m["outcome"])}</title>',
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="none" stroke="{color}" stroke-width="2"/>',
            f'<rect x="{u-25}" y="{v-10}" width="50" height="20" rx="4" fill="{color}"/>',
            f'<text x="{u}" y="{v+5}" text-anchor="middle" font-size="14" font-weight="bold" '
            f'fill="#FFF">{mark}</text></g>',
        ]
        if overlay:
            parts.append("</a>")
    return "\n".join(parts+["</svg>\n"])


def crosslinks(mark, *, local):
    if local:
        return f'<a href="{mark[0]}.html#{mark}">{mark}</a>'
    return f'[{mark}]({mark[0]}.md#{mark.lower()})'


def summary(row):
    notes = []
    if row["alternative"]:
        notes.append(f'Other readings {row["alternative"]}.')
    notes.extend(s for s in (row["note"], row["decision"]) if s)
    if row["reprint"]:
        notes.append("See "+row["reprint"]+".")
    if row["outcome"] == "rejected" and not notes:
        notes.append("No verified station and value.")
    return " ".join(notes)


def markdown(panel, marks):
    figure, name, units = PANEL[panel]
    page, left, top, right, bottom = CROPS[panel]
    count = sum(bool(m["read"]) for m in marks)
    lines = [
        f"# {figure} · {name}",
        "",
        f"[Index](README.md) · [Original p. {page+16}]({PAPER['url']}#page={page}) · "
        f"[Full-size diagram]({panel}.svg) · [Numerical register](register.csv)",
        "",
        f"{count} interpreted marks among {len(marks)} candidates. Units {units}. "
        f"Native crop from ({left}, {top}) to ({right}, {bottom}), excluding the right and bottom edges.",
        "",
        f"![Candidate locations on a 200 by 180 pixel grid]({panel}.svg)",
        "",
        "The ID links to the publisher PDF. Each row gives the centre on the full page scan. "
        "A dash denotes an unavailable reading or link. "
        "See the [index](README.md) for definitions, uncertainties and local replay.",
        "",
        "| ID | Cell | x, y (px) | First | Second | Review | Linked marks | Disposition | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in marks:
        mark = m["mark"]
        links = " ".join(crosslinks(k, local=False) for k in m["linked"].split())
        decision = " · ".join(filter(bool, (m["outcome"], m["accepted_id"] or m["compare"])))
        values = [
            f'<a id="{mark.lower()}"></a>[{mark}]({m["pdf"]})', m["cell"],
            f'{m["x_px"]:g}, {m["y_px"]:g}', escape(m["first"]), escape(m["independent"]),
            "**"+escape(m["read"])+"**" if m["read"] else "", links, decision,
            escape(summary(m), quote=False),
        ]
        lines.append("| "+" | ".join((value or "—").replace("|","&#124;") for value in values)+" |")
    return "\n".join(lines)+"\n"



STYLE = """
body{background:#F2F5F8;color:#162D42;margin:18px;font:16px/1.4 system-ui,sans-serif}
a{color:#205994;font-weight:600} nav{display:flex;gap:1em;flex-wrap:wrap}
h1{margin-bottom:0} p{margin:.5em 0 1em}
.wrapper{overflow:auto;border-radius:.3em;border:1px solid #BAC8D5}
#hide:checked~.wrapper .ink{visibility:hidden}
.sheet{background:white no-repeat;position:relative}
.ink{position:absolute;inset:0}.ink a:focus rect,.ink a:hover rect{fill:#BA281D}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(541px,1fr));gap:16px;margin-top:16px}
section{background:white;border:2px solid #D1DBE6;padding:14px;border-radius:6px}
h2{font-size:17px;margin:0 0 .8em} h2 a{float:right}
section:target{border-color:#B64D15;box-shadow:0 0 0 2px #B64D15}
.crop{position:relative;margin:14px auto;image-rendering:pixelated;outline:1px solid #CBD8E3}
.crop:before,.crop:after{position:absolute;content:"";background:#BA281D}
.crop:before{top:-8px;height:7px;width:3px;left:calc(50% - 1.5px)}
.crop:after{left:-8px;width:7px;height:3px;top:calc(50% - 1.5px)}
.cell{font-size:14px;color:#50687C;font-weight:normal}
summary{cursor:pointer;color:#205994;font-weight:650}
"""


def crop_css(page, window, scale):
    w, h = MY84[page][0]
    x, y = int(window["left"])*scale, int(window["top"])*scale
    return (f'width:{WIDTH*scale}px;height:{HEIGHT*scale}px;'
            f'background:url(page-{page}.png) -{x}px -{y}px/{w*scale}px {h*scale}px no-repeat')


def cards(panel, marks, windows):
    page, left, top, right, bottom = CROPS[panel]
    fig, name, unit = PANEL[panel]
    items = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        f'<title>{fig} · {name} · Miyaji 1984</title><style>{STYLE}</style><body>',
        '<nav><a href="index.html">Directory</a>',
        *(f'<a href="{p}.html">{p} · {PANEL[p][0]}</a>' for p in PANEL),
        '</nav>',
        f'<h1>{fig} · {name} ({unit})</h1>',
        f'<p>Miyaji 1984, p. {page+16}. Original ink with optional labels. Click an ID badge to inspect '
        f'its reading. The red ticks point to the centre pixel in each unmarked crop.</p>',
        '<input id="hide" type="checkbox"><label for="hide">Hide labels</label>',
        '<div class="wrapper" id="sheet">',
        f'<div class="sheet" style="width:{right-left}px;height:{bottom-top}px;'
        f'background-image:url(page-{page}.png);background-position:-{left}px -{top}px">',
        '<div class="ink">'+drawing(panel, marks, overlay=True)+'</div></div></div>',
        '<div class="cards">',
    ]
    for m in marks:
        mark = m["mark"]
        pos = f'{m["cell"]} · ({m["x_px"]:g}, {m["y_px"]:g}) px'
        links = " ".join(crosslinks(k, local=True) for k in m["linked"].split())
        details = " · ".join(filter(bool, (m["outcome"], m["accepted_id"] or m["compare"])))
        text = []
        for k, label in (("first","First"), ("independent","Second"), ("read","Review")):
            if m[k]:
                text.append(f"{label} <strong>{escape(m[k])}</strong>")
        readings = " · ".join(text) or "Unverified mark"
        items += [
            f'<section id="{mark}"><h2>{mark} <span class="cell">{pos}</span>'
            f'<a href="#spot-{mark}">Locate</a></h2>',
            *(f'<div class="crop" role="img" aria-label="{mark} at {scale} times native size" '
              f'style="{crop_css(page, windows[mark], scale)}"></div>' for scale in (1,3)),
            '<details><summary>Compare readings</summary>',
            f'<p>{readings}</p><p>{escape(details)}</p><p>{escape(summary(m))}</p></details>',
            f'<p>{links}</p>' if links else "",
            '</section>',
        ]
    return "\n".join(items+["</div></body></html>\n"])


def local_pages(local, rows):
    from PIL import Image
    windows = {r["mark"]:r for r in read_csv(WINDOWS)}
    index = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Reading Miyaji (1984)</title>',
        f'<style>{STYLE}</style><body><h1>Reading Miyaji (1984)</h1>',
        f'<p>{escape(PAPER["title"])}. These pages contain publisher scans. Use locally only.</p>',
        '<p>Candidate colours identify decisions. For an independent reading start with an unmarked page. '
        'Write down all visible depths, bounds, units and symbols before comparing the numbered locations. '
        'The labelled overlays cover some printed characters. Hide the labels or open a reading card '
        'to inspect the original ink. All coordinates refer to full pages in native pixels.</p>',
        '<h2>Full unmarked pages</h2><nav>',
    ]
    for page in sorted({v[0] for v in CROPS.values()}):
        image = local/f"page-{page}.png"
        with Image.open(image) as original:
            pixels = original.convert("L")
        require(pixels.size == MY84[page][0] and sha256(pixels.tobytes()).hexdigest() == MY84[page][1],
                f"Local image conversion would lose information on PDF page {page}")
        index.append(f'<a href="{image.name}">p. {page+16}</a>')
    index += ['</nav><h2>Indexed panels</h2><ol>']
    for p, (fig, name, unit) in PANEL.items():
        members = [r for r in rows if r["mark"].startswith(p)]
        (local/f"{p}.html").write_text(cards(p, members, windows), encoding="utf-8")
        index.append(f'<li><a href="{p}.html">{p} · {fig} · {name} ({unit})</a> · {len(members)} checks</li>')
    labels = [f'<span style="color:{COLORS[k]}">{v}</span>' for k,v in LABELS.items()]
    index += ['</ol><p>'+" · ".join(labels)+'</p></body></html>\n']
    (local/"index.html").write_text("\n".join(index), encoding="utf-8")


def build(rows):
    results = {OUT/"register.csv":csv_bytes(list(rows[0]),rows)}
    for panel in PANEL:
        members = [r for r in rows if r["mark"].startswith(panel)]
        results[OUT/f"{panel}.svg"] = drawing(panel, members).encode()
        results[OUT/f"{panel}.md"] = markdown(panel, members).encode()
    results[OUT/"receipt.json"] = json_bytes(dict(
        paper=PAPER,
        sources={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
            WINDOWS, LEDGER, *(BASE/"miyaji-1984"/key for key in
                               ("map-marks.csv","grain-marks.csv","links.csv","density-marks.csv")))},
        screened=len(rows),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        panels={p:{"page":CROPS[p][0], "native_size": MY84[CROPS[p][0]][0],
                   "raw_L_sha256":MY84[CROPS[p][0]][1], "bounds":CROPS[p][1:]} for p in PANEL},
        outputs={p.name:sha256(contents).hexdigest() for p, contents in results.items()}))
    return results


def local_root(path):
    resolved = path.resolve()
    root = ROOT.resolve()
    require(not resolved.is_relative_to(root) or
            ((root/"results").resolve() == root/"results" and resolved.is_relative_to(root/"results")),
            "Use an inspection directory under ignored results/ or outside the repository")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="Original J-STAGE PDF to verify with Poppler pdfimages")
    parser.add_argument("--local", type=Path, help="Private inspection directory for unmarked pages and HTML")
    parser.add_argument("--verify", action="store_true", help="Compare committed outputs without replacing them")
    args = parser.parse_args()
    if args.local and not args.paper:
        parser.error("To make local inspection sheets supply the original --paper PDF.")
    rows = list(markers())
    results = build(rows)
    if args.verify:
        for target, expected in results.items():
            require(target.read_bytes() == expected, "Rebuild "+target.name)
    if args.paper:
        local = local_root(args.local) if args.local else None
        if local:
            local.mkdir(exist_ok=True, parents=True)
            require(not any(p.is_symlink() for p in local.iterdir()), "Inspection paths must not be links")
        require(capture(args.paper, local) == WINDOWS.read_bytes(), "Original candidate windows changed")
        if local:
            local_pages(local, rows)
    if not args.verify:
        OUT.mkdir(exist_ok=True, parents=True)
        for target, expected in results.items():
            target.write_bytes(expected)
    print(f"{len(rows)} native windows, {len(PANEL)} plates, {len(results)} public files")
    if args.paper:
        print("Original PDF, image bytes, printed components and unmarked crops verified.")


if __name__ == "__main__":
    main()
