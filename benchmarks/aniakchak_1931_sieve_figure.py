"""Plot recovered masses and the reported cumulative values, closed bins only."""

from __future__ import annotations

from html import escape

from .aniakchak_1931_sieve_mass import Sample, cumulative
from .aniakchak_1931_sieve_sources import BASE, check, require


INK, SUB, DIRECT, REPORTED = "#142d3c", "#48606e", "#1b5c7b", "#ac431a"
SELECTION = {
    200: "Discovery case",
    177: "Largest change at 1 mm",
    188: "Largest resolved median shift",
    186: "Raw median in the pan",
}


def figure():
    by_page = {int(r["page"]): Sample.from_row(r) for r in check()}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 810" '
           'role="img" aria-labelledby="title desc" font-family="DejaVu Sans,sans-serif">',
           '<title id="title">Cumulative size distributions in four Aniakchak samples</title>',
           '<desc id="desc">The normalized printed curve is above the directly summed '
           'mass fraction. At the last sieve, the recovered mass in sample 16T still '
           'has a cumulative value below 50 percent. Its median is unresolved.</desc>',
           '<rect width="1120" height="810" fill="white"/>']
    put = svg.append

    def text(x, y, label, size=15, ink=INK, weight=400, align="start"):
        put(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{align}" fill="{ink}">{escape(label)}</text>')

    def symbol(x, y, reported):
        if reported:
            put(f'<rect x="{x-3.1:.2f}" y="{y-3.1:.2f}" width="6.2" height="6.2" '
                f'fill="{REPORTED}" stroke="white" stroke-width=".6"/>')
        else:
            put(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="{DIRECT}" '
                'stroke="white" stroke-width=".6"/>')

    text(38, 38, "How redistributing the pan mass moves the median", 25, weight=700)
    text(39, 67, "Cumulative mass through each sieve (%)", 16, SUB)
    symbol(602, 61, False)
    text(616, 67, "Direct mass", 16, DIRECT, 700)
    symbol(789, 61, True)
    text(803, 67, "Printed after normalization", 16, REPORTED, 700)
    for n, (p, caption) in enumerate(SELECTION.items()):
        s = by_page[p]
        left = 80+536*(n % 2)
        top = 129+310*(n//2)
        w, h = 452, 190
        text(left-2, top-20, f"{s.label}   p. {p}", 17, weight=700)
        text(left+w, top-20, caption, 15, SUB, align="end")
        for i in range(10):
            value = i-5
            x = left+w*i/9
            color = "#97a9b2" if value == 0 else "#edf2f4"
            put(f'<path d="M{x:.2f},{top}v{h}" stroke="{color}" fill="none"/>')
            text(round(x), top+h+22, str(value).replace("-", "−"), 14, SUB, align="middle")
        for percent in (0, 25, 50, 75, 100):
            y = top+h*(1-percent/100)
            extra = ' stroke-dasharray="5 4"' if percent == 50 else ""
            color = "#8298a3" if percent == 50 else "#d4e2e7"
            put(f'<path d="M{left},{y:.2f}h{w}" stroke="{color}"{extra} fill="none"/>')
            text(left-10, round(y+5), str(percent), 14, SUB, align="end")
        for method, color in (("raw_S", DIRECT), ("printed", REPORTED)):
            curve = cumulative(s, method)
            coords = [(left+w*i/18, top+h*(1-float(c))) for i, c in enumerate(curve[:-1])]
            coords_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
            put(f'<polyline points="{coords_str}" fill="none" stroke="{color}" stroke-width="2.4"/>')
            for x, y in coords:
                symbol(x, y, method == "printed")
        text(left, top+h+48, "Pan", 15, SUB, 700)
        text(left+42, top+h+48, f"{100*float(s.P/s.S):.2f}%", 15, DIRECT, 700)
        text(left+119, top+h+48, f"{100*float(s.pan):.2f}%", 15, REPORTED, 700)
        text(left+w, top+h+48, "Sieve boundary (φ)", 14, SUB, align="end")
    put('<path d="M38 710H1082" stroke="#b4c8d0"/>')
    text(38, 741, "The dashed line marks 50%. At 0φ (1 mm), subtract the curve from 100% to obtain the fraction passing.", 16)
    text(38, 767, "At 4φ (63 µm sieve), the remainder is the pan. The sieve resolves no sizes within this open class.", 16)
    text(38, 792, "Nicholson (2003), Appendix B. These examples include selected extremes.", 14, SUB)
    return "\n".join(svg+["</svg>", ""])


def verify(write=False):
    path = BASE/"curves.svg"
    svg = figure().encode()
    if write:
        path.write_bytes(svg)
    require(svg == path.read_bytes(), "Review cumulative size plot")
