"""Draw the registered water-component comparison and the Dorotea pixel check."""
import argparse

import numpy as np

from benchmarks import andes_reclus_basins as b
from benchmarks import andes_reclus_dumestre as d


TITLES = {"LA": "Lago Arauco", "LD": "Lago Dorotea", "SE": "Sitio Eberhard"}
WIDTH = {"LA": 2000, "LD": 3800, "SE": 600}
BARS = {"LA": 500, "LD": 1000, "SE": 100}
OUT = b.OUT/"lakes.svg"
WATER = "#267983"
LIGHT = "#91bbc8"
GROUND = "#f1eee5"


def draw_water(fig, spec, data, region, box, centre, station, mapped, gap):
    """Native classes and a local display scale. Scientific distances use WGS84."""
    x0, y0, width, height = box
    anchor = b.index(spec, centre, mapped)
    labels, _ = b.ndimage.label(data == 80, b.sg.ben.structure(4))
    comp = labels == labels[anchor]
    if not labels[anchor]:
        raise ValueError("Missing linked water")
    dx = b.s.GEOD.inv(centre[0]-.001, centre[1], centre[0]+.001, centre[1])[2]/.002
    dy = b.s.GEOD.inv(centre[0], centre[1]-.001, centre[0], centre[1]+.001)[2]/.002
    scale = width/WIDTH[region]
    left, upper = x0-width/2, y0-height/2
    identifier = region+spec.key
    fig.add(f'<defs><clipPath id="{identifier}"><rect x="{left}" y="{upper}" '
            f'width="{width}" height="{height}"/></clipPath></defs>')
    fig.add(f'<rect x="{left}" y="{upper}" width="{width}" height="{height}" fill="{GROUND}"/>')
    fig.add(f'<g clip-path="url(#{identifier})" shape-rendering="crispEdges">')
    ix, jy = spec.indices(centre)
    xs = x0+scale*dx*(ix/spec.dx-centre[0])
    ys = y0+scale*dy*(jy/spec.dy+centre[1])
    wx, wy = scale*dx/spec.dx, scale*dy/spec.dy
    for mode, colour in ((~comp & (data == 80), LIGHT), (comp, WATER)):
        runs = []
        for j in np.where((ys+wy >= upper) & (ys <= upper+height))[0]:
            v = np.r_[False, mode[j], False]
            k = np.flatnonzero(np.diff(v)).reshape(-1, 2)
            for a, z in k:
                if xs[a] <= left+width and xs[z-1]+wx >= left:
                    length = wx*(z-a)
                    runs.append(f"M{xs[a]:.2f} {ys[j]:.2f}h{length:.2f}v{wy:.2f}h{-length:.2f}Z")
        if runs:
            fig.add(f'<path d="{"".join(runs)}" fill="{colour}"/>')
    fig.add("</g>")
    if region == "LD":
        a = (int(gap["near_col"])+int(gap["far_col"]))/2
        m = (int(gap["near_row"])+int(gap["far_row"]))/2
        x, y = xs[0]+wx*(a+.5), ys[0]+wy*(m+.5)
        for stroke, weight in (("#fff", 4), (d.INK, 1.6)):
            fig.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="13" stroke="{stroke}" '
                    f'stroke-width="{weight}" fill="none"/>')
    for key, xy in (("PD", station), ("PD-P", mapped)):
        x = x0+scale*dx*(xy[0]-centre[0])
        y = y0+scale*dy*(centre[1]-xy[1])
        label, _, colour = d.LABELS[key]
        fig.marker(x, y, label, colour, 10)
    length = scale*BARS[region]
    y = upper+height-14
    fig.add(f'<rect x="{left+4}" y="{y-26}" width="{length+20:.2f}" height="34" '
            'rx="3" fill="white" fill-opacity=".94"/>')
    fig.segment(left+14, y, left+14+length, y, width=3)
    fig.label(left+14+.5*length, y-8, f"{BARS[region]} m", 11, 700, align="middle")
    return int(comp.sum())


def render():
    sites, _, groups = b.site_groups()
    rows = {(r["key"], r["layer"]): r for r in b.s.dc.read_csv(b.OUT/"lakes.csv") if r["neighbours"] == "4"}
    gap, = (r for r in b.s.dc.read_csv(b.OUT/"gaps.csv")
            if r["layer"] == "WC21" and r["key"] == "LD" and r["neighbours"] == "4")
    fig = d.Sheet(1160, 974, "Three S11 localities and PATICE alternatives",
                  "The S11 points lie near mapped water. Nearby components are connected to PATICE "
                  "except at Dorotea in 2021, where two intervening pixels are classified as bare or sparse.")
    fig.label(27, 36, "Do the paired positions fall beside the same mapped water?", 25, 700)
    for x, key, caption in ((38, "PD", "Stern et al. 2011"), (221, "PD-P", "PATICE locality")):
        tag, _, colour = d.LABELS[key]
        fig.marker(x, 64, tag, colour)
        fig.label(x+17, 69, caption)
    for x, colour, title in ((388, WATER, "Water linked to P"), (566, LIGHT, "Other water")):
        fig.add(f'<rect x="{x}" y="56" width="15" height="15" fill="{colour}"/>')
        fig.label(x+22, 69, title)
    fig.label(755, 69, "Four neighbours   ·   North up   ·   Scales differ", 14)
    with np.load(b.WINDOWS, allow_pickle=False) as saved:
        names = list(saved["keys"])
        cover = {q.key: saved[q.key] for q in b.SPEC[2:]}
    for col, region in enumerate(b.LAKES):
        x = 224+361*col
        fig.label(x, 107, TITLES[region], 17, 700, align="middle")
        for row, layer in enumerate(b.SPEC[2:]):
            y = 266+349*row
            a = cover[layer.key][names.index(region)]
            if col == 0:
                label = "WorldCover 20"+layer.key[-2:]
                fig.add(f'<text transform="translate(32 {y}) rotate(-90)" text-anchor="middle" '
                        f'font-size="15" font-weight="600">{label}</text>')
            used = draw_water(fig, layer, a, region, (x, y, 342, 294), groups[region].xy,
                              sites[region].xy, sites[region+"-P"].xy, gap)
            r = rows[region, layer.key]
            if int(r["water_pixels"]) != used or int(r["touches_edge"]):
                raise ValueError("Mapped extent differs from the tested water body")
            any_m, linked = (float(r[k]) for k in ("nearest_water_m", "nearest_linked_m"))
            fig.label(x, y+169, f"S to water   {any_m:.0f} m    ·    S to linked water   {linked:,.0f} m",
                      13, 600, align="middle")
    fig.label(28, 820, "Dorotea changes from one connected area to two. At the ring, two intervening pixels change class from water to bare or sparse.", 15)
    fig.label(28, 844, "The change could reflect mapping or surface conditions. It cannot identify the ancient shoreline or the precise drilling location.", 15)
    fig.label(28, 871, "Distances use WGS84 between S and the nearest qualifying pixel centre. PATICE is a regional compilation. Symbols hide some cells.", 13)
    fig.label(28, 901, "Source locations from Stern et al. (2011) and Davies et al. (PATICE v2). Class 80 water on both grids. See the data notice for licences.", 12)
    fig.label(28, 924, "© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium", 12)
    fig.label(28, 947, "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium", 12)
    return fig.finish()


def run(write=False):
    body = render()
    if write:
        OUT.write_bytes(body)
    elif OUT.read_bytes() != body:
        raise ValueError("Recheck water components")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    run(cli.parse_args().write)
