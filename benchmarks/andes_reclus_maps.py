"""Draw a compact geographic comparison from the four local source windows.

North is up. This figure uses a local equidistant scale along each axis,
not a display-space measurement for the reported results. All numerical
comparisons use the native products and WGS84 geodesics or projected metres.
"""
import argparse
from collections import defaultdict
from xml.sax.saxutils import escape

import numpy as np

from benchmarks import andes_reclus_benitez as site


OUT = site.OUT/"surfaces.svg"
HALF = (465., 535.)
SCALE = .278
HEIGHTS = (208, 209, 211, 216)
PALETTE = ("#e9f5ef", "#b7e0cf", "#79bdb9", "#417f93", "#193e5d")
COVER = {10: "#355d56", 20: "#a7c79e", 30: "#e5deb7", 40: "#ce9892",
         50: "#785760", 60: "#bd9172", 70: "#ffffff", 80: "#529cb1",
         90: "#86c8b5", 95: "#798b66", 100: "#b09da1"}
POINTS = {"S11": ("S", "#b44b21", "Stern et al. 2011"),
          "PATICE": ("P", "#705096", "PATICE Site 9"),
          "M21": ("M", "#18202b", "McCulloch et al. 2021")}


def colour_rows(key, spec, data, centre, metric):
    """Run-length encoded native nearest cells in plane coordinates."""
    lon, lat = spec.centres()
    dx, dy = metric
    x = (lon[0]-centre[0])*dx
    y = (centre[1]-lat[:, 0])*dy
    wx, wy = dx/spec.dx/2, dy/spec.dy/2
    cols = np.where(abs(x) < HALF[0]+wx)[0]
    rows = np.where(abs(y) < HALF[1]+wy)[0]
    seen = defaultdict(list)
    for r in rows:
        subset = data[r, cols]
        values = np.digitize(subset, HEIGHTS) if key.startswith("GLO") else subset
        starts = np.r_[0, np.flatnonzero(np.diff(values))+1, len(values)]
        for start, stop in zip(starts, starts[1:]):
            code = values[start]
            colour = COVER[code] if spec.area else PALETTE[code]
            left = SCALE*(x[cols[start]]-wx)
            top = SCALE*(y[r]-wy)
            w, h = 2*SCALE*wx*(stop-start), 2*SCALE*wy
            seen[colour].append(f"M{left:.2f} {top:.2f}h{w:.2f}v{h:.2f}h{-w:.2f}Z")
    return seen


def render():
    p, _ = site.points()
    c, _, specs = site.grids(p)
    dx = site.GEOD.inv(c[0]-.001, c[1], c[0]+.001, c[1])[2]/.002
    dy = site.GEOD.inv(c[0], c[1]-.001, c[0], c[1]+.001)[2]/.002
    metric = (dx, dy)
    gaps = {r["year"]: r for r in site.dc.read_csv(site.OUT/"opening-gaps.csv")
            if r["neighbours"]=="4" and r["near"]=="S11" and r["classes"]=="grass_wet"}
    with np.load(site.SRC/"windows.npz", allow_pickle=False) as release:
        layers = {key: release[key] for key in site.ASSETS}
    w, h = (a*SCALE for a in HALF)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="605" viewBox="0 0 1160 605" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Cerro Benítez at three reported locations</title>',
        '<desc id="desc">The surface is nearly level across the sites. Two land-cover maps '
        'put the northern locations in openings separated by a narrow tree strip from the '
        'southern location. The limiting gap shifts position between years.</desc>',
        '<rect width="1160" height="605" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#1b3242">',
        f'<defs><clipPath id="crop"><rect x="{-w}" y="{-h}" width="{2*w}" height="{2*h}"/></clipPath></defs>',
    ]

    def label(x, y, text, size=14, weight=400, align="start", fill="#1b3242"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{fill}">{escape(text)}</text>')

    def marker(x, y, key):
        tag, colour, _ = POINTS[key]
        parts.append(f'<circle cx="{x}" cy="{y}" r="9.1" fill="{colour}" stroke="#fff" stroke-width="1.6"/>')
        label(x, y+4, tag, 11, 700, "middle", "#fff")

    def chip(x, y, colour, text):
        parts.append(f'<rect x="{x}" y="{y-12}" width="15" height="15" fill="{colour}"/>')
        label(x+20, y, text, 13)

    label(27, 32, "Cerro Benítez   /   Three locations on a nearly level modern surface", 25, 700)
    for i, key in enumerate(site.SITES):
        x = (35, 242, 429)[i]
        marker(x, 61, key)
        label(x+17, 66, POINTS[key][2], 14)
    label(705, 66, "North up    ·    930 × 1,070 m around the three-site centre", 14)
    titles = ("GLO-90", "GLO-30", "WorldCover 2020", "WorldCover 2021")
    for i, name in enumerate(site.ASSETS):
        cx, cy = 156+283*i, 264
        spec = specs[name]
        label(cx, 100, titles[i], 17, 700, "middle")
        parts.append(f'<g transform="translate({cx},{cy})"><g clip-path="url(#crop)" '
                     'shape-rendering="crispEdges">')
        for colour, runs in colour_rows(name, spec, layers[name], c, metric).items():
            parts.append(f'<path d="{"".join(runs)}" fill="{colour}"/>')
        parts.append("</g>")
        if name in gaps:
            row = gaps[name]
            xx, yy = spec.centres()
            points = [(int(row[f"{k}_row"]), int(row[f"{k}_col"])) for k in ("first", "second")]
            x = SCALE*dx*(np.mean([xx[q] for q in points])-c[0])
            y = SCALE*dy*(c[1]-np.mean([yy[q] for q in points]))
            for ink, width in (("white", 4.2), ("#343547", 1.8)):
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="14" fill="none" '
                             f'stroke="{ink}" stroke-width="{width}"/>')
        for k in site.SITES:
            x = round((p[k][0]-c[0])*dx*SCALE, 2)
            y = round((c[1]-p[k][1])*dy*SCALE, 2)
            marker(x, y, k)
        parts.append('<rect x="-123" y="115" width="77" height="27" rx="3" fill="#fff" fill-opacity=".93"/>')
        label(-85, 128, "200 m", 12, 700, "middle")
        parts.append(f'<path d="M-112 135h{200*SCALE}" stroke="#1b3242" stroke-width="3"/></g>')

    label(26, 440, "Surface elevation (m)", 14, 700)
    for i, value in enumerate(("<208", "208–209", "209–211", "211–216", "≥216")):
        chip(26+100*i, 465, PALETTE[i], value)
    label(592, 440, "Land cover", 14, 700)
    for x, code, title in ((592, 10, "Tree cover"), (705, 30, "Grassland"), (813, 60, "Bare or sparse"),
                           (965, 100, "Moss and lichen")):
        chip(x, 465, COVER[code], title)
    label(26, 495, "Rings show the closest grassland or wetland pixels between the two openings, using four neighbours and 30 m site disks.", 14)
    label(26, 518, "The pixel centres are 11.56 m apart in 2020 and 41.50 m apart in 2021. Site markers can obscure small patches.", 14)
    label(26, 549, "© ESA WorldCover project 2020 and 2021. Contains modified Copernicus Sentinel data (2020, 2021) processed by ESA WorldCover consortium.", 12)
    label(26, 568, "Produced using Copernicus WorldDEM™-30 and -90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018", 12)
    label(26, 587, "provided under COPERNICUS by the European Union and ESA. All rights reserved. See the accompanying data notice.", 12)
    parts.append("</g></svg>")
    return ("\n".join(parts)+"\n").encode()


def run(write=False):
    body = render()
    if write:
        OUT.write_bytes(body)
    elif OUT.read_bytes() != body:
        raise ValueError("Recheck mapped positions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
