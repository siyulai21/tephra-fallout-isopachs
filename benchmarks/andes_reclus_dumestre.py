"""Render the two-reference Pantano Dumestre geography from registered results."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from xml.sax.saxutils import escape

import numpy as np
from pyproj import Transformer
import shapely

from benchmarks import andes_reclus_basins as b


s = b.s
OUT = b.OUT / "dumestre.svg"
UTM = Transformer.from_crs(4326, 32718, always_xy=True)
INK = "#1e3546"
FOG = "#496171"
WATER = "#bddfea"
LAND = "#ece9df"
COLORS = ("#e9f3e0", "#cee7c8", "#acd4b5", "#83bca6", "#55928b", "#326e75")
CUTS = (77, 78, 79, 82, 90)
LABELS = {
    "PD": ("S", "S11 printed", "#ae4320"),
    "PD-P": ("P", "PATICE locality", "#633f8c"),
    "PD-676387": ("A", "Digit swap", "#184268"),
    "PD-677387": ("B", "Digit change", "#184268"),
    "PD-663387": ("C", "Digit change", "#184268"),
    "PD-663787": ("D", "Digit swap", "#184268"),
    "PN": ("G", "GeoNames", INK),
    "PN-INE": ("I", "INE", INK),
}


@dataclass(frozen=True)
class Frame:
    left: int
    upper: int
    width: int
    height: int
    west: int
    north: int
    span: int

    @property
    def scale(self):
        return self.width/self.span

    def map(self, e, n):
        return (self.left + (e-self.west)*self.scale,
                self.upper + (self.north-n)*self.scale)

    def point(self, p):
        return self.map(*UTM.transform(*p))

    def outline(self, name):
        return (f'<defs><clipPath id="{name}"><rect x="{self.left}" y="{self.upper}" '
                f'width="{self.width}" height="{self.height}"/></clipPath></defs>')

    def rectangle(self, other):
        x, y = other.map(self.west, self.north)
        scale = other.scale/self.scale
        return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{self.width*scale:.2f}" '
                f'height="{self.height*scale:.2f}" fill="none" stroke="{INK}" stroke-width="1.8"/>')


class Sheet:
    def __init__(self, width, height, title, description):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            f'<rect width="{width}" height="{height}" fill="white"/>',
            f'<g font-family="DejaVu Sans, sans-serif" fill="{INK}">',
        ]

    def add(self, text):
        self.lines.append(text)

    def label(self, x, y, value, size=14, weight=400, ink=INK, align="start"):
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{ink}" text-anchor="{align}">{escape(str(value))}</text>')

    def marker(self, x, y, name, colour, radius=10):
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" '
                 f'fill="{colour}" stroke="white" stroke-width="1.5"/>')
        self.label(x, y+4, name, 12, 700, "#fff", "middle")

    def segment(self, x1, y1, x2, y2, colour=INK, width=1.4, extra=""):
        self.add(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{colour}" '
                 f'stroke-width="{width}" {extra}/>')

    def scale_bar(self, area, length, text):
        x = area.left+19
        y = area.upper+area.height-18
        width = length*area.scale
        self.add(f'<rect x="{x-9}" y="{y-27}" width="{width+18}" height="36" rx="3" '
                 f'fill="white" fill-opacity=".93"/>')
        self.label(x+width/2, y-8, text, 12, 700, align="middle")
        self.segment(x, y, x+width, y, INK, 3.2)

    def finish(self):
        return ("\n".join(self.lines)+"\n</g></svg>\n").encode()


def ring(frame, coords):
    x, y = frame.map(*UTM.transform(*np.array(coords).T))
    return "M"+"L".join(f"{i:.2f} {j:.2f}" for i, j in zip(x, y, strict=True))+"Z"


def shore(fig, frame):
    bounds = (-72.84, -51.94, -72.27, -51.61)
    fig.add(f'<rect x="{frame.left}" y="{frame.upper}" width="{frame.width}" '
            f'height="{frame.height}" fill="{WATER}"/>')
    for layer in (1, 5, 2, 3, 4):
        ref = s.terrain.geometry(f"f/10/3/{layer}")
        if ref is None:
            continue
        geo = shapely.clip_by_rect(shapely.get_parts(ref), *bounds)
        for p in shapely.get_parts(geo):
            if not isinstance(p, shapely.Polygon) or p.is_empty:
                continue
            body = ring(frame, p.exterior.coords) + "".join(ring(frame, hole.coords) for hole in p.interiors)
            colour = WATER if layer in (2, 4) else LAND
            fig.add(f'<path d="{body}" fill="{colour}" fill-rule="evenodd" stroke="#55899c" stroke-width=".6"/>')


def terrain(fig, frame, xy):
    """Draw adjacent equal-class posts as strips in UTM coordinates."""
    with np.load(b.WINDOWS, allow_pickle=False) as sources:
        if sources["keys"][0] != "PD-P":
            raise ValueError("Check map anchor")
        z = sources["GLO30"][0]
    spec = b.SPEC[1]
    ix, jy = spec.indices(xy)
    lon = (np.append(ix, ix[-1]+1)-.5)/spec.dx
    lat = -(np.append(jy, jy[-1]+1)-.5)/spec.dy
    e, n = UTM.transform(*np.meshgrid(lon, lat))
    groups = defaultdict(list)
    for i in range(len(z)):
        codes = np.digitize(z[i], CUTS)
        limits = np.r_[0, np.flatnonzero(np.diff(codes))+1, len(codes)]
        for a, y in zip(limits[:-1], limits[1:], strict=True):
            corners = [(i, a), (i, y), (i+1, y), (i+1, a)]
            xs, ys = frame.map(np.array([e[p] for p in corners]), np.array([n[p] for p in corners]))
            if (xs.max() < frame.left or xs.min() > frame.left+frame.width or
                    ys.max() < frame.upper or ys.min() > frame.upper+frame.height):
                continue
            groups[codes[a]].append("M"+"L".join(f"{u:.2f} {v:.2f}" for u, v in zip(xs, ys, strict=True))+"Z")
    for k, ranges in groups.items():
        fig.add(f'<path fill="{COLORS[k]}" shape-rendering="crispEdges" d="{"".join(ranges)}"/>')


def render():
    sites, dry, _ = b.site_groups()
    sites.update(dry)
    fig = Sheet(1160, 904, "Pantano Dumestre location checks",
                "The printed position lies offshore. Two western and two eastern single-edit "
                "eastings pass a relaxed screen. The two eastern variants flank the PATICE locality.")
    regional = Frame(28, 110, 568, 384, 660500, 4268700, 19800)
    detail = Frame(619, 110, 513, 384, 675650, 4258450, 2420)
    fig.label(28, 35, "Pantano Dumestre   /   One core name, uncertain position", 26, 700)
    fig.label(28, 61, "S11 and PATICE report the same core code. The PATICE coordinate also represents another core.", 15)
    fig.label(28, 94, "Puerto Natales and the two shores", 17, 700)
    fig.label(619, 94, "Eastern positions and GLO-30 elevation", 17, 700)
    fig.add(regional.outline("coast"))
    fig.add('<g clip-path="url(#coast)">')
    shore(fig, regional)
    for name in ("PD", "PD-P", "PD-663387", "PD-663787"):
        fig.segment(*regional.point(sites["PN"].xy), *regional.point(sites[name].xy),
                    "#71746b", 1.1, 'stroke-dasharray="5 4"')
    fig.add("</g>")
    points = {k: regional.point(sites[k].xy) for k in LABELS}
    for key in ("PN", "PN-INE", "PD"):
        x, y = points[key]
        tag, _, colour = LABELS[key]
        fig.marker(x, y, tag, colour, 9.0)
    x, y = points["PN-INE"]
    fig.label(x+18, y+12, "Puerto Natales", 14, 700)
    for key, offset in (("PD-663387", -12), ("PD-663787", 12)):
        x, y = points[key]
        tag, _, colour = LABELS[key]
        fig.segment(x, y, x+offset, y-21)
        fig.marker(x+offset, y-26, tag, colour)
        fig.marker(x, y, "", colour, 4)
    fig.add(detail.rectangle(regional))
    x, y = points["PD-P"]
    fig.label(x+9, y-37, "Detail", 13, 700)
    fig.marker(x, y, "", LABELS["PD-P"][2], 4.5)
    fig.scale_bar(regional, 3000, "3 km")
    fig.add(detail.outline("local"))
    fig.add('<g clip-path="url(#local)">')
    terrain(fig, detail, sites["PD-P"].xy)
    fig.add("</g>")
    for key in ("PD-P", "PD-676387", "PD-677387"):
        tag, _, colour = LABELS[key]
        x, y = detail.point(sites[key].xy)
        fig.marker(x, y, tag, colour, 11)
    fig.scale_bar(detail, 400, "400 m")
    fig.label(28, 519, "Dashed lines start at G. Both panels use UTM 18S, grid north up.", 13)
    for i, value in enumerate(("<77", "77–78", "78–79", "79–82", "82–90", "≥90 m")):
        x = 619+85*i
        fig.add(f'<rect x="{x}" y="507" width="14" height="14" fill="{COLORS[i]}"/>')
        fig.label(x+18, 519, value, 12)

    table = {(r["key"], r["ref"]): r for r in s.dc.read_csv(s.OUT/"dumestre.csv")}
    paths = {(r["key"], r["ref"]): r for r in s.dc.read_csv(b.OUT/"crossings.csv")
             if r["max_step_m"] == "10"}
    headers = [(29, "Position"), (231, "Easting (m)"), (370, "From G (GeoNames)"),
               (607, "From I (INE)"), (817, "Fjord, km   G / I"), (996, "Tests   G / I")]
    for x, caption in headers:
        fig.label(x, 556, caption, 14, 700)
    for row, key in enumerate(tuple(LABELS)[:6]):
        y = 582+27*row
        if row % 2 == 0:
            fig.add(f'<rect x="27" y="{y-18}" width="1106" height="27" fill="#f1f5f5"/>')
        tag, desc, colour = LABELS[key]
        fig.marker(41, y-5, tag, colour)
        fig.label(60, y, desc, 14, 600)
        fig.label(231, y, f"{UTM.transform(*sites[key].xy)[0]:,.0f}")
        crosses, tests = [], []
        for ref, x in zip(s.CENTRES, (370, 607), strict=True):
            loc = table[key, ref]
            fig.label(x, y, f"{float(loc['km']):.2f} km   {float(loc['azimuth_deg']):.2f}°")
            crosses.append(f"{float(paths[key, ref]['ocean_km']):.2f}")
            tests.append("yes" if loc["nominal"] == "1" else
                         ("wide" if loc["double_angle_and_height"] == "1" else "no"))
        fig.label(817, y, " / ".join(crosses))
        fig.label(996, y, " / ".join(tests), 14, 700)
    fig.segment(28, 731, 1132, 731, "#b8c9cf", .9)
    fig.label(28, 754, "The nominal test requires land in both WorldCover editions, 67–87 m on GLO-30 and 7–13 km at 150°–210° from the town.", 14)
    fig.label(28, 776, "Wide doubles the height and angle tolerances. All four displayed edits pass at least the wider test. The other 39 in range fail both.", 14)
    fig.label(28, 798, "Fjord lengths measure mapped ocean along the geodesic to each reference. Eastings are rounded. P is a locality proxy.", 14)
    fig.label(28, 830, "Stern et al. (2011) and Davies et al. (PATICE v2). GeoNames 3874958. INE 2024 and SENAPRED, Magallanes y de la Antártica Chilena.", 12)
    fig.label(28, 850, "Derived from Wessel and Smith, GSHHG 2.3.7. © ESA WorldCover project 2020 and 2021. See associated source credits and licences.", 12)
    fig.label(28, 870, "Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018", 12)
    fig.label(28, 890, "provided under COPERNICUS by the European Union and ESA. All rights reserved.", 12)
    return fig.finish()


def run(write=False):
    image = render()
    if write:
        OUT.write_bytes(image)
    elif OUT.read_bytes() != image:
        raise ValueError("Inspect changed Dumestre map")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    run(cli.parse_args().write)
