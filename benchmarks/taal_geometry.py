"""Independent scale checks on two published graphics. No station extraction.

Source and replay in comparisons/taal-2020/EVIDENCE.md. Approximate pixel
centres on Fig. 4a from Balangue-Tarriela et al. (2022), CC BY 4.0.
"""
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Geod

# Pixel (0, 0) at the upper left centre of PDF image object 126.
# Connect corners across overprinting. These are area probes, not site data.
TRACES = {
    .05: [(117,850), (138,696), (214,508), (304,363), (384,302), (461,270),
          (526,269), (581,289), (609,339), (619,379), (626,458), (624,498),
          (523,722), (412,851), (291,972), (226,971), (184,946), (147,910)],
    .10: [(144,882), (145,770), (162,708), (207,616), (259,540), (292,485),
          (325,465), (399,447), (419,447), (485,474), (506,532), (510,575),
          (495,674), (465,747), (337,896), (287,948), (242,958), (204,946), (172,921)],
    .30: [(163,881), (163,828), (187,724), (218,669), (264,600), (332,572),
          (372,575), (396,596), (419,625), (424,657), (414,708), (370,816),
          (347,867), (305,915), (288,930), (237,940), (204,928)],
}
EAST = [64.5, 156, 247.5, 339, 430, 521.5, 613, 704.5, 796]
NORTH = [92.5, 186.5, 281, 375.5, 469.5, 563.5, 658, 752.5, 846.5, 941, 1035.5, 1129.5, 1224]
# Fig. 6, object 151, columns in the top left plot, zero-based pixels.
TICKS = [126, 242, 359, 476.5, 594.5, 710.5, 827.5, 945]
CROSSES = [152.4, 190., 246.6, 287.6, 319.2, 405.8, 488.2]

# Fig. 5, object 137. Axis ticks and measured blue-line row centres at
# 11 equally spaced distances per window. One downwind sample is obscured.
PANELS = [
    ("downwind", [60.5, 304.5, 547.5, 792.5, 1036.5, 1279.5, 1523],
     [29, 84.5, 142, 199, 254.5, 311.5, 368.5, 424.5], 50, 3, [
         (2, 10, 1.40, [92.8, 98.6, 106.5, 110.1, 115.7, 121.2, 127., 133., 137.9, np.nan, 147.6]),
         (25, 240, 9.49, [182.8, 204.6, 226.7, 248.5, 270.2, 292.5, 314.4, 335.9, 357.5, 379.5, 401.3]),
     ]),
    ("crosswind", [66, 309.5, 553, 798, 1041.5, 1285, 1528],
     [527.5, 579.5, 633.5, 687.5, 740.5, 794, 847.5, 900], 10, 2, [
         (.5, 5, 1.28, [548.4, 551.2, 554.5, 557.5, 561., 564., 567.3, 570.9, 573.5, 576.9, 580.6]),
         (10, 48, 1.50, [611.3, 634., 656.8, 680.5, 703.6, 725.7, 748.6, 771.8, 794.6, 817.2, 840.1]),
     ]),
]


def calibrate(pixels, values):
    line = np.polyfit(pixels, values, 1)
    if np.max(np.abs((np.polyval(line, pixels)-values)/line[0])) > 1.:
        raise ValueError("Scale residual exceeds a pixel")
    return np.poly1d(line)


def directions(rgb=None):
    """Horizontal spans for a factor of two on a log10 plot, in labelled km."""
    rows = []
    for axis, xt, yt, step, top, windows in PANELS:
        scale = calibrate(xt, step*np.arange(len(xt)))
        depth = calibrate(yt, top-np.arange(len(yt)))
        for start, end, reported, trace in windows:
            u = np.rint((np.linspace(start, end, 11)-scale[0])/scale[1]).astype(int)
            v = np.array(trace)
            if rgb is not None:
                indices = np.arange(round(yt[0]), round(yt[-1]))
                for column, expected in zip(u, v, strict=True):
                    pixels = rgb[indices, column].astype(float)
                    weight = pixels[:, 2]-pixels[:, 0]
                    weight[weight < 25.] = 0.
                    centre = np.average(indices, weights=weight) if weight.any() else np.nan
                    np.testing.assert_allclose(centre, expected, atol=.25, rtol=0., equal_nan=True)
            for trim in [0, 1]:
                keep = np.isfinite(v) & (np.abs(np.arange(len(v))-5) <= 5-trim)
                x, z = scale(u[keep]), depth(v[keep])
                slope, b = np.polyfit(x, z, 1)
                half = -np.log10(2.)/slope
                rows.append(dict(axis=axis, window_start=start, window_end=end, trim=trim,
                                 samples=len(x), max_residual_px=max(abs((slope*x+b-z)/depth[1])),
                                 half_km=half, divided_km=half/np.sqrt(np.pi), text_km=reported))
    return pd.DataFrame(rows)


def areas(points):
    """Bar assumes square pixels. Graticule allows differing horizontal and vertical scales."""
    u, v = points.T
    pixels = .5*abs(u @ np.roll(v, 1) - v @ np.roll(u, 1))
    lon = calibrate(EAST, 120+np.arange(4, 13)/6)(u)
    lat = calibrate(NORTH, 15+np.arange(2, -11, -1)/6)(v)
    area, _ = Geod(ellps="WGS84").polygon_area_perimeter(lon, lat)
    return pixels*(30./156)**2, abs(area)*1.e-6


def compare(depths, printed):
    rows = []
    summed = printed.cumsum()
    for level, trace in TRACES.items():
        i, = np.flatnonzero(depths == level)
        points = np.array(trace, dtype=float)
        bar, ticks = areas(points)
        # Move every corner four pixels towards or away from the centroid.
        offset = points-points.mean(axis=0)
        offset *= 4./np.linalg.norm(offset, axis=1)[:, None]
        stress = np.array([areas(p) for p in (
            points, points[::2], points[1::2], points+offset, points-offset)])
        rows.append(dict(cm=level, bar_km2=bar, ticks_km2=ticks,
                         stress_min=stress.min(), stress_max=stress.max(),
                         printed_km2=printed[i], summed_km2=summed[i],
                         max_error_printed=max(abs(bar/printed[i]-1), abs(ticks/printed[i]-1)),
                         max_error_summed=max(abs(bar/summed[i]-1), abs(ticks/summed[i]-1))))
    scale = calibrate(TICKS, np.arange(0, 141, 20))
    x = scale(CROSSES)
    plot = pd.DataFrame(dict(cm=depths, plot_km=x, printed_km=np.sqrt(printed),
                             summed_km=np.sqrt(summed), printed_residual_px=(x-np.sqrt(printed))/scale[1],
                             summed_residual_px=(x-np.sqrt(summed))/scale[1]))
    return pd.DataFrame(rows), plot


def verify_source(folder, depths, printed):
    """Optional identity and pixel checks using separately retrieved original files."""
    xml = folder/"taal.xml"
    pdf = folder/"taal.pdf"
    for file, digest in [
        (xml, "e2268e0c3dc1136a3311af7d49af5596c92ccb954321d1a7c040774aedc23bd6"),
        (pdf, "386768a587f85193a6581ae72ac8f2189fbbd1206c7f417fe40721a4c960ec4a"),
    ]:
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reinspect the edition of {file.name}")
    tables = ET.parse(xml).findall(".//table-wrap")
    rows = [[("".join(cell.itertext())) for cell in r] for r in tables[2].findall(".//tr")]
    if [r[0] for r in rows[1:3]] != ["Thickness (cm)", "Area (km2)"]:
        raise ValueError("Table 3 units")
    np.testing.assert_array_equal(np.array([r[1:] for r in rows[1:3]], float), [depths, printed])
    with TemporaryDirectory() as tmp:
        for page, kind, suffix in [(10, "-png", "png"), (11, "-j", "jpg"), (12, "-j", "jpg")]:
            prefix = Path(tmp)/"image"
            subprocess.run(["pdfimages", "-f", str(page), "-l", str(page), kind,
                            str(pdf.resolve()), str(prefix)], check=True)
            with Image.open(Path(tmp)/f"image-000.{suffix}") as image:
                rgb = np.asarray(image.convert("RGB"), dtype=int)
            if page == 10:
                if rgb.shape != (1275, 1772, 3):
                    raise ValueError("Map dimensions changed")
                dark = rgb.max(axis=2) < 65
                np.testing.assert_array_equal(np.flatnonzero(dark[83, 640:840])+640, np.arange(659, 815))
                for ticks, line in [(EAST, dark[31]), (NORTH, dark[:, 30])]:
                    if not line[np.rint(ticks).astype(int)].all():
                        raise ValueError("Map tick position")
                for (_, trace), color in zip(TRACES.items(), [(56,168,0), (255,255,0), (255,170,0)],
                                             strict=True):
                    # Colour is a proximity check only. Some symbols share a hue.
                    ok = np.max(abs(rgb-color), axis=2) < 14
                    samples = np.array(trace)
                    probes = np.linspace(samples, np.roll(samples, -1, axis=0), 25, endpoint=False)
                    near = [ok[v-5:v+6, u-5:u+6].any() for u, v in np.rint(probes.reshape(-1, 2)).astype(int)]
                    print("Fraction near colour", round(np.mean(near), 3))
                    if np.mean(near) < .80:
                        raise ValueError("Inspect occlusions and contour keys")
            elif page == 11:
                if rgb.shape != (977, 2053, 3):
                    raise ValueError("Direction plot dimensions changed")
                directions(rgb)
            else:
                if rgb.shape != (1660, 2053, 3):
                    raise ValueError("Plot dimensions changed")
                for x, y in zip(CROSSES, [234, 256, 284, 300, 307, 320, 332], strict=True):
                    u = round(x)
                    _, columns = np.where(rgb[y-6:y+7, u-7:u+8].max(axis=2) < 95)
                    if not len(columns) or abs(columns.mean()+u-7-x) > 1:
                        raise ValueError("Inspect the observation marker")
    print("Checked both source identities, Table 3 and figure probes")
