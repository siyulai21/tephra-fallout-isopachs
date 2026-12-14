"""Verify six Sentinel-2 L2A TCI windows on the west coast of St Vincent."""
from __future__ import annotations

import argparse
import base64
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import zlib

import numpy as np
from PIL import Image
import shapely as sh

from benchmarks.st_vincent_panels import read, survey
from benchmarks.st_vincent_shoreline import grid, header, keep, lines, project
from benchmarks.st_vincent_sources import AUDIT, ROOT, SRC

PIN = "11a2e2aea2b8a95b54fb2ce4ee3e6734553815afb4f0242f1cd87b95f286a65a"
# Independent GDAL ReadAsArray(9025, 2501, 325, 368) for the same six scenes.
TCI = "1092add744a9a5b1ed9a6a3e2b20d049f9b567f5f83cf23992df48aab7fd23a8"
W, H = 325, 368
LEFT, TOP = 690250, 1474990
MOSAIC = SRC / "west-coast-tci.png"
FIG = AUDIT / "west-coast.svg"


def windows():
    if sha256((SRC / "coast-windows.csv").read_bytes()).hexdigest() != PIN:
        raise ValueError("Check Sentinel-2 window register")
    return read("coast-windows.csv")


def download(row, cache, fetch):
    cache = cache.expanduser().resolve()
    if cache.is_relative_to(ROOT):
        raise ValueError("Keep raw scenes outside the repository")
    target = (cache / row["file"]).resolve()
    if target.parent != cache:
        raise ValueError("Unexpected cache file")
    start, end = (int(row[c]) for c in ("first_byte", "last_byte"))
    if not target.exists() and fetch:
        req = Request(row["url"], headers={"Range": f"bytes={start}-{end}"})
        with urlopen(req, timeout=90) as response:
            if response.status != 206 or not response.getheader("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"):
                raise ValueError("Expected the specified byte range")
            payload = response.read(end - start + 2)
    else:
        payload = target.read_bytes()
    if len(payload) != end - start + 1 or sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed header or image block in {row['id']}")
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return payload


def tile(header_row, block_row, cache, fetch=False):
    """Decode horizontal differencing, including uint8 wraparound, for two TCI tiles."""
    if header_row["id"] != block_row["id"]:
        raise ValueError("Unexpected pair of ranges")
    t = header(download(header_row, cache, fetch))
    if ([t[i] for i in (256, 257, 258, 259, 262, 277, 317, 322, 323)] !=
            [10980, 10980, (8, 8, 8), 8, 2, 3, 2, 1024, 1024]
            or t[33550] != (10, 10, 0) or t[33922] != (0, 0, 0, 600000, 1500000, 0)
            or t[34735][8:12] != (1025, 0, 1, 1) or t[34735][24:28] != (3072, 0, 1, 32620)):
        raise ValueError("Unexpected TCI tie point, units, EPSG or band layout")
    start, end = (int(block_row[c]) for c in ("first_byte", "last_byte"))
    k = 2 * 11 + 8
    if t[324][k] != start or t[324][k + 1] + t[325][k + 1] != end + 1:
        raise ValueError("Selected range no longer represents Y=2, X=8 and 9")
    data = download(block_row, cache, fetch)
    chunks = []
    for i in (k, k + 1):
        a = t[324][i] - start
        buf = zlib.decompress(data[a:a + t[325][i]])
        arr = np.frombuffer(buf, np.uint8).reshape(1024, 1024, 3)
        chunks.append(np.cumsum(arr, axis=1, dtype=np.uint8))
    x = (LEFT - 600000) // 10 - 8 * 1024
    y = (1500000 - TOP) // 10 - 2 * 1024
    return np.hstack(chunks)[y:y + H, x:x + W]


def mosaic(cache, fetch=False):
    data = windows()
    patches = [tile(data[i], data[i + 1], cache, fetch) for i in range(0, len(data), 2)]
    return np.vstack([np.hstack(patches[:3]), np.hstack(patches[3:])])


def labels(x, y, value, size=17, color="#10304d", weight="normal", extra=""):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'{extra}>{value}</text>')


def overlay(shape, style):
    out = []
    for section in sh.get_parts(shape.boundary.intersection(
            sh.box(LEFT, TOP - H * 10, LEFT + W * 10, TOP))):
        if section.geom_type != "LineString":
            continue
        points = " ".join(f"{(e - LEFT) / 10:.2f},{(TOP - n) / 10:.2f}" for e, n in section.coords)
        out.append(f'<polyline points="{points}" fill="none" stroke-width="1.25" {style}/>')
    return out


def figure():
    """Two rows of original windows and three aligned overlays."""
    with Image.open(MOSAIC) as im:
        if im.size != (W * 3, H * 2) or sha256(im.tobytes()).hexdigest() != TCI:
            raise ValueError("Check TCI window pixels or order")
    data = base64.b64encode(MOSAIC.read_bytes()).decode("ascii")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="1100" height="1500" viewBox="0 0 1100 1500" font-family="DejaVu Sans,sans-serif">',
        '<title>Two river mouths on the west coast of St Vincent</title>',
        '<rect width="100%" height="100%" fill="#f3f6f7"/>',
        '<defs>',
        f'<clipPath id="window"><rect x="0" y="0" width="{W}" height="{H}"/></clipPath>',
        f'<image id="windows" xlink:href="data:image/png;base64,{data}" width="{W*3}" height="{H*2}"/>',
        '<g id="coast">',
    ]
    for year, style in [(2020, 'stroke="#ffca2f"'), (2021, 'stroke="#21edff" stroke-dasharray="5 3"')]:
        out += overlay(project(lines(grid(year))), style)
    table = survey()
    for i, dx, dy in [(3, 7, 17), (4, -21, -1), (67, -25, 13), (76, -24, -8)]:
        e, n = (int(table[i - 1][k]) for k in ("E_m", "N_m"))
        x, y = (e - LEFT) / 10, (TOP - n) / 10
        out += [f'<circle cx="{x}" cy="{y}" r="4.5" fill="none" stroke="white" stroke-width="1.6"/>',
                labels(x + dx, y + dy, i, 13, "white", "bold",
                       'stroke="#082538" stroke-width="3" paint-order="stroke"')]
    out += ['<path d="M 15,340 H 65" fill="none" stroke="white" stroke-width="3"/>',
            labels(15, 334, "500 m", 13, "white", "bold",
                   'stroke="#082538" stroke-width="3" paint-order="stroke"'),
            '</g></defs>',
            labels(37, 47, "St Vincent   /   Wallibou and Dry Wallibou", 29, weight="bold"),
            labels(37, 80, "Sentinel-2 Level-2A  ·  true colour  ·  north up  ·  10 m cells  ·  each window 3.25 × 3.68 km"),
            labels(37, 936, "Same cells with annual land cover and four survey positions", 22, weight="bold"),
            '<path d="M 37 965 h 42" stroke="#ffc117" stroke-width="4"/>',
            labels(90, 970, "2020 v100"),
            '<path d="M 237 965 h 42" stroke="#00b2cf" stroke-width="4" stroke-dasharray="8 5"/>',
            labels(290, 970, "2021 v200"),
            labels(425, 970, "White rings mark Table S1 coordinates. Cloud obscures much of 13 May.")]
    rows = windows()[::2]
    for pos, index in enumerate((0, 1, 2, 3, 4, 5, 1, 2, 5)):
        x, y = 37 + 350 * (pos % 3), (130, 537, 1018)[pos // 3]
        sx, sy = W * (index % 3), H * (index // 3)
        row = rows[index]
        stamp = row["datetime"].split("T")[0] + "   ·   " + row["id"][:3]
        out += [labels(x, y - 10, stamp, 16, weight="bold"),
                f'<g transform="translate({x} {y})" clip-path="url(#window)">',
                f'<use x="{-sx}" y="{-sy}" xlink:href="#windows"/></g>']
        if pos >= 6:
            out.append(f'<use x="{x}" y="{y}" xlink:href="#coast"/>')
    out += [labels(37, 1416, "Contains modified Copernicus Sentinel data (2021, 2022). UTM 20N. S1 from Constantinescu et al.", 14),
            labels(37, 1438, "© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium", 14),
            labels(37, 1460, "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium", 14),
            labels(37, 1482, "WorldCover source and S1 under CC BY 4.0. Annual classification edges are approximate and can cross the beach.", 14),
            "</svg>"]
    return ("\n".join(out) + "\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--raster", action="store_true", help="Render a JPEG preview using Inkscape")
    args = p.parse_args()
    if args.fetch and not args.cache:
        p.error("Choose --cache outside the repository")
    if args.cache:
        raw = mosaic(args.cache, args.fetch)
        if args.write:
            Image.fromarray(raw).save(MOSAIC)
        with Image.open(MOSAIC) as im:
            if not np.array_equal(np.asarray(im), raw):
                raise ValueError("TCI mosaic pixels differ from the range extracts")
        print(f"TCI pixel SHA-256 {sha256(raw.tobytes()).hexdigest()}", flush=True)
    keep(FIG, figure(), args.write)
    if args.raster:
        with TemporaryDirectory() as directory:
            png = Path(directory) / "overview.png"
            subprocess.run(["inkscape", str(FIG), "--export-filename", str(png)], check=True)
            with Image.open(png) as im:
                im.convert("RGB").save(FIG.with_suffix(".jpg"), quality=93, subsampling=0)
    print("Verified six Sentinel-2 windows")


if __name__ == "__main__":
    main()
