"""Measure native outcrop glyphs around the three Pelée S3 later exposures."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import find_objects, label

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_map import POSITIONS
from benchmarks.pelee_may_sources import SRC, SHA, checked_file, encoded_csv, read


@dataclass(frozen=True)
class Plate:
    edition: str
    digest: str
    size: tuple[int, int]
    ticks: tuple[int, int, int, int]
    cuts: tuple[int, int, int, int]
    bar: tuple[int, int, int]
    ring: int
    east: tuple[int, int, int, int]
    west: tuple[int, int, int, int]
    stream: tuple[int, int, str] | None = None

    def original(self, path):
        b = checked_file(path, self.digest)
        if self.stream:
            start, end, expected = self.stream
            b = b[start:end]
            if sha256(b).hexdigest() != expected:
                raise ValueError(f"Unrecognized {self.edition} JPEG stream")
        image = Image.open(BytesIO(b))
        if image.mode != "RGB" or image.size != self.size or image.format != "JPEG":
            raise ValueError(f"Unexpected {self.edition} source dimensions or encoding")
        return image


MD23 = Plate("MD23", "c94e92762b01aa6a119e697234a8847aa9e187256fc4b5b2a281bae605ddead1",
             (3549, 3880), (1071, 2510, 1173, 2612), (3655, 100, 210, 210),
             (150, 780, 3660), 17, (1198, 1185, 698, 420), (123, 1279, 698, 420))
S4 = Plate("S4", SHA, (3921, 4281), (1189, 2769, 1299, 2879), (100, 100, 210, 210),
           (155, 880, 4025), 19, (1430, 1275, 640, 470), (227, 1409, 640, 470),
           (4107544, 7136672, "63318767fd0d4dfef660affd01c52b4c06528407e093ba06b87e2c48d6115674"))
P5 = Plate("P5", "3bc744f5f5bdec7c3950ba0a089c2d82d7f7d3e5e743531a8c028522a3fdf12e",
           (2357, 2567), (710, 1658, 781, 1729), (51, 51, 116, 116),
           (90, 520, 2418), 11, (760, 642, 534, 422), (113, 768, 425, 342),
           (20083, 1375456, "60f7acbb28dee38cc8572dbb36487631b81fcb9ea0a7fd710472b84fa1b4d269"))
EDITION = {s.edition: s for s in (MD23, S4, P5)}
COORDS = (696000, 706000, 1638000, 1628000)
THRESHOLDS = (205, 228, 241)
RADIUS = 1250
INDEX = SRC / "outcrop-ids.csv"
SECOND = SRC / "outcrop-second.csv"
CONTROLS = SRC / "outcrop-controls.csv"
GLYPHS = SRC / "outcrop-glyphs.csv"
TRIANGLES = SRC / "outcrop-summits.csv"
BLUE = SRC / "outcrop-square.csv"
NAMES = SRC / "outcrop-places.csv"


def controls(plate, a):
    rows = []
    # First two vertical lines then two horizontal. Native, uncorrected JPEG RGB.
    for i, (t, cut, metre) in enumerate(zip(plate.ticks, plate.cuts, COORDS)):
        b = (a if i < 2 else a.transpose(1, 0, 2))[cut:cut+20, t-4:t+5]
        grey = np.median(b.min(axis=2), axis=0)
        rows.append(dict(edition=plate.edition, axis="E" if i < 2 else "N", metre=metre,
                         centre=t, cut=cut, median_min_rgb=" ".join(f"{g:g}" for g in grey)))
    return rows


def tick(r):
    q = np.array(r["median_min_rgb"].split(), float)
    if len(q) != 9 or np.any((q > 255) | (q < 0)) or np.sum(255-q) < 160:
        raise ValueError("Invalid graticule profile")
    return float(np.average(np.arange(-4, 5)+int(r["centre"]), weights=255-q))


@dataclass(frozen=True)
class Grid:
    x0: float
    y0: float
    ex: float
    ny: float

    @classmethod
    def from_controls(cls, rows):
        if tuple(int(r["metre"]) for r in rows) != COORDS:
            raise ValueError("Expected two control lines per axis")
        left, right, top, bottom = map(tick, rows)
        return cls(left, top, 10000/(right-left), -10000/(bottom-top))

    def project(self, x, y):
        return 696000+(x-self.x0)*self.ex, 1638000+(y-self.y0)*self.ny

    def inverse(self, e, n):
        return self.x0+(e-696000)/self.ex, self.y0+(n-1638000)/self.ny


def targets():
    return {r["mark"]: (float(r["e_32620"]), float(r["n_32620"])) for r in read(POSITIONS)
            if r["mark"].startswith("B")}


def box(a, grid, e, n, half):
    x, y = grid.inverse(e, n)
    w = round(half/grid.ex)
    c, d = int(x)-w, int(y)-w
    if c < 0 or d < 0 or c+2*w >= a.shape[1] or d+2*w >= a.shape[0]:
        raise ValueError("Incomplete crop")
    return c, d, a[d:d+2*w+1, c:c+2*w+1]


def moments(x, y):
    return dict(n=len(x), xsum=int(x.sum()), ysum=int(y.sum()), xmin=int(x.min()),
                xmax=int(x.max()), ymin=int(y.min()), ymax=int(y.max()))


def centroid(row):
    return int(row["xsum"])/int(row["n"]), int(row["ysum"])/int(row["n"])


def reference(plate, a, grid):
    c, d, a0 = box(a, grid, 697250, 1638200, 770)
    r, g, b = np.moveaxis(a0, 2, 0)
    orange, _ = label((r > 185) & (g > 70) & (g < 185) & (b < 80))
    count = np.bincount(orange.ravel())
    if np.count_nonzero(count[1:] >= 350) != 1:
        raise ValueError("Expected one orange triangle")
    y, x = np.where(orange == np.argmax(count[1:])+1)
    left, right, v = plate.bar
    dark = np.flatnonzero(a[v, left:right].max(axis=1) < 110)+left
    bars = np.split(dark, np.flatnonzero(np.diff(dark) != 1)+1)
    if len(bars) != 2 or any(len(bar) < 75 for bar in bars):
        raise ValueError("Incomplete scale")
    return dict(edition=plate.edition, **moments(x+c, y+d), bar_y=v,
                black1_x0=int(bars[0][0]), black1_x1=int(bars[0][-1]),
                black2_x0=int(bars[1][0]), black2_x1=int(bars[1][-1]))


def square(a):
    """The explicitly different MD23 blue square near B01, labelled MC."""
    x, y = MD23.east[:2]
    x += 405
    y += 105
    r, g, b = np.moveaxis(a[y:y+100, x:x+100], 2, 0)
    v, u = np.where((r < 70) & (g > 170) & (b > 210))
    if len(u) < 700:
        raise ValueError("Missing MD23 blue square")
    return dict(edition="MD23", text="MC", **moments(u+x, v+y))


def landmarks(folder, mc):
    """Nearest three named point references to each B and the MC pictogram."""
    records = []
    for i, r, geo in ign._table(folder, "TOPONYMIE"):
        code, x, y = struct.unpack("<idd", geo)
        if code != 1:
            raise ValueError("Expected point references")
        records.append(dict(row=i, ID=r["ID"], graphie=r["GRAPHIE"], nature=r["NATURE"],
                            statut=r["STATUT_TOP"], date_top=r.get("DATE_TOP", ""),
                            e_5490=repr(x), n_5490=repr(y)))
    tf = Transformer.from_crs(32620, 5490, always_xy=True)
    for name, en in {**targets(), "MC": mc}.items():
        x, y = tf.transform(*en)
        near = sorted((np.hypot(x-float(r["e_5490"]), y-float(r["n_5490"])), r["row"], r)
                      for r in records)
        for distance, _, r in near[:3]:
            yield dict(mark=name, offset_m=f"{distance:.2f}", **r)


def candidates(plate, a, grid, threshold):
    radius = plate.ring
    angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
    rx, ry = radius*np.cos(angles), radius*np.sin(angles)
    seen = {}
    for e, n in targets().values():
        c, d, a0 = box(a, grid, e, n, 1690)
        components, _ = label(a0.min(axis=2) >= threshold)
        for i, (p, q) in enumerate(find_objects(components), 1):
            if any(not .85*radius <= s.stop-s.start <= 2.4*radius for s in (p, q)):
                continue
            y, x = np.where(components[p, q] == i)
            if len(x) < 1.15*radius**2:
                continue
            y += p.start+d
            x += q.start+c
            u, v = x.mean(), y.mean()
            east, north = grid.project(u, v)
            if np.hypot(east-e, north-n) > RADIUS:
                continue
            # A bright glyph enclosed by a dark annulus. Record failures as well.
            ring = a[np.rint(v+ry).astype(int), np.rint(u+rx).astype(int)].max(axis=1)
            row = dict(edition=plate.edition, min_rgb=threshold, **moments(x, y),
                       dark_of_72=int(np.count_nonzero(ring < 110)))
            seen[u, v] = row
    return [seen[k] for k in sorted(seen)]


def cards(folder, plate, image, grid, glyphs):
    folder.mkdir(exist_ok=True, parents=True)
    for group in ("east", "west"):
        x, y, w, h = getattr(plate, group)
        for suffix in ("", "-overlay"):
            crop = image.crop((x, y, x+w, y+h))
            if suffix:
                draw = ImageDraw.Draw(crop)
                for r in glyphs:
                    if r["min_rgb"] != 228:
                        continue
                    u, v = centroid(r)
                    color = "#006a4e" if r["dark_of_72"] >= 56 else "#bf0a30"
                    draw.ellipse((u-x-3, v-y-3, u-x+3, v-y+3), fill=color)
                for name, position in targets().items():
                    u, v = grid.inverse(*position)
                    u -= x
                    v -= y
                    draw.line((u-10, v, u+10, v), fill="#ff006e", width=3)
                    draw.line((u, v-10, u, v+10), fill="#ff006e", width=3)
                    draw.text((u+10, v), name, fill="#ff006e", stroke_width=1, stroke_fill="white")
            crop.save(folder / f"{plate.edition}-{group}{suffix}.png")


def recover(paths, folder=None, ign_folder=None):
    grats, triangles, glyphs = [], [], []
    result = {}
    for edition, plate in EDITION.items():
        image = plate.original(paths[edition])
        a = np.asarray(image)
        lines = controls(plate, a)
        grid = Grid.from_controls(lines)
        grats.extend(lines)
        triangles.append(reference(plate, a, grid))
        if plate == MD23:
            blue = square(a)
            result[BLUE] = encoded_csv([blue])
            if ign_folder:
                mc = grid.project(*centroid(blue))
                result[NAMES] = encoded_csv(list(landmarks(ign_folder, mc)))
        selected = []
        for threshold in THRESHOLDS:
            selected.extend(candidates(plate, a, grid, threshold))
        glyphs.extend(selected)
        if folder is not None:
            cards(folder, plate, image, grid, selected)
    return {**result, CONTROLS: encoded_csv(grats), TRIANGLES: encoded_csv(triangles),
            GLYPHS: encoded_csv(glyphs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for edition in EDITION:
        parser.add_argument(f"--{edition.lower()}", type=Path, required=True)
    parser.add_argument("--cards", type=Path, help="Write private comparison crops")
    parser.add_argument("--ign", type=Path, help="Also remeasure the four modern landmark checks")
    parser.add_argument("--refresh", action="store_true", help="Write source moments on purpose")
    args = parser.parse_args()
    tables = recover({e: getattr(args, e.lower()) for e in EDITION}, args.cards, args.ign)
    for path, body in tables.items():
        if args.refresh:
            path.write_bytes(body)
        elif path.read_bytes() != body:
            raise ValueError(f"Check {path.name}")
    print("Outcrop inventory reconciled across three native plates")


if __name__ == "__main__":
    main()
