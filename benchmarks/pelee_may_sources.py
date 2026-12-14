"""Verify the original S3 raster and its complete point inventory without republishing it."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import zlib

import numpy as np
from scipy.ndimage import find_objects, label

from benchmarks.martinique_ign import ROOT, encoded_csv

SLUG = "pelee-1902-may-2"
SRC = ROOT / "data/sources" / SLUG
AUDIT = ROOT / "data/audits" / SLUG
DOI = "10.1007/s00445-025-01795-3"
URL = ("https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-025-01795-3/"
       "MediaObjects/445_2025_1795_MOESM1_ESM.pdf")
SHA = "b644ed9e78d4b967d50b7f9bfe1c6947c3af38c2ab423ad83aa1c75b8e19dddb"
RGB_SHA = "c5286de79f3dd57033b723ffb4651e7f4ff2eb0e8be5c7d7fe84e7df5718bfec"
MASK_SHA = "b24026f6cd053980efbbed0717e9c7b834c78641a4d3f4180927cca652378cbd"
WIDTH, HEIGHT = 3978, 4362
# Unscaled pixel indices. Upper-left pixel centre (0,0), x right, y down.
COLOURS = {(130, 87, 190): "H", (17, 240, 233): "B", (88, 255, 255): "B",
           (255, 131, 30): "V"}
# Approximate centres select a connected component, never define its centroid.
CITIES = {
    "D01": ("Basse Pointe", 1601, 602, 4417),
    "D02": ("Sainte-Marie", 2555, 1260, 3462),
    "D03": ("Saint-Pierre", 1238, 1495, 1764),
    "D04": ("Le Robert", 2863, 1925, 1196),
    "D05": ("Bellefontaine", 1317, 1996, 1850),
    "D06": ("Le Diamant", 2329, 3339, 3676),
    "D07": ("Sainte-Anne", 3267, 3610, 4662),
    "F01": ("FORT-DE-FRANCE", 2090, 2460, 4847),
    "A01": ("Airport pictogram", 2358, 2568, None),
}
MARKS, CONTROLS = SRC / "s3-marks.csv", SRC / "s3-controls.csv"
READINGS, SECOND = SRC / "s3-readings.csv", SRC / "s3-independent.csv"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def checked_file(path, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Unexpected Pelée source or protocol {path.name}")
    return payload


def raster(pdf):
    """Flate streams 40 (RGB) and 42 (opacity) from the digest-pinned PDF page 5."""
    b = checked_file(pdf, SHA)
    mask = zlib.decompress(b[4030284:4106023])
    if sha256(mask).hexdigest() != MASK_SHA or mask.count(b"\xff") != WIDTH * HEIGHT:
        raise ValueError("Unexpected S3 transparency")
    rgb = zlib.decompress(b[609091:4030066])
    if sha256(rgb).hexdigest() != RGB_SHA:
        raise ValueError("Unexpected S3 source stream")
    return np.frombuffer(rgb, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


def _components(mask, x, y, minimum, maximum=None):
    """Four-neighbour components. Preserve integer moments before division."""
    components, _ = label(mask)
    for index, bounds in enumerate(find_objects(components), 1):
        j, i = np.where(components[bounds] == index)
        if len(j) < minimum or (maximum is not None and len(j) > maximum):
            continue
        i += x + bounds[1].start
        j += y + bounds[0].start
        yield dict(n=len(j), xsum=int(i.sum()), ysum=int(j.sum()),
                   xmin=int(i.min()), ymin=int(j.min()), xmax=int(i.max()), ymax=int(j.max()))


def centre(row):
    return float(row["xsum"]) / int(row["n"]), float(row["ysum"]) / int(row["n"])


def inventory(rgb):
    found = {"H": [], "B": [], "V": []}
    for colour, code in COLOURS.items():
        mask = rgb[:, :, 0] == colour[0]
        mask &= rgb[:, :, 1] == colour[1]
        mask &= rgb[:, :, 2] == colour[2]
        components = list(_components(mask, 0, 0, 350))
        if sum(c["n"] for c in components) != int(mask.sum()):
            raise ValueError("Unassigned exact-colour pixels")
        for component in components:
            found[code].append(dict(rule="#" + bytes(colour).hex(), **component))
    if [len(found[c]) for c in ("H", "B", "V")] != [23, 3, 1]:
        raise ValueError("S3 inventory differs from the visual survey")
    marks = []
    for code, items in found.items():
        for number, row in enumerate(sorted(items, key=lambda r: centre(r)[1]), 1):
            marks.append(dict(mark=f"{code}{number:02}", **row))
    for key, (_, x, y, _) in CITIES.items():
        a = rgb[y - 75:y + 75, x - 75:x + 75]
        light = key != "A01"
        mask = np.all(a >= 234, axis=2) if light else np.all(a == 0, axis=2)
        lo, hi = (700, 850) if key.startswith("D") else (2700, 3100)
        candidates = [r for r in _components(mask, x - 75, y - 75, lo, hi)
                      if r["xmin"] > x - 75 and r["xmax"] < x + 74
                      and r["ymin"] > y - 75 and r["ymax"] < y + 74]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous cartographic symbol {key}")
        row, = candidates
        marks.append(dict(mark=key, rule="min >= 234" if light else "#000000", **row))
    return marks


def controls(rgb):
    """Grey graticules in the interior, checked against opposite margin transitions."""
    rows = []
    picks = {
        "x": [(771, 689000, 774), (2037, 709000, 2033), (3302, 729000, 3305)],
        "y": [(919, 1640000, 921), (2184, 1620000, 2180), (3449, 1600000, 3452)],
    }
    for axis, specs in picks.items():
        image = rgb if axis == "x" else rgb.swapaxes(0, 1)
        for at, metres, edge in specs:
            # Two widely separated crossings over white beyond the relief.
            profiles = image[[230, 3920], at - 2:at + 3]
            line = profiles[0, :, 0]
            if not np.all(profiles == line[None, :, None]) or int((255 - line).sum()) != 192:
                raise ValueError("Unexpected line profile, obliquity or relief interference")
            a, b = (21, 4223) if axis == "x" else (119, 3954)
            bars = image[[a, b], edge:edge + 2, 0] < 127
            if not (np.all(bars[0] == bars[1]) and bars[0, 0] != bars[0, 1]):
                raise ValueError("Graticule border mismatch")
            rows.append(dict(axis=axis, metres=metres, first_px=at - 2,
                             profile=" ".join(map(str, line)), edge_px=edge + 0.5))
    bar = np.flatnonzero(np.diff(rgb[4045, 180:920, 0] < 127)) + 180
    if bar.tolist() != [244, 566, 877, 883]:
        raise ValueError("Scale bar endpoints changed")
    return rows


def verify_original(pdf, *, refresh=False):
    a = raster(pdf)
    for path, rows in ((MARKS, inventory(a)), (CONTROLS, controls(a))):
        expected = encoded_csv(rows)
        if refresh:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)
        elif expected != path.read_bytes():
            raise ValueError(f"Source extraction disagrees with {path.name}")
    return a


def crosscheck():
    """Reconcile two reading orders, both measurements and visual disagreements."""
    marks = {m["mark"]: m for m in read(MARKS)}
    first, second = read(READINGS), read(SECOND)
    if len(marks) != 36 or len(first) != 27 or len(second) != 27:
        raise ValueError("Incomplete reading inventory")
    if {r["mark"] for r in first} != set(marks) - CITIES.keys():
        raise ValueError("Missing or duplicate source mark")
    if [int(r["id"]) for r in second] != list(range(1, 28)):
        raise ValueError("Expected independent order, with summit last")
    if sorted(int(r["review_id"]) for r in first) != list(range(1, 28)):
        raise ValueError("Independent review links must each be used once")
    for r in first:
        key = r["mark"]
        independent = second[int(r["review_id"]) - 1]
        x, y = centre(marks[key])
        if (abs(float(independent["x"]) - x) > 0.0051
                or abs(float(independent["y"]) - y) > 0.0051
                or int(independent["point_n"]) != int(marks[key]["n"])):
            raise ValueError(f"Displaced or crossed independent pair at {key}")
        if (independent["colour"] != {"H": "purple", "B": "blue", "V": "summit"}[key[0]]
                or independent["cm"] != r["native_cm"]):
            raise ValueError(f"Unresolved independent transcription at {key}")
        if (r["thumbnail_cm"] != r["native_cm"]) != (key == "H17"):
            raise ValueError("Review discrepancy is not the recorded H17 change")
    return marks, {r["mark"]: r for r in first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="Original publisher supplement")
    parser.add_argument("--refresh", action="store_true", help="Recompute raw marker and tick CSVs")
    parser.add_argument("--cards", type=Path, help="Private full plate and visual gallery outside repository")
    args = parser.parse_args()
    if (args.refresh or args.cards) and not args.pdf:
        parser.error("--refresh and --cards require --pdf")
    if args.pdf:
        a = verify_original(args.pdf, refresh=args.refresh)
    crosscheck()
    if args.cards:
        from benchmarks.pelee_may_cards import local_cards
        local_cards(a, args.cards)
    print("S3 inventory reconciled" + (" with publisher PDF" if args.pdf else " offline"))


if __name__ == "__main__":
    main()
