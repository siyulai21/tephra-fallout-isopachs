"""Verify the twelve published P5 distances and the two independent plate readings."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import ImageDraw
from scipy.ndimage import label

from benchmarks.pelee_may_sources import ROOT, checked_file, encoded_csv, read
from benchmarks.pelee_outcrop_source import (
    CONTROLS as SI_CONTROLS, P5, TRIANGLES as SI_TRIANGLES,
    Grid, Plate, centroid, controls, moments, reference,
)

SRC = ROOT / "data/sources/pelee-p5-a"
AUDIT = ROOT / "data/audits/pelee-p5-a"
PROTOCOL = AUDIT / "RANGE-PROTOCOL.md"
LOCK = "69e7cd44bf866c1bbd39b6773e06a4cde415d40e"
ANCHORS, TABLE = SRC / "range-anchors.csv", SRC / "table-s1.csv"
FROZEN = {
    PROTOCOL: "f8a19c27395eba5a4b9b98168610ddccf5629c72768950a2764add8b7e8ef45a",
    ANCHORS: "65a3f2f3154321e5210630032502e89f4fed58b0ec9054b17eca2dac7caa0f87",
    TABLE: "22f57b36a7c40d8c9c0e7fe885708806bbf4f69c441c0dcfe2893de3d1fad03e",
}
F2 = Plate("F2", "0eabfa015ef572c610638c7cf522094e065955b402b9adc0bdfcfa6f1c4b079b",
           (2368, 2186), (683, 1661, 798, 1776), (48, 48, 110, 110),
           (145, 510, 1980), 15, (1240, 90, 480, 426), (870, 745, 485, 330))
PLATES = {"F2": F2, "S1": P5}
CONTROLS = SRC / "range-controls.csv"
REFERENCE = SRC / "range-summits.csv"
FILLS = SRC / "range-fills.csv"
EXTRA = {"F2": {"84": (1036, 887), "251": (1404, 181), "e": (1059, 920)},
         "S1": {"84": (1052, 867), "251": (1173, 874), "245": (1077, 899)}}


def primary():
    for path, digest in FROZEN.items():
        checked_file(path, digest)
    data = read(TABLE)
    anchors = read(ANCHORS)
    if len(data) != 12 or [r["site"] for r in data] != [r["site"] for r in anchors]:
        raise ValueError("Unreconciled Table S1")
    return [{**a, **r} for a, r in zip(anchors, data, strict=True)]


def check_text(path):
    checked_file(path, P5.digest)
    content = subprocess.run(["pdftotext", "-layout", "-f", "2", "-l", "2", str(path), "-"],
                             stdout=subprocess.PIPE, check=True).stdout.decode("utf-8")
    lines = [line.split() for line in content.splitlines() if "Bulk" in line]
    if lines != [list(r.values()) for r in read(TABLE)]:
        raise ValueError("Poppler text differs from manually entered Table S1")


def centred(edition, site, a, x, y):
    """Secondary method intentionally retains a displaced fill if the ring is occluded."""
    left, top = x-51, y-51
    patch = a[top:top+103, left:left+103]
    if patch.shape != (103, 103, 3):
        raise ValueError("Incomplete measurement window")
    components, count = label(patch.min(axis=2) >= 228)
    options = []
    for i in range(1, count+1):
        v, u = np.where(components == i)
        if 160 <= len(u) <= 800:
            u += left
            v += top
            options.append((np.hypot(u.mean()-x, v.mean()-y), i, moments(u, v)))
    if not options or min(options)[0] > 15:
        raise ValueError(f"No eligible bright component for {edition} {site}")
    return dict(plate=edition, site=site, anchor_x=x, anchor_y=y, **min(options)[2])


def inspect(folder, image, mark):
    """Original-scale local comparison. Orange cross is integer reading, blue ring the fill."""
    folder.mkdir(exist_ok=True, parents=True)
    x, y = mark["anchor_x"], mark["anchor_y"]
    u, v = centroid(mark)
    left, top = x-137, y-107
    crop = image.crop((left, top, left+275, top+215))
    base = folder / f"{mark['plate']}-{mark['site']}"
    crop.save(base.with_suffix(".png"))
    draw = ImageDraw.Draw(crop)
    draw.line((126, 107, 148, 107), fill="#e65100", width=2)
    draw.line((137, 96, 137, 118), fill="#e65100", width=2)
    draw.ellipse((u-left-5, v-top-5, u-left+5, v-top+5), outline="#0356ac", width=2)
    crop.save(base.with_name(f"{base.name}-checks.png"))


def sources(f2_path, si_path, cards=None):
    survey = primary()
    check_text(si_path)
    ticks, summits, fills = [], [], []
    for name, plate in PLATES.items():
        image = plate.original(f2_path if name == "F2" else si_path)
        a = np.asarray(image)
        lines = controls(plate, a)
        summit = reference(plate, a, Grid.from_controls(lines))
        if name == "S1":
            old = [r for r in read(SI_CONTROLS) if r["edition"] == "P5"]
            old_marker = [r for r in read(SI_TRIANGLES) if r["edition"] == "P5"]
            if encoded_csv(lines) != encoded_csv(old) or encoded_csv([summit]) != encoded_csv(old_marker):
                raise ValueError("S1 registration differs from outcrop check")
        ticks.extend(dict(r, edition=name) for r in lines)
        summits.append(dict(summit, edition=name))
        targets = {r["site"]: (int(r[name.lower()+"_x"]), int(r[name.lower()+"_y"])) for r in survey}
        for code, (x, y) in (targets | EXTRA[name]).items():
            record = centred(name, code, a, x, y)
            fills.append(record)
            if cards:
                inspect(cards, image, record)
    return {CONTROLS: encoded_csv(ticks), REFERENCE: encoded_csv(summits),
            FILLS: encoded_csv(fills)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f2", type=Path, required=True)
    parser.add_argument("--si", type=Path, required=True)
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    for path, body in sources(args.f2, args.si, args.cards).items():
        if args.refresh:
            path.write_bytes(body)
        elif path.read_bytes() != body:
            raise ValueError(f"Check {path.name}")
    print("Table S1, F2 and S1 verified")


if __name__ == "__main__":
    main()
