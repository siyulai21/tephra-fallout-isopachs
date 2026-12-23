"""Replay station registration. Supply the original MTU GIF to inspect the picks locally."""

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from math import atan2, degrees, hypot
from pathlib import Path

from pyproj import Geod, Transformer

HERE = Path(__file__).resolve().parents[1] / "data/audits/santa-maria-1902"
DATA = HERE.parents[1]
GEOD = Geod(ellps="WGS84")
SUMMIT = -91.55171, 14.75709


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def project(x, y):
    east, north = float(x) - 232, 746 - float(y)
    return GEOD.fwd(*SUMMIT, degrees(atan2(east, north)), 1000 * hypot(east, north) / 26)[:2]


def check_position(row, xy):
    assert (row["Lon"], row["Lat"]) == tuple(f"{v:.6f}" for v in xy), row["EvidenceID"]


def verify(receipt, inset):
    for file, digest in receipt["files"].items():
        assert sha256((DATA / file).read_bytes()).hexdigest() == digest, file
    sites = {r["EvidenceID"]: r for r in rows(DATA / "inputs/santa-maria-1902-reported.csv")}
    assert len(sites) == receipt["rows_fitted"] == 73
    assert tuple(receipt["vent_lonlat"]) == tuple(round(v, 6) for v in project(182, 787))
    for row in sites.values():
        assert [float(row[k]) for k in ("Vent Lon", "Vent Lat")] == receipt["vent_lonlat"]
    assert {p["ID"] for p in inset} == {k for k in sites if k.startswith("W")}
    for pick in inset:
        row = sites[pick["ID"]]
        check_position(row, project(pick["x"], pick["y"]))
        assert row["Kind"] == "lower_limit" and row["Limit_cm"] == pick["pumice_cm"]
    geo = Transformer.from_crs(32615, 4326, always_xy=True)
    for key, x, y, cm in [("M23", 582187, 1699969, "6"), ("M26", 582768, 1700500, "8"),
                          ("M64", 583181, 1700382, "5")]:
        check_position(sites[key], geo.transform(x, y))
        assert sites[key]["Limit_cm"] == cm and sites[key]["Kind"] == "lower_limit"
    check_position(sites["X01"], GEOD.fwd(*SUMMIT, 315, 3000)[:2])
    check_position(sites["J01"], (-91.574, 14.701))
    inventory = {r["id"] for r in json.loads((HERE / "archive-sites.json").read_bytes())["sites"]}
    assert not set(sites) & inventory
    other, = receipt["bed_sums"]["phase_only_sections"]
    assert other["EvidenceID"] == "GL02" and other["Thickness"] == "45.5"
    assert sites["GL03"]["Thickness"] == "40" and "GL02" not in sites
    for place in rows(HERE / "places.csv"):
        key = place["ID"]
        if key in {"V", "V2"} or key in inventory:
            continue
        row = other if key == "GL02" else sites[key]
        check_position(row, (float(place["lon"]), float(place["lat"])))
        if key.startswith("O"):
            assert Decimal(row["Thickness"]) * 10 == Decimal(place["source_field"])
    assert {f"O{n:02d}" for n in range(1, 34)} == {k for k in set(sites) | inventory if k.startswith("O")}


def overlay(source, destination, picks, receipt):
    from PIL import Image, ImageDraw

    assert sha256(source.read_bytes()).hexdigest() == receipt["source_sha256"]["jane7.gif"]
    original = Image.open(source).convert("RGB")
    assert original.size == (900, 841)
    destination.mkdir(parents=True, exist_ok=True)
    full = original.resize((5400, 5046), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(full)
    for item in picks:
        key = item["ID"]
        x, y = float(item["x"]), float(item["y"])
        u, v = 6*x + 3, 6*y + 3
        colour = "#ac1342" if key.startswith("W") else "#00638b"
        draw.ellipse((u-17, v-17, u+17, v+17), outline=colour, width=2)
        draw.text((u+8, v-23), key, fill=colour, stroke_width=1, stroke_fill="white")
        left, top = round(x)-47, round(y)-37
        crop = original.crop((left, top, left+95, top+75)).resize((665, 525), Image.Resampling.NEAREST)
        card = Image.new("RGB", (1336, 562), "white")
        card.paste(crop)
        card.paste(crop, (671, 0))
        draw_card = ImageDraw.Draw(card)
        u, v = 671+7*(x-left)+3, 7*(y-top)+3
        draw_card.ellipse((u-26, v-26, u+26, v+26), outline=colour, width=3)
        reading = item.get("review") or item["pumice_cm"] + " cm pumice, minimum for the eruption"
        draw_card.text((8, 537), f"{key}    ({x:g}, {y:g})    {reading}    |    Williams & Self (1983), MTU jane7.gif",
                       fill=colour, font_size=16)
        card.save(destination / f"{key}.png")
    full.save(destination / "overview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    log = json.loads((HERE / "provenance.json").read_bytes())
    marks = rows(HERE / "marks.csv")
    verify(log, marks)
    if args.plate:
        if not args.out:
            parser.error("Choose a private directory for --out")
        overlay(args.plate, args.out, marks + rows(HERE / "regional.csv"), log)
    print("Santa María positions, proximal minima and observatory conversions verified.")
