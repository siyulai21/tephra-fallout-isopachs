"""Replay Fig. 3 using a local copy of Bisson & Del Carlo (2013)."""

import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
from pyproj import Transformer

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check(source, output):
    import fitz
    from PIL import Image, ImageDraw

    audit = json.loads((HERE / "provenance.json").read_bytes())
    for name, digest in audit["files"].items():
        assert hashlib.sha256((HERE.parents[1] / name).read_bytes()).hexdigest() == digest, name
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha in audit["source_sha256"].values()
    output.mkdir(parents=True, exist_ok=True)
    pdf = fitz.open(stream=source.read_bytes(), filetype="pdf")
    assert [item[0] for item in pdf[3].get_images()] == [33, 34]
    marks = read(HERE / "marks.csv")
    assert len(set(r["Mark"] for r in marks)) == len(marks) == 253
    phase = read(HERE.parents[1] / "inputs/etna-122-bce-phases.csv")
    beds = {r["EvidenceID"]: r for r in phase}
    controls = read(HERE / "controls.csv")
    locate = Transformer.from_crs(32633, 4326, always_xy=True).transform
    by_site = defaultdict(dict)
    for i, unit in enumerate("ABCDEF"):
        image = Image.open(io.BytesIO(pdf.extract_image(33 + i // 3)["image"])).convert("RGB")
        x0, x1 = (0, 488, 977, 1465)[i % 3:i % 3 + 2]
        panel = image.crop((x0, 0, x1, image.height))
        panel.save(output / f"{unit}.png")
        scale = 8
        overlay = panel.resize((panel.width * scale, panel.height * scale), Image.Resampling.NEAREST)
        pointer = ImageDraw.Draw(overlay)
        u, v, w, h = audit["registration"][unit]
        fit = [r for r in controls if r["Panel"] == unit and r["use"] == "fit"]
        for axis, key, slope, intercept in [("x", "easting", w, u), ("y", "northing", -h, v)]:
            a, b = np.polyfit([float(r[axis]) for r in fit], [float(r[key]) for r in fit], 1)
            assert abs(a - slope) < 1e-5 and abs(b - intercept) < .002
        for r in marks:
            mark = r["Mark"]
            if mark[0] != unit:
                continue
            x, y = float(r["x"]), float(r["y"])
            pt = np.array([u + w * x, v - h * y])
            assert np.allclose(locate(*pt), [float(r["Lon"]), float(r["Lat"])], atol=6e-8, rtol=0)
            identifier = r["EvidenceID"]
            if identifier:
                bed = beds[identifier]
                assert bed["SectionID"] == r["SectionID"] and bed["Phases"] == unit
                assert Decimal(bed["Thickness"] or bed["Limit_cm"]) == Decimal(r["check_cm"])
                assert bed["ThicknessCompleteness"] == ("minimum" if r["status"] == "minimum" else "complete")
                by_site[r["SectionID"]][unit] = pt
            cx, cy = round(scale * (x + .5)), round(scale * (y + .5))
            colour = "cyan" if identifier else "yellow"
            pointer.ellipse((cx-9, cy-9, cx+9, cy+9), outline=colour, width=2)
            pointer.text((cx+8, cy-10), mark[1:], fill=colour, stroke_width=1, stroke_fill="black")
            card = Image.new("RGB", (640, 394), "white")
            left, top = round(x)-20, round(y)-20
            detail = panel.crop((left, top, left+40, top+40)).resize((320, 320), Image.Resampling.NEAREST)
            card.paste(detail)
            card.paste(detail, (320, 0))
            draw = ImageDraw.Draw(card)
            xx, yy = cx + 320 - left*scale, cy - top*scale
            draw.ellipse((xx-17, yy-17, xx+17, yy+17), outline=colour, width=2)
            draw.text((6, 326), f"Bisson & Del Carlo (2013) Fig. 3{unit.lower()}   {mark}   ({x}, {y})   {r['colour']}", fill="black")
            draw.text((6, 348), f"cm   {r['first_cm']} / {r['check_cm']}   {r['status']}   {identifier}", fill="black")
            draw.text((6, 370), r["note"], fill="black")
            card.save(output / f"{mark}.png")
        overlay.save(output / f"{unit}-indexed.png")
    for row in read(HERE.parents[1] / "inputs/etna-122-bce-reported.csv"):
        key = row["EvidenceID"]
        if key not in by_site:
            continue
        pts = by_site[key]
        anchor = np.mean([p for k, p in pts.items() if k != "C"] or [pts["C"]], axis=0)
        assert np.allclose(locate(*anchor), [float(row["Lon"]), float(row["Lat"])], rtol=0, atol=5.1e-7)
        total = Decimal(0)
        for unit, pt in pts.items():
            bed = beds[key + "-" + unit]
            assert (row["Lon"], row["Lat"]) == (bed["Lon"], bed["Lat"])
            assert np.linalg.norm(pt - anchor) < 180
            total += Decimal(bed["Thickness"] or bed["Limit_cm"])
        assert total == Decimal(row["Thickness"] or row["Limit_cm"])
        assert bool(row["Thickness"]) == (len(pts) == 6)
    assert set(by_site) == {r["SectionID"] for r in phase if r["SectionID"].startswith("FG")}
    print(len(by_site), "mapped sections", Counter(r["status"] for r in marks))


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
