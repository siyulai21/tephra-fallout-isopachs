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


def core_maps(figure, priolo, output):
    """Locate the independently described outcrops and holes on the authors' maps."""
    import fitz
    from PIL import Image, ImageDraw

    audit = json.loads((HERE / "provenance.json").read_bytes())
    sites = {r["SectionID"]: r for r in read(HERE / "sections.csv")}
    for path in (figure, priolo):
        assert hashlib.sha256(path.read_bytes()).hexdigest() in audit["source_sha256"].values()
    ionian = Image.open(figure).convert("RGB")
    paper = fitz.open(stream=priolo.read_bytes(), filetype="pdf")
    page = paper[25]
    lagoon = page.get_pixmap(matrix=fitz.Matrix(6, 6))
    full = Image.frombytes("RGB", (lagoon.width, lagoon.height), lagoon.samples)
    locate = Transformer.from_crs(32633, 4326, always_xy=True).transform
    for name, panel, marks in [
        ("Lippert-1", ionian, [("Etna220620-2", 249, 410), ("Etna220620-3", 298, 352),
                                ("M178-18-1", 626, 436)]),
        ("Priolo-6", full, [("OPR-S10", 165, 200), ("OPR-S11", 149, 207),
                             ("OPR-S6", 185, 173), ("OPR-S17", 159, 187)]),
    ]:
        copy = panel.copy()
        draw = ImageDraw.Draw(copy)
        for k, x, y in marks:
            if panel is full:
                if k in sites:
                    point = locate(519000 + .723*(x-97), 4111000 - .723*(y-186))
                    assert np.allclose(point, [float(sites[k]["Lon"]), float(sites[k]["Lat"])],
                                       atol=5.1e-8, rtol=0)
                x, y = x + 201*6, y + 243*6
            elif k in sites:
                point = (15 + (x - 203 + 5*(y-43)/819)/1550, 37.7 - (y-371)/1545)
                assert np.allclose(point, [float(sites[k]["Lon"]), float(sites[k]["Lat"])],
                                   atol=8/1545, rtol=0)  # One symbol radius.
            box = x-50, y-50, x+50, y+50
            card = panel.crop(box).resize((500, 500), Image.Resampling.NEAREST)
            card.save(output / (k + ".png"))
            draw.ellipse((x-10, y-10, x+10, y+10), outline="magenta", width=2)
            side = -1 if k in {"OPR-S11", "OPR-S17"} else 1
            end = x + 75*side, y + (50 if k in {"OPR-S11", "OPR-S10"} else -50)
            draw.line(((x+9*side, y), end), fill="magenta", width=2)
            draw.text(end, k, fill="black", stroke_width=2, stroke_fill="white",
                      anchor="lm" if side == 1 else "rm")
        copy.save(output / (name + "-indexed.png"))


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv) == 5:
        core_maps(Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[2]))
