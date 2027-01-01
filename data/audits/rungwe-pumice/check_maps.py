"""Replay the two RP figures locally. Keep the derived images with the papers."""

import csv
import hashlib
import io
import json
import sys
from html import escape
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "provenance.json").read_text())


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def positions():
    controls = rows(HERE / "controls.csv")
    axes = []
    for pair in ("NS", "WE"):
        train = [r for r in controls if r["edge"] in pair and r["use"] == "fit"]
        basis = [[float(r["x"]), float(r["y"]), 1] for r in train]
        angles = [float(r["degree"]) for r in train]
        axes.append(np.linalg.lstsq(basis, angles, rcond=None)[0])
    np.testing.assert_allclose(axes, META["registration"]["fig11"], atol=1e-12)
    for point in controls:
        direction = int(point["edge"] in "WE")
        observed = axes[direction] @ [float(point["x"]), float(point["y"]), 1]
        assert abs(observed - float(point["degree"])) < .00031
    return np.array(axes)


def audit(marks):
    for name, digest in META["files"].items():
        assert hashlib.sha256((HERE.parents[1] / name).read_bytes()).hexdigest() == digest
    phases = rows(HERE.parents[1] / "inputs/rungwe-pumice-phases.csv")
    by_id = {r["SectionID"]: r for r in phases}
    axes = positions()
    np.testing.assert_array_equal(np.round(axes @ [*META["registration"]["triangle"], 1], 5),
                                  META["vent_lonlat"])
    for m in marks:
        xy = np.round(axes @ [int(m["x"]), int(m["y"]), 1], 5)
        np.testing.assert_array_equal(xy, [float(m["map_lon"]), float(m["map_lat"])])
        if m["decision"] == "withhold":
            assert not m["SectionID"]
            continue
        row = by_id.pop(m["SectionID"])
        if row["SectionID"] == "KF176":
            xy = [33.71692774, -9.205386025]  # EarthChem, both sample sheets
        np.testing.assert_array_equal(xy, [float(row["Lon"]), float(row["Lat"])])
        lower = m["check_cm"].startswith("+")
        assert row["Kind"] == m["decision"] == ("lower_limit" if lower else "measurement")
        assert row["SectionCompleteness"] == ("partial" if lower else "complete")
        assert row["ThicknessCompleteness"] == ("minimum" if lower else "complete")
        assert row["Phases"] == "ALL" and row["SequenceScope"] == "cumulative_all"
        assert (row["Limit_cm"] if lower else row["Thickness"]) == m["check_cm"].lstrip("+")
    assert len(phases) == META["rows_fitted"] and not by_id


def figure(path, doi, page, xref):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == META["source_sha256"][doi]
    with fitz.open(path) as doc:
        assert xref in [im[0] for im in doc[page].get_images()]
        return Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")


def review(out, marks, current, earlier):
    out.mkdir(exist_ok=True, parents=True)
    current.save(out / "raw.png")
    earlier.save(out / "original.png")
    scale = 10
    sheet = current.resize(tuple(n * scale for n in current.size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(sheet)
    links, cards = [], []
    for m in marks:
        x, y = int(m["x"]), int(m["y"])
        key = m["Mark"]
        cx, cy = (x + .5) * scale, (y + .5) * scale
        color = "orange" if not m["SectionID"] else "cyan"
        draw.ellipse((cx-16, cy-16, cx+16, cy+16), outline=color, width=2)
        draw.text((cx, cy), str(int(key[2:])), fill=color, anchor="mm",
                  stroke_width=2, stroke_fill="black")
        links.append(f'<area shape="circle" coords="{int(cx)},{int(cy)},15" href="#{key}">')
        for prefix, image, ratio in [("later", current, 1), ("first", earlier, .545)]:
            box = tuple(round(v * ratio) for v in (x-44, y-32, x+45, y+33))
            crop = image.crop(box).resize((534, 390), Image.Resampling.NEAREST)
            crop.save(out / f"{prefix}-{key}.png")
        cards.append(f'<h3 id="{key}"><a href="#map">{key}</a> ({x}, {y}) '
                     f'{m["first_cm"]} → {m["check_cm"]} cm · {m["decision"]}</h3>'
                     f'<p>{escape(m["reason"])}</p><img src="later-{key}.png"> '
                     f'<img src="first-{key}.png">')
    sheet.save(out / "numbered.png")
    (out / "index.html").write_text(
        '<meta charset="utf-8"><title>RP field check</title>'
        '<a href="raw.png">Fig. 11</a> · <a href="original.png">Fig. 3</a>'
        '<p>Choose a number to compare Fig. 11 (left) with the vicinity in Fig. 3a (right).</p>'
        '<img id="map" src="numbered.png" usemap="#stations"><map name="stations">'
        + "".join(links) + "</map>" + "".join(cards), encoding="utf8")


if __name__ == "__main__":
    records = rows(HERE / "marks.csv")
    audit(records)
    if len(sys.argv) > 1:
        paper12, paper11, directory = map(Path, sys.argv[1:])
        review(directory, records,
               figure(paper12, "10.1016/j.jafrearsci.2011.11.005", 13, 49),
               figure(paper11, "10.1007/s00445-011-0486-8", 4, 86))
    print(len(records), "marks checked,", META["rows_fitted"], "sections")
