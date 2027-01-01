"""Replay the site picks. Supply the three local PDFs and a private output directory."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer


HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def replay(pdf_paths, output):
    import fitz
    from PIL import Image, ImageDraw

    manifest = json.loads((HERE / "provenance.json").read_text())
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((HERE.parents[1] / name).read_bytes()).hexdigest() == digest, name
    output.mkdir(parents=True, exist_ok=True)
    forward = Transformer.from_crs(4326, 6676, always_xy=True)
    data = read(HERE.parents[1] / "inputs/fuji-su-7-reported.csv")
    reported = {row["EvidenceID"]: row for row in data}
    mapped = set()
    sheets = [
        ("A", "10.9795/bullgsj.71.517", "fig53", 60, None, None),
        ("B", "10.9795/bullgsj.62.405", "fig5", 7, 5, (56, 612, 297, 744)),
        ("K", "10.18940/kazan.43.5_349", "fig2", 3, 3, (52, 66, 451, 352)),
    ]
    for pdf, (name, doi, key, page, scale, clip) in zip(pdf_paths, sheets, strict=True):
        assert hashlib.sha256(pdf.read_bytes()).hexdigest() == manifest["source_sha256"][doi]
        with fitz.open(stream=pdf.read_bytes(), filetype="pdf") as doc:
            if name == "A":
                pix = fitz.Pixmap(fitz.csRGB, fitz.Pixmap(doc, 371))
            else:
                pix = doc[page].get_pixmap(matrix=fitz.Matrix(scale, scale), clip=fitz.Rect(clip))
            original = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            marked = original.copy()
            draw = ImageDraw.Draw(marked)
            if name == "K":
                column = doc[4].get_pixmap(matrix=fitz.Matrix(3, 3), clip=fitz.Rect(81, 60, 418, 490))
                column.save(output / "columns.png")
                picks = read(HERE / "koyama.csv")
            else:
                picks = [r for r in read(HERE / "maps.csv") if r["Mark"].startswith(name)]
        matrix = np.array(manifest["registration"][key])
        for row in picks:
            label = name + row["Loc"] if name == "K" else row["Mark"]
            x, y = float(row["x"]), float(row["y"])
            en = np.linalg.solve(matrix[:2].T, [x, y] - matrix[2])
            coord = forward.transform(*en, direction="INVERSE")
            assert tuple(round(v, 5) for v in coord) == (float(row["Lon"]), float(row["Lat"])), label
            site = row["SectionID"]
            if label == "A05" or site.startswith("FJK98-"):
                obs = reported[site]
                assert row["Lon"] == obs["Lon"] and row["Lat"] == obs["Lat"]
                width = float(row.get("reread_cm") or row["Checked_cm"])
                if name == "K":
                    pixels = float(row["Column_base_y"]) - float(row["Column_top_y"])
                    assert round(pixels * 200 / (1233 - 1077)) == width
                assert width == float(obs["Thickness"])
                mapped.add(site)
            draw.ellipse((x-6, y-6, x+6, y+6), outline="red", width=2)
            draw.text((x+5, y-16), label, fill="red", stroke_width=1, stroke_fill="white")
            crop = original.crop((int(x)-64, int(y)-38, int(x)+64, int(y)+38))
            crop.resize((384, 228), Image.Resampling.NEAREST).save(output / (label + ".png"))
        original.save(output / (name + "-original.png"))
        marked.save(output / (name + "-check.png"))
    assert mapped == {k for k in reported if not k.startswith("FJ702-")}
    print(f"Verified {len(mapped)} map-derived observations and all three registrations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", type=Path, nargs=3, help="Yamamoto 2020, Yamamoto 2011, Koyama 1998")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.pdfs, args.output)
