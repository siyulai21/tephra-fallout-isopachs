"""Read the seven GSJ map panels and generate a visual check for every field mark."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.pacific_fuji_east import frame_id, sources as east_sources, verify_papers
from benchmarks.pacific_fuji_osawa import pixels, sources as west_sources, verify_artwork
from benchmarks.pacific_fuji_sources import FOLDER
from benchmarks.pacific_fuji_visual import face

OUT = FOLDER / "plate-review"
PANELS = {
    "YA14": ("Ōsawa", 21, "YA14", "Yamamoto (2014), GSJ OFR 606"),
    "TA16": ("Ōsawa", 10, "TA16", "Takada et al. (2016), Geological Map of Fuji Volcano"),
    "YA20": ("Ōsawa", 16, "YA20", "Yamamoto et al. (2020)"),
    "F11": ("S-22", 11, "TA16", "Takada et al. (2016), Geological Map of Fuji Volcano"),
    "F31": ("S-18", 31, "YA20", "Yamamoto et al. (2020)"),
    "F32": ("S-19", 32, "YA20", "Yamamoto et al. (2020)"),
    "F38": ("S-22", 38, "YA20", "Yamamoto et al. (2020)"),
}
RUBY = (185, 17, 39)
NAVY = (3, 64, 102)
WIDTH, HEIGHT = 31, 16


def surveys():
    """Use the authenticated survey transcripts and check each link to the ledgers."""
    west, source_west = west_sources()
    east, source_east = east_sources()
    if Counter(r["id"][:4] for r in west) != {"YA14": 57, "YA20": 88}:
        raise ValueError("Changed Ōsawa plate inventory")
    if Counter(frame_id(r) for r in east) != {"F11": 45, "F31": 64, "F32": 14, "F38": 97}:
        raise ValueError("Changed eastern plate inventory")
    for items, audit in ((west, "fuji-osawa"), (east, "fuji-s18/east-review")):
        table = read_csv(ROOT / "data/audits" / audit / "map-checks.csv")
        by_id = {r["id"]: r for r in table}
        if len(items) != len(table) or len(items) != len(by_id):
            raise ValueError("Missing map check")
        for item in items:
            row = by_id[item["id"]]
            if not item.items() <= row.items():
                raise ValueError(f"Review {item['id']} in {audit}")
    specs = {**source_west["artwork"], **source_east["artwork"]}
    for panel in PANELS:
        if panel in source_west["artwork"]:
            tag = "YA14" if panel == "TA16" else panel
            marks = [m for m in west if m["id"].startswith(tag+"-")]
        else:
            marks = [m for m in east if frame_id(m) == panel]
        yield panel, specs[panel], marks


def original(path, spec):
    ref = json.loads((FOLDER / "upstream.json").read_bytes())["literature"][spec["citation"]]
    if sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError(f"Wrong edition at {path}")
    with TemporaryDirectory() as temp:
        page = str(spec["page_pdf"])
        subprocess.run(["pdfimages", "-png", "-f", page, "-l", page, str(path), str(Path(temp) / "panel")],
                       check=True)
        return Image.open(Path(temp) / f"panel-{spec.get('image_index', 0):03d}.png").convert("L")


def badge_positions(image, marks):
    """Prefer unprinted areas and reserve the original dot and surrounding ring."""
    intensity = np.asarray(image)
    # Black text on white labels takes priority over pale relief shading.
    ink = 200*(intensity < 103).astype(np.int32)+(intensity < 166).astype(np.int32)
    xys = np.array([pixels(r) for r in marks])
    # A summed-area table scores a proposed label without copying the whole map.
    integ = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    grid = np.zeros_like(ink, dtype=bool)
    for x, y in xys.astype(int):
        grid[max(y-9, 0):y+10, max(x-9, 0):x+10] = True
    distances = np.linalg.norm(xys[:, None]-xys[None, :], axis=-1)
    ordered = np.argsort(-np.sum(distances < 64, axis=0), kind="stable")
    offsets = []
    for d in range(16, 101, 4):
        for i in range(32):
            angle = math.tau*i/32
            offsets.append((d, round(d*math.cos(angle)), round(d*math.sin(angle))))
    result = {}
    for i in ordered:
        x, y = xys[i].astype(int)
        winner = None
        for d, dx, dy in offsets:
            if winner is not None and d > winner[0]:
                break
            a, b = x+dx-WIDTH//2, y+dy-HEIGHT//2
            c, e = a+WIDTH, b+HEIGHT
            if a < 2 or b < 2 or c >= image.width-2 or e >= image.height-2:
                continue
            if grid[b-2:e+2, a-2:c+2].any():
                continue
            score = d+.04*(integ[e, c]-integ[b, c]-integ[e, a]+integ[b, a])
            if winner is None or score < winner[0]:
                winner = score, a, b, c, e
        if winner is None:
            raise ValueError(f"Cannot place label at {x, y}")
        _, a, b, c, e = winner
        grid[b:e, a:c] = True
        result[marks[i]["id"]] = list(map(int, (a, b, c, e)))
    return result


def ring(draw, x, y, radius):
    for half, ink, w in [(radius+1, "white", 4), (radius, RUBY, 2)]:
        draw.ellipse((x-half, y-half, x+half, y+half), outline=ink, width=w)


def numbered(image, marks, boxes):
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    for row in marks:
        x, y = pixels(row)
        a, b, c, e = boxes[row["id"]]
        cx, cy = (a+c)//2, (b+e)//2
        az = math.atan2(cy-y, cx-x)
        xx, yy = int(x+7*math.cos(az)), int(y+7*math.sin(az))
        draw.line((xx, yy, cx, cy), width=3, fill="white")
        draw.line((xx, yy, cx, cy), width=1, fill=NAVY)
    for row in marks:
        x, y = map(int, pixels(row))
        ring(draw, x, y, 7)
        a, b, c, e = boxes[row["id"]]
        draw.rounded_rectangle((a, b, c-1, e-1), radius=3, fill=NAVY)
        draw.text(((a+c)//2, (b+e)//2-1), row["id"][-3:], font=face(12, True), fill="white", anchor="mm")
    return out


def reading(image, panel, row):
    """Pair two identically scaled crops. Only the right one has a pointer."""
    x, y = map(int, pixels(row))
    left, top = x-73, y-48
    crop = ImageOps.expand(image, border=76, fill=255).crop((left+76, top+76, left+223, top+173))
    view = crop.resize((441, 291), Image.Resampling.NEAREST)
    out = Image.new("RGB", (930, 383), "#f4f6f8")
    draw = ImageDraw.Draw(out)
    out.paste(view, (16, 47))
    out.paste(view, (473, 47))
    ring(draw, 473+3*73+1, 47+3*48+1, 20)
    unit, fig, code, _ = PANELS[panel]
    text = f"{row['id']}     {unit}     {row['label_cm']} cm"
    draw.text((16, 10), text, font=face(20, True), fill=NAVY)
    draw.text((914, 12), f"{code}   Fig. {fig}     x {row['x_px']}    y {row['y_px']}",
              font=face(17, False), fill=NAVY, anchor="ra")
    paired = "OFR 702 Loc. "+row["loc_702"] if row["loc_702"] else "No unique OFR 702 match"
    draw.text((16, 349), f"GSJ / AIST     3× native pixels     {row['pick']}", font=face(16, False), fill=NAVY)
    draw.text((914, 349), f"{paired}     {row['status']}", font=face(16, True), fill=NAVY, anchor="ra")
    return out


def index(panel, spec, marks):
    unit, number, _, author = PANELS[panel]
    ref = json.loads((FOLDER / "upstream.json").read_bytes())["literature"][spec["citation"]]
    link = ref.get("url") or ref["doi"]
    audit = "fuji-osawa" if unit == "Ōsawa" else "fuji-s18/east-review"
    archive = "https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive"
    lines = [
        f"# {unit} field marks in {author}, Fig. {number}", "",
        f"[Original article and legend]({link}) · PDF p. {spec['page_pdf']} · "
        f"[Unmarked panel]({archive if panel == 'TA16' else 'original.png'}) · "
        f"[Numbered panel]({archive if panel == 'TA16' else 'numbered.png'}) · "
        f"[Position checks](../../../../audits/{audit}/map-checks.csv) · [All panels](../README.md)", "",
        "Each link opens a pair of enlargements. The number on the overview is the last three digits of the ID. "
        "All labelled point readings are thickness in cm. A dash means that the station match remains open. "
        "The map alone cannot establish independence or primary preservation.", "",
    ]
    if panel == "TA16":
        lines.extend(["This is a reprint of the [2014 plate](../YA14/README.md). The IDs are shared.", ""])
    if panel == "F32":
        lines.extend(["This S-19 panel tests the location of the Kōfuji section. It adds no S-18 observations.", ""])
    lines.extend(["| Reading card | x, y in pixels | cm | OFR 702 | Interpretation |",
                  "|---|---|---:|---:|---|"])
    for r in marks:
        decision = r["review"] or "Matches the table. Count no additional observation."
        decision = decision.replace("|", r"\|").replace("\n", " ")
        lines.append(f"| [{r['id']}]({r['id']}.png) | {r['x_px']}, {r['y_px']} | {r['label_cm']} "
                     f"| {r['loc_702'] or '—'} | {decision} |")
    return ("\n".join(lines)+"\n").encode()


def encode(image):
    stream = BytesIO()
    image.save(stream, format="PNG", compress_level=6)
    return stream.getvalue()


def generate(panel, spec, marks, image):
    if list(image.size) != spec["dimensions_px"] or sha256(image.tobytes()).hexdigest() != spec["luminance_sha256"]:
        raise ValueError(f"Changed source image {panel}")
    if any(image.getpixel(tuple(map(int, pixels(r)))) >= 110 for r in marks):
        raise ValueError(f"Missing dot in {panel}")
    boxes = badge_positions(image, marks)
    yield "README.md", index(panel, spec, marks)
    yield "original.png", encode(image)
    yield "numbered.png", encode(numbered(image, marks, boxes))
    yield "labels.json", json_bytes(boxes)
    for r in marks:
        yield r["id"]+".png", encode(reading(image, panel, r))


def run(out, papers, verify):
    if papers:
        verify_artwork(papers)
        verify_papers(papers)
    hashes = {}
    for panel, spec, marks in surveys():
        path = out / panel
        if papers:
            image = original(papers[PANELS[panel][2]], spec)
        else:
            image = Image.open(path / "original.png").convert("L")
        for name, data in generate(panel, spec, marks, image):
            file = path / name
            hashes[panel+"/"+name] = sha256(data).hexdigest()
            if verify:
                if file.read_bytes() != data:
                    raise ValueError(f"Check {file}")
            else:
                path.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
        print(panel, len(marks), "field marks", flush=True)
    receipt = out / "digests.json"
    if verify:
        if json_bytes(hashes) != receipt.read_bytes():
            raise ValueError("Plate inventory changed")
    else:
        receipt.write_bytes(json_bytes(hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="append", nargs=2, metavar=("CODE", "PDF"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    papers = {k: Path(v) for k, v in args.paper or []}
    if papers and set(papers) != {"YA14", "TA16", "YA20"}:
        parser.error("Supply all three original papers")
    run(args.out, papers, args.verify)


if __name__ == "__main__":
    main()
