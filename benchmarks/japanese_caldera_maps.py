"""Publish the numbered map readings beside their unmarked source pixels."""
import json
from math import ceil

from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont

from benchmarks.japanese_caldera_airfall import ROOT, SOURCE, read_csv
from benchmarks.source_fixtures import plate_links

INK = "#173340"
MARK = "#a72855"
FONT = findfont("DejaVu Sans")


def mark(draw, x, y, radius=10):
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=MARK, width=2)


def review(slug, image_name, candidates, crop, prefix, index="README.md", review_link=""):
    home = ROOT / "data/audits" / slug / "figures"
    home.mkdir(exist_ok=True)
    with Image.open(SOURCE / slug / image_name) as original:
        original = original.convert("RGB")
    view = original.crop(crop)
    view = view.resize((view.width*2, view.height*2))
    pen = ImageDraw.Draw(view)
    font = ImageFont.truetype(FONT, 16)
    placed = []
    for number, (key, x, y, label, decision) in enumerate(candidates, 1):
        cx, cy = round((x-crop[0])*2), round((y-crop[1])*2)
        mark(pen, cx, cy, 11)
        offsets = [(10,-21),(12,5),(-30,-20),(-32,8),(4,-42),(5,25),(-55,-5),(29,-4),(0,43),(10,-59)]
        for dx, dy in offsets:
            box = pen.textbbox((cx+dx,cy+dy), str(number), font=font, stroke_width=2)
            if not any(box[0]<b[2]+2 and box[2]>b[0]-2 and box[1]<b[3]+2 and box[3]>b[1]-2 for b in placed):
                break
        placed.append(box)
        pen.line((cx+2,cy-9,(box[0]+box[2])/2,box[3]), fill=MARK,width=2)
        pen.text((cx+dx,cy+dy),str(number),font=font,fill=MARK,stroke_width=2,stroke_fill="white")
    view.save(home / f"{prefix}-numbered.png", optimize=True)
    lines = ["# Field-map readings", "", f"[Original pixels](../../../sources/{slug}/{image_name}) · "
             f"[Numbered full map]({prefix}-numbered.png){review_link}", "",
             "| Number | Source ID | Reading or station | Decision | Close-up |",
             "|---:|---|---|---|---|"]
    card_w, card_h = 360, 256
    for first in range(0, len(candidates), 12):
        group = candidates[first:first+12]
        name = f"{prefix}-{first+1:02d}-{first+len(group):02d}.png"
        page = Image.new("RGB", (card_w*3, card_h*ceil(len(group)/3)), "white")
        draw = ImageDraw.Draw(page)
        for j, (key, x, y, label, decision) in enumerate(group):
            col, row = j%3*card_w, j//3*card_h
            cut = original.crop((round(x)-68, round(y)-40, round(x)+68, round(y)+40))
            cut = cut.resize((340,200),Image.Resampling.LANCZOS)
            page.paste(cut,(col+10,row+42))
            mark(draw, col+180, row+142, 14)
            draw.text((col+10,row+8),f"{first+j+1:02d}  {key}   {label}",font=font,fill=INK)
            lines.append(f"| {first+j+1} | {key} | {label} | {decision} | [View]({name}) |")
        page.save(home/name, optimize=True)
    (home/index).write_text(plate_links(home, "\n".join(lines)+"\n"), encoding="utf-8")


def yamagata_maps():
    slug = "shikotsu-1"
    folder = SOURCE / slug
    audit = ROOT / "data/audits" / slug
    stations = {r["id"]: r for r in read_csv(audit / "localities.csv")}
    selections = read_csv(folder / "yamagata-pixels.csv")
    candidates = [(r["id"], float(r["x_px"]), float(r["y_px"]),
                   (r["printed_cm"] or r["candidate_reading"]) + " cm", stations[r["id"]]["decision"])
                  for r in selections]
    review(slug, "yamagata-fig4.png", candidates, (0,0,966,688), "yamagata", "yamagata.md",
           " · [Seven reviewed readings and site decisions](../yamagata-review.md)")

    evidence = folder / "yamagata-review"
    receipt = json.loads((evidence / "registration.json").read_text())
    native = Image.open(evidence / "fig4-native.png").convert("RGB")
    screenshot = Image.open(evidence / "reviewer-crop.png").convert("RGB")
    original = Image.open(folder / "yamagata-fig4.png").convert("RGB")
    plates = audit / "figures"
    font = ImageFont.truetype(FONT, 18)
    cards = Image.new("RGB", (760, 4 * 190), "white")
    draw = ImageDraw.Draw(cards)
    lookup = {row["id"]: row for row in selections}
    for index, key in enumerate(receipt["reviewed_ids"]):
        row = lookup[key]
        ox, oy = receipt["map_to_native_crop"]["offset_xy"]
        sx, sy = receipt["map_to_native_crop"]["scale_xy"]
        x, y = round(ox + sx*float(row["x_px"])), round(oy + sy*float(row["y_px"]))
        tile = native.crop((x-40, y-16, x+46, y+17)).resize((344, 132), Image.Resampling.NEAREST)
        left, top = (index % 2) * 380 + 17, (index // 2) * 190 + 6
        draw.text((left, top), f"{key}   {row['printed_cm']} cm", font=font, fill=INK)
        cards.paste(tile, (left, top+36))
        # The two margin ticks identify the marker without covering ink.
        draw.line((left+162, top+27, left+162, top+34), fill=MARK, width=2)
        draw.line((left-9, top+102, left-2, top+102), fill=MARK, width=2)
    draw.text((397, 576), "Submitted 35 cm pick", font=font, fill=INK)
    cards.paste(screenshot.crop((110, 120, 325, 260)), (425, 605))
    cards.save(plates / "yamagata-reviewed-readings.png", optimize=True)

    sx, sy = receipt["screenshot_to_map"]["scale_xy"]
    ox, oy = receipt["screenshot_to_map"]["offset_xy"]
    transform = (sx, 0, ox + (1-sx)/2, 0, sy, oy + (1-sy)/2)
    aligned = original.transform(screenshot.size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)
    overlay = aligned.copy()
    x, y = receipt["green_dot_centroid"]
    ImageDraw.Draw(overlay).ellipse((x-13, y-13, x+13, y+13), outline=MARK, width=2)
    comparison = Image.new("RGB", (3*screenshot.width, screenshot.height+34), "white")
    titles = ImageDraw.Draw(comparison)
    for i, (label, panel) in enumerate((("Submitted crop", screenshot), ("Original figure", aligned),
                                        ("Reviewed marker", overlay))):
        titles.text((i*screenshot.width+9, 5), label, font=font, fill=INK)
        comparison.paste(panel, (i*screenshot.width, 34))
    comparison.save(plates / "yamagata-129-registration.png", optimize=True)


def second_review():
    yamagata_maps()
    slug = "shikotsu-1"
    folder = SOURCE / slug
    audit = ROOT / "data/audits" / slug
    stations = {r["id"]: r for r in read_csv(audit / "localities.csv")}
    local = read_csv(folder / "local-map-stations.csv")
    for name, filename, bounds, prefix in [
            ("Oka Fig. 3", "oka-fig3.png", (0,0,900,640), "oka"),
            ("HEPCO p. 268", "tomari-p268.png", (0,0,595,690), "tomari")]:
        picks = [(r["id"], float(r["x_px"]), float(r["y_px"]), r["id"], stations[r["id"]]["decision"])
                 for r in local if r["map"] == name]
        review(slug, filename, picks, bounds, prefix, prefix + ".md")
    pick = [("KIM-MINA", 237, 443, "v-12 core", stations["KIM-MINA"]["decision"])]
    review(slug, "kimura-fig1.png", pick, (0,0,492,736), "kimura", "kimura.md")
    slug = "aira-osumi"
    points = read_csv(SOURCE / slug / "fukushima-pixels.csv")
    picks = [(r["id"], float(r["x_px"]), float(r["y_px"]), r["printed_cm"] + " cm",
              r["reason"] or "Use separately identified Ōsumi fall layers.") for r in points]
    review(slug, "fukushima-fig8.png", picks, (0,0,776,1041), "fukushima", "fukushima.md")
    picks = [(r["id"], float(r["x_px"]), float(r["y_px"]), r["printed_cm"] + " cm", r["reason"])
             for r in read_csv(SOURCE / slug / "nagaoka-pixels.csv")]
    review(slug, "nagaoka-fig17.png", picks, (0,0,1080,1050), "nagaoka", "nagaoka.md")
    for r in read_csv(SOURCE / slug / "historical-positions.csv"):
        prefix = r["id"].lower()
        picks = [(r["id"], float(r["x_px"]), float(r["y_px"]), "locality proxy", r["description"])]
        review(slug, r["image"], picks, (0,0,256,256), prefix, prefix + ".md")


def main():
    slug = "aira-osumi"
    candidates = []
    for r in read_csv(SOURCE/slug/"map-readings.csv"):
        decision = "Use field point" if not r["gsj_match"] else f"Represented at {r['gsj_match']}"
        candidates.append((r["id"],int(r["x_px"]),int(r["y_px"]),r["printed_cm"]+" cm",decision))
    review(slug, "kobayashi-fig3.png", candidates, (133,180,970,894), "kobayashi")
    slug = "shikotsu-1"
    candidates = []
    for r in read_csv(SOURCE/slug/"md179-position.csv"):
        candidates.append((r["site"],float(r["x_px"]),float(r["y_px"]),r["site"][-4:],r["role"]))
    review(slug, "kakuwa-fig1b.png", candidates, (0,0,490,630), "md179")
    second_review()


if __name__ == "__main__":
    main()
