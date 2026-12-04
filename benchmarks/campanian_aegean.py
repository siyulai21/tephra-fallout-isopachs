"""Replay the seven CI sample selections in Aksu et al. (2008), Figure 3."""
import argparse
import csv
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageDraw

from benchmarks.sakurajima_satsuma import csv_bytes

AUDIT = Path(__file__).resolve().parents[1] / "data/audits/Campanian-Ignimbrite/occurrence-review"
FIGURE = AUDIT / "aegean"
TICKS = (81, 435)  # Rows for the labeled 0 m and 11 m ticks in the original JPEG.


def envelope(top, base, edge_pixels):
    cm_per_pixel = 1100 / (TICKS[1] - TICKS[0])
    return (floor(max(0, base - top - 2 * edge_pixels) * cm_per_pixel),
            ceil((base - top + 2 * edge_pixels) * cm_per_pixel))


def selections():
    with (FIGURE / "selections.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def limits():
    rows = []
    for record in selections():
        top, base = int(record["top_y"]), int(record["base_y"])
        lower, upper = envelope(top, base, 1)
        weak_lower, weak_upper = envelope(top, base, 2)
        rows.append(dict(id=record["id"], action=record["action"], top_y=top, base_y=base,
                         tick_0m_y=TICKS[0], tick_11m_y=TICKS[1], lower_cm=lower, upper_cm=upper,
                         wider_lower_cm=weak_lower, wider_upper_cm=weak_upper))
    return rows


def render():
    source = Image.open(FIGURE / "figure3.jpg").convert("RGB")
    if source.size != (669, 456):
        raise ValueError("Unexpected Fig. 3 dimensions")
    # Keep the source band visible between the two colored brackets.
    plate = source.resize((source.width * 2, source.height * 2), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(plate)
    for record in selections():
        x, top, base = (int(record[k]) for k in ("x", "top_y", "base_y"))
        color = "#006b68" if record["action"] == "control" else "#b52838"
        left = (x - 11) * 2
        draw.line((left, top * 2, left, base * 2), fill=color, width=2)
        for y in (top, base):
            draw.line((left, 2*y, left + 6, 2*y), fill=color, width=2)
        center = (left - 11, top * 2)
        draw.ellipse((center[0]-8,center[1]-8,center[0]+8,center[1]+8), fill=color)
        draw.text(center, record["number"], fill="white", anchor="mm")
        box = (x - 17, top - 13, x + 32, base + 13)
        detail = source.crop(box).resize(((box[2]-box[0])*5, (box[3]-box[1])*5), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (detail.width, detail.height + 29), "white")
        canvas.paste(detail, (0, 29))
        d = ImageDraw.Draw(canvas)
        d.text((6, 8), record["number"] + ". " + record["label"], fill=color)
        for y in (top, base):
            yy = 29 + (y-box[1])*5 + 2
            d.line((7, yy, 49, yy), fill=color, width=2)
        canvas.save(FIGURE / (record["number"] + ".png"))
    plate.save(FIGURE / "numbered.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = limits()
    payload = csv_bytes(list(rows[0]), rows)
    file = AUDIT / "field-aegean-bounds.csv"
    if args.verify:
        assert file.read_bytes() == payload
        with (AUDIT / "field-records.csv").open(newline="") as stream:
            records = {r["id"]: r for r in csv.DictReader(stream)}
        for row in rows:
            rec = records[row["id"]]
            if row["action"] == "control":
                assert row["lower_cm"] <= float(rec["value_cm"]) <= row["upper_cm"]
            elif row["action"] == "upper_limit":
                assert rec["kind"] == "upper_limit" and row["lower_cm"] == 0
                assert float(rec["value_cm"]) == row["upper_cm"]
            else:
                assert rec["kind"] == "interval"
                assert (float(rec["value_cm"]), float(rec["upper_cm"])) == (row["lower_cm"], row["upper_cm"])
        for filename in ["numbered.png", *(r["number"] + ".png" for r in selections())]:
            Image.open(FIGURE / filename).verify()
    else:
        file.write_bytes(payload)
        render()


if __name__ == "__main__":
    main()
