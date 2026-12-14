"""Optional, private review of the native Alfano (2011) maps.

Requires PyMuPDF 1.26.6. This standalone script does not need the model.
The factual tables are public. Keep original artwork and local crops private.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "data/sources/chaiten-2008"
FIVE = ("Alfano-5-markers.csv", "Alfano-5-labels.csv", "Alfano-5-leaders.csv")


def read(name):
    with (SOURCE / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(file, identifier):
    edition = next(row for row in read("originals.csv") if row["id"] == identifier)
    if sha256(file.read_bytes()).hexdigest() != edition["sha256"]:
        raise ValueError(f"Different edition of {identifier}")


def centre(rect):
    return (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2


def geo_panel(x, y):
    if y < 422:
        return "a"
    if y >= 596:
        return None
    return "b" if x < 337 else "c"


def vector_labels(page):
    # Data labels use regular black Times. Bold red text is for contours.
    # A and C have 8.1 pt numbers and B has 10.1 pt, as does its scale bar.
    labels = {k: [] for k in "abc"}
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                if span["color"] != 197379 or span["font"] != "Times-Roman":
                    continue
                for char in span["chars"]:
                    x, y = char["origin"]
                    panel = geo_panel(x, y)
                    if (not panel or char["c"] == " " or span["size"] >= (10.4 if panel == "b" else 9)
                            or (panel == "b" and x < 145 and y > 582)):
                        continue
                    entries = labels[panel]
                    left, _, right, _ = char["bbox"]
                    if entries and abs(y - entries[-1]["y"]) < .1 and abs(left - entries[-1]["right"]) < .5:
                        entries[-1]["text"] += char["c"]
                        entries[-1]["right"] = right
                    else:
                        entries.append(dict(id=f"{panel}{len(entries) + 1}", text=char["c"], x=x, y=y, right=right))
    for entries in labels.values():
        for r in entries:
            float(r["text"])  # fail on unexpected units or an unseparated pair
            yield dict(id=r["id"], label_cm=r["text"], x=round(r["x"], 5), y=round(r["y"], 5),
                       right=round(r["right"], 5))


def vector_symbols(page):
    dots, leaders = [], []
    for i, d in enumerate(page.get_drawings(), 1):
        x, y = centre(d["rect"])
        panel = geo_panel(x, y)
        if not panel:
            continue
        if d["type"] == "f" and len(d["items"]) == 4:
            color = tuple(round(v, 2) for v in d["fill"])
            if color == (.14, .12, .13):
                shape = "diamond"
            elif color == (.01, .01, .01):
                shape = "circle"
            else:
                continue
            if any(it[0] != ("l" if shape == "diamond" else "c") for it in d["items"]):
                raise ValueError(f"Unexpected shape in path {i}")
            dots.append(dict(index=i, panel=panel, shape=shape, x=round(x, 5), y=round(y, 5),
                             width=round(d["rect"].width, 4), height=round(d["rect"].height, 4)))
        if 401 <= i <= 444:
            for j, (shape, a, b) in enumerate(d["items"], 1):
                if shape != "l":
                    raise ValueError(f"Changed line segment in path {i}")
                leaders.append(dict(segment=f"{i}.{j}", x1=round(a.x, 4), y1=round(a.y, 4),
                                    x2=round(b.x, 4), y2=round(b.y, 4)))
    return dots, leaders


def vector_locations(page, rectangle):
    stations = {int(r["path_index"]): r["station"] for r in read("Alfano-1.csv")}
    classes = {23: "purple", 2: "green", 63: "orange", 1: "black"}
    for i, d in enumerate(page.get_drawings(), 1):
        if d["type"] != "f" or len(d["items"]) != 4:
            continue
        color = classes.get(round(100 * d["fill"][0]))
        if color is None:
            continue
        x, y = centre(d["rect"])
        yield dict(station=stations[i], path_index=i, colour=color,
                   x=round((x - rectangle.x0) * 615 / rectangle.width, 5),
                   y=round((y - rectangle.y0) * 868 / rectangle.height, 5),
                   width_px=round(d["rect"].width * 615 / rectangle.width, 5),
                   height_px=round(d["rect"].height * 868 / rectangle.height, 5))


def phase_records(page, first_stations):
    """Register all 108 phase symbols to the original traverse path order.

    The coloured vectors in Fig. 4 reproduce the station blocks in Fig. 1.
    Label and leader associations below are manual and map-specific.
    """
    order = {r["path_index"]: r["station"] for r in first_stations}
    blocks = {
        132: (62, 10, "a"), 152: (73, 20, "a"), 11: (42, 18, "b"),
        36: (18, 21, "b"), 72: (42, 18, "c"), 92: (18, 21, "c"),
    }
    # Extract station labels in PDF text order within each panel.
    labels = {k: [] for k in "abc"}
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                if span["font"] != "Times-Roman":
                    continue
                for char in span["chars"]:
                    x, y = char["origin"]
                    if 180 < x < 298 and 230 < y < 387 and span["color"] in (0, 10427680):
                        panel = "a"
                    elif span["color"] in (18688, 1442210):
                        panel = "b" if y < 387 else "c"
                    else:
                        continue
                    entries = labels[panel]
                    left, _, right, _ = char["bbox"]
                    if entries and abs(y - entries[-1][2]) < .1 and abs(left - entries[-1][3]) < .5:
                        entries[-1][0] += char["c"]
                        entries[-1][3] = right
                    elif char["c"] != " ":
                        entries.append([char["c"], x, y, right])
    if [len(v) for v in labels.values()] != [30, 10, 31]:
        raise ValueError("Different Fig. 4 station labels")
    # Panel-specific text order keyed by path order. Some lines double back.
    mapping = {}

    def link(first, path, stations, text):
        for j, (k, t) in enumerate(zip(stations, text, strict=True)):
            mapping[k] = (first + j if path is None else path, 1 if path is None else first + j, t)

    link(142, None, range(132, 142), range(1, 11))
    link(1, 172, [*range(152, 160), *range(161, 167), 160, *range(167, 172)],
         [24, 23, 22, 25, 18, 20, 29, 28, 26, 21, 19, 30, 17, 16, 27, 15, 14, 13, 12, 11])
    link(1, 29, range(11, 18), [9, 8, 7, 2, 6, 5, 4])
    link(1, 31, range(18, 21), [10, 3, 1])
    link(1, 90, [72], [1])
    link(1, 91, [*range(73, 84), 87, 85, 86, 84], [2, 16, 4, 5, 14, 12, 7, 13, 11, 8, 9, 3, 6, 15, 10])
    link(1, 113, [93, 94, 95, 97, 98, 101, 103, 102, 112, 108, 107, 106, 105, 111, 104],
         [17, 18, 19, 30, 31, 20, 29, 21, 24, 27, 26, 25, 28, 23, 22])
    ds = page.get_drawings()
    for start, (key, n, panel) in blocks.items():
        for i in range(n):
            k = start + i
            x, y = centre(ds[k-1]["rect"])
            r = dict(panel=panel, path_index=k, station=order[key + i], x=round(x, 4), y=round(y, 4),
                     label_cm="", label_x="", label_y="", leader="", x1="", y1="", x2="", y2="")
            if k in mapping:
                path, segment, text = mapping[k]
                num, tx, ty, _ = labels[panel][text-1]
                _, u, v = ds[path-1]["items"][segment-1]
                r.update(label_cm=num.strip(), label_x=round(tx, 4), label_y=round(ty, 4), leader=f"{path}.{segment}",
                         x1=round(u.x, 4), y1=round(u.y, 4), x2=round(v.x, 4), y2=round(v.y, 4))
            yield r


def measured_bars(doc):
    # The enclosing vertical outlines express total thickness, including top ash.
    rows = read("Alfano-2-3.csv")
    for number, key in ((5, 277.403), (7, 278.071)):
        page = doc[number - 1]
        strokes = [(i, d) for i, d in enumerate(page.get_drawings(), 1) if d["type"] == "s"]
        scale_id, ruler = next((i, d["rect"]) for i, d in strokes if abs(d["rect"].x0 - key) < .002
                               and d["rect"].width < .01 and 57 < d["rect"].height < 59)
        columns = [(i, d) for i, d in strokes if d["rect"].y0 > 345 and 8 < d["rect"].width < 15
                   and 687 < d["rect"].y1 < 689 and 1.25 < d["width"] < 1.31]
        stations = [r for r in rows if r["panel"][0] == ("2" if number == 5 else "3")]
        for (i, d), r in zip(sorted(columns, key=lambda entry: entry[1]["rect"].x0), stations, strict=True):
            t = d["rect"]
            yield dict(panel=r["panel"], column=r["column"], code=r["code"], path_index=i,
                       x=round(centre(t)[0], 3), top=round(t.y0, 3), base=round(t.y1, 3),
                       stroke_width=round(d["width"], 3), ruler_path=scale_id, ruler_cm="5",
                       ruler_top=round(ruler.y0, 3), ruler_base=round(ruler.y1, 3))


def original_cards(page, directory, items, scale, *, half_width=45, half_height=35):
    # Only the reviewer's local copy uses the original artwork.
    import pymupdf as pdf

    description = []
    # Reuse the source page and add the mark to the raster crop in a
    # fresh PDF. This avoids repeatedly copying thousands of vector objects.
    for key, x, y, label in items:
        cy = 536 if key.startswith("AL-") else y
        crop = pdf.Rect(x - half_width, cy - half_height, x + half_width, cy + half_height)
        img = page.get_pixmap(matrix=pdf.Matrix(scale, scale), clip=crop)
        img.save(directory / f"{key}-native.png")
        with pdf.open() as layer:
            marked = layer.new_page(width=img.width, height=img.height)
            marked.insert_image(marked.rect, pixmap=img)
            u, v = x * scale - img.x, y * scale - img.y
            marked.draw_circle(pdf.Point(u, v), 1.9 * scale, color=(0, .4, .85), width=.3*scale)
            marked.draw_line((u + 1.5*scale, v - 1.5*scale), (u + 8*scale, v - 13*scale),
                             color=(0, .4, .85), width=.28*scale)
            marked.insert_text((u + 8*scale, v - 13*scale), key, fontsize=2.4*scale, color=(0, .2, .72))
            marked.get_pixmap().save(directory / f"{key}-marked.png")
        description.append((key, round(x, 5), round(y, 5), label))
    return description


def numbered(page, directory, items, n):
    """Preserve a local numbered copy of the intact source page with unobtrusive pointers."""
    import pymupdf as pdf

    locations = [(ident, x, y) for ident, x, y, _ in items]
    with pdf.open() as layer:
        layer.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        marked = layer[0]
        occupied = set()

        def footprint(x, y, a, b):
            return {(i, j) for i in range(int(x-a), int(x+a)+1) for j in range(int(y-b), int(y+b)+1)}

        for _, x, y in locations:
            occupied.update(footprint(x, y, 1.8, 1.8))
        for ident, x, y in locations:
            label = ident.split("-")[-1]
            directions = ((1, -1), (-1, 1), (1, 1), (-1, -1), (0, -1), (0, 1), (-1, 0), (1, 0))
            for d in range(6, 90, 3):
                candidates = ((x+dx*d, y+dy*d) for dx, dy in directions)
                spot = next(((u, v) for u, v in candidates if 5 < u < marked.rect.width-5
                             and 3 < v < marked.rect.height-3 and occupied.isdisjoint(footprint(u, v, 3, 1.3))), None)
                if spot is not None:
                    u, v = spot
                    occupied.update(footprint(u, v, 3, 1.3))
                    break
            else:
                raise ValueError("No free location for " + ident)
            distance = ((u-x)**2 + (v-y)**2)**.5
            start = x + 1.9*(u-x)/distance, y + 1.9*(v-y)/distance
            marked.draw_circle((x, y), 1.9, color=(0, .3, .85), width=.23)
            marked.draw_line(start, (u, v), color=(0, .3, .85), width=.18)
            marked.draw_rect((u-2.9, v-1.3, u+2.9, v+1.3), color=None, fill=(.94,.97,1))
            marked.insert_text((u-2.35, v+.8), label, fontsize=2, color=(0, .15, .65))
        layer.save(directory / f"Alfano-{n}-numbered.pdf", deflate=True)


def run(original, output, cards=False):
    import pymupdf as pdf

    if output.resolve().is_relative_to(BASE):
        raise ValueError("Use a private scratch directory outside the repository")
    check(original, "A11")
    output.mkdir(parents=True, exist_ok=True)
    with pdf.open(original) as doc:
        first, fifth = doc[3], doc[10]
        box = first.get_image_rects(300)[0]
        first_stations = list(vector_locations(first, box))
        markers, lines = vector_symbols(fifth)
        labels = list(vector_labels(fifth))
        files = {
            "Alfano-1.csv": first_stations,
            **dict(zip(FIVE, (markers, labels, lines), strict=True)),
            "Alfano-bars.csv": list(measured_bars(doc)),
            "Alfano-4.csv": list(phase_records(doc[9], first_stations)),
        }
        for name, rows in files.items():
            with (output / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        for n, number in ((1, 300), (5, 337)):
            (output / f"Alfano-{n}-raw.jpg").write_bytes(doc.extract_image(number)["image"])
        if cards:
            points = [(f"A1-{n:02d}", box.x0 + r["x"] * box.width / 615,
                       box.y0 + r["y"] * box.height / 868, r["station"]) for n, r in enumerate(first_stations, 1)]
            dots = [(f"A5{r['panel']}-{r['index']:03d}", r["x"], r["y"], r["shape"]) for r in markers]
            phases = [(f"A4{r['panel']}-{r['path_index']}", r["x"], r["y"], r["station"])
                      for r in files["Alfano-4.csv"]]
            for page, items in ((4, points), (10, phases), (11, dots)):
                numbered(doc[page-1], output, items, {4: 1, 10: 4, 11: 5}[page])
            info = original_cards(first, output, points, 8) + original_cards(fifth, output, dots, 8)
            info.extend(original_cards(doc[9], output, phases, 8))
            for page, n in ((5, "2"), (7, "3")):
                sections = [("AL-" + r["code"].replace("F9", "F09"), r["x"], r["top"], r["code"])
                            for r in files["Alfano-bars.csv"] if r["panel"][0] == n]
                numbered(doc[page-1], output, sections, n)
                info.extend(original_cards(doc[page-1], output, sections, 4, half_width=30, half_height=195))
            with (output / "native-index.csv").open("w", encoding="utf-8", newline="") as stream:
                out = csv.writer(stream, lineterminator="\n")
                out.writerow(("id", "centre_x_pt", "centre_y_pt", "station_or_shape"))
                out.writerows(info)
    for name in files:
        if (output / name).read_bytes() != (SOURCE / name).read_bytes():
            raise ValueError(f"Changed vector extraction in {name}")
        print(name, len(files[name]), "matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("private_output", type=Path)
    parser.add_argument("--cards", action="store_true")
    args = parser.parse_args()
    run(args.original, args.private_output, args.cards)
