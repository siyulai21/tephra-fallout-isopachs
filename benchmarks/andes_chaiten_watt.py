"""Reconcile 227 Watt map symbols with Appendix G and the later composite map.

This check uses positions only, keeping all values and isopach levels out of the assignment.
Source extraction and the optional private contact sheets need PyMuPDF 1.26.6.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/chaiten-2008"
SOURCES = ROOT / "data/sources/chaiten-2008"
OUTPUT = AUDIT / "watt"
FIGURE = OUTPUT / "paths.csv"
CITATION = "https://doi.org/10.5287/ora-qzmygz1yg"


def read(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def data(rows):
    stream = StringIO()
    w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def paths(page):
    """Extract points in native drawing order, including the key, which has the same shape."""
    counts = 0
    for i, path in enumerate(page.get_drawings(), 1):
        rect = path["rect"]
        if not (path["type"] == "fs" and len(path["items"]) == 4
                and abs(rect.width-.287) < .003 and abs(rect.height-.287) < .003):
            continue
        counts += 1
        if i != 165 + counts or abs(path["width"] - 1.23887) > .00001:
            raise ValueError("Unexpected order or width of the printed points")
        x, y = (rect.x0 + rect.x1)/2, (rect.y0 + rect.y1)/2
        # Path 166 sits in the printed key beside "Data point".
        if (i == 166) != (105.8 < x < 105.9 and 559.3 < y < 559.4):
            raise ValueError("Map key changed")
        yield dict(id=f"W53-{i}", path=i, type="key" if i == 166 else "station",
                   x_pt=f"{x:.5f}", y_pt=f"{y:.5f}", width_pt=f"{rect.width:.5f}",
                   height_pt=f"{rect.height:.5f}", stroke_pt=f"{path['width']:.5f}")
    if counts != 228:
        raise ValueError("Wrong symbol count")


def from_original(path, cards=None):
    import pymupdf as pdf

    record, = (r for r in read(SOURCES / "originals.csv") if r["id"] == "W")
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Use the pinned DPhil PDF")
    if cards is not None and cards.resolve().is_relative_to(ROOT):
        raise ValueError("Use private scratch space for the author's maps")
    with pdf.open(path) as doc:
        page = doc[77]
        rows = list(paths(page))
        if cards is None:
            return data(rows)
        cards.mkdir(parents=True, exist_ok=True)
        with pdf.open() as check:
            check.insert_pdf(doc, from_page=77, to_page=77)
            annotated = check[0]
            for r in rows:
                x, y, label = float(r["x_pt"]), float(r["y_pt"]), r["id"]
                piece = pdf.Rect(x-19, y-14, x+19, y+14)
                page.get_pixmap(matrix=pdf.Matrix(14, 14), clip=piece).save(cards / (label+"-native.png"))
                annotated.draw_circle(pdf.Point(x, y), 1.25, color=(0, .3, .8), width=.18)
                annotated.draw_line(pdf.Point(x+1, y-.8), pdf.Point(x+3, y-3), color=(0, .3, .8), width=.16)
                annotated.insert_text((x+3, y-3), str(r["path"]), fontsize=1.6, color=(0, .25, .7))
            check.save(cards / "W53-numbered.pdf")
            for r in rows:
                x, y = float(r["x_pt"]), float(r["y_pt"])
                piece = pdf.Rect(x-19, y-14, x+19, y+14)
                annotated.get_pixmap(matrix=pdf.Matrix(14, 14), clip=piece).save(cards / (r["id"]+"-marked.png"))
    return data(rows)


def registered():
    import numpy as np
    from pyproj import Geod
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    def coords(group):
        return np.array([[r["longitude"], r["latitude"]] for r in group], float)

    def design(group):
        lon, lat = coords(group).T
        return np.column_stack((lon, np.sin(np.deg2rad(lat)), np.ones(len(lon))))

    all_paths = read(FIGURE)
    key, *stations = all_paths
    if key["type"] != "key" or [int(r["path"]) for r in stations] != list(range(167, 394)):
        raise ValueError("Wrong Fig. 5.3 series")
    marks = np.array([[r["x_pt"], r["y_pt"]] for r in stations], float)
    numbers = np.array([int(r["path"]) for r in stations])
    # The numbered Martin entries extend Appendix G. Do not use the January
    # revisit codes as positional anchors for a map of the earlier survey.
    survey = {r["locality"]: {**r, "id": "W-" + r["locality"]} for r in read(SOURCES / "Watt-G.csv")}
    for r in read(SOURCES / "Martin-S1-S2.csv"):
        if r["sample"][0].isdigit():
            survey.setdefault(r["sample"], {**r, "id": "M"+r["table"]+"-"+r["sample"]})
    names = list(survey)
    points = design(survey.values())

    # Initialize from printed graticule edges at 288° E and 40° S.
    # x is proportional to longitude and y to sin(latitude). Infer both
    # scales rather than presupposing a particular named map projection.
    transform = np.array([[42.36, 0], [0, -4840], [136.5+42.36*72, 195-4840*np.sin(np.deg2rad(40))]])
    previous = {}
    for _ in range(8):
        matrix = cdist(points @ transform, marks)
        a, b = linear_sum_assignment(np.minimum(matrix, 1.2))
        valid = matrix[a, b] < 1.2
        a, b = a[valid], b[valid]
        direct = dict(zip(b, a, strict=True))
        if direct == previous:
            break
        previous = direct
        train = numbers[b] % 4 != 0
        transform = np.zeros((3, 2))
        for j in range(2):
            transform[[j, 2], j] = np.linalg.lstsq(points[a[train]][:, [j, 2]], marks[b[train], j], rcond=None)[0]
    else:
        raise ValueError("Unstable point assignment")

    if len(direct) != 200 or {names[i] for i in set(range(len(names))) - set(a)} != {"07-02"}:
        raise ValueError("Additional or missing station links")
    lonlat = (marks - transform[2]) / transform[[0, 1], [0, 1]]
    lonlat[:, 1] = np.rad2deg(np.arcsin(lonlat[:, 1]))
    project = Geod(ellps="WGS84")

    def distances(x, y):
        return np.asarray(project.inv(x[:, 0], x[:, 1], y[:, 0], y[:, 1])[2])

    gaps = distances(coords(survey.values())[a], lonlat[b])
    metric = dict(zip(b, gaps, strict=True))
    other = names.index("07-02")
    neighbour = np.argmin(matrix[other])

    def summary(v):
        return dict(count=len(v), median=round(float(np.median(v)), 5), maximum=round(float(np.max(v)), 5))

    # Plate geometry alone now predicts the locations of every diamond,
    # independently of the layer labels or the edition's station choices.
    diamonds = [r for r in read(AUDIT / "alfano-5-sites.csv") if r["shape"] == "diamond"]
    cost = cdist(design(diamonds) @ transform, marks)
    ids, assigned = linear_sum_assignment(cost)
    mapping = dict(zip(assigned, ids, strict=True))
    rest = [i for i in range(len(diamonds)) if i not in ids]
    gaps_a5 = distances(coords(diamonds)[ids], lonlat[assigned])
    offset = dict(zip(assigned, gaps_a5, strict=True))
    if (len(mapping) != len(stations) or {diamonds[i]["id"] for i in rest} != {"A5a-098", "A5a-216"}
            or max(cost[ids, assigned]) >= .45 or max(matrix[a, b]) >= .12):
        raise ValueError("Changed positional crosswalk")
    ledger = {r["id"]: r for r in read(AUDIT / "localities.csv")}
    combined = []
    for k, station in enumerate(stations):
        row = diamonds[mapping[k]]
        name = names[direct[k]] if k in direct else ""
        if name != row["linked_station"]:
            raise ValueError("Different joint assignment " + station["id"])
        code = survey[name]["id"] if name else ""
        comparison = ledger[row["id"]]
        if code and comparison["accepted_id"] != code:
            raise ValueError("Reached a different field record")
        qualified = ("Matches a numbered field record." if code else
                     "Later label at a distinct field mark. No direct station name." if row["label_cm"] else
                     "Point in both surveys. No secure reading.")
        gap = cost[:, k].copy()
        gap[mapping[k]] = np.inf
        next_candidate = diamonds[np.argmin(gap)]
        combined.append(dict(
            **station, longitude=f"{lonlat[k, 0]:.7f}", latitude=f"{lonlat[k, 1]:.7f}",
            control=("test" if int(station["path"]) % 4 == 0 else "train") if name else "",
            survey_id=code, survey_mm=survey[name]["thickness_mm"] if name else "",
            survey_gap_pt=f"{matrix[direct[k], k]:.5f}" if name else "",
            survey_gap_m=f"{metric[k]:.2f}" if name else "", later_id=row["id"], later_label_cm=row["label_cm"],
            later_gap_pt=f"{cost[mapping[k], k]:.5f}", later_gap_m=f"{offset[k]:.2f}",
            competing_id=next_candidate["id"], competing_gap_pt=f"{min(gap):.5f}",
            decision=qualified, accepted_id=comparison["accepted_id"]))
    # Keep sequence hypotheses outside the public station key and accepted data.
    # A name may be suggested only inside a single day's uninterrupted run.
    for k, r in enumerate(combined):
        hint = ""
        if not r["survey_id"]:
            first = max(i for i in direct if i < k)
            last = min((i for i in direct if i > k), default=None)
            if last is not None:
                day, n = names[direct[first]].split("-")
                stop, m = names[direct[last]].split("-")
                if day == stop and int(m)-int(n) == last-first:
                    hint = f"{day}-{int(n)+k-first:02d}"
        r["sequence_hypothesis_only"] = hint
    if sum(bool(r["sequence_hypothesis_only"]) for r in combined) != 17:
        raise ValueError("Changed survey order")
    outside = []
    for i in rest:
        k = np.argmin(cost[i])
        s = diamonds[i]
        outside.append(dict(later_id=s["id"], later_cm=s["label_cm"], longitude=s["longitude"], latitude=s["latitude"],
                            nearest_path=stations[k]["id"], nearest_pt=f"{cost[i,k]:.5f}",
                            earlier_id=combined[k]["survey_id"], matched_later_id=combined[k]["later_id"],
                            matched_gap_pt=combined[k]["later_gap_pt"], accepted_id=ledger[s["id"]]["accepted_id"]))
    report = dict(
        source_sha256=next(r["sha256"] for r in read(SOURCES / "originals.csv") if r["id"] == "W"),
        page=78, figure="5.3", printed=167, legend=key["id"],
        coefficients=np.round(transform, 10).tolist(),
        survey_train_pt=summary(matrix[a[train], b[train]]), survey_test_pt=summary(matrix[a[~train], b[~train]]),
        survey_train_m=summary(gaps[train]), survey_test_m=summary(gaps[~train]),
        alfano_pt=summary(cost[ids, assigned]), alfano_m=summary(gaps_a5),
        nearby_07_02=dict(nearest=stations[neighbour]["id"], given_to=names[direct[neighbour]],
                          distance_pt=round(float(matrix[other, neighbour]), 5)),
    )
    return combined, outside, report


def labelled(points):
    """Keep labels outside all markers and previously placed type, with a short leader."""
    import math
    occupied = [(x-6, y-6, x+6, y+6) for x, y in points]
    for x, y in points:
        for radius in (24, 34, 46, 60, 76, 96, 120, 148, 184, 222):
            for j in (18, 6, 21, 3, 15, 9, 0, 12, 17, 19, 7, 5, 14, 10, 2, 22, 1, 11, 13, 23):
                a = 2*math.pi*j/24
                u, v = x+radius*math.cos(a), y+radius*math.sin(a)
                if min(u-12, v-12, 3200-u, 2980-v) < 20:
                    continue
                if not any(x0 < u+17 and x1 > u-17 and y0 < v+10 and y1 > v-10 for x0, y0, x1, y1 in occupied):
                    occupied.append((u-17, v-10, u+17, v+10))
                    yield u, v
                    break
            else:
                continue
            break
        else:
            raise ValueError("Cannot place original path number")


def diagram(rows, *, sheet=None):
    from benchmarks.andes_chaiten_visual import box, circle, line, svg, text
    ink, blue, rust, grey = "#16313c", "#006b78", "#ac391f", "#52696e"
    n = 8
    full = sheet is None
    selected = rows if full else rows[sheet*n:(sheet+1)*n]
    width = 3200 if full else 1280
    height = 3000 if full else 1350
    title = "Watt • Observations in Argentina" if full else f"Watt • Reading sheet {sheet+1:02d}"
    parts = [box(0, 0, width, height, "white"), text(36, 52, title, 32, ink, 700)]
    parts.append(text(36, 90, "Fig. 5.3 • Independent diagram of station symbols • PDF page 78 • "
                       "Numbers follow drawing order. The map gives no individual thickness labels.", 17, grey))
    pts = [(float(r["x_pt"]), float(r["y_pt"])) for r in rows]
    if full:
        points = [(95+(x-91)*7, 175+(y-179)*7) for x, y in pts]
        labels = list(labelled(points))
        for (x, y), (u, v) in zip(points, labels, strict=True):
            parts.append(line(x, y, u, v, grey, 1))
        for (x, y), (u, v), r in zip(points, labels, rows, strict=True):
            colour = blue if r["survey_id"] else rust
            parts += [circle(x, y, 4, colour), box(u-15, v-9, 30, 18, "white"),
                      text(u, v+5, r["path"], 15, colour, 700, "middle")]
        parts += [text(36, 130, "200 with a field key", 20, blue, 700),
                  text(320, 130, "27 without a field key", 20, rust, 700)]
        for j in range(13):
            x = 95+430*7*j/12
            parts.append(line(x, 174, x, 2898, "#bfcecf", .6))
            if j < 12:
                parts.append(text(x+122, 162, "ABCDEFGHIJKL"[j], 20, grey))
        for j in range(11):
            y = 175+389*7*j/10
            parts.append(line(95, y, 3105, y, "#bfcecf", .6))
            if j < 10:
                parts.append(text(56, y+137, str(j+1), 20, grey))
        parts.append(text(36, 2964, "S. F. L. Watt (2010) • "+CITATION+" • See paths.csv for native coordinates.", 19, grey))
    else:
        for index, r in enumerate(selected):
            base = 120+index*149
            x, y = float(r["x_pt"]), float(r["y_pt"])
            parts.append(box(32, base, 292, 136, "#edf3f3"))
            for u, v in pts:
                if abs(u-x) < 17.4 and abs(v-y) < 7.4:
                    parts.append(circle(178+8*(u-x), base+68+8*(v-y), 2.5, ink))
            parts.append(circle(178, base+68, 8, "none", rust, 1.7))
            assign = r["survey_id"]+"  •  "+r["survey_mm"]+" mm" if r["survey_id"] else "No numbered field record"
            later = r["later_id"]+"  •  "+(r["later_label_cm"]+" cm" if r["later_label_cm"] else "no secure label")
            parts += [text(350, base+24, r["id"], 20, ink, 700),
                      text(507, base+24, f"({x:.3f}, {y:.3f}) pt    •    {r['longitude']}°, {r['latitude']}°", 16, grey),
                      text(350, base+54, assign, 17, blue if r["survey_id"] else rust, 600),
                      text(795, base+54, later, 17, ink, 600),
                      text(350, base+84, "Nearest competing diamond "+r["competing_id"]+" at "+r["competing_gap_pt"]+
                           " pt. Assigned symbol at "+r["later_gap_pt"]+" pt.", 16, grey),
                      text(350, base+114, r["decision"]+"   Accepted ID "+(r["accepted_id"] or "—"), 16, ink)]
        parts.append(text(36, 1331, "Rings mark diagram centres. The coordinates are map estimates. "+CITATION, 15, grey))
    return svg(width, height, parts)


def files():
    rows, outside, report = registered()
    yield "crosswalk.csv", data(rows)
    yield "unpaired.csv", data(outside)
    yield "registration.json", (json.dumps(report, indent=2)+"\n").encode()
    yield "numbered.svg", diagram(rows)
    reading = {r["id"]: r["sheet"] for r in read(AUDIT / "visual-check/review.csv")}
    index = ["# Watt's 227 map symbols", "",
             "[Source, p. 167]("+CITATION+") · [Numbered diagram](numbered.svg) · "
             "[Methods](README.md) · [Crosswalk](crosswalk.csv)", "",
             "Open a path for the neighbouring points. Follow the later mark to the thickness reading. "
             "Only the later map labels and the field tables supply thicknesses.", "",
             "| Path | Grid | Field record | Later symbol | Accepted ID |",
             "|---|---|---|---|---|"]
    for i, r in enumerate(rows):
        sheet, offset = divmod(i, 8)
        location = f"cards/{sheet+1:02d}.svg"
        if offset == 0:
            yield location, diagram(rows, sheet=sheet)
        grid = "ABCDEFGHIJKL"[int((float(r["x_pt"])-91)*12/430)] + str(1+int((float(r["y_pt"])-179)*10/389))
        link = "../visual-check/"+reading[r["later_id"]]
        index.append(f"| [{r['id']}]({location}) | {grid} | {r['survey_id'] or '—'} | "
                     f"[{r['later_id']}]({link}) | {r['accepted_id'] or '—'} |")
    yield "index.md", ("\n".join(index)+"\n").encode()


def run(verify):
    hashes = [f"{sha256(FIGURE.read_bytes()).hexdigest()}  paths.csv"]
    for name, body in files():
        path = OUTPUT / name
        if verify:
            if path.read_bytes() != body:
                raise ValueError(f"Changed Fig. 5.3 evidence at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        hashes.append(f"{sha256(body).hexdigest()}  {name}")
    check = ("\n".join(hashes)+"\n").encode()
    if verify:
        if (OUTPUT / "SHA256SUMS").read_bytes() != check:
            raise ValueError("Changed Watt manifest")
    else:
        (OUTPUT / "SHA256SUMS").write_bytes(check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, help="Local DPhil PDF to verify path coordinates")
    parser.add_argument("--cards", type=Path, help="Optional private working directory for original artwork")
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    if options.cards and not options.original:
        parser.error("--cards requires --original")
    if options.original:
        extracted = from_original(options.original, options.cards)
        if options.verify:
            if extracted != FIGURE.read_bytes():
                raise ValueError("Different Watt paths")
        else:
            FIGURE.parent.mkdir(parents=True, exist_ok=True)
            FIGURE.write_bytes(extracted)
        print("Checked key and 227 paths.")
    else:
        run(options.verify)
        print("Reconciled Watt Fig. 5.3 with field and figure evidence.")
