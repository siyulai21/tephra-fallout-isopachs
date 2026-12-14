"""Check the upper Teo plot and the supporting regional map against the originals.

Optional PyMuPDF 1.26.6. Source data contain scalar readings and display
list indices. No original figures or chemical workbooks are redistributed.
"""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]/"data/sources/chaiten-2008"
OUT = SOURCE/"teo"


def csv_data(items):
    rows = list(items)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def check(file, key):
    data = "teo/articles.csv" if key in ("LTM", "QJ") else "search/originals.csv"
    with (SOURCE/data).open(encoding="utf8") as stream:
        original, = [x for x in csv.DictReader(stream) if x["id"] == key]
    if file.stat().st_size != int(original["bytes"]) or sha256(file.read_bytes()).hexdigest() != original["sha256"]:
        raise ValueError(f"Check edition {key}")


def f(v):
    return f"{v:.5f}"


def spans(display):
    """Read the two highlighted bands in Fig. 1A independently."""
    ticks = (1451, 1453, 1455)
    zero, twenty, forty = [display[i]["rect"][1] for i in ticks]
    if abs(forty-2*twenty+zero) > .02 or not (17 < twenty-zero < 18):
        raise ValueError("Changed 20 cm ticks")
    step = (twenty-zero)/20
    for title, key in (("stratigraphy", 1910), ("density", 1440)):
        item = display[key]
        if item["type"] != "f" or len(item["items"]) != 1:
            raise ValueError("Changed highlight")
        x0, y0, x1, y1 = item["rect"]
        result = dict(panel=title, path=key, ticks=" ".join(map(str, ticks)),
                      tick_rows_pt=" ".join(map(f, [zero, twenty, forty])),
                      top_pt=f(y0), base_pt=f(y1), top_cm=f((y0-zero)/step),
                      base_cm=f((y1-zero)/step), span_cm=f((y1-y0)/step),
                      first_12_points_in_band="", marker_paths="", minimum_x_inside_pt="",
                      maximum_x_outside_pt="")
        if title == "density":
            inside, outside = {}, {}
            for k in range(1493, 1505):
                marker = display[k]
                a, b, c, d = marker["rect"]
                x, y = (a+c)/2, (b+d)/2
                if marker["type"] != "fs" or not x0 < x < x1 or not .8 < d-b < 1.1:
                    raise ValueError("Changed density symbols")
                (inside if y0 <= y <= y1 else outside)[k] = x
            result.update(first_12_points_in_band=len(inside), marker_paths=" ".join(map(str, inside)),
                          minimum_x_inside_pt=f(min(inside.values())), maximum_x_outside_pt=f(max(outside.values())))
        yield result


def reference(display):
    """The apparent Campo Grande section in the DR map has different unit labels."""
    for name, key in (("72°45′W", 38), ("43°S", 39), ("0 km", 43), ("10 km", 42),
                      ("Lago Teo", 34), ("Pum-2", 46), ("Pum-4", 47), ("Campo Grande", 48)):
        x0, y0, x1, y1 = display[key]["rect"]
        yield dict(name=name, path=key, x_pt=f((x0+x1)/2), y_pt=f((y0+y1)/2),
                   width_pt=f(x1-x0), height_pt=f(y1-y0))


def derive(main, dr, journal):
    import fitz
    check(main, "LTM")
    check(dr, "LT")
    check(journal, "QJ")
    with fitz.open(main, filetype="pdf") as doc:
        bands = csv_data(spans(doc[1].get_cdrawings()))
    with fitz.open(dr, filetype="pdf") as doc:
        controls = csv_data(reference(doc[7].get_cdrawings()))
    return {OUT/"profile.csv": bands, OUT/"map-reference.csv": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dr", type=Path, required=True)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in derive(args.main, args.dr, args.journal).items():
        if args.verify:
            if data != path.read_bytes():
                raise ValueError(f"Different readings at {path}")
        else:
            path.write_bytes(data)
