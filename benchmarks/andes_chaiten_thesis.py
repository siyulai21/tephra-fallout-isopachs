"""Recover Alfano (2011) Appendix A3, including blank and vertically merged table cells.

Requires PyMuPDF 1.26.6 only for extraction from a private copy. Replays of
the field ledger and its decision rules use the checked factual transcripts.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re


BASE = Path(__file__).resolve().parents[1]
FOLDER = BASE / "data/sources/chaiten-2008"
HASH = "4ce5b3edda3e25b209bce420d12354eae2c1e15d2a5cd95a6b32d7f70286ae9d"
SITE = re.compile(r"[A-Z]{1,2}\d{2}")
VALUE = re.compile(r"(?:[<>]?\s*\d+(?:\.\d+)?|[Tt]races)")
# Codepoints come from the symbol font. The two phi glyphs distinguish layers.
SOUTH = list("ONMLKJIHGFEDCBA")
NORTH = "ρ θ ο ν* ν μ λ κ φ ι η γ ϕ ε δ χ β α".split()
SYMBOL = dict(zip("r q o n* n m l k j i h g f e d c b a".split(), NORTH, strict=True))


def text_bytes(rows):
    out = StringIO()
    stream = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    stream.writeheader()
    stream.writerows(rows)
    return out.getvalue().encode()


def register(words, page):
    count = 0
    for i, word in enumerate(words):
        if not SITE.fullmatch(word[4]):
            continue
        count += 1
        station, east, north, az, km = (w[4] for w in words[i:i+5])
        if not (600000 < float(east) < 800000 and 5200000 < float(north) < 5300000
                and -80 <= float(az) < 180 and 2 <= float(km) <= 25):
            raise ValueError("Unexpected table row " + station)
        yield dict(table=f"A3.{page-100}", row=count, station=station, easting=east,
                   northing=north, azimuth_deg=az, distance_km=km)
    if count != {101: 30, 102: 39}[page]:
        raise ValueError("Changed station register")


def decode(word):
    # Greek code points in this file are private-use Symbol characters.
    if not word or ord(word[0]) < 0xf000:
        return word
    return SYMBOL.get("".join(chr(ord(c)-0xf000) for c in word).strip())


def cells(words, rules, page):
    # Native pages are upright. Tables are printed sideways, so the rows
    # advance along +x, while station columns advance along -y.
    stations, widths = [], []
    word_data = []
    for x0, y0, x1, y1, raw, *_ in words:
        x, y = (x0+x1)/2, (y0+y1)/2
        if SITE.fullmatch(raw):
            stations.append((y, x, raw))
        word_data.append((x, y, raw))
    stations.sort(reverse=True)
    if len(stations) != {103: 10, 104: 20, 105: 18, 106: 21}[page]:
        raise ValueError("Unexpected heading count")
    layers = SOUTH if page < 105 else NORTH
    left = stations[0][0]
    labels = sorted((x, decode(raw)) for x, y, raw in word_data if y > left+15 and decode(raw) in layers)
    if [k for _, k in labels] != layers:
        raise ValueError("Changed layer order")
    xlo, xhi = labels[0][0]-10, labels[-1][0]+10
    assigned = 0
    for column, (y, x, station) in enumerate(stations, 1):
        edges = []
        for x0, y0, x1, y1, typ, _, fill in rules:
            mid = (x0+x1)/2
            if (xlo < mid < xhi and y0 < y < y1 and y1-y0 > 15 and typ == "f" and max(fill) == 0):
                edges.append(mid)
                widths.append(x1-x0)
        edges.sort()
        if len(edges) < 2 or edges[0] >= labels[0][0] or edges[-1] <= labels[-1][0]:
            raise ValueError("Unbounded column " + station)
        span = []
        for row, (a, b) in enumerate(zip(edges, edges[1:]), 1):
            group = [k for px, k in labels if a < px < b]
            if not group:
                raise ValueError("Spurious rule in " + station)
            span.extend(group)
            # The most tightly spaced station headings are >28 pt apart and
            # all decimal/inequality groups fall within 14 pt of their centre.
            terms = sorted([(u, v, raw) for u, v, raw in word_data if a < u < b and abs(y-v) < 14],
                           key=lambda r: -r[1])
            raw = " ".join(w[2] for w in terms)
            if raw and not VALUE.fullmatch(raw):
                raise ValueError("Unexpected cell " + station + " " + raw)
            assigned += len(terms)
            yield dict(table=f"A3.{page-100}", column=column, station=station, cell=row,
                       top=group[0], base=group[-1], loci=" ".join(group), printed_cm=raw,
                       header_y_pt=round(y, 4), first_rule_x_pt=round(a, 4), last_rule_x_pt=round(b, 4),
                       centre_x_pt=round(terms[0][0], 4) if terms else "",
                       centre_y_pt=round(terms[0][1], 4) if terms else "")
        if span != layers:
            raise ValueError("Layer span lost")
    ymin, ymax = stations[-1][0]-15, stations[0][0]+15
    expected = sum(xlo < x < xhi and ymin < y < ymax for x, y, _ in word_data)
    if expected != assigned or max(widths) > 1.45:
        raise ValueError(f"Unclaimed content on {page}: {expected} tokens vs {assigned} claimed")


def extract(pdf):
    import pymupdf

    if sha256(pdf.read_bytes()).hexdigest() != HASH:
        raise ValueError("Use the specified UNIGE thesis edition, including cover")
    registers, thicknesses = [], []
    with pymupdf.open(pdf) as doc:
        for page in range(101, 107):
            p = doc[page-1]
            words = p.get_text("words")
            if page <= 102:
                registers.extend(register(words, page))
            else:
                lines = [[*x["rect"], x["type"], x["width"], x["fill"]] for x in p.get_drawings()]
                thicknesses.extend(cells(words, lines, page))
    keys = {r["station"] for r in registers}
    if len(keys) != 69 or keys != {r["station"] for r in thicknesses}:
        raise ValueError("Incomplete station matrix")
    return {"Alfano-thesis-sites.csv": registers, "Alfano-thesis-cells.csv": thicknesses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, help="Optional separate directory to save a new extraction")
    args = parser.parse_args()
    for name, rows in extract(args.pdf).items():
        content = text_bytes(rows)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / name).write_bytes(content)
        elif content != (FOLDER / name).read_bytes():
            raise ValueError(f"Different thesis transcript in {name}")
        print(name, len(rows), sha256(content).hexdigest())
