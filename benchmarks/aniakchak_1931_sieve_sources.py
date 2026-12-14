"""Recover the scan and uncorrected text-layer readings of Appendix B.

Poppler bbox coordinates are in points from the displayed top left. Any
change to digit interpretation is a separate visual reading. No prediction
of the normalization, mass balance, sorting or quantile enters extraction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tempfile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/audits/aniakchak-1931/sieve"
SOURCES = ROOT / "data/sources/aniakchak-1931-t1/sources.csv"
PAGES = range(164, 235)
OFFSET = 14
DISCOVERY = {200, 209}
OTHER_SEEN = {164, 165, 218, 232, 233, 234}
INDEX = ["id", "total", "phi95", "phi84", "phi16", "phi5", "md", "sigma", "F", "bulk_pan"]
MASS = [f"g{i}" for i in range(20)]
CUM = [f"c{i}" for i in range(20)]
KEYS = INDEX+MASS+CUM


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def verify(name, rows, write=False):
    path = BASE/(name+".csv")
    data = table(rows)
    if write:
        path.write_bytes(data)
    require(data == path.read_bytes(), f"Review {path}")


def exposure(p):
    if p in DISCOVERY:
        return "discovery"
    return "also-seen" if p in OTHER_SEEN else "transfer"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def page_words(page):
    out = []
    for r in page.findall(".//{*}word"):
        x, y = ((float(r.get(k+"Min")) + float(r.get(k+"Max")))/2 for k in "xy")
        out.append((x, y, r.text or ""))
    return out


def anchor(words):
    # Top of Weight Fractions. Page 182 splits "Grain" across words.
    top = [(x, y) for x, y, w in words if 215 < x < 370 and 60 < y < 95 and w == "Grain"]
    if not top:
        first = [(x, y) for x, y, w in words if 335 < x < 365 and 60 < y < 95 and w == "ra"]
        require(len(first) == 1, "Review split heading")
        top = first
    require(len(top) == 1, "Review Grain Diameter heading")
    return top[0]


def centers(wide):
    # Offsets from "Grain" in points, half-width, half-height.
    lookup = {"id": (-73, 0, 29, 4), "total": (-42, 17, 20, 4),
              "bulk_pan": (393 if wide else 171, 397, 11, 4)}
    for i, x in enumerate((-135, -103, -72, -38)):
        lookup[INDEX[i+2]] = (x, 52.5, 15, 4)
        if i < 3:
            lookup[INDEX[i+6]] = (x, 70, 15, 4)
    for i in range(20):
        y = 27 + 8.8*i
        lookup[MASS[i]] = (72, y, 17, 4)
        lookup[CUM[i]] = (108, y, 17, 4)
    return lookup


def candidates(data):
    pages = ET.fromstring(data).findall(".//{*}page")
    require(len(pages) == len(PAGES), "Check page range")
    out = []
    for page, node in zip(PAGES, pages, strict=True):
        words = page_words(node)
        x, y = anchor(words)
        boxes = centers(x < 300)
        cells = {}
        for key in KEYS:
            dx, dy, w, h = boxes[key]
            hits = sorted((u, v, t) for u, v, t in words
                          if abs(u - x - dx) < w and abs(v - y - dy) < h)
            cells[key] = "".join(t for _, _, t in hits)
        out.append(dict(page=page, pdf=page+OFFSET, exposure=exposure(page),
                        layout="wide" if x < 300 else "narrow",
                        x_pt=f"{x:.6f}", y_pt=f"{y:.6f}", **cells))
    return out


def resolved(items, changes):
    require([int(r["page"]) for r in items] == list(PAGES), "Incomplete page census")
    indexed = {int(r["page"]): r.copy() for r in items}
    seen = set()
    for correction in changes:
        p, key = int(correction["page"]), correction["cell"]
        row = indexed[p]
        require(key in KEYS and (p, key) not in seen, f"Unexpected correction {p}, {key}")
        require(row[key] == correction["text_layer"], f"Recheck text layer {p}, {key}")
        require(correction["evidence"] and row[key] != correction["scan"],
                f"Missing visual reading {p}, {key}")
        seen.add((p, key))
        row[key] = correction["scan"]
    out = []
    for p, r in indexed.items():
        require(int(r["pdf"]) == p+OFFSET and r["exposure"] == exposure(p), f"Page {p}")
        require(r["layout"] in ("wide", "narrow"), f"Review layout on {p}")
        require(re.fullmatch(r"(?:AC|ANI)-\d+[A-Z]*", r["id"]), f"Review ID on {p}")
        for k in KEYS[1:]:
            signed = "-?" if k in ("phi95", "phi84", "phi16", "phi5", "md") else ""
            nd = 3 if k in MASS or k == "total" else 2
            unit = "%" if k == "F" else ""
            require(re.fullmatch(signed + r"\d+\.\d{" + str(nd) + "}" + unit, r[k]),
                    f"Unrecognized value on {p}, {k}")
        out.append({k: v for k, v in r.items() if k not in ("x_pt", "y_pt")})
    return out


def plates(info, images):
    entries = [r.split() for r in info.splitlines()[2:] if r.strip()]
    out = []
    for p, vals, image in zip(PAGES, entries, images, strict=True):
        require((int(vals[0]), int(vals[1])) == (p+OFFSET, p-PAGES.start), f"Order on {p}")
        require(vals[2] == "image" and vals[8] == "jpeg" and vals[12:14] == ["600", "600"],
                f"Unexpected scan on {p}")
        out.append(dict(page=p, pdf=p+OFFSET, width=vals[3], height=vals[4],
                        dpi=vals[12], sha256=digest(image)))
    return out


def replay_raw(raw, overlay=None):
    source, = (r for r in read(SOURCES) if r["source"] == "N03")
    require(raw.stat().st_size == int(source["bytes"]) and digest(raw) == source["sha256"],
            "Use the pinned Nicholson 2003 scan")
    pages = ["-f", str(PAGES.start+OFFSET), "-l", str(PAGES.stop+OFFSET-1), str(raw)]
    words = subprocess.check_output(["pdftotext", "-bbox", *pages, "-"])
    verify("text-layer", candidates(words))
    info = subprocess.check_output(["pdfimages", "-list", *pages], text=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-j", *pages, str(Path(tmp)/"scan")], check=True)
        paths = sorted(Path(tmp).glob("scan-*.jpg"))
        verify("plates", plates(info, paths))
        if overlay:
            from .aniakchak_1931_sieve_readings import inspect
            inspect(paths, read(BASE/"text-layer.csv"), overlay)


def independent(records):
    fields = "page id total g19 bulk_pan c18 phi95 phi84 phi16 phi5 md sigma F".split()
    second = read(BASE/"independent.csv")
    reference = {r["page"]: r for r in records}
    require([int(r["printed_page"]) for r in second] == [173, 188, 200, 209, 217, 229],
            "Check independent sample")
    for row in second:
        page = row["printed_page"]
        main = reference[page]
        for key, value in zip(fields, row.values(), strict=True):
            require(main[key].removesuffix("%") == value, f"Reader disagreement {page}, {key}")


def check():
    first = read(BASE/"text-layer.csv")
    pages = read(BASE/"plates.csv")
    require([int(r["page"]) for r in pages] == list(PAGES), "Check native plates")
    require(all(int(r["page"])+OFFSET == int(r["pdf"]) and r["dpi"] == "600" and
                re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in pages),
            "Check native plate metadata")
    records = resolved(first, read(BASE/"visual.csv"))
    verify("readings", records)
    independent(records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Local N03 PDF for a full offline check")
    parser.add_argument("--overlay", type=Path, help="Local directory for visual checks")
    args = parser.parse_args()
    if args.overlay and not args.raw:
        parser.error("Supply --raw with --overlay")
    if args.raw:
        replay_raw(args.raw, args.overlay)
    print(f"{len(check())} Appendix B readings verified")


if __name__ == "__main__":
    main()
