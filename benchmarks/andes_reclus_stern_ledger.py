"""Check individual Reclus R1 section assignments without fitting a model.

Recompute bed-level joins, a post hoc check of the Alero Quemado section
and source identities. Full offline mode also replays all spatial tests.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from benchmarks import andes_reclus_stern as s
from benchmarks import andes_reclus_stern_grids as grids
from benchmarks import andes_reclus_stern_patice as patice
from benchmarks import andes_reclus_basins as basins
from benchmarks import andes_reclus_dumestre as dumestre
from benchmarks import andes_reclus_lakes as lakes


SOURCE = ("anchors.csv", "documents.csv", "Q5-scale.csv", "Q5-widths.csv",
          "rasters.csv", "roads.csv", "readings.csv", "windows.npz", "basins.npz")
TABLES = ("locations.csv", "edits.csv", "roads.csv", "core-identity.csv", "position-lineage.json",
          "compiler.csv", "elevations.csv", "cover.csv", "windows.csv", "dumestre.csv",
          "beds.csv", "windows-depths.csv", "quemado.json")
BASIN = ("lakes.csv", "gaps.csv", "ridges.csv", "open.csv", "crossings.csv",
         "windows.csv", "dumestre.svg", "lakes.svg")
IMAGE = "8167a6b4a968e99d6277bae5a6ea978aa38b99fee5f9d7d3fb00836a192dc5c1"
STATUS = Counter({"land-proxy": 3, "sediment-proxy": 4, "hold-position": 1, "hold": 2,
                  "shelter-only": 1, "exclude": 5})


def sections():
    positions = s.anchors()
    readings = s.dc.read_csv(s.SRC / "readings.csv")
    table = s.dc.read_csv(s.terrain.SRC / "S11-T2.csv")
    if (Counter(r["status"] for r in readings) != STATUS
            or {r["station"] for r in readings} != set(s.SITES) | {"LG"}
            or len({r["record"] for r in readings}) != len(readings)):
        raise ValueError("Recheck candidate completeness")
    samples, beds, indices = [], [], []
    for record in readings:
        key = record["station"]
        if record["map_key"]:
            if positions[record["map_key"]].station != key:
                raise ValueError("Incorrect paired locality")
        elif key != "LG":
            raise ValueError("Missing location interpretation")
        linked = [int(i) for i in record["table2_rows"].split("|") if i]
        indices.extend(linked)
        values, rb, window_sum = set(), [], 0
        for row in linked:
            a = table[row-1]
            if a["station"] != key:
                raise ValueError("Assay linked to different station")
            low_high = re.search(r"(\d+)-(\d+) cm$", a["sample"])
            thickness = a["thickness_cm"]
            values.add(thickness)
            rb.append(int(a["rb"]))
            if low_high:
                low, high = map(int, low_high.groups())
                if low >= high:
                    raise ValueError("Check reported sample depths")
                window_sum += high-low
                samples.append(dict(record=record["record"], index=row, sample=a["sample"],
                                    depth_start_cm=low, depth_end_cm=high, window_cm=high-low,
                                    Table2_bed_cm=thickness))
        if len(values) > 1:
            raise ValueError("Different thickness labels grouped together")
        t2 = next(iter(values), "")
        if record["status"] in ("land-proxy", "sediment-proxy") and not t2:
            raise ValueError("Missing analysed local bed")
        beds.append(dict(record=record["record"], station=key, status=record["status"],
                         key_for_context=record["map_key"], prose_cm=record["text_cm"],
                         Table2_cm=t2, context_cm=record["further_cm"], assays=len(linked),
                         sum_of_sample_windows_cm=window_sum or "",
                         Rb_min_ppm=min(rb) if rb else "", Rb_max_ppm=max(rb) if rb else ""))
    if sorted(indices) != list(range(1, len(table)+1)) or len(table) != 15:
        raise ValueError("Repeated or omitted analytical evidence")
    return beds, sorted(samples, key=lambda r: r["index"])


def native(path):
    """Native, eight-bit image from PDF p. 5. Store only derived widths."""
    with TemporaryDirectory() as tmp:
        stem = Path(tmp)/"fig"
        subprocess.run(["pdfimages", "-f", "5", "-l", "5", "-png", str(path), str(stem)],
                       check=True)
        with Image.open(stem.with_name("fig-000.png")) as image:
            a = np.array(image.convert("L"))
    if a.shape != (773, 452) or sha256(a.tobytes()).hexdigest() != IMAGE:
        raise ValueError("Recheck Fig. 5 native pixels")
    return a


def contact(values, start, end, threshold):
    """Midpoint of first contiguous dark run in a single contact band."""
    dark = values[start:end] < threshold
    rows, = np.nonzero(dark)
    if not len(rows) or rows[0] == 0:
        raise ValueError("Cannot distinguish contact from edge")
    length = np.diff(rows)
    gaps, = np.nonzero(length > 1)
    last = rows[gaps[0]] if len(gaps) else rows[-1]
    if last == len(dark)-1:
        raise ValueError("First dark line ends at the edge")
    return float(start+(rows[0]+last)/2)


def widths(a):
    rows = []
    for threshold in (128, 160, 192):
        for col in range(250, 356):
            vals = a[:, col]
            surface, top, base, rock = [contact(vals, lo, hi, threshold)
                                        for lo, hi in ((148, 177), (560, 610),
                                                       (625, 676), (690, 715))]
            rows.append(dict(threshold=threshold, column=col, ash_px=base-top,
                             overlying_px=top-surface, ash_plus_clay_px=rock-top))
    return rows


def distances():
    """Check alternative readings of the invalid DMS expression in the paper."""
    DMS = ((72, 57, 64), (51, 54, 79))
    reference = s.anchors()["AQ"].xy
    sites = {
        "carried_seconds": tuple(-(d+m/60+sec/3600) for d, m, sec in DMS),
        "decimal_minutes": tuple(-(d+(m+sec/100)/60) for d, m, sec in DMS),
        "decimal_degrees": tuple(-(d+m/100+sec/10_000) for d, m, sec in DMS),
    }
    return {k: round(s.displace(v, reference)[0], 2) for k, v in sites.items()}


def profile(rows):
    values = [(int(r["threshold"]), int(r["column"])) for r in rows]
    if values != [(t, x) for t in (128, 160, 192) for x in range(250, 356)]:
        raise ValueError("Unexpected panel transects")
    scales = {r["mark"]: (int(r["end"])-int(r["start"]))/float(r["centimetres"])
              for r in s.dc.read_csv(s.SRC / "Q5-scale.csv")}
    if len(scales) != 3 or scales["I-V"] != scales["VI-XVI"]:
        raise ValueError("Check assumptions on the vertical scale")
    checks = []
    for threshold in (128, 160, 192):
        subset = [row for row in rows if int(row["threshold"]) == threshold]
        for metric in ("ash_px", "overlying_px", "ash_plus_clay_px"):
            lengths = np.array([float(row[metric]) for row in subset])
            if lengths.min() <= 0:
                raise ValueError("Nonpositive thickness")
            values = np.array([lengths.min(), np.median(lengths), lengths.max()])
            checks.append(dict(threshold=threshold, metric=metric, min_median_max_px=values.tolist(),
                               min_median_max_cm=np.round(values/scales["I-V"], 2).tolist()))
    return dict(assumed_DMS_offset_m=distances(), px_per_cm=scales, columns=[250, 355],
                traces=checks, text_depth_cm=dict(top=168, rock=195),
                different_positions_possible=True, infer_point_thickness=False,
                decoded_gray_sha256=IMAGE)


def verify_documents(directory):
    for r in s.dc.read_csv(s.SRC / "documents.csv"):
        if s.terrain.digest(directory/r["file"]) != r["sha256"]:
            raise ValueError(f"Check primary source edition {r['study']}")


def manifest():
    paths = [s.PLAN, basins.PLAN, s.dc.boom.OUT / "origins.csv", s.patice.POSITIONS]
    paths.extend(s.terrain.SRC / f"S11-T{i}.csv" for i in range(1, 4))
    for root, names in ((s.SRC, SOURCE), (s.OUT, TABLES), (basins.OUT, BASIN)):
        paths.extend(root/f for f in names)
    return {str(p.relative_to(s.terrain.ROOT)): s.terrain.digest(p) for p in paths}


def run(*, documents=None, directory=None, boom=None, archive=None, full=False, write=False):
    beds, samples = sections()
    if write and documents is None:
        raise ValueError("Use source PDFs to regenerate the section check")
    if documents is not None:
        verify_documents(documents)
        proof = widths(native(documents/"r1-quemado.pdf"))
        path = s.SRC / "Q5-widths.csv"
        if write:
            path.write_bytes(s.dc.tab(proof))
        elif path.read_bytes() != s.dc.tab(proof):
            raise ValueError("Changed profile measurements")
    derived = profile(s.dc.read_csv(s.SRC / "Q5-widths.csv"))
    s.compare({"beds.csv": s.dc.tab(beds), "windows-depths.csv": s.dc.tab(samples),
               "quemado.json": s.dc.json_bytes(derived)}, write)
    s.run(directory=directory, archive=archive, boom=boom)
    if archive is not None:
        patice.run(archive)
    if directory is not None or full:
        grids.run(directory=directory)
        basins.run(directory=directory)
        dumestre.run()
        lakes.run()
    s.compare({"files.json": s.dc.json_bytes(manifest())}, write)
    return len(beds), sum(r["assays"] for r in beds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--documents", type=Path, help="Local directory with all papers in documents.csv")
    cli.add_argument("--directory", type=Path, help="Folder with GeoTIFFs and ArcGIS query results")
    cli.add_argument("--archive", type=Path, help="PATICE v2 archive")
    cli.add_argument("--boom", type=Path, help="BOOM CSV")
    cli.add_argument("--full", action="store_true", help="Replay spatial checks and both figures")
    cli.add_argument("--write", action="store_true", help="Update section proof and receipt")
    print("Section candidates and Table 2 analyses checked", run(**vars(cli.parse_args())))
