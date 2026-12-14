"""Audit candidate Misti sections across Boletín C100, its annexes and H23.

The local reader consumes the original archive, extracted annexes and elevation
tiles. The replay without those files checks the decisions from station IDs,
pixel readings, sample suffixes and the saved elevation diagnostics.
"""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmarks import andes_misti_crosswalk as mc
from benchmarks import andes_misti_geometry as geo


SRC = geo.SRC/"c100"
OUT = geo.OUT.parent/"c100"
PLAN = "e29198c442d9b5fc61e0c7329bb527702af0f4a8f6e432d7a784f45dcc00554a"
INVENTORY = "bcf111129f82d77d0233175faf8069cfe0461be52f7ee85127bf39be9e8e1309"
NATIVE = "d94f39092af7c61fb82e68ac90c6327535160b04c4e27c85b051921a310be417"
EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
DATUMS = ("WGS84", "PSAD56")
UTM = {key: mc.to_wgs84(19, key) for key in DATUMS}


def filemap(directory):
    if geo.digest(SRC/"PLAN.md") != PLAN or geo.digest(SRC/"publications.csv") != INVENTORY:
        raise ValueError("C100 registration changed")
    records = geo.read(SRC/"publications.csv")
    files = {r["file"]: directory/r["file"] for r in records}
    for rec in records:
        if geo.digest(files[rec["file"]]) != rec["sha256"]:
            raise ValueError(f"Review {rec['file']}")
    return files


def log_receipts(path):
    """Number images in reading order using their actual relationship IDs."""
    with ZipFile(path) as z:
        rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
        targets = {ref.get("Id"): ref.get("Target") for ref in rels}
        body = ET.fromstring(z.read("word/document.xml"))
        ordered = [targets[node.get(EMBED)] for node in body.findall(".//{*}blip")]
        records = []
        for i, target in enumerate(ordered, 1):
            data = z.read("word/"+target)
            with Image.open(BytesIO(data)) as raster:
                w, h = raster.size
            records.append(dict(log_no=i, file=target, width=w, height=h,
                                sha256=sha256(data).hexdigest()))
    if len(records) != 20 or len(set(ordered)) != 20:
        raise ValueError("Check log attachment order")
    return records


def analyses(path):
    """Read the columns as originally printed. Keep all strings and limits."""
    data = []
    with ZipFile(path) as z:
        body = ET.fromstring(z.read("word/document.xml"))
    tables = body.findall(".//{*}tbl")
    if len(tables) != 5:
        raise ValueError("Check Annex 2 text")
    for i, table in enumerate(tables, 1):
        rows = [["".join(c.itertext()).strip() for c in r.findall("./{*}tc")]
                for r in table.findall("./{*}tr")]
        if len(rows) != 63:
            raise ValueError("Check the element sequence")
        names, *samples = zip(*rows, strict=True)
        for j, sample in enumerate(samples, 2):
            data.append((i, j, names, sample))
    if len(data) != 64 or len({sample[5] for _, _, _, sample in data}) != 64:
        raise ValueError("Recount analyses, including duplicate IDs")
    return data


def centres(path, marks):
    """Review centre readings using black pixels, without geographic information."""
    with TemporaryDirectory() as tmp:
        stem = Path(tmp)/"fig"
        subprocess.run(["pdfimages", "-f", "30", "-l", "30", "-j", str(path),
                        str(stem)], check=True)
        jpg = stem.with_name("fig-000.jpg")
        if geo.digest(jpg) != NATIVE:
            raise ValueError("Unexpected Fig. 3.9 JPEG stream")
        with Image.open(jpg) as raster:
            mask = np.max(np.asarray(raster.convert("RGB")), axis=2) < 90
    if mask.shape != (1202, 1834):
        raise ValueError("Unexpected map size")
    records = []
    for mark in marks:
        x, y = (float(mark[q]) for q in ("x", "y"))
        left, top = round(x)-4, round(y)-4
        a, b = np.where(mask[top:top+9, left:left+9])
        r = dict(map_id=mark["map_id"], n=len(a), x="", y="", separation_px="")
        if len(a):
            rx, ry = float(b.mean()+left), float(a.mean()+top)
            r.update(x=round(rx, 3), y=round(ry, 3),
                     separation_px=round(float(np.hypot(x-rx, y-ry)), 3))
        records.append(r)
    return records


def frame():
    controls = geo.read(SRC/"ticks.csv")
    fits = []
    for axis in ("easting", "northing"):
        px, m = np.array([(float(r["pixel"]), int(r["metres"])) for r in controls
                          if r["axis"] == axis]).T
        if len(m) != {"easting": 6, "northing": 5}[axis] or not np.all(np.diff(px) > 0):
            raise ValueError("Check Fig. 3.9 ticks")
        a, b = np.linalg.lstsq(np.column_stack((px, np.ones_like(px))), m, rcond=None)[0]
        err = a*px+b-m
        fits.append(dict(axis=axis, n=len(m), origin_m=round(float(b), 5),
                         metres_per_px=round(float(a), 8),
                         rms_m=round(float(np.sqrt(np.mean(err**2))), 3),
                         max_m=round(float(max(abs(err))), 3)))
    return fits


def checked_headers():
    data = geo.read(SRC/"headers.csv")
    marks = geo.read(SRC/"marks.csv")
    a = {int(r["log_no"]): r for r in data}
    b = {int(r["log_no"]): r for r in marks}
    if (len(data) != 20 or len(marks) != 20 or set(a) != set(b)
            or set(a) != set(range(1, 21)) or len({r["map_id"] for r in marks}) != 20):
        raise ValueError("Check the annex and figure crosswalk")
    return a, b


def read_surface(directory, key, w, points):
    """Read one native-post rectangle covering all points in a source tile."""
    if w == -72:
        path = geo.source(directory, key)
    elif w == -71:
        row, = (r for r in geo.read(SRC/"tile-supplement.csv") if r["key"] == key)
        path = directory/row["file"]
        if geo.digest(path) != row["sha256"]:
            raise ValueError("Check second tile")
    else:
        raise ValueError("Location outside both reference tiles")
    n = geo.LAYERS[key]
    xy = np.array([(lon-w, -16-lat) for lon, lat in points])*n
    left, top = np.floor(xy.min(axis=0)-16).astype(int)
    xend, yend = np.ceil(xy.max(axis=0)+16).astype(int)
    if min(left, top) < 0 or max(xend, yend) > n:
        raise ValueError("Need additional terrain coverage")
    if key == "Skadi":
        with gzip.open(path, "rb") as f:
            z = np.frombuffer(f.read(), dtype=">i2").reshape(n+1, n+1)
        h = z[top:yend, left:xend].astype(float)
    else:
        meta = json.loads(subprocess.check_output(["gdalinfo", "-json", str(path)]))
        if (meta["size"] != [n, n] or meta["metadata"][""]["AREA_OR_POINT"] != "Point"
                or meta["bands"][0]["type"] != "Float32" or not np.allclose(
                    meta["geoTransform"], (w-.5/n, 1/n, 0, -16+.5/n, 0, -1/n),
                    atol=1e-11, rtol=0)):
            raise ValueError("Check DEM registration")
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"surface.bin"
            offsets = list(map(str, (left, top, xend-left, yend-top)))
            subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-srcwin", *offsets,
                            str(path), str(file)], check=True)
            if "byte order = 0" not in file.with_suffix(".hdr").read_text():
                raise ValueError("Non-little-endian raster")
            h = np.fromfile(file, dtype="<f4").reshape(yend-top, xend-left)
    if not np.isfinite(h).all() or h.min() <= 0 or h.max() > 7000:
        raise ValueError("Inspect elevation coverage")
    return w+left/n, -16-top/n, h, n


def terrain(surface, lon, lat):
    """Interpolate the centre only. Test all native posts in both circles."""
    west, north, z, n = surface
    col, row = (lon-west)*n, (north-lat)*n
    j, i = int(col), int(row)
    x, y = col-j, row-i
    if min(j, i, z.shape[0]-i-1, z.shape[1]-j-1) < 14:
        raise ValueError("Elevation check crossed raster boundary")
    centre = np.array([1-y, y]) @ z[i:i+2, j:j+2] @ np.array([1-x, x])
    offsets = np.arange(-13, 15)
    jj, ii = np.meshgrid(j+offsets, i+offsets)
    yy, xx = north-ii/n, west+jj/n
    d = geo.GEO.inv(np.full_like(xx, lon), np.full_like(yy, lat), xx, yy)[2]
    if min(d[0].min(), d[-1].min(), d[:, 0].min(), d[:, -1].min()) <= 250:
        raise ValueError("Incomplete circle")
    rec = dict(centre_m=round(float(centre), 3))
    for radius in (100, 250):
        posts = z[ii[d <= radius], jj[d <= radius]]
        if not len(posts):
            raise ValueError("No native posts in comparison")
        rec[f"count_{radius}"] = len(posts)
        rec[f"low_{radius}_m"] = round(float(min(posts)), 3)
        rec[f"high_{radius}_m"] = round(float(max(posts)), 3)
    return rec


def identifiers():
    pairs = {}
    for r in geo.read(SRC/"codes.csv"):
        for token in r["sample_numbers"].split():
            key = r["prefix"]+"-"+token.replace("_", " ")
            if key in pairs:
                raise ValueError(f"Duplicate log code {key}")
            pairs[key] = int(r["log_no"])
    if set(pairs.values()) != set(range(1, 21)):
        raise ValueError("Unaccounted log")
    return pairs


def translated(code):
    """Test year-preserving only, including corrected zero padding."""
    prefix, raw = code.rsplit("-", 1)
    match = re.fullmatch(r"([0-9]{2,3})(.*)", raw)
    if not match:
        raise ValueError("Check sample code")
    number, suffix = match.groups()
    if prefix in ("33t-MIS-VR22", "MIS-VR22"):
        prefix = "33t-MST-R22"
    return f"{prefix}-{int(number):03d}{suffix}"


def sample_register(columns):
    records = []
    for i, j, _, values in columns:
        material = {"Pómez": "pumice", "Ceniza (bulk)": "bulk_ash"}[values[3]]
        name = values[4].lower()
        if "flujo" in name:
            unit = "flow"
        elif "caída" in name:
            unit = "fall"
        else:
            raise ValueError(f"Unclassified {name}")
        records.append(dict(table=i, col=j, code=values[5], easting=int(values[2]),
                            northing=int(values[1]), material=material, deposit=unit))
    return records


def attach(register):
    log = identifiers()
    normal = defaultdict(list)
    for k in log:
        normal[translated(k)].append(k)
    linked = set()
    records = []
    for row in register:
        code = row["code"]
        candidates = normal[code]
        if len(candidates) == 1:
            key, = candidates
            status = "same_code" if key == code else "translated_prefix_or_padding"
        elif code == "MIS-VR21-021A" and not candidates:
            key = "MIS-VR22-021A"
            status = "different_year_no_code_match"
        else:
            raise ValueError(f"Review ambiguous or new laboratory code {code}")
        linked.add(key)
        records.append(dict(code=code, log_code=key, log_no=log[key], status=status))
    for key in log:
        if key not in linked:
            records.append(dict(code="", log_code=key, log_no=log[key],
                                status="no_assay_in_annex"))
    return records


def candidates(headers, marks, register, links):
    """Disaggregate every analytical position, including inconsistencies."""
    raw = {s["code"]: s for s in register}
    groups = defaultdict(list)
    for link in links:
        if not link["code"]:
            continue
        row = raw[link["code"]]
        groups[int(link["log_no"]), int(row["easting"]), int(row["northing"])].append(row)
    fitted, positions = frame(), []
    for k, h in headers.items():
        mark = marks[k]
        xe, yn = mc.grid_xy(fitted, float(mark["x"]), float(mark["y"]))
        e, n = int(h["easting"]), int(h["northing"])
        alternatives = [("header", e, n, [])]
        for (other, e1, n1), assays in groups.items():
            if k == other:
                alternatives.append(("rock", e1, n1, assays))
        for number, (label, e0, n0, assays) in enumerate(alternatives):
            for datum, t in UTM.items():
                lon, lat = t.transform(e0, n0)
                lonf, latf = t.transform(xe, yn)
                map_same = geo.GEO.inv(lonf, latf, lon, lat)[2]
                lonw, latw = UTM["WGS84"].transform(xe, yn)
                map_fixed = geo.GEO.inv(lonw, latw, lon, lat)[2]
                positions.append(dict(
                    alternative=f"L{k:02d}-{number}", log_no=k, map_id=mark["map_id"],
                    source=label, height_m=int(h["height_m"]), easting=e0, northing=n0,
                    table_columns=" ".join(f"{r['table']}.{r['col']}" for r in assays),
                    from_header_grid_m=round(float(np.hypot(e0-e, n0-n)), 2),
                    map_e_m=round(xe, 2), map_n_m=round(yn, 2),
                    grid_residual_m=round(float(np.hypot(e0-xe, n0-yn)), 2),
                    datum=datum, longitude=round(lon, 9), latitude=round(lat, 9),
                    same_datum_m=round(map_same, 2), wgs_map_m=round(map_fixed, 2)))
    return positions


def elevations(directory, positions):
    groups = defaultdict(dict)
    for row in positions:
        west = int(np.floor(float(row["longitude"])))
        key = row["alternative"], row["datum"]
        groups[west][key] = float(row["longitude"]), float(row["latitude"])
    rows = []
    for west, elements in groups.items():
        for layer in geo.LAYERS:
            surface = read_surface(directory, layer, west, elements.values())
            for (item, datum), (lon, lat) in elements.items():
                rows.append(dict(alternative=item, datum=datum, layer=layer,
                                 **terrain(surface, lon, lat)))
    return rows


def proximity(positions):
    """Keep every point to 300 m plus the nearest in each reference group."""
    earlier = geo.read(geo.SRC/"earlier-grid.csv")
    refs = {key: mc.separate_grid(mc.earlier(earlier, key), key) for key in mc.MAPS}
    refs["H23_nominal"] = mc.marker_locations()
    refs["H23_terrain"] = mc.marker_locations(shift=(0., -40.))
    refs["H23_dated"] = {
        r["sample"]: (float(r["longitude"]), float(r["latitude"]))
        for r in geo.read(geo.SRC/"dated.csv")}
    all_sites = {(r["alternative"], r["datum"]): (float(r["longitude"]), float(r["latitude"]))
                 for r in positions}
    if len(all_sites) != len(positions):
        raise ValueError("Alternative identifiers repeat")
    records = []
    for dataset, reference in refs.items():
        table = mc.distances(all_sites, reference)
        keys = list(reference)
        for row, ((key, datum), point) in enumerate(all_sites.items()):
            for rank, c in enumerate(np.argsort(table[row], kind="stable"), 1):
                d = table[row, c]
                if d > 300 and rank > 1:
                    break
                offset = ""
                if dataset == "H23_dated":
                    centre = np.asarray(reference[keys[c]])
                    clip = np.clip(point, centre-.0005, centre+.0005)
                    offset = round(geo.GEO.inv(*point, *clip)[2], 2)
                thresholds = {f"within_{v}": int(d <= v) for v in mc.LIMITS}
                records.append(dict(alternative=key, datum=datum, source=dataset,
                                    rank=rank, id=keys[c], m=round(float(d), 2),
                                    from_clipped_point_m=offset, **thresholds))
    return records


def check_heights(positions, records):
    """The height in this comparison belongs to the log header only."""
    index = {(r["alternative"], r["datum"], r["layer"]): r for r in records}
    if len(records) != len(index) or len(index) != len(positions)*len(geo.LAYERS):
        raise ValueError("Incomplete elevation check")
    rows = []
    for position in positions:
        rec = {k: position[k] for k in ("alternative", "datum", "source", "height_m")}
        target = int(position["height_m"])
        for layer in geo.LAYERS:
            tile = index[(rec["alternative"], rec["datum"], layer)]
            d = float(tile["centre_m"])-target
            rec[layer+"_difference_m"] = round(d, 2)
            for radius in (100, 250):
                low = float(tile[f"low_{radius}_m"])
                high = float(tile[f"high_{radius}_m"])
                if (low > high or int(tile[f"count_{radius}"]) < 1 or not 0 < low < 7000):
                    raise ValueError("Invalid native elevation summary")
                if radius == 250 and (low > float(tile["low_100_m"])
                                      or high < float(tile["high_100_m"])
                                      or int(tile["count_100"]) > int(tile["count_250"])):
                    raise ValueError("Broken nesting of elevation samples")
                rec[f"{layer}_gap_{radius}_m"] = round(
                    max(0., low-target, target-high), 2)
        rows.append(rec)
    return rows


def prereqs(directory):
    data = filemap(directory)
    return (log_receipts(data["saca-log.docx"]),
            sample_register(analyses(data["saca-rock.docx"])),
            centres(data["saca-c100.pdf"], geo.read(SRC/"marks.csv")))


def replay(directory=None):
    headers, marks = checked_headers()
    files = {}
    names = ("log-images.csv", "laboratory.csv", "centre-check.csv")
    if directory is not None:
        raw = prereqs(directory)
        files.update({name: geo.tab(rows) for name, rows in zip(names, raw, strict=True)})
        register = raw[1]
    else:
        for name in names:
            files[name] = (OUT/name).read_bytes()
        register = geo.read(OUT/names[1])
    links = attach(register)
    positions = candidates(headers, marks, register, links)
    sf = "elevations.csv"
    if directory is not None:
        values = elevations(directory, positions)
        files[sf] = geo.tab(values)
    else:
        values = geo.read(OUT/sf)
        files[sf] = (OUT/sf).read_bytes()
    results = {"grid": frame(), "attachments": links, "positions": positions,
               "proximity": proximity(positions), "height-check": check_heights(positions, values)}
    for name, rows in results.items():
        files[name+".csv"] = geo.tab(rows)
    receipts = {file: sha256(data).hexdigest() for file, data in files.items()}
    for name in ("PLAN.md", "publications.csv", "tile-supplement.csv", "headers.csv",
                 "marks.csv", "ticks.csv", "codes.csv"):
        receipts["source/"+name] = geo.digest(SRC/name)
    for name in ("geometry-sources.csv", "labels.csv", "cuno-points.csv", "dated.csv",
                 "earlier-grid.csv"):
        receipts["parent/"+name] = geo.digest(geo.SRC/name)
    files["stations.json"] = geo.encoded(receipts)
    return files


def run(*, directory=None, write=False):
    if write and directory is None:
        raise ValueError("Regenerate from the original sources")
    files = replay(directory)
    if write:
        OUT.mkdir(exist_ok=True, parents=True)
    for name, data in files.items():
        if write:
            (OUT/name).write_bytes(data)
        elif (OUT/name).read_bytes() != data:
            raise ValueError(f"Check {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
