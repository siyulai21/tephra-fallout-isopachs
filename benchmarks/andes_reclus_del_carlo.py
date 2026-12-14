"""Compare Del Carlo et al. (2018) Table 1 with Fig. 1 and the pinned BOOM edition.

Read the original papers and archive locally. Publish original factual readings,
derived checks and aggregate archive comparisons only. No fitted eruption here.
"""
import argparse
from collections import Counter
from decimal import Decimal
from itertools import combinations
from pathlib import Path
import re

import numpy as np
from PIL import Image

from benchmarks import andes_boom as boom
from benchmarks import andes_reclus_terrain as terrain
from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from src.Laea import make_laea_transform


SRC = terrain.SRC
OUT = terrain.OUT / "del-carlo"
PLAN = "c4a60851ce80576dbc1c2d9fd65400b9cc98514a6960116fe46881ea6ab5a3f9"
ARTICLE = "ab9c4b46262e06abaf91d50b8c28827e98bf0a7823b41984b3add9cc1cfd2b58"
JPEG = "38d4a5657f9bf88d367db80ec22c1812022dde64454c5d6f26ba0ca01b23c13e"
SCALE = (115.5, 449.5, 400)
NAMES = ("PA-1", "RTB-1", "RTB-2", "LA-1", "EO-1", "EO-2", "ROH-2", "AR-1", "RR-2")
GEO = "lonlat"
PROJECTED = "laea"
LAEA = make_laea_transform(-72.5, -52.5)[0]
ORIGINALS = ("sites", "layers", "dates", "F1", "tiles")


def dms(value):
    """Table 1 is entirely south and west. Preserve the last printed decimal place."""
    if not re.fullmatch(r"\d{2,3} \d{1,2} \d{1,2}\.\d{1,2}", value):
        raise ValueError(f"Unsupported DMS {value!r}")
    d, m, s = map(Decimal, value.split())
    if not (d <= 90 and m < 60 and s < 60):
        raise ValueError(f"Invalid sexagesimal coordinate {value!r}")
    return -(3600*d + 60*m + s)/3600, boom.half(s)/3600


def original():
    if terrain.digest(SRC / "D18-CHECK.md") != PLAN:
        raise ValueError("Changed comparison plan")
    sites, layers, dates, marks, tiles = (read_csv(SRC / f"D18-{k}.csv") for k in ORIGINALS)
    if (tuple(r["station"] for r in sites) != NAMES
            or len(layers) != 16 or len(set(r["sample"] for r in layers)) != 16
            or {r["section"] for r in layers} != set(NAMES)
            or any(r["sample"][:-1] != r["section"] for r in layers)
            or Counter(r["group"] for r in layers) != {"Rh1": 9, "Tr": 4, "Rh2": 3}
            or len(dates) != 12 or len(set(r["lab"] for r in dates)) != 12
            or len(marks) != 8 or len(set(r["marker"] for r in marks)) != 8
            or any(terrain.source(r["tile"]) != r["url"] for r in tiles)):
        raise ValueError("Incomplete station, layer, age, figure or terrain register")
    levels = {r["sample"]: r for r in layers}
    if {n for n, r in levels.items() if r["group"] == "Rh2"} != {"EO-2B", "RTB-2B", "LA-1B"}:
        raise ValueError("Recheck Reclus evidence")
    for r in dates:
        link = r["Reclus_layer"]
        if link and (r["dated_sample"][:-1] != levels[link]["section"] or levels[link]["group"] != "Rh2"):
            raise ValueError("Do not transfer chronological limits between sections")
        if (r["cal_median"] != "Modern"
                and not int(r["cal_2sigma_low"]) <= int(r["cal_median"]) <= int(r["cal_2sigma_high"])):
            raise ValueError("Mislabeled age")
    return (sites, levels, {r["dated_sample"]: r for r in dates}, marks,
            {r["tile"]: r["sha256"] for r in tiles})


def printed(sites):
    return {r["station"]: tuple(dms(r[k]) for k in ("longitude_W", "latitude_S")) for r in sites}


def archive(path, levels, dates):
    """Keep source rows local. Check every linked analysis and dated contact."""
    groups = {k: [] for k in NAMES}
    conflicts = set()
    present = set()
    for row in boom.records(path):
        if row["authors"] != "Del Carlo et al., 2018":
            continue
        if row["source"].lower() != "https://doi.org/10.1016/j.quascirev.2018.07.028":
            raise ValueError("Changed source locator")
        name = row["sample"]
        if name in levels:
            source = boom.reading(levels[name]["thickness_cm"].replace("–", "-"))
            if row["value"] != source:
                conflicts.add(name)
            if (row["event"] == ("Reclus", "R1")) != (levels[name]["fig3_label"] == "R1"):
                raise ValueError("Inspect a new R1 assignment")
        elif name not in dates or row["value"] != ("blank",):
            raise ValueError("Unclassified sample")
        present.add(name)
        groups[name[:-1]].append(row)
    if not set(levels) <= present:
        raise ValueError("Unmatched field sample")
    positions = {}
    for name, entries in groups.items():
        pts = {r["pos"] for r in entries}
        if len(pts) != 1 or any("Position_Issue" in r["code"] for r in entries):
            raise ValueError(f"Check {name} location history")
        positions[name] = tuple((q, boom.half(q)) for q in pts.pop())
    flat = sum(groups.values(), [])
    r1 = [r for r in flat if r["event"] == ("Reclus", "R1")]
    ledger = dict(archive_sha256=boom.DIGEST, rows=len(flat),
                  blank=sum(not boom.quantity(r) for r in flat), samples=len(present),
                  measured_layers=len(set(levels) & present),
                  date_samples_missing=sorted(set(dates) - present),
                  thickness_conflicts=sorted(conflicts),
                  R1_rows=len(r1), R1_analyses=sum(boom.quantity(r) for r in r1),
                  R1_layers=sorted({r["sample"] for r in r1 if boom.quantity(r)}))
    return positions, ledger


def status(one, two):
    if all(v == w for (v, _), (w, _) in zip(one, two, strict=True)):
        return "same"
    if all(abs(v-w) <= h+g for (v, h), (w, g) in zip(one, two, strict=True)):
        return "display compatible"
    return "different"


def xy(precision):
    return {name: tuple(float(v) for v, _ in p) for name, p in precision.items()}


def marks_at(stations, markers):
    """The single RTB dot provides only one degree of freedom in the location check."""
    rtb = np.mean([stations["RTB-1"], stations["RTB-2"]], axis=0)
    return np.asarray([rtb if row["marker"] == "RTB" else stations[row["marker"]] for row in markers])


def examine_jpeg(path, markers):
    """Native pixel centres have integer coordinates. Exclude leaders outside the dot footprint."""
    if terrain.digest(path) != JPEG:
        raise ValueError("Supply the original embedded Fig. 1 JPEG")
    with Image.open(path) as image:
        if image.size != (1033, 1038):
            raise ValueError("Changed Fig. 1 dimensions")
        grey = np.asarray(image.convert("L"))
    for row in markers:
        x, y, d = map(float, (row["x"], row["y"], row["diameter_px"]))
        j, i = np.ogrid[:grey.shape[0], :grey.shape[1]]
        dark = ((i-x)**2+(j-y)**2 <= (d/2+1)**2) & (grey < 70)
        rr, cc = np.nonzero(dark)
        if (not 170 <= dark.sum() <= 235 or np.hypot(cc.mean()-x, rr.mean()-y) > 1
                or grey[int(round(y)), int(round(x))] > 10):
            raise ValueError(f'Check figure reading at {row["marker"]}')
    for x in SCALE[:2]:
        if np.count_nonzero(grey[916:936, int(x)-1:int(x)+3] < 82) < 9:
            raise ValueError("Recheck scale bar")


def design(points, projection):
    if projection == PROJECTED:
        u, v = LAEA.transform(*points.T)
        return np.column_stack((u, v, np.ones(len(points))))
    if projection == GEO:
        return np.column_stack((points + [72.5, 52.5], np.ones(len(points))))
    raise ValueError("Expected laea or lonlat")


def residuals(controls, test, target, projection):
    """Fit without each target. Coordinates in test never enter the corresponding calibration."""
    x, z = design(controls, projection), design(test, projection)
    values = []
    for i in range(len(target)):
        keep = np.arange(len(target)) != i
        coef, _, rank, _ = np.linalg.lstsq(x[keep], target[keep], rcond=None)
        if rank != 3:
            raise ValueError("Collinear controls")
        values.append(np.linalg.norm(z[i] @ coef - target[i]))
    return np.asarray(values)


def offsets(controls, test, projection):
    """Pixel sensitivity to moving every mark independently by at most one px.

    For a held station i, control dot changes u_j affect predicted minus read
    position by sum_j a_j*u_j - u_i. The exact disc of possible displacements
    has radius 1 + sum_j |a_j|. The same marks occur in both comparisons so
    comparing disjoint discs in error *magnitude* is conservative.
    """
    x, z = design(controls, projection), design(test, projection)
    shifts = []
    for i in range(len(controls)):
        keep = np.arange(len(controls)) != i
        a, _, rank, _ = np.linalg.lstsq(x[keep].T, z[i], rcond=None)
        if rank != 3 or not np.allclose(x[keep].T @ a, z[i], atol=1e-9, rtol=0):
            raise ValueError("Control prediction not estimable")
        shifts.append(1.0 + np.abs(a).sum())
    return np.asarray(shifts)


def perturb(points, markers):
    """Post hoc one-pixel stress, independent of source and map calibration."""
    centres = {key: marks_at(pos, markers) for key, pos in points.items()}
    target = np.asarray([(float(r["x"]), float(r["y"])) for r in markers])
    rows = []
    for projection in (PROJECTED, GEO):
        for base, fit in centres.items():
            bands = {}
            for version, trial in centres.items():
                e = residuals(fit, trial, target, projection)
                d = offsets(fit, trial, projection)
                bands[version] = (np.maximum(0.0, e-d), e+d)
            for i, mark in enumerate(markers):
                t0, t1 = (b[i] for b in bands["table"])
                a0, a1 = (b[i] for b in bands["archive"])
                verdict = "table" if t1 < a0 else "archive" if a1 < t0 else "overlap"
                rows.append(dict(projection=projection, controls=base, marker=mark["marker"],
                                 table_min_px=round(float(t0), 3), table_max_px=round(float(t1), 3),
                                 archive_min_px=round(float(a0), 3), archive_max_px=round(float(a1), 3),
                                 smaller_residual=verdict))
    return rows


def figure(points, markers):
    centres = {key: marks_at(pos, markers) for key, pos in points.items()}
    target = np.asarray([(float(r["x"]), float(r["y"])) for r in markers])
    diam = np.asarray([float(r["diameter_px"]) for r in markers])
    errors = {}
    stats = []
    for projection in (PROJECTED, GEO):
        for base, fit in centres.items():
            for version, trial in centres.items():
                e = residuals(fit, trial, target, projection)
                label = f"{projection}_{base}_{version}"
                errors[label] = e
                stats.append(dict(projection=projection, controls=base, tested=version,
                                  median_px=round(float(np.median(e)), 3),
                                  max_px=round(float(e.max()), 3),
                                  median_diameters=round(float(np.median(e/diam)), 3),
                                  mean_px=round(float(e.mean()), 3), within_diameter=int((e <= diam).sum())))
    held = []
    for i, row in enumerate(markers):
        item = {"marker": row["marker"]}
        for name, e in errors.items():
            item[name+"_px"] = round(float(e[i]), 3)
            item[name+"_diameters"] = round(float(e[i]/diam[i]), 3)
        held.append(item)
    a, b, km = SCALE
    pairs = []
    for i, j in combinations(range(len(markers)), 2):
        delta = np.linalg.norm(target[i] - target[j])
        r = dict(first=markers[i]["marker"], second=markers[j]["marker"],
                 map_px=round(float(delta), 3), bar_km=round(float(delta*km/(b-a)), 3))
        for name, model in centres.items():
            value = boom.GEOD.inv(*model[i], *model[j])[2]/1000
            r[name+"_km"] = round(value, 3)
            r[name+"_error_km"] = round(value-delta*km/(b-a), 3)
        pairs.append(r)
    return held, stats, pairs


def tab(rows):
    return csv_bytes(list(rows[0]), rows)


def tables(data):
    """Independent of the external compiler and optional terrain downloads."""
    sites, levels, dates, marks, _ = data
    pts = xy(printed(sites))
    held, _, pairs = figure({"table": pts}, marks)
    locations = []
    for r in sites:
        key = r["station"]
        lon, lat = pts[key]
        tile, col, row = terrain.cell(lon, lat)
        locations.append(dict(section=key, lon=round(lon, 8), lat=round(lat, 8),
                              mask=terrain.mask(lon, lat), tile=tile, col=col, row=row,
                              sample_ids=" ".join(k for k, m in levels.items() if m["section"] == key),
                              dates=" ".join(k for k in dates if k[:-1] == key)))
    return {"positions.csv": tab(locations), "table-only.csv": tab(held), "scale.csv": tab(pairs)}


def external(data, inventory, directory):
    sites, levels, dates, marks, hashes = data
    original_points = printed(sites)
    copied, ledger = archive(inventory, levels, dates)
    pts = xy(original_points)
    compared = xy(copied)
    records = []
    for key in NAMES:
        lon, lat = pts[key]
        x, y = compared[key]
        d = boom.GEOD.inv(lon, lat, x, y)[2]
        heights = terrain.height(directory, hashes, lon, lat)
        bo_height = terrain.height(directory, hashes, x, y)
        records.append(dict(section=key, display=status(original_points[key], copied[key]),
                            separation_m=round(d), table_mask=terrain.mask(lon, lat),
                            archive_mask=terrain.mask(x, y),
                            **{f"table_{n}": v for n, v in heights.items()},
                            **{f"archive_{n}": v for n, v in bo_height.items()}))
    versions = {"table": pts, "archive": compared}
    held, summary, pairs = figure(versions, marks)
    ledger["R1_readings"] = {k: levels[k]["thickness_cm"] for k in ledger["R1_layers"]}
    ledger["bar"] = dict(x0=SCALE[0], x400=SCALE[1], km=SCALE[2])
    ledger["RTB_table_separation_m"] = round(boom.GEOD.inv(*pts["RTB-1"], *pts["RTB-2"])[2], 2)
    ledger["RTB_archive_shared_coordinates"] = compared["RTB-1"] == compared["RTB-2"]
    for name in ("table", "archive"):
        distances = [abs(r[name+"_error_km"]) for r in pairs]
        ledger[name+"_pair_checks"] = dict(n=len(distances),
            median_abs_error_km=round(float(np.median(distances)), 3), max_abs_error_km=round(max(distances), 3))
    ledger["scale_pair_table_closer"] = sum(
        bool(abs(r["table_error_km"]) < abs(r["archive_error_km"])) for r in pairs)
    ledger["scale_pair_ties"] = sum(
        bool(abs(r["table_error_km"]) == abs(r["archive_error_km"])) for r in pairs)
    return {"comparison.csv": tab(records), "held.csv": tab(held), "figure.csv": tab(summary),
            "jitter.csv": tab(perturb(versions, marks)),
            "summary.json": json_bytes(ledger)}


def manifest():
    files = [SRC / "D18-CHECK.md"] + [SRC / f"D18-{key}.csv" for key in ORIGINALS]
    files += [OUT / f for f in ("positions.csv", "table-only.csv", "scale.csv", "comparison.csv",
                                "held.csv", "figure.csv", "jitter.csv", "summary.json")]
    return "".join(f"{terrain.digest(f)}  {f.relative_to(terrain.ROOT)}\n" for f in files).encode()


def run(*, inventory=None, directory=None, pdf=None, figure1=None, write=False):
    """In offline mode, recalculate every field that needs only the public DMS and marker readings."""
    data = original()
    if pdf is not None and terrain.digest(pdf) != ARTICLE:
        raise ValueError("Expected the archived Del Carlo et al. edition")
    if figure1 is not None:
        examine_jpeg(figure1, data[3])
    if (inventory is None) != (directory is None):
        raise ValueError("Supply both pinned BOOM source and GLO-90 directory")
    if write and any(v is None for v in (inventory, directory, pdf, figure1)):
        raise ValueError("Rebuilding requires all four external sources")
    outputs = tables(data)
    if inventory is not None:
        outputs.update(external(data, inventory, directory))
    for name, body in outputs.items():
        path = OUT / name
        if write:
            OUT.mkdir(exist_ok=True, parents=True)
            path.write_bytes(body)
        elif path.read_bytes() != body:
            raise ValueError(f"Changed section check {name}")
    checksum = OUT / "SHA256SUMS"
    if write:
        checksum.write_bytes(manifest())
    elif checksum.read_bytes() != manifest():
        raise ValueError("Changed inputs or outputs")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, help="Pinned BOOMDataset.csv")
    parser.add_argument("--directory", type=Path, help="Directory with all seven GLO-90 tiles")
    parser.add_argument("--pdf", type=Path, help="Published Del Carlo et al. paper")
    parser.add_argument("--figure1", type=Path, help="Use pdfimages -j -f 2 -l 2 and pass the extracted JPEG")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run(**vars(args))
    print("Verified", len(result), "recomputed products")
