"""Independent checks on anonymous particle columns, cross-plots and distal panels.

No survey value is assigned from these diagnostic figures. Keep source pages private.
"""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from subprocess import check_output
from xml.etree import ElementTree
from zipfile import ZipFile

from benchmarks.andes_chaiten_loads import (
    AUDIT, BINS, BULK_KG_M3, OUT as PARENT, SOURCES,
    one_decimal, original, phi_quantile, read, size_percentages, tab,
)


OUT = PARENT / "crosschecks"
SNAPSHOTS = ("distal-increments", "cumulative-anomaly", "scatter", "distal-panels", "distal-labels")
DISTAL = 997
FIG7 = {"7a": 121, "7b": 61, "7c": 3}
# Encode no pairings for the three paper/table exceptions.
FIVE_CONTROLS = {11: "F12", 12: "F10", 13: "F09", 14: "F07", 15: "F06", 16: "F11",
                 17: "F21", 18: "F05", 19: "F24", 20: "CH71", 21: "F08", 22: "D08",
                 23: "F04", 27: "F20", 28: "F18", 29: "F15", 30: "F19", 31: "F16", 32: "F14"}


def check_shared_accumulation(sheet, target="AC", source="AA", first=9, last=19):
    """Validate one vertical shared recurrence without evaluating workbook code.

    The literal formula column in the archival CSV preserves formula text
    only. Empty text in a shared follower has a different meaning from a
    missing formula element. Check the original XML before interpreting it.
    This is deliberately restricted to the observed relative A1 pattern.
    """
    if not 2 <= first < last:
        raise ValueError("Expected a multi-row range with a preceding row")
    locations = {f"{target}{i}" for i in range(first, last + 1)}
    leader = f"{target}{first}"
    expression = f"{source}{first}+{target}{first - 1}"
    nodes = {}
    groups = {}
    for cell in sheet.findall(".//{*}c"):
        key = cell.get("r")
        equations = cell.findall("{*}f")
        if key in locations:
            if key in nodes or len(equations) != 1:
                raise ValueError(f"Expected one formula at {key}")
            nodes[key] = equations[0]
        for equation in equations:
            if equation.get("t") == "shared":
                groups.setdefault(equation.get("si"), []).append(key)
    if set(nodes) != locations:
        raise ValueError("Missing a shared formula cell")
    head = nodes[leader]
    index = head.get("si", "")
    if (
        len(index) > 10
        or not index.isascii()
        or not index.isdecimal()
        or int(index) >= 2**32
        or head.get("t") != "shared"
        or head.get("ref") != f"{leader}:{target}{last}"
        or head.text != expression
    ):
        raise ValueError(f"Check the shared range and relative formula at {leader}")
    if len(groups[index]) != len(locations) or set(groups[index]) != locations:
        raise ValueError("Unexpected shared formula membership")
    for key, equation in nodes.items():
        if key != leader and (equation.text or "ref" in equation.attrib):
            raise ValueError(f"Unexpected definition at shared follower {key}")


def checked_sheet(folder):
    """Verify the A16-S2 edition and shared range before reading caches."""
    with ZipFile(original(folder, "A16-S2")) as workbook:
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    check_shared_accumulation(sheet)
    return sheet


def extract_tables(folder):
    raw = check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(original(folder, "A16-S1")), "-"])
    page = raw.decode().split("\f")[1]
    lines = [line.split() for line in page.splitlines() if line.strip()]
    distal = [r for r in lines if len(r) == 6 and r[0].isdigit()]
    sheet = checked_sheet(folder)
    cells = {r.get("r"): r.findtext("{*}v") for r in sheet.findall(".//{*}c")}
    formulas = {r.get("r"): r.findtext("{*}f") for r in sheet.findall(".//{*}c")}
    columns = read(SOURCES / "Alfano-SM2.csv")[22:]
    if len(distal) != 42 or len(columns) != len(distal):
        raise ValueError("Changed row count in A16-S1 or A16-S2")
    increments = []
    for i, (paper, entry) in enumerate(zip(distal, columns, strict=True), 1):
        c = entry["column"]
        if any(abs(float(entry[k])-float(paper[j])) > .501 for j, k in enumerate(("northing", "easting"))):
            raise ValueError("Review SM1 and SM2 row order")
        numbers = [Decimal(cells.get(c+str(j)) or 0) for j in range(2, 20)]
        if numbers[0] != 0 or any(m < n for m, n in zip(numbers[1:], numbers)):
            raise ValueError("Check cumulative convention")
        increments.append(dict(column=c, row=i, sm1a_md=paper[2], sm1a_sigma=paper[3],
                               sm2_md=cells[c+"24"], sm2_sigma=cells[c+"25"],
                               **{"phi_"+str(u): str(w-v)
                                  for u, v, w in zip(BINS, numbers[:-1], numbers[1:], strict=True)}))
    exceptional = [dict(row=j, AA=cells.get("AA"+str(j)), AC=cells.get("AC"+str(j)),
                        AC_formula=formulas.get("AC"+str(j))) for j in range(8, 20)]
    return {"distal-increments.csv": tab(increments), "cumulative-anomaly.csv": tab(exceptional)}


def extract_figures(document):
    scatter, panels, labels = [], [], []
    page = document[49]
    for i, obj in enumerate(page.get_drawings(), 1):
        if i in range(11, 33):
            role = "proximal"
        elif i in range(33, 159, 3):
            role = "distal"
        else:
            continue
        b = obj["rect"]
        if len(obj["items"]) != 4 or obj["type"] != "f" or page.rotation or abs(b.width-6.55) > .04:
            raise ValueError("Changed scatter object")
        scatter.append(dict(path=i, role=role, x_pt=f"{(b.x0+b.x1)/2:.6f}", y_pt=f"{(b.y0+b.y1)/2:.6f}"))
    page = document[51]
    drawings = page.get_drawings()
    for panel, first in FIG7.items():
        for i in range(first, first+42):
            obj = drawings[i-1]
            b = obj["rect"]
            if (len(obj["items"]) != 4 or obj["type"] != "f" or page.rotation != 90
                    or page.rect.width != 792 or abs(b.width-1.87) > .02):
                raise ValueError("Changed map object")
            panels.append(dict(panel=panel, path=i, x_pt=f"{792-(b.y0+b.y1)/2:.6f}", y_pt=f"{(b.x0+b.x1)/2:.6f}"))
    # PDF word grouping joins adjacent labels in this frame. Parse the character boxes.
    figures = {p: [] for p in FIG7}
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["color"] != 197636 or round(span["size"], 3) not in (5.089, 6.725):
                    continue
                for char in span["chars"]:
                    if char["c"].isspace():
                        continue
                    x, y, u, v = char["bbox"]
                    code = "7a" if span["size"] < 6 else ("7b" if x < 380 else "7c")
                    figures[code].append((char["c"], 792-(y+v)/2, (x+u)/2))
    for panel, chars in figures.items():
        if len(chars) != (126 if panel == "7a" else 123):
            raise ValueError("Unexpected point-label character count")
        for start in range(0, len(chars), 3):
            left, dot, right = chars[start:start+3]
            if not (dot[0] == "." and left[0].isdigit() and right[0].isdigit() and
                    left[1] < dot[1] < right[1] and abs(left[2]-right[2]) < .01):
                raise ValueError("Review joined labels")
            labels.append(dict(panel=panel, index=start//3+1, x_pt=f"{dot[1]:.6f}", y_pt=f"{dot[2]:.6f}",
                               printed=left[0]+"."+right[0]))
    return {"scatter.csv": tab(scatter), "distal-panels.csv": tab(panels), "distal-labels.csv": tab(labels)}


def extract(folder):
    import pymupdf
    with pymupdf.open(original(folder, "A16")) as doc:
        snapshots = extract_figures(doc)
    snapshots.update(extract_tables(folder))
    return snapshots

def station_columns():
    records = read(AUDIT / "mass-crosswalk.csv")[22:]
    direct = {r["locality"]: r for r in read(SOURCES / "Watt-G.csv")}
    increments = read(OUT / "distal-increments.csv")
    result = []
    for row, x in zip(records, increments, strict=True):
        k = row["station"]
        c = x["column"]
        if "AX-"+c != row["sheet_id"]:
            raise ValueError("Workbook column changed")
        percentages = [u * BULK_KG_M3 / DISTAL for u in size_percentages(x)]
        total = sum(percentages)*DISTAL/100
        measured = Decimal(direct[k]["thickness_mm"])
        mass = measured * Decimal(DISTAL) / 1000
        mismatch = abs(total-DISTAL) > .0001
        if mismatch != (c == "AC"):
            raise ValueError("Check closure")
        med = phi_quantile(percentages, 50)
        sigma = (phi_quantile(percentages, 84)-phi_quantile(percentages, 16))/2
        if not mismatch and (abs(med-float(x["sm2_md"])) > .00001 or abs(sigma-float(x["sm2_sigma"])) > .00001):
            raise ValueError("Check nominal phi interpolation")
        def load(selection):
            return "" if mismatch else f"{float(mass)*sum(selection)/100:.8f}"
        result.append(dict(station=k, column=c, sm1a_md=x["sm1a_md"], sm2_md=x["sm2_md"],
                           sm1a_sigma=x["sm1a_sigma"], sm2_sigma=x["sm2_sigma"],
                           recovered_kg_m3=f"{total:.8f}", closure="no" if mismatch else "yes",
                           derived_md="" if mismatch else f"{med:.8f}",
                           derived_sigma="" if mismatch else f"{sigma:.8f}",
                           watt_mm=measured, derived_total_kg_m2=mass, sm1a_printed_g_m2=row["printed_g_m2"],
                           lapilli_kg_m2=load(percentages[:5]), coarse_kg_m2=load(percentages[5:10]),
                           fine_kg_m2=load(percentages[10:]), distance_km=row["sheet_km"]))
    return result


def cumulative_anomaly():
    """Check the cached numbers separately from the original worksheet XML."""
    rows = read(OUT / "cumulative-anomaly.csv")
    checked = []
    for prev, r in zip(rows, rows[1:]):
        prior = float(prev["AC"] or 0)
        repeat = prior + float(r["AA"])
        cached = float(r["AC"])
        if repeat != cached:
            raise ValueError("AC recurrence changed")
        checked.append(dict(row=r["row"], formula=r["AC_formula"], prior_AC=prev["AC"] or "0",
                            AA=r["AA"], predicted_AC=repr(repeat), cached_AC=r["AC"],
                            binary64_difference=repr(repeat-cached)))
    return checked


def scatter(distal):
    """Calibrate semilog scatter using only uncontested proximal controls."""
    import numpy as np
    controls = read(OUT / "scatter.csv")
    grids = {r["station"]: r for r in read(PARENT / "positions.csv")}
    columns = {r["station"]: r for r in read(PARENT / "column-check.csv")}
    paths = {int(r["path"]): r for r in controls}
    sheet = [grids[k]["sheet_distance_km"] for k in FIVE_CONTROLS.values()]
    sizes = [columns[k]["md_phi"] for k in FIVE_CONTROLS.values()]
    x = np.array([paths[i]["x_pt"] for i in FIVE_CONTROLS], float)
    y = np.array([paths[i]["y_pt"] for i in FIVE_CONTROLS], float)
    scale, base = np.polyfit(x, np.log10(np.array(sheet, float)), deg=1)
    step, start = np.polyfit(y, np.array(sizes, float), deg=1)
    rows = []
    for r in controls:
        index = int(r["path"])
        d = 10**(scale*float(r["x_pt"])+base)
        md = step*float(r["y_pt"])+start
        if r["role"] == "distal":
            target = distal[(index-33)//3]
            reference_d, reference_md = target["distance_km"], target["sm2_md"]
            station = target["station"]
        else:
            station = FIVE_CONTROLS.get(index, "")
            reference_d = grids[station]["sheet_distance_km"] if station else ""
            reference_md = columns[station]["md_phi"] if station else ""
        rows.append(dict(path=index, role="unmatched" if not station else r["role"],
                         inferred_distance_km=f"{d:.5f}", inferred_md_phi=f"{md:.5f}",
                         comparison=station, target_distance_km=reference_d,
                         delta_distance_km=f"{d-float(reference_d):+.5f}" if station else "",
                         target_md_phi=reference_md, delta_md_phi=f"{md-float(reference_md):+.5f}" if station else ""))
    summary = dict(log10_km_per_pt=round(float(scale), 10), log10_km_intercept=round(float(base), 10),
                   md_per_pt=round(float(step), 10), md_intercept=round(float(start), 10))
    return rows, summary


def distal_maps(distal):
    """Match map centres from positions only. Report inventories for the unled load labels."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    points = {k: [q for q in read(OUT / "distal-panels.csv") if q["panel"] == k] for k in FIG7}
    labels = {k: [q for q in read(OUT / "distal-labels.csv") if q["panel"] == k] for k in FIG7}
    direct = {r["locality"]: r for r in read(SOURCES / "Watt-G.csv")}
    lonlat = np.array([[direct[r["station"]][q] for q in ("longitude", "latitude")] for r in distal], float)
    design = np.c_[lonlat, np.ones(len(lonlat))]
    guess = (lonlat-[-72.6514, -42.8349])*[43, -44]+[404, 177]
    xy = {key: np.array([[r["x_pt"], r["y_pt"]] for r in readings], float) for key, readings in points.items()}
    rows = []
    offsets = {}
    for k in ("7b", "7c"):
        delta = xy[k]-xy["7a"]
        offsets[k] = dict(translation_pt=delta.mean(axis=0).round(5).tolist(),
                          max_residual_pt=round(float(np.linalg.norm(delta-delta.mean(axis=0), axis=1).max()), 5))
    # Stabilize a one-to-one assignment by alternating a planar transform and the assignment.
    def indices(obj):
        return linear_sum_assignment(cdist(obj, xy["7a"]))[1]
    order = indices(guess)
    for _ in range(10):
        affine = np.linalg.lstsq(design, xy["7a"][order], rcond=None)[0]
        fitted = design @ affine
        alternate = indices(fitted)
        if np.array_equal(order, alternate):
            break
        order = alternate
    else:
        raise ValueError("Distal position assignment did not stabilize")
    err = np.linalg.norm(fitted-xy["7a"][order], axis=1)
    if max(err) >= .20 or not np.array_equal(cdist(fitted, xy["7a"]).argmin(axis=1), order):
        raise ValueError("Check distal geometry or registration")
    costs, matches = {}, {}
    for k in FIG7:
        centres = np.array([[r["x_pt"], r["y_pt"]] for r in labels[k]], float)
        costs[k] = cdist(xy[k][order], centres)
        matches[k] = dict(zip(*linear_sum_assignment(costs[k]), strict=True))
    saved = []
    for i, (site, j) in enumerate(zip(distal, order, strict=True)):
        keep = np.arange(len(order)) != i
        fit = np.linalg.lstsq(design[keep], xy["7a"][order[keep]], rcond=None)[0]
        held = hypot(*(design[i]@fit-xy["7a"][j]))
        r = dict(station=site["station"], column=site["column"], registration_pt=f"{err[i]:.5f}",
                 leave_one_out_pt=f"{held:.5f}", paper_md=site["sm1a_md"])
        for panel in FIG7:
            mapped = matches[panel].get(i)
            mark = points[panel][j]
            text = labels[panel][mapped] if mapped is not None else None
            if panel == "7a" and Decimal(text["printed"]) != Decimal(site["sm1a_md"]):
                raise ValueError("Only the 7a medians have complete text confirmation")
            r[panel+"_path"] = mark["path"]
            r[panel+"_nearest_assignment"] = text["index"] if text else ""
            r[panel+"_text"] = text["printed"] if text else ""
            r[panel+"_gap_pt"] = f"{costs[panel][i,mapped]:.5f}" if text else ""
        rows.append(r)
        saved.append(held)
    # Inventory comparison avoids forcing neighbouring labels onto a station.
    inventory = []
    for key, term in (("7b", "coarse"), ("7c", "fine")):
        actual = Counter(Decimal(r["printed"]) for r in labels[key])
        predictions = [Decimal(r[term+"_kg_m2"]) for r in distal if r["closure"] == "yes"]
        direct_round = Counter(one_decimal(x) for x in predictions)
        double = Counter(one_decimal(x.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)) for x in predictions)
        for x in sorted(actual.keys() | direct_round.keys() | double.keys()):
            inventory.append(dict(panel=key, kg_m2=x, plotted=actual[x],
                                  expected_direct=direct_round[x], expected_via_0_01=double[x]))
    summary = dict(affine_lon_lat_intercept=affine.round(7).tolist(), offsets=offsets,
                   median_error_pt=round(float(np.median(err)), 5), max_error_pt=round(float(max(err)), 5),
                   max_withheld_error_pt=round(max(saved), 5))
    return rows, inventory, summary


def files():
    sites = station_columns()
    points, scatter_axes = scatter(sites)
    maps, distribution, geographic = distal_maps(sites)
    details = {"figure_5a": scatter_axes, "figure_7": geographic}
    results = {"mass-balance.csv": tab(sites), "duplicate-check.csv": tab(cumulative_anomaly()),
               "scatter-check.csv": tab(points), "figure7.csv": tab(maps), "load-inventory.csv": tab(distribution),
               "registration.json": (json.dumps(details, indent=2, ensure_ascii=False)+"\n").encode()}
    products = {k+".csv": (OUT/(k+".csv")).read_bytes() for k in SNAPSHOTS}
    hashes = [f"{sha256(raw).hexdigest()}  {k}\n" for k, raw in sorted({**products, **results}.items())]
    results["SHA256SUMS"] = "".join(hashes).encode()
    return results


def run(verify=False, originals=None):
    outputs = extract(originals) if originals else files()
    if not verify:
        OUT.mkdir(exist_ok=True, parents=True)
    for key, raw in outputs.items():
        if verify:
            if (OUT / key).read_bytes() != raw:
                raise ValueError(f"Changed A16 check {key}")
        else:
            (OUT / key).write_bytes(raw)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path, help="Extract source figures and numerical snapshots only")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--workbook-only",
        action="store_true",
        help="With --originals and --verify, check only the A16-S2 edition and AC9:AC19 formula structure",
    )
    args = parser.parse_args(argv)
    if args.workbook_only:
        if args.originals is None or not args.verify:
            parser.error("--workbook-only requires --originals DIR and --verify")
        checked_sheet(args.originals)
        print("A16-S2 SHA-256 and AC9:AC19 shared formula verified. Cached values were not tested.")
    else:
        run(args.verify, args.originals)


if __name__ == "__main__":
    main()
