"""Recover the component loads for Alfano et al. (2016), conditional on station and layer.

Extract the native PDF mark, leader and type coordinates in the displayed orientation.
Retain the Oxford manuscript and original review images outside this repository.
"""
import argparse
import csv
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from hashlib import sha256
from io import StringIO
import json
from math import hypot, pi
from pathlib import Path
from subprocess import check_output
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/sources/chaiten-2008"
AUDIT = ROOT / "data/audits/chaiten-2008"
OUT = AUDIT / "loads"
# A station name, median grain size, lapilli, coarse ash, fine ash.
PANELS = ("1b", "6a", "6b", "6c", "6d")
FIG6_PATHS = {"6a": (71, 93, 33), "6b": (3, 29, 4), "6c": (199, 221, 98), "6d": (143, 165, 71)}
FIRST = tuple(range(27, 39)) + tuple(range(40, 50))
FIRST_LEADERS = (39, *range(50, 71))  # Path 71 exactly overprints path 69 at D08.
# Station correspondence from the labelled Fig. 1b to all four Fig. 6 panels,
# before checking the coordinate pairs, size fraction totals or layer values.
FIRST_TO_SIXTH = (48, 47, 46, 49, 37, 38, 45, 44, 43, 42, 41, 40, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27)
CHALLENGE = ("F23", "F43", "CH71")
BINS = list(range(-5, 12))
LOADING = Decimal("12.5")  # 1 cm at 1250 kg/m³
TENTH = Decimal(".1")
# Class edges inferred from rounded mass percentages and the stated calculation.
# Exact 2**(-phi) in mm diverges from the reproduced bins above phi 3.
SIEVES = (64, 32, 16, 8, 4, 2, 1, .5, .25, .125, .063, .032, .016, .008, .004, .002, .001, .0005)
EXACT_EDGES = tuple(2.**(-phi) for phi in range(-6, 12))
PARTICLE_KG_M3 = 2140
BULK_KG_M3 = 1250
SNAPSHOTS = ("distribution", "sheet-statistics", "particle-increments", "marks", "leaders", "labels")


def read(path):
    with path.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def tab(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def original(folder, ident):
    r, = (r for r in read(SOURCES / "originals.csv") if r["id"] == ident)
    path = folder / r["local_name"]
    if sha256(path.read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError(f"Wrong edition of {ident}")
    return path


def extract_table(folder):
    content = check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(original(folder, "A16-S1")), "-"])
    pages = content.decode().split("\f")
    a = {}
    for i, line in enumerate(pages[0].splitlines()[4:26], 1):
        name, n, e, median, sd, value, km = line.split()
        a[name] = dict(station=name, pdf_row=i, md_phi=median, sigma_phi=sd)
    b = []
    for line in pages[2].splitlines():
        row = line.split()
        if not row or row[0] not in a:
            continue
        b.append(dict(**a[row[0]], distribution_row=len(b)+1,
                      **{"phi_"+str(i): v for i, v in zip(BINS, row[1:], strict=True)}))
    if len(b) != 22 or len({r["station"] for r in b}) != 22:
        raise ValueError("Changed composition register")
    with ZipFile(original(folder, "A16-S2")) as file:
        sheet = ElementTree.fromstring(file.read("xl/worksheets/sheet1.xml"))
    cells = {r.get("r"): r.findtext("{*}v") for r in sheet.findall(".//{*}c")}
    if any(Decimal(cells["A"+str(i)]) != i-8 or Decimal(cells["B"+str(i)]) != Decimal(2)**(8-i)
           for i in range(2, 20)):
        raise ValueError("Check nominal class and size axes")
    sheet_values = [dict(column=c, md_phi=cells[c+"24"], sigma_phi=cells[c+"25"])
                    for c in "CDEFGHIJKLMNOPQRSTUVWX"]
    increments = []
    for row in sheet_values:
        c = row["column"]
        numbers = [Decimal(cells.get(c+str(i)) or 0) for i in range(2, 20)]
        if numbers[0] != 0 or any(x > y for x, y in zip(numbers, numbers[1:])):
            raise ValueError("Recheck cumulative particle number convention")
        increments.append(dict(column=c, **{
            "phi_"+str(i): str(v-u) for i, u, v in zip(BINS, numbers[:-1], numbers[1:], strict=True)
        }))
    return {"distribution.csv": tab(b), "sheet-statistics.csv": tab(sheet_values),
            "particle-increments.csv": tab(increments)}


def extract_figures(doc):
    marks, lines, labels = [], [], []
    for page_no, groups in ((46, ("1b",)), (51, PANELS[1:])):
        page = doc[page_no-1]
        right = page.rect.width
        if right != 792 or page.rotation != 90:
            raise ValueError("Unexpected rotation or page size")
        ds = page.get_drawings()
        words = page.get_text("words")
        if page_no == 46 and ds[68]["items"] != ds[70]["items"]:
            raise ValueError("D08 leader paths no longer coincide")
        for name in groups:
            if name == "1b":
                targets, leads, glyphs = FIRST, FIRST_LEADERS, range(14, 36)
            else:
                i, j, k = FIG6_PATHS[name]
                targets, leads, glyphs = range(i, i+22), range(j, j+22), range(k, k+22)
            for index in targets:
                point = ds[index-1]
                rect = point["rect"]
                if len(point["items"]) != 4 or point["type"] != "f" or not 1.74 < rect.width < 1.82:
                    raise ValueError("Changed mark")
                x, y = right-(rect.y0+rect.y1)/2, (rect.x0+rect.x1)/2
                marks.append(dict(panel=name, pdf_page=page_no, path=index, x=f"{x:.6f}", y=f"{y:.6f}",
                                  width=f"{rect.height:.5f}", height=f"{rect.width:.5f}"))
            for index in leads:
                item = ds[index-1]["items"][0]
                if item[0] != "l":
                    raise ValueError("Recheck leader type")
                a, b = item[1:]
                lines.append(dict(panel=name, path=index, x1=f"{right-a.y:.6f}", y1=f"{a.x:.6f}",
                                  x2=f"{right-b.y:.6f}", y2=f"{b.x:.6f}"))
            for index in glyphs:
                x, y, u, v, s, *_ = words[index-1]
                if name != "1b" and abs((u-x)-7.52) > .02:
                    raise ValueError("Check that type is station text")
                labels.append(dict(panel=name, word=index, x=f"{right-v:.6f}", y=f"{x:.6f}",
                                   right=f"{right-y:.6f}", bottom=f"{u:.6f}", printed=s))
    return {"marks.csv": tab(marks), "leaders.csv": tab(lines), "labels.csv": tab(labels)}


def private_cards(doc, folder, marks):
    """Original-page crops and overlays. Each b/c/d quantity at the same site gets a separate card."""
    import pymupdf as pdf
    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("Set a scratch directory outside the repository")
    folder.mkdir(parents=True, exist_ok=True)
    for page_no in (46, 51):
        selected = [r for r in marks if int(r["pdf_page"]) == page_no]
        page = doc[page_no-1]
        with pdf.open() as registered:
            registered.insert_pdf(doc, from_page=page_no-1, to_page=page_no-1)
            shown = registered[0]
            shown.remove_rotation()
            for r in selected:
                x, y = float(r["x"]), float(r["y"])
                key = r["panel"] + "-" + r["path"]
                part = pdf.Rect(x-60, y-55, x+60, y+55)
                image = page.get_pixmap(matrix=pdf.Matrix(7, 7), clip=part)
                image.save(folder / (key+"-native.png"))
                with pdf.open() as foil:
                    q = foil.new_page(width=image.width, height=image.height)
                    q.insert_image(q.rect, pixmap=image)
                    u, v = 7*x-image.x, 7*y-image.y
                    q.draw_circle(pdf.Point(u, v), 12, color=(0, .42, .88), width=2)
                    q.draw_line(pdf.Point(u+12, v), pdf.Point(u+96, v+32), color=(0, .42, .88), width=2)
                    q.insert_text((u+96, v+32), key, fontsize=19, color=(0, .25, .7))
                    q.get_pixmap().save(folder / (key+"-marked.png"))
                shown.draw_circle(pdf.Point(x, y), 1.2, color=(0, .42, .88), width=.23)
                shown.draw_line(pdf.Point(x+1, y), pdf.Point(x+3, y+4), color=(0, .42, .88), width=.16)
                shown.insert_text((x+3, y+4), r["path"], fontsize=1.5, color=(0, .25, .7))
            registered.save(folder/f"page-{page_no}-numbered.pdf")


def extract(folder, private=None):
    import pymupdf as pdf
    with pdf.open(original(folder, "A16")) as doc:
        outputs = extract_figures(doc)
        if private:
            private_cards(doc, private, list(csv.DictReader(StringIO(outputs["marks.csv"].decode()))))
    outputs.update(extract_table(folder))
    return outputs


def pairings(folder=OUT):
    """Pair marks and printed values using end-to-mark and end-to-label distances only."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    panels = {}
    for panel in PANELS:
        def group(name):
            return [r for r in read(folder / (name+".csv")) if r["panel"] == panel]
        marks, leaders, labels = map(group, ("marks", "leaders", "labels"))
        if not len(marks) == len(leaders) == len(labels) == 22:
            raise ValueError("Missing source objects")
        xy = np.array([[r["x"], r["y"]] for r in marks], float)
        endpoints = np.array([[[r["x"+k], r["y"+k]] for k in ("1", "2")] for r in leaders], float)
        rectangle = np.array([[r["x"], r["y"], r["right"], r["bottom"]] for r in labels], float)
        centres = (rectangle[:, :2]+rectangle[:, 2:])/2
        costs = np.stack([cdist(xy, endpoints[:, k]) for k in (0, 1)])
        cost = np.min(costs, axis=0)
        ids, line = linear_sum_assignment(cost)
        direction = np.argmin(costs[:, ids, line], axis=0)
        ends = endpoints[line, 1-direction]
        gaps = cdist(ends, centres)
        _, glyph = linear_sum_assignment(gaps)
        if np.any(cost[ids, line] > 1.) or np.any(gaps[ids, glyph] > 10.):
            raise ValueError("Implausible mark or glyph gap")
        panel_rows = {}
        for i, row in enumerate(marks):
            key = int(row["path"])
            panel_rows[key] = dict(**row, line=leaders[line[i]]["path"], word=labels[glyph[i]]["word"],
                                   printed=labels[glyph[i]]["printed"], marker_gap_pt=f"{cost[i, line[i]]:.5f}",
                                   centre_gap_pt=f"{gaps[i, glyph[i]]:.5f}",
                                   nearest_label="yes" if np.argmin(gaps[i]) == glyph[i] else "no")
        panels[panel] = panel_rows
    linked = []
    for i, first in enumerate(FIRST_TO_SIXTH):
        key = panels["1b"][first]
        for panel in PANELS:
            idx = first if panel == "1b" else FIG6_PATHS[panel][0]+i
            linked.append(dict(station=key["printed"], **panels[panel][idx]))
    return linked

def size_percentages(increments, edges=SIEVES):
    """Recover the class masses in 1 m³ using the manuscript's sphere convention."""
    result = []
    for i, upper, lower in zip(BINS, edges[:-1], edges[1:], strict=True):
        count = float(increments["phi_"+str(i)])
        mean_diameter_m = (lower+upper)/2000
        mass = count * (pi / 6) * mean_diameter_m**3 * PARTICLE_KG_M3
        result.append(mass * (100 / BULK_KG_M3))
    return result


def phi_quantile(values, percentile):
    """Piecewise linear interpolation in nominal phi, from coarse to fine."""
    for phi, x in zip(BINS, values, strict=True):
        if x >= percentile and x:
            return phi-1 + percentile/x
        percentile -= x
    raise ValueError("Quantile outside class distribution")


def identify_columns(folder=OUT):
    """Match the 22 anonymous columns against 22 named distributions, before using UTM."""
    source = read(folder / "distribution.csv")
    recovered, rows, checks = {}, [], []
    for increments in read(folder / "particle-increments.csv"):
        c = increments["column"]
        values = size_percentages(increments)
        alternative = size_percentages(increments, EXACT_EDGES)
        if abs(sum(values)-100) > 1e-8:
            raise ValueError("Particle masses do not close at 1250 kg/m³ in column "+c)
        scores = sorted((max(abs(x-float(st["phi_"+str(i)])) for i, x in zip(BINS, values)), st["station"])
                        for st in source)
        (err, name), (next_error, runner) = scores[:2]
        if err > .005 or next_error <= .005 or name in recovered:
            raise ValueError("Non-unique or failed composition link")
        matching, = [r for r in source if r["station"] == name]
        sheet, = [r for r in read(folder / "sheet-statistics.csv") if r["column"] == c]
        md = phi_quantile(values, 50)
        sigma = (phi_quantile(values, 84)-phi_quantile(values, 16)) / 2
        checks.append(dict(station=name, column=c,
                           recovered_bulk_kg_m3=f"{sum(values)*BULK_KG_M3/100:.10f}",
                           max_error_pct_pt=f"{err:.7f}", runner_up=runner,
                           runner_up_max_error_pct_pt=f"{next_error:.7f}",
                           exact_phi_bulk_kg_m3=f"{sum(alternative)*BULK_KG_M3/100:.8f}",
                           md_phi=f"{md:.12f}", sigma_phi=f"{sigma:.12f}",
                           paper_md_phi=matching["md_phi"], paper_sigma_phi=matching["sigma_phi"],
                           sheet_md_phi=sheet["md_phi"], sheet_sigma_phi=sheet["sigma_phi"]))
        for i, p, other in zip(BINS, values, alternative, strict=True):
            raw = matching["phi_"+str(i)]
            rows.append(dict(station=name, column=c, cell=c+str(i+8), phi=i,
                             sieve_boundary_mm=SIEVES[i+6], printed_pct=raw, recovered_pct=f"{p:.9f}",
                             difference_pct_pt=f"{p-float(raw):+.9f}", exact_phi_pct=f"{other:.9f}"))
        recovered[name] = values
    if len(recovered) != 22:
        raise ValueError("Incomplete particle crosswalk")
    return recovered, rows, checks


def one_decimal(value):
    return value.quantize(TENTH, rounding=ROUND_HALF_UP)


def components(values):
    """A weight in kg/m² per cm is a slope, conditional on the stated proximal density."""
    return tuple(Decimal(str(sum(group))) * LOADING / 100 for group in
                 (values[:5], values[5:10], values[10:]))


def feasible(slopes, printed, two_steps):
    """Analytic intersection for nonnegative thickness and conventional half-up rounding."""
    left, right = Decimal(0), Decimal("Infinity")
    for i, (a, x) in enumerate(zip(slopes, printed, strict=True)):
        if i == 2:
            low = high = Decimal(".05")
        elif two_steps:
            low, high = Decimal(".55"), Decimal(".45")
        else:
            low = high = Decimal(".5")
        if a == 0:
            if x != 0:
                raise ValueError("Positive label on an absent fraction")
            continue
        left, right = max(left, (x-low)/a), min(right, (x+high)/a)
    if not right.is_finite():
        raise ValueError("No usable component")
    first, last = (int((v*10).to_integral_value(rounding=ROUND_CEILING)) for v in (left, right))
    return left, right, tuple(TENTH * i for i in range(first, last))


def printed_loads(slopes, value):
    a, b, c = [one_decimal(x*value) for x in slopes]
    return (a.quantize(Decimal(1), rounding=ROUND_HALF_UP),
            b.quantize(Decimal(1), rounding=ROUND_HALF_UP), c)


def thicknesses(linked, recovered):
    """The 20 direct thesis readings serve as checks only after solving for all labels."""
    thesis = {r["station"]: r["printed_cm"] for r in read(SOURCES / "Alfano-thesis-cells.csv")
              if r["loci"] == "β" and r["printed_cm"]}
    pdf = {r["sample"]: r for r in read(SOURCES / "Alfano-SM1.A.csv") if r["sample"]}
    results = []
    for name, values in recovered.items():
        panels = {r["panel"]: r["printed"] for r in linked if r["station"] == name}
        labels = tuple(Decimal(panels[p]) for p in ("6b", "6c", "6d"))
        slopes = components(values)
        lo, hi, possible = feasible(slopes, labels, True)
        lo1, hi1, simple = feasible(slopes, labels, False)
        if len(possible) != 1 or printed_loads(slopes, possible[0]) != labels:
            raise ValueError("Expected one compatible deci-centimetre thickness per station")
        t, = possible
        total = sum(labels)
        measured = thesis.get(name, "")
        if measured and Decimal(measured) != t:
            raise ValueError("Thesis control changed")
        sm1 = pdf[name]["mpa_printed_g_m2"]
        expectation = one_decimal(t*LOADING / 10)
        results.append(dict(station=name, figure_md_phi=panels["6a"], lapilli_kg_m2=labels[0],
                            coarse_kg_m2=labels[1], fine_kg_m2=labels[2], sum_kg_m2=total,
                            sum_as_cm=f"{total/LOADING:.5f}", lapilli_pct=f"{slopes[0]*8:.7f}",
                            coarse_pct=f"{slopes[1]*8:.7f}", fine_pct=f"{slopes[2]*8:.7f}",
                            inferred_beta_cm=t, control_beta_cm=measured,
                            direct_error_cm="" if not measured else f"{total/LOADING-t:+.5f}",
                            conditional_min_cm=f"{lo:.7f}", conditional_max_exclusive_cm=f"{hi:.7f}",
                            nearest_min_cm=f"{lo1:.7f}", nearest_max_exclusive_cm=f"{hi1:.7f}",
                            nearest_tenths_cm=" ".join(map(str, simple)),
                            sm1a_printed_g_m2=sm1, sm1a_test_1_25_beta=expectation,
                            sm1a_test_match="yes" if expectation == Decimal(sm1) else "no"))
    return results


def registration(linked, checks):
    """Check the figure geometries and the separate distance field without moving observations."""
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.distance import cdist

    named = {r["sample"]: r for r in read(SOURCES / "Alfano-SM1.A.csv") if r["sample"]}
    sheet = {r["column"]: r for r in read(SOURCES / "Alfano-SM2.csv")}
    cols = {r["station"]: r["column"] for r in checks}
    names = list(cols)
    keys = {k: sheet[cols[k]] for k in names}
    thesis = read(SOURCES / "Alfano-thesis-sites.csv")
    panels = {p: {q["station"]: q for q in linked if q["panel"] == p} for p in PANELS}

    def utm(row):
        return [float(row[k]) for k in ("easting", "northing")]

    def near(point):
        distance, identity = min((hypot(*(point-utm(t))), t["station"]) for t in thesis)
        return identity, f"{distance:.2f}"

    x = np.array([utm(named[k]) for k in names])
    y = np.array([utm(keys[k]) for k in names])
    control = np.array([k not in CHALLENGE for k in names])
    if not np.array_equal(x[control], y[control]):
        raise ValueError("Coordinate controls disagree")
    design = {p: np.array([[float(panel[k]["x"]), float(panel[k]["y"]), 1] for k in names])
              for p, panel in panels.items()}
    results = [dict(station=k, column=cols[k], role="control" if flag else "withheld",
                    paper_e=named[k]["easting"], paper_n=named[k]["northing"],
                    sheet_e=keys[k]["easting"], sheet_n=keys[k]["northing"])
               for k, flag in zip(names, control)]
    summary = {"utm": "18S, assumed WGS84", "withheld": list(CHALLENGE),
               "control_count": int(control.sum()), "figures": {}}
    predicted = {}
    for panel, prefix in (("1b", "f1"), ("6d", "f6")):
        def fit(mask):
            return np.linalg.lstsq(design[panel][mask], x[mask], rcond=None)[0]
        coeff = fit(control)
        obs = predicted[panel] = design[panel] @ coeff
        statistic = np.linalg.norm(obs-x, axis=1)
        held_errors = []
        for i, row in enumerate(results):
            test = design[panel][i] @ fit(control & (np.arange(len(names)) != i))
            discrepancy = hypot(*(test-x[i]))
            if control[i]:
                held_errors.append(discrepancy)
            station, separation = near(obs[i])
            row.update({prefix+"_e": f"{obs[i,0]:.2f}", prefix+"_n": f"{obs[i,1]:.2f}",
                        prefix+"_to_paper_m": f"{statistic[i]:.2f}",
                        prefix+"_to_sheet_m": f"{hypot(*(obs[i]-y[i])):.2f}",
                        prefix+"_out_to_paper_m": f"{discrepancy:.2f}",
                        prefix+"_closest_thesis": station, prefix+"_to_thesis_m": separation})
        summary["figures"][panel] = dict(
            affine_rows_x_y_intercept=np.round(coeff, 6).tolist(),
            control_median_m=round(float(np.median(statistic[control])), 3),
            control_max_m=round(float(np.max(statistic[control])), 3),
            leave_one_out_median_m=round(float(np.median(held_errors)), 3),
            leave_one_out_max_m=round(max(held_errors), 3))
    correspondence = cdist(predicted["1b"], predicted["6d"])
    if not np.array_equal(correspondence.argmin(axis=1), np.arange(len(names))):
        raise ValueError("Cross-panel assignment fails independent registration")
    summary["max_first_sixth_separation_m"] = round(float(np.diag(correspondence).max()), 3)
    summary["panel_shifts"] = {}
    for p in PANELS[1:-1]:
        delta = design[p][:, :2]-design["6d"][:, :2]
        shift = np.mean(delta, axis=0)
        error = np.linalg.norm(delta-shift, axis=1)
        if error.max() > .01:
            raise ValueError("Review panel-specific registration")
        summary["panel_shifts"][p] = dict(from_6d_pt=np.round(shift, 5).tolist(),
                                          max_residual_pt=round(float(error.max()), 5))
    distance_m = 1000 * np.array([float(keys[k]["distance_km"]) for k in names])
    # The apparent origin is a register diagnostic, not a new vent.
    match = np.array([k not in ("F23", "F43") for k in names])
    point = least_squares(lambda z: np.linalg.norm(y[match]-z, axis=1)-distance_m[match],
                          np.array([692100., 5255000.])).x
    for i, row in enumerate(results):
        row.update(paper_distance_km=named[names[i]]["distance_km"],
                   sheet_distance_km=keys[names[i]]["distance_km"],
                   origin_to_paper_utm_m=f"{hypot(*(x[i]-point)):.2f}",
                   origin_to_sheet_utm_m=f"{hypot(*(y[i]-point)):.2f}",
                   sheet_distance_residual_m=f"{hypot(*(y[i]-point))-distance_m[i]:+.2f}")
    summary["sheet_distance"] = dict(excluded=["F23", "F43"], utm_origin_m=np.round(point, 2).tolist())
    return results, summary


def object_map(linked, rows, plate=None):
    """New diagrams from factual coordinates. Exclude contours, terrain and original typography."""
    from html import escape
    from math import ceil
    heads = ("Fig. 1b · site", "6a · median φ", "6b · lapilli", "6c · coarse ash", "6d · fine ash")
    lines = {(r["panel"], r["path"]): r for r in read(OUT / "leaders.csv")}
    labels = {(r["panel"], r["word"]): r for r in read(OUT / "labels.csv")}
    sheet = plate is not None
    subset = rows[8*plate:8*plate+8] if sheet else [None, None]
    n = len(subset)
    width, height = (1620, n*244+150) if sheet else (1580, 1000)
    title = (f"Source marks  ·  sheet {plate+1} of {ceil(len(rows)/8)}" if sheet
             else "Field symbols by panel  ·  blue path numbers replace the printed labels")
    bits = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}">',
        f'<title>Chaitén • {title}</title>',
        '<rect width="100%" height="100%" fill="#f2f5f6"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#162d42">',
        f'<text x="30" y="42" font-size="26" font-weight="bold">{title}</text>',
        '<text x="30" y="73" font-size="16">Alfano et al. (2016)  ·  independent point and label geometry  ·  '
        'DOI 10.1007/s00445-016-1040-5  ·  loads in kg/m²  ·  drawing path numbers in blue</text>',
    ]

    def panel(idx, name, key, bx, by, w, h, all_marks):
        index = PANELS.index(key)
        key_rows = [r for r in linked if r["panel"] == key]
        entries = []
        for r in key_rows:
            label = labels[(key, r["word"])]
            leader = lines[(key, r["line"])]
            entries.append((r, float(r["x"]), float(r["y"]), (float(label["x"])+float(label["right"]))/2,
                            (float(label["y"])+float(label["bottom"]))/2,
                            *[float(leader[u]) for u in ("x1", "y1", "x2", "y2")]))
        if all_marks:
            xx = [t[i] for t in entries for i in (1, 3)]
            yy = [t[i] for t in entries for i in (2, 4)]
            cx, cy = (min(xx)+max(xx))/2, (min(yy)+max(yy))/2
            factor = min((w-82)/(max(xx)-min(xx)), (h-112)/(max(yy)-min(yy)))
            label_text = heads[index]
        else:
            entry, = [t for t in entries if t[0]["station"] == name]
            r, x, y, u, v, *_ = entry
            cx, cy = (x+u)/2, (y+v)/2
            factor = min((w-100)/max(1, abs(x-u)), (h-101)/max(1, abs(y-v)), 8.5)
            label_text = f"{key}–{r['path']}   ·   {name}"
            if key != "1b":
                label_text += f"   ·   {r['printed']}"
        bits.extend([
            f'<g transform="translate({bx},{by})">',
            f'<rect width="{w}" height="{h}" fill="#fff" rx="6"/>',
            f'<text x="15" y="24" fill="#126099" font-size="16" font-weight="bold">{escape(label_text)}</text>',
            f'<clipPath id="crop{idx}"><rect y="33" width="{w}" height="{h-37}"/></clipPath>',
            f'<g clip-path="url(#crop{idx})">',
        ])
        def X(a):
            return f"{w/2+(a-cx)*factor:.2f}"
        def Y(a):
            return f"{h/2+16+(a-cy)*factor:.2f}"
        for r, x, y, u, v, a, b, c, d in entries:
            if not all_marks and r["station"] != name:
                if 2 <= float(X(x)) <= w-2 and 33 <= float(Y(y)) <= h-3:
                    bits.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="3" fill="#a8bcc6"/>')
                continue
            bits.append(f'<path d="M{X(a)} {Y(b)} L{X(c)} {Y(d)}" stroke="#607381" stroke-width="1.4"/>')
        for r, x, y, u, v, *_ in entries:
            if not all_marks and r["station"] != name:
                continue
            radius = "3.2" if all_marks else "5"
            size = 13 if all_marks else 19
            bits.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="{radius}" fill="#d84914"/>')
            color = "#126099" if all_marks else "#162d42"
            bits.append(f'<text x="{X(u)}" y="{Y(v)}" fill="{color}" dominant-baseline="central" text-anchor="middle" '
                        f'font-size="{size}" stroke="white" stroke-width="3" paint-order="stroke">'
                        +escape(r["path"] if all_marks else r["printed"])+"</text>")
        bits.append("</g></g>")

    if sheet:
        for j, heading in enumerate(heads):
            bits.append(f'<text x="{42+j*316}" font-size="18" y="111" font-weight="bold">{heading}</text>')
        for i, r in enumerate(subset):
            for j, key in enumerate(PANELS):
                panel(i*5+j, r["station"], key, 26+j*316, 125+i*244, 304, 232, False)
    else:
        panel(0, None, "1b", 25, 100, 580, 875, True)
        for j, key in enumerate(PANELS[1:]):
            panel(j+1, None, key, 618+(j % 2)*475, 100+(j//2)*443, 462, 432, True)
    bits.append("</g></svg>")
    return ("\n".join(bits)+"\n").encode()


def files():
    from benchmarks.andes_chaiten_closure import common_conversion, infer_diameters
    counts = [[r["phi_"+str(i)] for i in BINS] for r in read(OUT / "particle-increments.csv")]
    diameters = infer_diameters(counts, BULK_KG_M3, PARTICLE_KG_M3)
    if tuple(diameters["reconstructed_edges_mm"]) != SIEVES:
        raise ValueError("Inverse mass balance disagrees with practical sieve edges")
    linked = pairings()
    recovered, grains, checks = identify_columns()
    results = thicknesses(linked, recovered)
    conversion = common_conversion(
        {k: [v/LOADING for v in components(row)] for k, row in recovered.items()},
        {r["station"]: [r[q+"_kg_m2"] for q in ("lapilli", "coarse", "fine")] for r in results},
        {r["station"]: r["control_beta_cm"] for r in results if r["control_beta_cm"]})
    closure = dict(inverse=diameters, display=conversion)
    positions, summary = registration(linked, checks)
    outputs = {"linked.csv": tab(linked), "grain-check.csv": tab(grains), "column-check.csv": tab(checks),
               "inversion.csv": tab(results), "positions.csv": tab(positions),
               "closure.json": (json.dumps(closure, indent=2, ensure_ascii=False)+"\n").encode(),
               "registration.json": (json.dumps(summary, indent=2, ensure_ascii=False)+"\n").encode(),
               "panels.svg": object_map(linked, results)}
    index = ["# Reading index for Alfano et al. (2016)", "",
             "Select the station for its five marked panels. The printed numbers in each column identify "
             "drawing paths, counted from 1 on the source page. "
             "[Numbered overview](panels.svg) · [Individual label links](linked.csv) · [Method](README.md)", "",
             "| Station | SM2 | 1b | 6a | 6b | 6c | 6d | 6b–d in kg/m² | β in cm |",
             "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for i, r in enumerate(results):
        name = r["station"]
        plate = i//8
        filename = f"readings-{plate+1}.svg"
        if filename not in outputs:
            outputs[filename] = object_map(linked, results, plate)
        marks = {q["panel"]: q for q in linked if q["station"] == name}
        fields = [f"[{name}]({filename})", checks[i]["column"], *[marks[p]["path"] for p in PANELS],
                  " + ".join(marks[p]["printed"] for p in PANELS[2:]),
                  r["control_beta_cm"] or f'{r["inferred_beta_cm"]} inferred']
        index.append("| "+" | ".join(fields)+" |")
    outputs["index.md"] = ("\n".join(index)+"\n").encode()
    frozen = {name+".csv": (OUT/(name+".csv")).read_bytes() for name in SNAPSHOTS}
    hashes = [f"{sha256(raw).hexdigest()}  {name}\n" for name, raw in sorted({**outputs, **frozen}.items())]
    outputs["SHA256SUMS"] = "".join(hashes).encode()
    return outputs


def run(verify=False, originals=None, private=None):
    if private and not originals:
        raise ValueError("Private page images require originals")
    outputs = extract(originals, private) if originals else files()
    if not verify:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        target = OUT / name
        if verify:
            if target.read_bytes() != content:
                raise ValueError(f"Changed load audit product {target}")
        else:
            target.write_bytes(content)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path, help="Regenerate six snapshots only, using original documents")
    parser.add_argument("--cards", type=Path, help="Optional original page overlays outside the repository")
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    run(opts.verify, opts.originals, opts.cards)

