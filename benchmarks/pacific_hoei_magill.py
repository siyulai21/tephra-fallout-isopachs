"""Audit 17 Magill phase plots and the whole Hōei sequence against the publisher's KML.

Read only measured abscissae and station dots. Test the inferred correspondence
between plotted orders, preserving grouped labels and unresolved cases.
"""
import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import math
import re
from zipfile import ZipFile
import zlib

from pyproj import Transformer

from benchmarks.european_airfall import ROOT, json_bytes
from benchmarks.fuji_airfall import FOLDER, KMZ, SUPPLEMENTS, UNITS, check_sources, survey
from benchmarks.sakurajima_satsuma import csv_bytes

REVIEW = ROOT / "data/audits/fuji-hoei-revision/magill-review"
ARTICLE = "s00445-015-0967-2.pdf"
SOURCES = {
    ARTICLE: "eedf135be76807f27fec80fd8ed529ae817709a05682f97416cfcf9b82e15fe9",
    SUPPLEMENTS: "95489667d34d85ab7b06722021481a78f3c4d92d8454bbce5a33ab420a74b630",
    KMZ: "a293883b7026bd874ced3d3aaa08032cd9767ab3ad4ab655513ac6db76b310b2",
}
PHASES = "ABCDEFGHIJKLMNOPQ"
# Magill et al. (2015), Table 1, p. 4. HS is independent of phase counts.
COUNTS = dict(zip(PHASES, (69, 35, 28, 18, 19, 23, 17, 16, 14, 14, 18, 24, 22, 17, 9, 6, 4), strict=True))
UTM = Transformer.from_crs(4326, 32654, always_xy=True)
E0, N0, WIDTH_M, HEIGHT_M = 293000, 3861000, 198000, 157000
# GMT ESM command -JX2.5i/1.9929625982i. The PDF panels use matching aspect ratios.
HEIGHT = 300*1.9929625982
WHOLE_HEIGHT = HEIGHT*1.2
# Lower-left baselines and abscissae in native PDF points. Map and measured axes
# have their own origins. Extents are calibrated by the horizontal plot borders.
FIG5 = dict(map_x0=128.199, x0=337.231, width_pt=171.338, width_ticks=750,
            y0={"P": 94.093, "H": 261.522, "C": 428.950, "A": 596.378},
            kg_m2={"P": 350, "H": 500, "C": 700, "A": 700})
FIG6 = dict(map_x0=67.106, x0=350.001, width_pt=239.065, width_ticks=900, y0=542.519, kg_m2=5500)


def records():
    for name, expected in SOURCES.items():
        if name == ARTICLE and not (FOLDER / ARTICLE).exists():
            continue  # check_sources reports this absence and checks any supplied article
        if sha256((FOLDER/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Hōei source edition changed at {name}")
    check_sources()
    rows = survey()
    if [r["loc_id"] for r in rows] != sorted(r["loc_id"] for r in rows):
        raise ValueError("Review publisher's station order")
    return {r["loc_id"]: r for r in rows}


def grid(rows, width, height):
    choices = defaultdict(list)
    for key, row in rows.items():
        east, north = UTM.transform(float(row["longitude"]), float(row["latitude"]))
        choices[round((east-E0)*width/WIDTH_M), round((north-N0)*height/HEIGHT_M)].append(key)
    return choices


def map_residual(row, x, y, width, height):
    """Station minus the centre of its UTM plot cell. No relocation is implied."""
    if row is None:
        return dict(residual_east_m=None, residual_north_m=None, residual_m=None)
    east, north = UTM.transform(float(row["longitude"]), float(row["latitude"]))
    dx, dy = east-E0-x*WIDTH_M/width, north-N0-y*HEIGHT_M/height
    if abs(dx) > WIDTH_M/width/2 or abs(dy) > HEIGHT_M/height/2:
        raise ValueError("Claimed KML station is outside the plotted map cell")
    return dict(residual_east_m=round(dx, 3), residual_north_m=round(dy, 3),
                residual_m=round(math.hypot(dx, dy), 3))


def vector_stream(pdf, index):
    """Decode one pinned Flate stream without executing PDF or PostScript."""
    match = re.search(rb"\b"+str(index).encode()+rb" 0 obj\s*<<[^>]+/FlateDecode[^>]*>>\s*stream\r?\n", pdf)
    if match is None:
        raise ValueError(f"Missing PDF stream {index}")
    return zlib.decompress(pdf[match.end():])


def vector_marks(stream, diameters):
    """Each filled circle is a translated path of four cubic arcs from the right edge."""
    marks = []
    pattern = r"^1 0 0 1 ([\d.]+) ([\d.]+) cm\n0 0 m\n((?:[-.\d ]+ c\n){4})f\nQ"
    for match in re.finditer(pattern, stream.decode("latin-1"), re.M):
        x, y = float(match[1]), float(match[2])
        points = list(map(float, match[3].replace("c", "").split()))
        diameter = -points[10]
        near = [d for d in diameters if abs(diameter-d) < .01]
        if not near:
            continue
        if (len(points) != 24 or len(near) != 1 or abs(points[11]) > .002 or
                abs(points[5]-diameter/2) > .003 or abs(points[17]+diameter/2) > .003):
            raise ValueError("The indicated path is not a circle of the expected size")
        marks.append((x-diameter/2, y, near[0]))
    return marks


def tick(value, zero, calibration):
    coord = (value-zero)*calibration["width_ticks"]/calibration["width_pt"]
    if abs(coord-round(coord)) > .01:
        raise ValueError("PDF calibration differs from the original plotter grid")
    return round(coord)


def pair(marks, calibration, y0, diameters):
    """Return X,Y of each map dot and the corresponding measured-axis X only."""
    n = len(marks)//2
    for (x, y, d), (u, _, d2) in zip(marks[:n], marks[n:], strict=True):
        if (d, d2) != diameters:
            raise ValueError("Unexpected marking order or glyph")
        yield (tick(x, calibration["map_x0"], calibration), tick(y, y0, calibration),
               tick(u, calibration["x0"], calibration))


@dataclass(frozen=True)
class Phase:
    number: int
    maximum: int
    positions: tuple
    measured: tuple
    solutions: tuple


def ps_panels(rows):
    """Match all plotted locations, retaining each order-consistent collision solution."""
    choices = grid(rows, 750, HEIGHT)
    panels = {}
    with ZipFile(FOLDER/SUPPLEMENTS) as z:
        for number in range(1, 6):
            raw = z.read(f"445_2015_967_MOESM{number}_ESM.ps").decode("latin-1")
            for p in re.split(r"%%GMT:  grdcontour -JX2\.5i/1\.9929625982i phase", raw)[1:]:
                key = p[0]
                if key in panels or key not in PHASES or p[1] != "_":
                    raise ValueError("Check the identity of this phase")
                cart = p.split("-R293000/491000/3861000/4018000")[1].split("%%GMT: ")[0]
                axis = p.split("Measured accumulation")[1].split("%%GMT: ")[0]
                maximum = int(re.search(r"-JX1\.9929625982i/1\.9929625982i -R0/(\d+)/0/\d+ -x3", p)[1])
                positions = tuple(tuple(map(int, v)) for v in re.findall(r"^5 (-?\d+) (-?\d+) SC$", cart, re.M))
                measured = tuple(map(int, re.findall(r"^6 (-?\d+) -?\d+ SC$", axis, re.M)))
                if cart.count(" SC\n") != len(positions) or axis.count(" SC\n") != len(measured):
                    raise ValueError("Unparsed map or measured point")
                if len(positions) != COUNTS[key] or len(measured) != COUNTS[key]-(key == "F"):
                    raise ValueError(f"Map or scatter count changed for {key}")
                options = tuple(c for c in product(*(choices[xy] for xy in positions))
                                if all(x < y for x, y in zip(c, c[1:])))
                if len(options) != 1+(key == "D"):
                    raise ValueError(f"Review KML alignment for {key}")
                panels[key] = Phase(number, maximum, positions, measured, options)
    if set(panels) != set(PHASES):
        raise ValueError("Missing phase plots")
    return panels, choices


def check_figure5(stream, panels):
    """A separate print of four phases uses changed axes for A and C."""
    diameters = (2.285, 2.742)
    marks = vector_marks(stream, diameters)
    if len(marks) != 238:
        raise ValueError("Missing Figure 5 graphics")
    checks = {}
    j = 0
    for u, y0 in FIG5["y0"].items():
        panel, stop = panels[u], j+COUNTS[u]*2
        picked = pair(marks[j:stop], FIG5, y0, diameters)
        m = FIG5["kg_m2"][u]
        for ordinal, ((x, y, v), xy, obs) in enumerate(zip(picked, panel.positions, panel.measured, strict=True), 1):
            if (x, y) != xy or 2*abs(v*m-obs*panel.maximum) > m+panel.maximum:
                raise ValueError(f"Figure 5 disagrees at {u} mark {ordinal}")
            checks[u, ordinal] = v
        j = stop
    return checks


def literal(r, u):
    return r[u].removesuffix("kg/m^2") if u in UNITS else ""


def numeric(raw):
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", raw)) and float(raw) > 0


def group_labels(r):
    return list(dict.fromkeys(literal(r, u) for u in UNITS if literal(r, u).startswith("(")))


def ps_measurements(panels, d_index, omit):
    """Pair by ordinal under the stated hypotheses for D and F."""
    for phase in PHASES:
        panel = panels[phase]
        stations = panel.solutions[d_index if phase == "D" else 0]
        axis = list(panel.measured)
        if phase == "F":
            axis.insert(omit, None)
        for ordinal, (st, observed, xy) in enumerate(zip(stations, axis, panel.positions, strict=True), 1):
            yield phase, ordinal, st, observed, xy


def whole_marks(stream, rows):
    """Calibrate coordinates and retained measured values for Figure 6."""
    diameters = (2.656, 3.188)
    marks = vector_marks(stream, diameters)
    if len(marks) != 202:
        raise ValueError("Review the whole-sequence figure count")
    choices = grid(rows, 900, WHOLE_HEIGHT)
    result = []
    for j, (x, y, v) in enumerate(pair(marks, FIG6, FIG6["y0"], diameters), 1):
        hits = choices[x, y]
        if len(hits) > 1:
            raise ValueError("Ambiguous full-sequence station position")
        key = hits[0] if hits else None
        result.append((j, key, x, y, v))
    keys = [k for j, k, x, y, v in result if k is not None]
    if (len(keys) != 57 or len(set(keys)) != 57 or keys[:52] != sorted(keys[:52]) or
            len({(x, y) for j, k, x, y, v in result}) != 101):
        raise ValueError("Review registered full-sequence positions")
    return result


def partial_sums(panels, d_index, omit):
    sums = defaultdict(list)
    for u, ordinal, k, v, xy in ps_measurements(panels, d_index, omit):
        if v is not None:
            step = panels[u].maximum / HEIGHT / 10
            sums[k].append((u, v*step, step/2))
    return sums


def discrepancy(sums, k, v):
    """Allow one half tick per measured abscissa, in cm, with no model error assumed."""
    spread = math.fsum(e for u, c, e in sums[k])+.5*FIG6["kg_m2"]/WHOLE_HEIGHT/10
    total = math.fsum(c for u, c, e in sums[k])
    residual = v*FIG6["kg_m2"]/WHOLE_HEIGHT/10 - total
    return total, residual, spread, max(0., abs(residual)-spread)


def alignment_trials(panels, full):
    # Compare only station identities from the phase-resolved first part of the
    # survey, loc-id 1 through 40. These are the first 32 whole-sequence marks.
    early = [(k, v) for j, k, x, y, v in full if k is not None and k <= 40 and j <= 52]
    if len(early) != 32 or early != [(k, v) for _, k, _, _, v in full[:32]]:
        raise ValueError("Review the early-station subtotal check")
    runs = []
    for d in (0, 1):
        for omit in range(23):
            sums = partial_sums(panels, d, omit)
            errors = [discrepancy(sums, k, v)[-1] for k, v in early]
            runs.append(dict(d_station=panels["D"].solutions[d][14], f_omitted_ordinal=omit+1,
                             f_omitted_station=panels["F"].solutions[0][omit],
                             stations_tested=len(early), failures=sum(e > 0 for e in errors),
                             residual_beyond_ticks_cm=round(math.fsum(errors), 6),
                             conflicting_stations=" ".join(str(k) for (k, _), e in zip(early, errors) if e > 0)))
    best = min(r["failures"] for r in runs)
    optima = [(r["d_station"], r["f_omitted_station"]) for r in runs if r["failures"] == best]
    if best != 1 or optima != [(31, 91)]:
        raise ValueError("Review D/F alignment and original logs")
    # Falsification check with fixed station identities. Try cyclic shifts of
    # the observed Xs and of the reversed order, retaining the same values.
    sums = partial_sums(panels, 0, 22)
    order = []
    for reverse in (False, True):
        values = [v for _, v in (reversed(early) if reverse else early)]
        for i in range(len(early)):
            errors = [discrepancy(sums, k, v)[-1] for (k, _), v in zip(early, values[i:]+values[:i], strict=True)]
            order.append(dict(reversed=reverse, left_shift=i, compatible=sum(e == 0 for e in errors)))
    return sums, runs, order


def mark_table(rows, panels, choices, fig5):
    marks = []
    for u, i, k, measured, (x, y) in ps_measurements(panels, 0, 22):
        p, r = panels[u], rows[k]
        number = literal(r, u)
        valid = numeric(number)
        calc = round(float(number)*10*HEIGHT/p.maximum) if valid else None
        raw = round(float(number)*HEIGHT/p.maximum) if valid else None
        if measured is None:
            note = "No separate scatter point under the preferred F assignment"
        elif u == "J":
            note = "KML has no J point file"
        elif not valid:
            note = "No positive numerical phase value at this KML position"
        elif measured == calc and raw == calc:
            note = "Unresolved by plot precision"
        elif measured == calc:
            note = "Matches cm"
        elif measured == raw:
            note = "Matches literal loading only"
        else:
            note = "Different from both conversions"
        if (u, k) == ("A", 72):
            note += ". Text reports approximately 2 mm"
        if (u, k) == ("A", 28):
            note += ". Consistent with 3.5 cm before rounding"
        scale = p.maximum/HEIGHT/10
        marks.append(dict(phase=u, supplement=p.number, ordinal=i, map_x=x, map_y=y,
                          grid_candidates=" ".join(map(str, choices[x, y])), loc_id=k, locality=r["site"],
                          longitude=r["longitude"], latitude=r["latitude"], point_label=r.get(u, ""),
                          **map_residual(r, x, y, 750, HEIGHT),
                          axis_max_kg_m2=p.maximum, measured_x=measured, fig5_x=fig5.get((u, i)),
                          x_if_cm=calc, x_if_kg_m2=raw, cm_from_axis=None if measured is None else round(measured*scale, 6),
                          half_tick_cm=round(scale/2, 6), comparison=note))
    return marks


def phase_audit(rows, panels, marks):
    for u in PHASES:
        panel = panels[u]
        entries = [r for r in marks if r["phase"] == u]
        with_tick = [r for r in entries if r["measured_x"] is not None]
        plotted = {r["loc_id"] for r in entries}
        positive = {k for k, r in rows.items() if numeric(literal(r, u))}
        yield dict(phase=u, panel=f"ESM {panel.number}", publication_count=COUNTS[u],
                   phase_file=u in UNITS, kml_positive=len(positive) if u in UNITS else None,
                   plotted_locations=len(plotted), measured_glyphs=len(with_tick),
                   kml_cm_matches=sum(r["x_if_cm"] == r["measured_x"] for r in with_tick),
                   kml_loading_matches=sum(r["x_if_kg_m2"] == r["measured_x"] for r in with_tick),
                   kml_both_match=sum(r["x_if_cm"] == r["x_if_kg_m2"] == r["measured_x"] for r in with_tick),
                   kml_missing_from_plot=" ".join(map(str, sorted(positive-plotted))),
                   plot_missing_numeric_kml=" ".join(map(str, sorted(plotted-positive))))


def whole_table(full, rows, sums):
    """Represent the published plot, never promote a reconstructed sum automatically."""
    for i, k, x, y, v in full:
        lon, lat = UTM.transform(E0+x*WIDTH_M/900, N0+y*HEIGHT_M/WHOLE_HEIGHT, direction="INVERSE")
        cm = v*FIG6["kg_m2"]/WHOLE_HEIGHT/10
        tick_cm = .5*FIG6["kg_m2"]/WHOLE_HEIGHT/10
        groups = group_labels(rows[k]) if k is not None else []
        test = i <= 32
        total, residual, tol, excess = discrepancy(sums, k, v) if k in sums else (None,)*4
        if k == 18:
            status = "HS smaller than resolved phases"
        elif test and groups:
            status = "Compatible with phase subtotal. Grouped evidence unresolved"
        elif test:
            status = "Compatible with phase subtotal. Check completeness independently"
        elif k is not None:
            status = "KML coordinate match. Check whole-bed attribution"
        else:
            status = "No KML identity. Position and measured value paired by ordinal only"
        if k in (40, 126, 127):
            status += ". Consistent with explicit p. 11 account"
        if k == 72:
            status += ". Text gives approximately 20 mm"
        if i == 54:
            status += ". Coincidence with Midono in a later block requires historical review"
        value = literal(rows[k], "D") if k is not None else ""
        check_d = numeric(value) and abs(float(value)-cm) <= tick_cm

        def logged(value):
            return None if value is None else round(value, 6)

        yield dict(id=f"MG15-HS-{i:03}", ordinal=i, map_x=x, map_y=y, measured_x=v,
                   centre_lon=round(lon, 7), centre_lat=round(lat, 7), loc_id=k,
                   site=rows[k]["site"] if k else "", longitude=rows[k]["longitude"] if k else "",
                   latitude=rows[k]["latitude"] if k else "", **map_residual(rows.get(k), x, y, 900, WHOLE_HEIGHT),
                   measured_axis_cm=logged(cm), kml_d_number=value if numeric(value) else None,
                   d_matches_hs=check_d if numeric(value) else None,
                   half_tick_cm=logged(tick_cm), first_block_test=test,
                   measured_phases="".join(u for u, c, e in sums.get(k, [])),
                   phase_sum_cm=logged(total), hs_minus_sum_cm=logged(residual), combined_half_ticks_cm=logged(tol),
                   absolute_excess_cm=logged(excess), other_kml_labels=" ".join(groups), reading=status)


def granularity(full):
    """Screen both blocks for a 3 cm increment, retaining controls for coarser scaling."""
    for i, k, x, y, v in full:
        cm = v*FIG6["kg_m2"]/WHOLE_HEIGHT/10
        tol = .5*FIG6["kg_m2"]/WHOLE_HEIGHT/10
        tests = {}
        for step, tag in ((1, "cm"), (3, "3cm"), (3.03, "3_03cm")):
            nearest = round(cm/step)
            gap = cm - nearest*step
            tests[f"nearest_{tag}_count"] = nearest
            tests[f"residual_{tag}"] = round(gap, 6)
            tests[f"compatible_{tag}"] = abs(gap) <= tol
        yield dict(id=f"MG15-HS-{i:03}", ordinal=i, loc_id=k, block="1…52" if i <= 52 else "53…101",
                   measured_x=v, measured_axis_cm=round(cm, 6), half_tick_cm=round(tol, 6), **tests)


def reviewed_ticks():
    """Replay the two transcriptions without claiming to have decoded a missing PDF."""
    raw = (REVIEW / "provenance.json").read_bytes()
    if sha256(raw).hexdigest() != "67cf1b026c3c211d0517b50cc3a6649919900244ae798853489d7d49c7a32905":
        raise ValueError("Review the Magill transcription receipt")
    receipt = json.loads(raw)

    def table(name):
        data = (REVIEW / name).read_bytes()
        if sha256(data).hexdigest() != receipt["tables_sha256"][name]:
            raise ValueError(f"Changed Magill transcription at {name}")
        return csv.DictReader(data.decode("utf-8-sig").splitlines())

    checked = {(r["phase"], int(r["ordinal"])): int(r["fig5_x"])
               for r in table("phase-marks.csv") if r["fig5_x"]}
    full = [(int(r["ordinal"]), int(r["loc_id"]) if r["loc_id"] else None,
             int(r["map_x"]), int(r["map_y"]), int(r["measured_x"]))
            for r in table("whole-sequence.csv")]
    return checked, full, receipt


def build():
    rows = records()
    panels, choices = ps_panels(rows)
    if (FOLDER / ARTICLE).exists():
        pdf = (FOLDER / ARTICLE).read_bytes()
        five, six = vector_stream(pdf, 157), vector_stream(pdf, 187)
        checked = check_figure5(five, panels)
        full = whole_marks(six, rows)
        five_digest, six_digest = sha256(five).hexdigest(), sha256(six).hexdigest()
    else:
        checked, full, receipt = reviewed_ticks()
        five_digest, six_digest = receipt["figure5"]["sha256"], receipt["figure6"]["sha256"]
    sums, trials, order = alignment_trials(panels, full)
    marks = mark_table(rows, panels, choices, checked)
    tables = {
        "phase-marks.csv": marks,
        "phase-counts.csv": list(phase_audit(rows, panels, marks)),
        "whole-sequence.csv": list(whole_table(full, rows, sums)),
        "ordinal-trials.csv": order,
        "alignment-trials.csv": trials,
        "granularity.csv": list(granularity(full)),
    }
    files = {REVIEW/name: csv_bytes(list(data[0]), data) for name, data in tables.items()}
    info = dict(sources_sha256=SOURCES, article="https://doi.org/10.1007/s00445-015-0967-2",
                map_crs="EPSG:32654", extent_m=[E0, E0+WIDTH_M, N0, N0+HEIGHT_M],
                conversion_kg_m2_per_cm=10, phase_grid=[750, HEIGHT], whole_grid=[900, WHOLE_HEIGHT],
                figure5=dict(stream=157, sha256=five_digest, checked_pairs=len(checked), **FIG5),
                figure6=dict(stream=187, sha256=six_digest, measured_pairs=len(full), **FIG6),
                tables_sha256={p.name: sha256(data).hexdigest() for p, data in files.items()})
    files[REVIEW/"provenance.json"] = json_bytes(info)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Review {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
