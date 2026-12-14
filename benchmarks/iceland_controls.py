"""Investigate preservation, support and duplicate layers in two Icelandic data archives."""
import argparse
from collections import Counter, defaultdict
import csv
import io
from itertools import combinations
import math
from statistics import fmean, median, stdev

from pyproj import Geod

from . import iceland_control_sources as src

GEOD = Geod(ellps="WGS84")
SHEETS = {
    ("GC1", "Sheet1"): (400, "G2011", "B", "mm", "offset"),
    ("GC2", "Sheet1"): (200, "G2011", "C", "mm", "quadrat"),
    ("GC2", "Sheet2"): (45, "K1918", "C", "", "unresolved"),
    ("GC3", "Sheet1"): (120, "G2011", "A", "mm", "unordered"),
    ("HC", "Sheet1"): (320, "H1947", "B", "mm", "order_unconfirmed"),
    ("GC", "Sheet1"): (43, "G2011", "AB", "mm", "hummock_means"),
}
BASIS = {"GC1": "sheet_heading", "GC": "sheet_heading", "GC2": "Cutler_2016_method",
         "GC3": "Cutler_2016_method", "HC": "Dugmore_2018_match_provisional"}
SURVEYS = {"Ey2010": "2019-09-09", "G2011": "2019-09-06"}
LENGTHS = {"LNT1": 10., "LNT2": 10., "LNT3": 7.5, "LNT4": 6.25}


def summarize(depth):
    return dict(n=len(depth), minimum=min(depth), maximum=max(depth), mean=fmean(depth), median=median(depth),
                sample_sd=stdev(depth), printed_zeros=depth.count(0))


def sheets():
    rows = defaultdict(list)
    for r in src.csv_rows("worksheet-values.csv"):
        group = r["workbook"], r["sheet"]
        if int(r["row"]) != len(rows[group])+1:
            raise ValueError(f"Unexpected row IDs {group}")
        rows[group].append(r)
    if rows.keys() != SHEETS.keys():
        raise ValueError("Check worksheet inventory")
    preserved, summaries = [], []
    for (book, sheet), items in rows.items():
        n, event, cols, unit, role = SHEETS[book, sheet]
        if len(items) != n+1:
            raise ValueError(f"Check worksheet length {book} {sheet}")
        basis = BASIS[book] if unit else "unspecified"
        for col in cols:
            values = [float(r[col]) for r in items[1:]]
            if not all(x >= 0 and math.isfinite(x) for x in values):
                raise ValueError(f"Invalid value {book} {sheet} {col}")
            summaries.append(dict(book=book, sheet=sheet, column=col, heading=items[0][col], layer=event, unit=unit,
                                  unit_basis=basis, support=role, **summarize(values)))
            for r in items[1:]:
                preserved.append(dict(book=book, sheet=sheet, row=r["row"], column=col, layer=event,
                                      offset_cm=r["A"] if book == "GC1" else "",
                                      quadrat=r["A"] if book == "GC2" else "",
                                      printed_id=r["B"] if book == "GC2" else "",
                                      value=r[col], unit=unit, unit_basis=basis, printed_zero=float(r[col]) == 0,
                                      status="unresolved_unit_and_context" if not unit else "preservation_only"))
    return rows, preserved, summaries


def quadrat_audit(rows):
    first, other = [], []
    for s, out in [("Sheet1", first), ("Sheet2", other)]:
        for r in rows["GC2", s][1:]:
            out.append((int(r["A"]), int(r["B"])))
    if first != [(i, j) for i in range(1, 41) for j in range(1, 6)]:
        raise ValueError("Changed G2011 quadrat key")
    q = sorted({i for i, _ in other})
    if other != [(i, j) for i in q for j in range(1, 6)] or not set(other) <= set(first):
        raise ValueError("Changed correspondence with K1918 sheet")
    # Shared labels are a lead for checking provenance, not proof of physical coincidence.
    second = {k: int(r["row"]) for k, r in zip(other, rows["GC2", "Sheet2"][1:], strict=True)}
    left = {k: float(r["C"]) for k, r in zip(first, rows["GC2", "Sheet1"][1:], strict=True)}
    right = {k: float(r["C"]) for k, r in zip(other, rows["GC2", "Sheet2"][1:], strict=True)}
    return [dict(quadrat=k[0], printed_id=k[1], g2011_row=i, k1918_row=second.get(k),
                 shared_label=k in second, joint_site_confirmed=False,
                 same_numeral=(left[k] == right[k]) if k in second else None)
            for i, k in enumerate(first, 2)]


def quadrat_sensitivity(rows):
    """Post hoc check of label overlap and alternative handling of printed zeros."""
    def vectors(sheet):
        data = defaultdict(list)
        for r in rows["GC2", sheet][1:]:
            data[int(r["A"])].append(float(r["C"]))
        return data

    gm, kt = vectors("Sheet1"), vectors("Sheet2")
    exact = {key: [j for j, vec in kt.items() if vec == vals] for key, vals in gm.items()}
    trace = []
    for k, vals in gm.items():
        trace.append(dict(quadrat=k, all_zero=not any(vals), n_zero=vals.count(0),
                          all_mean_mm=fmean(vals), positive_mean_mm=fmean(v for v in vals if v > 0) if any(vals) else None,
                          matching_5_numerals_in_sheet2="|".join(str(j) for j in exact[k])))
    cases = []
    for drop in (False, True):
        for policy in ("as_printed", "positive_readings", "omit_zero_quadrats"):
            blocks = [v for k, v in gm.items() if not (drop and exact[k])]
            if policy == "positive_readings":
                blocks = [[x for x in v if x > 0] for v in blocks if any(v)]
            if policy == "omit_zero_quadrats":
                blocks = [v for v in blocks if any(v)]
            readings = [x for v in blocks for x in v]
            means = list(map(fmean, blocks))
            for unit, y in [("reading", readings), ("quadrat_mean", means)]:
                cases.append(dict(omit_exact_vector=drop, zero_treatment=policy, support=unit, **summarize(y),
                                  sample_cv=stdev(y)/fmean(y)))
    return trace, cases


def paired_means(rows):
    grain = src.csv_rows("GC-grain.csv")
    identified = src.csv_rows("GC-median.csv")
    alternate = src.csv_rows("GC-mean-label.csv")
    pairs = []
    series = rows["GC", "Sheet1"][1:]
    if not len(grain) == len(identified) == len(alternate) == 2*len(series):
        raise ValueError("Grain size record count")
    crosswalk = []
    for index, (r, sample, extra) in enumerate(zip(grain, identified, alternate, strict=True)):
        site, position = str(1+index//2), ("C", "H")[index % 2]
        if ((sample["location "], sample["position "]) != (site, position)
                or (extra["Thufur No. "], extra["position "]) != (site, position)
                or float(r["median_t"]) != float(sample["median_t"])):
            raise ValueError("Companion median or location order changed")
        crosswalk.append(dict(source_row=index+2, location=site, position=position, grain_median_um=sample["median_t"],
                              paired_thickness_mm=r["thickness_t"], alternate_label_value=extra["mean_thickness"],
                              alternate_decision="unresolved_quantity"))
    for j, item in enumerate(series):
        c, h = grain[2*j:2*j+2]
        if (c["position "].strip(), h["position "].strip()) != ("Crest", "Hollow"):
            raise ValueError("Unexpected grain size order")
        crest, hollow = float(item["A"]), float(item["B"])
        deltas = (crest-float(c["thickness_t"]), hollow-float(h["thickness_t"]))
        if max(map(abs, deltas)) > .005:
            raise ValueError("The row order or value changed between the two sources")
        pairs.append(dict(workbook_row=j+2, other_crest_row=2*j+2, other_hollow_row=2*j+3,
                          crest_mean_mm=crest, hollow_mean_mm=hollow,
                          crest_rounding_difference_mm=deltas[0], hollow_rounding_difference_mm=deltas[1],
                          hollow_minus_crest_mm=hollow-crest, hollow_over_crest=hollow/crest))
    changes = [r["hollow_minus_crest_mm"] for r in pairs]
    ratios = [r["hollow_over_crest"] for r in pairs]
    return crosswalk, pairs, [dict(pairs=len(pairs), hollow_thicker=sum(x > 1e-9 for x in changes),
                        crest_thicker=sum(x < -1e-9 for x in changes),
                        ties=sum(abs(x) <= 1e-9 for x in changes), mean_difference_mm=fmean(changes),
                        median_difference_mm=median(changes), median_ratio=median(ratios),
                        ratio_of_means=fmean(r["hollow_mean_mm"] for r in pairs) /
                        fmean(r["crest_mean_mm"] for r in pairs))]


def window_diagnostic(depth, width):
    """Compare positions chosen uniformly without replacement and uniform contiguous starts."""
    n = len(depth)
    if not isinstance(width, int) or not 1 <= width <= n or n < 2:
        raise ValueError("Invalid subset length")
    full = fmean(depth)
    windows = [fmean(depth[start:start+width]) for start in range(n-width+1)]
    bias = fmean(windows)-full
    mse = fmean((w-full)**2 for w in windows)
    return dict(available=n, observations=width, population_mean_mm=full,
                srs_rmse_mm=math.sqrt(1/width-1/n)*stdev(depth),
                windows=len(windows), min_window_mean_mm=min(windows), max_window_mean_mm=max(windows),
                window_bias_mm=bias, window_rmse_mm=math.sqrt(mse))


def ordered(rows):
    out = []
    sample = rows["GC1", "Sheet1"][1:]
    if [float(r["A"]) for r in sample] != [2.5+i*5 for i in range(400)]:
        raise ValueError("GC1 offset spacing changed")
    for book, values, order in (("GC1", sample, "increasing_offset"),
                                ("HC", rows["HC", "Sheet1"][1:], "assumed_row_order_only")):
        for n in (20, 40, 80):
            diagnostic = window_diagnostic([float(x["B"]) for x in values], n)
            out.append(dict(book=book, order=order, unit_basis=BASIS[book], **diagnostic))
    middle = [float(r["B"]) for r in sample if 500 <= float(r["A"]) <= 1500]
    return out, [dict(book="GC1", unit="mm", min_offset_cm=500, max_offset_cm=1500, **summarize(middle))]


def length(lonlat, a, b, nominal, role):
    metres = GEOD.inv(*lonlat[a], *lonlat[b])[2]
    # Sub-nanometre platform differences in Geod should not determine
    # the saved bytes. Calculate the discrepancy before rounding.
    return dict(first=a, second=b, role=role, nominal_m=nominal,
                observed_m=round(metres, 3), minus_nominal_m=round(metres-nominal, 3))


def coordinate_audit(lonlat):
    rows = [length(lonlat, tr+"A", tr+"F", size, "endpoints") for tr, size in LENGTHS.items()]
    expected = {key for tr in LENGTHS for key in (tr+"A", tr+"F")}
    for grid in ("FDM", "FDB"):
        corners = ["00", "04", "40", "44"]
        expected.update(grid+c for c in corners)
        for i, j in combinations(corners, 2):
            diag = all(x != y for x, y in zip(i, j, strict=True))
            rows.append(length(lonlat, grid+i, grid+j, math.sqrt(200) if diag else 10.,
                               "diagonal" if diag else "edge"))
    if set(lonlat) != expected:
        raise ValueError("Unexpected survey coordinates")
    return rows


def morison():
    records = src.csv_rows("morison-metrics.csv")
    bins = src.csv_rows("morison-bins.csv")
    identifiers = [r["Sample_ID"] for r in records]
    if [r["Sample_ID"] for r in bins] != identifiers or len(set(identifiers)) != len(records) or len(records) != 122:
        raise ValueError("Review sample IDs or binned volume join")
    by_site = {r["Sample_ID"]: r for r in records if r["Portion_or_whole"] == "Whole"}
    if len(by_site) != 86:
        raise ValueError("Review number of measured sites")
    pieces = defaultdict(list)
    sites, coordinates, groups = [], {}, defaultdict(list)
    for i, record in enumerate(records, 2):
        item = record["Sample_ID"]
        key = item.split("_")[0]
        main = by_site[key]
        lat, lon = (None, None)
        if record["Coordinates"]:
            lat, lon = map(float, record["Coordinates"].split(","))
            if not 63 < lat < 65 or not -20 < lon < -17:
                raise ValueError("Unexpected locality")
        whole = item == key
        if (bool(record["Layer_thickness_mm"]) != whole
                or any(main[k] != record[k] for k in ["Location", "Tephra_ID", "Vegetation", "Coordinates"])):
            raise ValueError(f"Check row and subsample {item}")
        if whole:
            groups[record["Tephra_ID"], record["Vegetation"]].append(int(record["Layer_thickness_mm"]))
            if lon is not None:
                coordinates[key] = lon, lat
        else:
            pieces[key].append(record["Portion_or_whole"])
        sites.append(dict(row=i, sample_id=item, parent_site=key, layer=record["Tephra_ID"],
                          date=SURVEYS[record["Tephra_ID"]], location=record["Location"],
                          cover=record["Vegetation"], support=record["Portion_or_whole"], longitude=lon, latitude=lat,
                          depth_mm=record["Layer_thickness_mm"],
                          decision="modern_bed" if whole else "grain_subsample"))
    if Counter(map(len, pieces.values())) != {2: 12, 3: 4}:
        raise ValueError("Unexpected number of sub-samples")
    for item in pieces:
        should = {"Portion_lower", "Portion_upper"}
        if by_site[item]["Tephra_ID"] == "G2011":
            should.add("Portion_middle")
        if set(pieces[item]) != should:
            raise ValueError("Check layer membership")
    summary = [dict(layer=s, cover=c, unit="mm", **summarize(v)) for (s, c), v in groups.items()]
    return sites, summary, coordinate_audit(coordinates)


def encode(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        if r.keys() != rows[0].keys():
            raise ValueError("Unequal column sets")
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})
    return stream.getvalue().encode()


def output(files, *, verify):
    for name, data in files.items():
        path = src.OUT / name
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Review audit differences at {path}")
        else:
            path.write_bytes(data)
        print(name, src.digest(data))


def build():
    src.checked((src.OUT / "DESIGN.md").read_bytes(), src.DESIGN, "exploratory design")
    rows, preserved, summaries = sheets()
    crosswalk, pairs, pair_summary = paired_means(rows)
    trace, cases = quadrat_sensitivity(rows)
    windows, subset = ordered(rows)
    sites, vegetation, distances = morison()
    audits = {"control-ledger": preserved, "control-summary": summaries, "quadrat-keys": quadrat_audit(rows),
              "quadrat-check": trace, "quadrat-sensitivity": cases, "grain-rows": crosswalk,
              "hummocks": pairs, "hummock-summary": pair_summary, "transect-windows": windows,
              "gc1-offset-subset": subset, "morison-samples": sites, "morison-summary": vegetation,
              "morison-distances": distances}
    return {f"{name}.csv": encode(items) for name, items in audits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output(build(), verify=args.verify)
