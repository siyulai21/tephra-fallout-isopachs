"""Preservation and sampling audit of Katla 1918, Thompson et al. 2019 fieldwork.

From the repository root use python -m benchmarks.iceland_katla --verify.
This never exports fitting observations or treats contours as field readings.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import io
from itertools import combinations
import json
import math
from statistics import fmean, pstdev, pvariance, stdev, variance
from string import ascii_uppercase

from PIL import Image
from pyproj import Geod, Transformer
from shapely.geometry import Point, shape

from . import iceland_katla_sources as source

OUTPUT = source.ROOT / "data/audits/katla-1918"
DETAIL = "K19-06"
SWAP = {"K19-03": "K19-05", "K19-05": "K19-03"}
YEARS = 101
INTERVALS = (10, 20, 40, 60, 80, 120, 210)


def supplemental_csv(number):
    name = f"k1918-mmc{number}.csv"
    raw = gzip.decompress((source.SOURCE / (name+".gz")).read_bytes())
    source.checked(raw, source.FILES[name][1], name)
    return list(csv.reader(io.StringIO(raw.decode("ascii"))))


def sections_and_readings():
    grain, book = supplemental_csv(1), supplemental_csv(2)
    lengths = Counter(r[-1] for r in grain[1:])
    if grain[0] != ["micron", "phi ", "% Volume", "Site"] or lengths != dict.fromkeys(ascii_uppercase[:21], 28):
        raise ValueError("Unexpected granulometry table, check site association")
    if len(book) != 70 or any(len(row) != 19 for row in book):
        raise ValueError("Unexpected supplementary table")
    readings, sections = [], []
    for head in range(1, 58, 14):
        if book[head+11][0] != "Mean" or book[head+12][0] != "SeAR (mm per yr)":
            raise ValueError("Unexpected summary rows")
        for col in range(0, 19, 4):
            label, soil, tephra = book[head][col:col+3]
            if not label:
                if any(any(row[col:col+3]) for row in book[head:head+13]):
                    raise ValueError("Measurements without section name")
                continue
            if (label != ascii_uppercase[len(sections)] or soil != "Soil (mm)" or tephra != "K1918 (mm)"):
                raise ValueError("Unexpected section or units")
            sample = []
            for j in range(10):
                line = head+j+1
                pos, above, bed = book[line][col:col+3]
                if int(pos) != j % 5+1 or min(int(above), int(bed)) <= 0:
                    raise ValueError("Check duplicate labels or non-positive observation")
                sample.append(dict(site_id=DETAIL, section=label, line=line+1,
                                   group_column=ascii_uppercase[col], run=j//5+1, printed_label=pos,
                                   soil_cell=ascii_uppercase[col+1]+str(line+1), soil_mm=int(above),
                                   tephra_cell=ascii_uppercase[col+2]+str(line+1), tephra_mm=int(bed)))
            readings.extend(sample)
            summary = dict(site_id=DETAIL, section=label, n=len(sample), header_cell=ascii_uppercase[col]+str(head+1))
            for role, offset in (("soil", 1), ("tephra", 2)):
                values = [r[role+"_mm"] for r in sample]
                raw = book[head+11][col+offset]
                if Fraction(sum(values), len(values)) != Fraction(raw):
                    raise ValueError(f"{role} section mean differs at {label}")
                summary[role+"_mean_mm"] = raw
                summary[role+"_pop_sd_mm"] = pstdev(values)
                summary[role+"_sample_sd_mm"] = stdev(values)
            rate = book[head+12][col+1]
            if round(Fraction(summary["soil_mean_mm"])/YEARS, 2) != Fraction(rate):
                raise ValueError(f"Unexpected accumulation rate at {label}")
            summary["reported_sear_mm_per_year"] = rate
            summary["granulometry_bins"] = lengths[label]
            sections.append(summary)
    if len(readings) != 210 or len(sections) != 21:
        raise ValueError("Incomplete set of depth pairs")
    return sections, readings


def hierarchy(groups):
    """Balanced finite set of sections. Each reading and each section have equal weight at their own level."""
    groups = list(groups)
    if len(groups) < 2 or len(groups[0]) < 2 or any(len(g) != len(groups[0]) for g in groups):
        raise ValueError("Require a balanced design with replication at both levels")
    pool = [x for g in groups for x in g]
    means = [fmean(g) for g in groups]
    within = fmean(map(pvariance, groups))
    between = pvariance(means)
    total = pvariance(pool)
    if not math.isclose(total, within+between, rel_tol=1e-12):
        raise ValueError("Variance decomposition failed")
    mean_sd = fmean(map(pstdev, groups))
    mu = fmean(pool)
    return dict(sections=len(groups), readings_per_section=len(groups[0]), readings=len(pool),
                min_mm=min(pool), max_mm=max(pool), mean_mm=mu, min_section_mean_mm=min(means),
                max_section_mean_mm=max(means), mean_section_pop_sd_mm=mean_sd,
                cv_of_mean_section_sd_pct=100*mean_sd/mu,
                mean_section_sample_sd_mm=fmean(map(stdev, groups)),
                mean_within_pop_variance_mm2=within, between_means_pop_variance_mm2=between,
                pooled_pop_variance_mm2=total, between_share=between/total if total else None,
                pooled_pop_sd_mm=pstdev(pool), pooled_pop_cv_pct=100*pstdev(pool)/mu,
                pooled_sample_sd_mm=stdev(pool), section_means_sample_sd_mm=stdev(means),
                mean_section_sample_variance_mm2=fmean(map(variance, groups)))


def finite_variance(summary, s, k):
    """Exact sampling variance of a balanced two-stage mean, without replacement at each stage."""
    m, n = summary["sections"], summary["readings_per_section"]
    if not (isinstance(s, int) and isinstance(k, int) and 1 <= s <= m and 1 <= k <= n):
        raise ValueError("The subset must consist of whole available measurements")
    first = (1/s - 1/m)*summary["section_means_sample_sd_mm"]**2
    second = (1/k - 1/n)*summary["mean_section_sample_variance_mm2"]/s
    return first, second


def sampling_designs(summary):
    m, n = summary["sections"], summary["readings_per_section"]
    results = []
    for total in INTERVALS:
        for s in range(1, m+1):
            k, remainder = divmod(total, s)
            if remainder or not 1 <= k <= n:
                continue
            first, second = finite_variance(summary, s, k)
            results.append(dict(layer=summary["layer"], readings=total, sections=s, per_section=k,
                                variance_from_sections_mm2=first, variance_from_readings_mm2=second,
                                mean_rmse_mm=math.sqrt(first+second),
                                ungrouped_srs_rmse_mm=math.sqrt(1/total-1/(m*n))*summary["pooled_sample_sd_mm"]))
    return results


def variation(readings, sites):
    diagnostics, designs = [], []
    for layer in ("tephra", "soil"):
        measured = defaultdict(list)
        for r in readings:
            measured[r["section"]].append(r[layer+"_mm"])
        detail = dict(layer=layer, **hierarchy(measured.values()))
        published = sites[DETAIL]
        for x, k in (("mean_mm", "mean_mm"), ("mean_section_pop_sd_mm", "sd_mm"),
                     ("cv_of_mean_section_sd_pct", "cv_pct")):
            if round(detail[x], 1) != float(published[layer+"_"+k]):
                raise ValueError(f"Revisit inferred site identification or variability statistic {x}")
        diagnostics.append(detail)
        designs.extend(sampling_designs(detail))
    return diagnostics, designs


def positions():
    table = source.transcript("tables.csv")
    records = {r["site_id"]: r for r in table}
    if len(table) != len(records) or len(table) != 6:
        raise ValueError("Six distinct site summaries required")
    if (sum(int(r["sections"]) for r in table) != 81 or sum(int(r["tephra_n"]) for r in table) != 810
            or sorted(int(r["table2_3_4_row"]) for r in table) != list(range(1, 7))):
        raise ValueError("Unexpected site totals")
    rows = []
    for key, record in records.items():
        n = int(record["sections"])
        if (int(record["tephra_n"]) != n*int(record["tephra_per_section"])
                or int(record["soil_per_section"]) != 10 or int(record["tephra_per_section"]) != 10
                or (n, int(record["grain_samples"])) != ((21, 21) if key == DETAIL else (12, 0))):
            raise ValueError("Unexpected section or measurement count")
        ratio = float(record["tephra_mean_mm"]) / int(record["mapped_mm"])
        delta = float(record["tephra_mean_mm"]) - int(record["mapped_mm"])
        rows.append(dict(site_id=key, name=record["site"], longitude=-float(record["longitude_W"]),
                         latitude=float(record["latitude_N"]), sections=n, tephra_n=record["tephra_n"],
                         recovered_readings=n*10 if key == DETAIL else 0,
                         modern_tephra_mean_mm=record["tephra_mean_mm"], mapped_reference_mm=record["mapped_mm"],
                         reported_difference_mm=record["reported_difference_mm"], difference_from_means_mm=delta,
                         modern_to_map_ratio=ratio, map_conflict=key in SWAP,
                         decision="preservation_only"))
    return records, rows


def white_centres():
    """Diagnostics only. Integer coordinates denote native PDF image pixel centres."""
    x0, y0, x1, y1 = source.REGION
    marks = {}
    with Image.open(source.SOURCE / "figure-1-sites.png") as raster:
        source.checked(raster.tobytes(), source.REGION_RGB, "Figure 1 sites")
        if raster.size != (x1-x0, y1-y0) or raster.mode != "RGB":
            raise ValueError("Wrong source image or orientation")
        for row in source.transcript("figure-1.csv"):
            cx, cy = int(row["x_search_px"]), int(row["y_search_px"])
            white = [(x, y) for x in range(cx-18, cx+19) for y in range(cy-18, cy+19)
                     if min(raster.getpixel((x-x0, y-y0))) > 248]
            if not 800 <= len(white) <= 1000:
                raise ValueError("Re-examine the printed site circle")
            x, y = map(fmean, zip(*white))
            marks[row["site_id"]] = dict(row, white_samples=len(white), x=x, y=y)
    return marks


def similarity(anchors, pixels, model):
    """Similarity from native x-iy to projected E+iN, least squares with equal site weight."""
    u = sum((pixels[i] for i in anchors), 0j)/len(anchors)
    v = sum((model[i] for i in anchors), 0j)/len(anchors)
    a = sum((pixels[i]-u).conjugate()*(model[i]-v) for i in anchors)/sum(abs(pixels[i]-u)**2 for i in anchors)
    return a, v-a*u


def placement(site_rows):
    marks = white_centres()
    selected = source.checked((source.SOURCE / "is50v-selected.json").read_bytes(), source.PLACE_SHA, "place names")
    places = json.loads(selected)
    project = Transformer.from_crs("EPSG:4326", places["crs"], always_xy=True)
    geod = Geod(ellps="WGS84")
    coords = {r["site_id"]: (r["longitude"], r["latitude"]) for r in site_rows}
    dist = [dict(first=i, second=j, geodesic_km=geod.inv(*coords[i], *coords[j])[2]/1000)
            for i, j in combinations(coords, 2)]
    metric = {k: complex(*project.transform(*xy)) for k, xy in coords.items()}
    pixels = {k: complex(r["x"], -r["y"]) for k, r in marks.items()}
    control = [k for k, marker in marks.items() if marker["control"] == "yes"]
    if set(marks) != set(coords) or set(control) != set(coords)-set(SWAP):
        raise ValueError("Unexpected sites or map labels")
    a, b = similarity(control, pixels, metric)
    fits = {i: similarity([j for j in control if j != i], pixels, metric) for i in control}
    checks, names = [], []
    for r in site_rows:
        i = r["site_id"]
        mark = marks[i]
        if mark["printed_label"] != r["name"]:
            raise ValueError(f"Check the table to map spelling for {i}")
        point = a*pixels[i]+b
        other = SWAP.get(i)
        leave_one_out = [abs(c*pixels[i]+d-metric[i]) for j, (c, d) in fits.items() if i == j or other]
        checks.append(dict(site_id=i, printed_name=mark["printed_label"], anchor=i in control,
                           white_samples=mark["white_samples"], native_x=mark["x"], native_y=mark["y"],
                           table_easting_m=metric[i].real, table_northing_m=metric[i].imag,
                           marker_easting_m=point.real, marker_northing_m=point.imag,
                           distance_to_same_name_m=abs(point-metric[i]), swapped=other,
                           distance_to_other_m=abs(point-metric[other]) if other else None,
                           omit_control_same_name_min_m=min(leave_one_out),
                           omit_control_same_name_max_m=max(leave_one_out),
                           omit_control_other_max_m=max(abs(c*pixels[i]+d-metric[other])
                                                        for c, d in fits.values()) if other else None))
        for fid in mark["place_feature_ids"].split("|"):
            item = places["features"][fid]
            geom = shape(item["geometry"])

            def separation(key):
                return geom.distance(Point(metric[key].real, metric[key].imag))

            names.append(dict(site_id=i, table_name=r["name"], is50v_name=item["ornefni"], feature=fid,
                              same_spelling=r["name"] == item["ornefni"], table_to_feature_m=separation(i),
                              swapped_to_feature_m=separation(other) if other else None))
    transform = [dict(controls="|".join(control), a_real=a.real, a_imag=a.imag, b_real=b.real,
                      b_imag=b.imag, metres_per_pixel=abs(a), rotation_degrees=math.degrees(math.atan2(a.imag, a.real)))]
    return {"distances": dist, "markers": checks, "place-names": names, "registration": transform}


def encoded(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})
    return stream.getvalue().encode()


def build():
    by_id, sites = positions()
    sections, readings = sections_and_readings()
    diagnostics, designs = variation(readings, by_id)
    outputs = {"sites": sites, "sections": sections, "readings": readings,
               "variation": diagnostics, "sampling": designs, **placement(sites)}
    return {k+".csv": encoded(rows) for k, rows in outputs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, content in build().items():
        path = OUTPUT / name
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Review changed audit {path}")
        else:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(name, source.digest(content))


if __name__ == "__main__":
    main()
