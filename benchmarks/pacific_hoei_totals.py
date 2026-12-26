"""Test whether plotted Hōei totals can contain the identified phases."""

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product

from pyproj import Geod

from benchmarks import pacific_hoei_magill as plots
from benchmarks.sakurajima_satsuma import csv_bytes

AUDIT = plots.REVIEW.parent
OUT = AUDIT / "whole-check"
INPUTS = {
    "whole-check/PLAN.md": "9b2442750de5ae8730460ae8abc740310b685331ed855d2fc9900d4f687a7b5c",
    "miyaji-review/marks.csv": "ba0b854b0648918afb04980e70945df51f78a07a34c83e06cd427a8aac9368a5",
    "grouped-labels/groups.csv": "c0f4672680d42f8d35f7025c849bb0008a5e1f21a0c39365fe12e747f72a2dfa",
}
GEOD = Geod(ellps="WGS84")
PHASE_WIDTH = Fraction("597.88877946")
HS_WIDTH = PHASE_WIDTH * Fraction(6, 5)


def read_table(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def nearest(distances, site, panel):
    """Nearest mark, forward gap and signed gap to the closest rival station."""
    (distance, key), (second, other) = sorted((d, k) for k, d in distances[site].items())[:2]
    rival_d, rival = min((row[key], i) for i, row in distances.items() if i != site)
    entry = dict(mark=key, m=round(distance, 1), second=other, gap_m=round(second-distance, 1),
                 rival_id=rival, rival_gap_m=round(rival_d-distance, 1))
    return {f"{panel}_{k}": v for k, v in entry.items()}, distance, distance < min(second, rival_d)


def geography(roster, rows, marks):
    """Select by distance before looking up the numbers. No affine site correction."""
    for datum, lon, lat in (("Tokyo", "longitude", "latitude"), ("WGS84", "modern_lon", "modern_lat")):
        tables = {}
        for panel in "AB":
            points = {k: (float(m[lon]), float(m[lat])) for k, m in marks.items() if k.startswith(panel)}
            tables[panel] = {
                i: {k: GEOD.inv(float(r["longitude"]), float(r["latitude"]), x, y)[2]
                    for k, (x, y) in points.items()} for i, r in rows.items()
            }
        for i in roster:
            a, da, ok_a = nearest(tables["A"], i, "A")
            b, db, ok_b = nearest(tables["B"], i, "B")
            whole, basal = marks[a["A_mark"]], marks[b["B_mark"]]
            paired = whole["mark"] == basal["total_mark"]
            ok = paired and ok_a and ok_b
            yield dict(loc_id=i, site=rows[i]["site"], datum=datum, **a, **b,
                       paired=paired, reciprocal=ok_a and ok_b,
                       pass_500m=ok and max(da, db) <= 500, pass_1000m=ok and max(da, db) <= 1000,
                       A_printed_cm=whole["printed"], B_printed_cm=basal["printed"])


def interval(tick, maximum, width):
    """Closed interval in cm under the authors' conversion, clipped at zero."""
    half = Fraction(maximum, 20) / width
    return max(0, 2*tick-1) * half, (2*tick+1) * half


def measured(panels, d, omit, roster):
    bounds = {i: {} for i in roster}
    for letter, _, i, v, _ in plots.ps_measurements(panels, d, omit):
        if v is not None and i in bounds:
            bounds[i][letter] = interval(v, panels[letter].maximum, PHASE_WIDTH)
    return bounds


def compatible_subsets(beds, hs):
    """All subsets whose summed measurement interval intersects HS."""
    for size in range(len(beds)+1):
        for subset in combinations(beds, size):
            if sum(beds[u][0] for u in subset) <= hs[1] and sum(beds[u][1] for u in subset) >= hs[0]:
                yield "".join(subset) or "empty"


def capacity(lower, upper):
    """Maximum shortfall at a common threshold and smallest uniform allowance in cm.

    For a complete assignment the k-th largest upper must cover the k-th
    largest lower. The excess of sites over usable totals at any threshold
    is unavoidable. Discarding that maximum excess from the largest lower
    bounds makes all remaining sorted pairs feasible.
    """
    if not lower or len(upper) < len(lower):
        raise ValueError("Need at least one site and at least as many HS records")
    required = sorted(lower, reverse=True)
    available = sorted(upper, reverse=True)
    short, threshold, count = max(
        (k - sum(u >= t for u in available), t, k) for k, t in enumerate(required, 1)
    )
    allowance = max(l-u for l, u in zip(required, available))
    return max(0, short), threshold, count, count-short, max(0, allowance)


def cm(x):
    return round(float(x), 6)

def trials(panels, hs, groups):
    """First 32 HS sites, then the exploratory extension to all 52 ordered sites."""
    roster = [i for _, i, _, _ in hs[:52]]
    upper = [b[1] for _, _, _, b in hs]
    for d, omit in product(range(2), range(23)):
        observed = measured(panels, d, omit, roster)
        for label, scale in (("plots", 0), ("suffix", Fraction(1, 10)), ("cm", 1)):
            floors = [max(sum(v[0] for v in observed[i].values()), scale*groups[i]) for i in roster]
            short, t, count, available, extra = capacity(floors[:32], upper[:32])
            yield dict(d_id=panels["D"].solutions[d][14], f_missing_id=panels["F"].solutions[0][omit],
                       rule=label, order_failures=sum(l > u for l, u in zip(floors[:32], upper)),
                       short_32=short, threshold_cm=cm(t), required=count, available=available,
                       allowance_cm=cm(extra), short_32_of_101=capacity(floors[:32], upper)[0],
                       short_52_of_52=capacity(floors, upper[:52])[0])


def station_rows(hs, bounds, groups, rows):
    for j, i, tick, (low, high) in hs[:32]:
        beds = bounds[i]
        floor = sum(v[0] for v in beds.values())
        yield dict(ordinal=j, loc_id=i, site=rows[i]["site"], phases="".join(beds),
                   lower_cm=cm(floor), lower_without_DF_cm=cm(sum(v[0] for k, v in beds.items() if k not in "DF")),
                   hs_tick=tick, hs_lower_cm=cm(low), hs_upper_cm=cm(high), excess_cm=cm(max(0, floor-high)),
                   largest_group=str(groups[i]) if groups[i] else "",
                   suffix_excess_cm=cm(max(0, max(floor, groups[i]/10)-high)),
                   cm_excess_cm=cm(max(0, max(floor, groups[i])-high)))


def targets(hs, bounds, geo, marks):
    for j, i, _, support in hs[:32]:
        if i not in (9, 18):
            continue
        key = next(g["A_mark"] for g in geo if g["loc_id"] == i and g["datum"] == "Tokyo")
        mark = marks[key]
        readings = [(key, mark["printed"])]
        if mark["earlier_transcript_cm"] != mark["printed"]:
            readings.append((mark["reprint"], mark["earlier_transcript_cm"]))
        for source, value in readings:
            for divisor in (1, 10):
                depth = Fraction(value) / divisor
                hits = [n for n, _, _, (a, b) in hs if a <= depth <= b]
                yield dict(loc_id=i, hs_ordinal=j,
                           compatible_plot_subsets=" ".join(compatible_subsets(bounds[i], support)),
                           source=source, printed=value, divisor=divisor, test_cm=cm(depth),
                           hits_own_tick=j in hits, compatible_HS_ordinals=" ".join(map(str, hits)))


def build():
    for name, digest in INPUTS.items():
        if sha256((AUDIT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check study edition at {name}")
    rows = plots.records()
    panels, _ = plots.ps_panels(rows)
    article = plots.FOLDER / plots.ARTICLE
    if article.exists():
        full = plots.whole_marks(plots.vector_stream(article.read_bytes(), 187), rows)
    else:
        _, full, _ = plots.reviewed_ticks()
    hs = [(j, i, v, interval(v, 5500, HS_WIDTH)) for j, i, _, _, v in full]
    roster = [i for _, i, _, _ in hs[:32]]
    if len(rows) != 96 or roster != [i for _, i, _, _ in hs[:52] if i <= 40]:
        raise ValueError("Review the HS and KML rosters")
    groups = {i: Fraction(0) for i in rows}
    for entry in read_table("grouped-labels/groups.csv"):
        i = int(entry["loc_id"])
        groups[i] = max(groups[i], Fraction(entry["amount"]))
    marks = {m["mark"]: m for m in read_table("miyaji-review/marks.csv")}
    geo = list(geography(roster, rows, marks))
    bounds = measured(panels, 0, 22, roster)
    tables = {"neighbours.csv": geo, "stations.csv": list(station_rows(hs, bounds, groups, rows)),
              "capacity.csv": list(trials(panels, hs, groups)),
              "alternatives.csv": list(targets(hs, bounds, geo, marks))}
    return {OUT/name: csv_bytes(list(data[0]), data) for name, data in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Check {path.name}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
