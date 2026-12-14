"""Check Dugmore et al. (2018) preserved-layer observations and slope sensitivities.

Public tables are read in the supplied local cache. The released census identifies
source rows. Recreate a detailed local ledger with --local-ledger.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, asdict
from fractions import Fraction
import io
from itertools import combinations
import math
from pathlib import Path
from statistics import fmean, median

from scipy.special import stdtr

from . import iceland_control_sources as src
from .iceland_controls import GEOD, encode, output


@dataclass(frozen=True)
class Record:
    table: int
    row: int
    key: str
    event: str
    place: str
    date: str
    role: str
    cover: str
    start: tuple
    end: tuple
    positions: int | None
    n: int
    mean_mm: float | None
    sd_mm: float | None
    dip: int | None

    @property
    def located(self):
        return self.start != ("Not recorded", "Not recorded")

    @property
    def group(self):
        if self.located:
            return self.start+self.end
        return ("unknown", self.key)

    @property
    def coord(self):
        if not self.located:
            raise ValueError(f"No coordinates for {self.key}")
        return tuple(map(float, self.start))


def parse(table, num, r):
    """Keep original coordinate precision as strings. Return longitude first in all four tables."""
    key = r[0]
    if table == 1:
        return Record(table, num, key, "H1947", "Hamragardur", "2015", "replication", "",
                      tuple(r[1:3]), tuple(r[3:5]), None, int(r[5]), None, None, None)
    if table == 2:
        if int(r[10])*int(r[11]) != int(r[12]):
            raise ValueError(f"Plot count error {key}")
        return Record(table, num, key, r[3], r[2], r[4].strip(), r[1].lower(), r[5], tuple(r[6:8]), tuple(r[8:10]),
                      int(r[10]), int(r[12]), float(r[13]), float(r[14]), None)
    if table == 3:
        if r[6] not in {"1", "2", "3", "4", "5"} or not 0 <= int(r[3]) < 90:
            raise ValueError(f"Check cover and slope {key}")
        return Record(table, num, key, "G2011", "Kalfafell", "June 2012", "slope_plot", r[6],
                      tuple(r[1:3]), (), 1, int(r[7]), float(r[4]), float(r[5]), int(r[3]))
    if table == 4:
        # Headers read Long, Lat, but all values are north-positive followed by west-negative.
        return Record(table, num, key, r[2], r[1], r[3].strip(), "vegetation_plot", r[4], (r[6], r[5]), (), 1,
                      int(r[7]), float(r[8]), float(r[9]), None)
    raise ValueError("Unknown source")


def observations(cache):
    records = []
    for table, skipped in enumerate((2, 3, 4, 2), 1):
        name = f"pal2017-mmc{table}.csv"
        raw = src.checked((cache / name).read_bytes(), src.SUPPLEMENTS[table], name)
        book = list(csv.reader(io.StringIO(raw.decode("ascii"), newline="")))
        for i, line in enumerate(book[skipped:], skipped+1):
            item = parse(table, i, line)
            region = ((-120, -117), (46, 48)) if item.event == "MtStH 1980" else ((-21, -16), (63, 65))
            if item.located:
                for xy in [item.start, item.end]:
                    if xy and not all(lo < float(v) < hi for (lo, hi), v in zip(region, xy, strict=True)):
                        raise ValueError(f"Review site or axis order {item.key}")
            if item.n <= 0 or (item.table != 1 and (item.mean_mm <= 0 or item.sd_mm < 0)):
                raise ValueError(f"Check measurement {item.key}")
            records.append(item)
    if (len(records) != len({r.key for r in records}) or len(records) != 101
            or sum(r.n for r in records) != 5919 or [r.key for r in records if not r.located] != ["k1"]):
        raise ValueError("Changed table coverage")
    return records


def census(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r.group].append(r.key)
    result = []
    for r in records:
        peers = [x for x in grouped[r.group] if x != r.key]
        if not r.located:
            location = "missing"
        elif not r.end:
            location = "plotted_location"
        elif r.end == r.start:
            location = "coincident_endpoints"
        else:
            location = "endpoints"
        result.append(dict(source=f"S{r.table}", line=r.row, code=r.key, event=r.event, place=r.place, date=r.date,
                           sampling=r.role, positions=r.positions, observations=r.n, location=location,
                           swapped_axes=r.table == 4, same_printed_geometry="|".join(peers),
                           status="no_thickness_column" if r.table == 1 else "preservation_only"))
    return result


def weighted_mean(values, weights):
    # statistics.fmean(weights=...) requires Python 3.11, the project also runs 3.10.
    return math.fsum(float(w)*x for x, w in zip(values, weights, strict=True))/math.fsum(weights)


def check_models(plots, fit, omission):
    """Replay the regressions with separate numerical routines, including every omitted block."""
    import numpy as np
    from scipy.stats import linregress, theilslopes

    for row in [*fit, *omission]:
        removed = set(row.get("omitted_ids", "").split("|"))
        group = row["cover"]
        keep = [r for r in plots if r.key not in removed and (r.located or row["subset"] == "all_plots")
                and (group == "all" or (group == "higher") == (int(r.cover) <= 2))]
        x = np.array([r.dip for r in keep])
        y = np.array([r.mean_mm for r in keep])
        if row["response"] != "normal":
            y /= np.cos(np.deg2rad(x))
        if row["subset"] == "equal_position":
            at = Counter(r.coord for r in keep)
            sqrt_weight = np.sqrt([1./at[r.coord] for r in keep])
            matrix = np.column_stack((x, np.ones_like(x))) * sqrt_weight[:, None]
            slope, intercept = np.linalg.lstsq(matrix, y*sqrt_weight, rcond=None)[0]
        else:
            reg = linregress(x, y)
            slope, intercept = reg.slope, reg.intercept
            if not np.allclose([reg.rvalue**2, reg.pvalue, theilslopes(y, x).slope],
                               [row["r_squared"], row["nominal_p_two_sided"], row["median_pair_slope"]],
                               rtol=1e-10, atol=1e-11):
                raise ValueError("Ordinary regression or pairwise slope mismatch")
        if not np.allclose([slope, intercept], [row["slope_mm_per_degree"], row["intercept_mm"]],
                           rtol=1e-10, atol=1e-11):
            raise ValueError("Regression coefficient mismatch")


def slope_record(records, cover, response, subset):
    weighted = subset == "equal_position"
    rows = [r for r in records if r.located or subset == "all_plots"]
    repeated = Counter(r.group for r in rows)
    x = [r.dip for r in rows]
    y = [r.mean_mm if response == "normal" else r.mean_mm/math.cos(math.radians(r.dip)) for r in rows]
    weights = [Fraction(1, repeated[r.group] if weighted else 1) for r in rows]
    wx, wy = weighted_mean(x, weights), weighted_mean(y, weights)
    sxx = math.fsum(float(w)*(a-wx)**2 for w, a in zip(weights, x, strict=True))
    syy = math.fsum(float(w)*(b-wy)**2 for w, b in zip(weights, y, strict=True))
    sxy = math.fsum(float(w)*(a-wx)*(b-wy) for w, a, b in zip(weights, x, y, strict=True))
    slope = sxy/sxx
    r2 = sxy**2/(sxx*syy)
    dof = len(y)-2
    p = None if weighted else 2*float(stdtr(dof, -math.sqrt(dof*r2/(1-r2))))
    # Theil-Sen and median describe all plots in this subset. Avoid a mixed
    # interpretation by omitting both for the equal-position sensitivity.
    median_slope = None
    if not weighted:
        median_slope = median((y[j]-y[i])/(x[j]-x[i]) for i, j in combinations(range(len(y)), 2) if x[j] != x[i])
    return dict(cover=cover, response=response, subset=subset, plots=len(rows),
                distinct_coordinates=len({r.group for r in rows if r.located}),
                unlocated=sum(not r.located for r in rows), observed_readings=sum(r.n for r in rows),
                mean_mm=wy, median_mm=None if weighted else median(y),
                reading_weighted_mean_mm=None if weighted else weighted_mean(y, [r.n for r in rows]),
                slope_mm_per_degree=slope, intercept_mm=wy-wx*slope, r_squared=r2,
                nominal_p_two_sided=p, median_pair_slope=median_slope)


def slopes(records):
    plots = [r for r in records if r.table == 3]
    fit, omission = [], []
    for cover, codes in (("all", "12345"), ("higher", "12"), ("lower", "345")):
        subset = [r for r in plots if r.cover in codes]
        blocks = defaultdict(list)
        for r in subset:
            blocks[r.group].append(r.key)
        for response in ("normal", "vertical_sensitivity"):
            candidates = [slope_record(subset, cover, response, method)
                          for method in ("all_plots", "located_plots", "equal_position")]
            fit.extend(candidates)
            for position, omitted in blocks.items():
                rest = [r for r in subset if r.group != position]
                stats = slope_record(rest, cover, response, "all_plots")
                change = stats["slope_mm_per_degree"]-candidates[0]["slope_mm_per_degree"]
                omission.append(dict(**stats, omitted_ids="|".join(omitted), change_slope=change))
    check_models(plots, fit, omission)
    return fit, omission


def vegetation(records):
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.table == 4:
            groups[r.place][r.cover.lower()].append(r)
    classes, pairs = [], []
    for place, by_cover in groups.items():
        for cover, sites in by_cover.items():
            moss = by_cover["moss heath"]
            y = [r.mean_mm for r in sites]
            moss_y = [r.mean_mm for r in moss]
            counts = [r.n for r in sites]
            classes.append(dict(place=place, event=sites[0].event, cover=cover, plots=len(sites), readings=sum(counts),
                                mean_of_plot_means_mm=fmean(y), median_plot_mean_mm=median(y),
                                weighted_by_count_mm=weighted_mean(y, counts),
                                ratio_to_moss_mean=fmean(y)/fmean(moss_y), ratio_to_moss_median=median(y)/median(moss_y)))
            if cover == "moss heath":
                continue
            for site in sites:
                dist, _, nearest = min((GEOD.inv(*site.coord, *m.coord)[2], m.key, m) for m in moss)
                pairs.append(dict(place=place, cover=cover, other=site.key, nearest_moss=nearest.key,
                                  separation_m=dist, difference_mm=site.mean_mm-nearest.mean_mm,
                                  ratio_to_nearest_moss=site.mean_mm/nearest.mean_mm))
    return classes, pairs


def contrasts(records):
    by_place = defaultdict(list)
    for r in records:
        if r.located:
            by_place[r.place].append(r)
    results = []
    for place, rows in by_place.items():
        pairs = [(GEOD.inv(*a.coord, *b.coord)[2], a.key, b.key) for a, b in combinations(rows, 2)]
        nonzero = [p for p in pairs if p[0] > 0]
        longest = max(pairs) if pairs else None
        shortest = min(nonzero) if nonzero else None
        results.append(dict(site=place, positioned_rows=len(rows), distinct_starts=len({r.coord for r in rows}),
                            maximum_separation_m=longest[0] if longest else None,
                            furthest_pair="|".join(longest[1:]) if longest else None,
                            minimum_nonzero_separation_m=shortest[0] if shortest else None,
                            nearest_distinct_pair="|".join(shortest[1:]) if shortest else None))
    return results


def local_ledger(records, folder):
    """Rebuild a local row-level table including the protected original quantities."""
    path = folder / "dugmore-local-ledger.csv"
    if src.ROOT in path.resolve().parents and src.ROOT / "results" not in path.resolve().parents:
        raise ValueError("Choose an external cache or the ignored results directory for the original table fields")
    rows = []
    for r in records:
        values = asdict(r)
        values["start"] = "|".join(r.start)
        values["end"] = "|".join(r.end)
        rows.append(values)
    path.write_bytes(encode(rows))


def build(cache, *, ledger=False):
    src.checked((src.OUT / "DESIGN.md").read_bytes(), src.DESIGN, "exploratory design")
    records = observations(cache)
    if ledger:
        local_ledger(records, cache)
    results, deletions = slopes(records)
    classes, matches = vegetation(records)
    reports = {"dugmore-census": census(records), "location-extents": contrasts(records),
               "slope-summary": results, "slope-omissions": deletions,
               "vegetation-groups": classes, "vegetation-neighbours": matches}
    return {f"{name}.csv": encode(rows) for name, rows in reports.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--local-ledger", action="store_true")
    args = parser.parse_args()
    output(build(args.cache, ledger=args.local_ledger), verify=args.verify)
