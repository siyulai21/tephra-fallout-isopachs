"""Test for repeated sections in Miyaji (1984) Fig. 3. Never generate fitting data."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_hoei_groups import MATRIX, PHASE_PLOT, HS_PLOT, FIXED as GROUP_INPUTS
from benchmarks.pacific_hoei_magill import literal, numeric
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, PAPER, as_csv, require
from benchmarks.pacific_hoei_visual import pages, MY84

SOURCE = BASE/"miyaji-columns/readings.json"
OUTPUT = REVIEW/"miyaji-columns"
POS = REVIEW/"station-registration/positions.csv"
GSJ = REVIEW/"gsj-review/sites.csv"
VENTS = REVIEW/"baba-2022/symbols.csv"
GROUPS = REVIEW/"grouped-labels/stations.csv"
FIXED = {
    OUTPUT/"PROTOCOL.md": "d0b8cdef3d03058941459a66d6e5467321ec3fb0651238e38132c7eb4b38d0b8",
    SOURCE: "12dd35fd67fa892b9e305efedf453beb6ceec0c8ee944c0329fae5bc27b463b5",
    MATRIX: GROUP_INPUTS[MATRIX],
    PHASE_PLOT: GROUP_INPUTS[PHASE_PLOT],
    HS_PLOT: GROUP_INPUTS[HS_PLOT],
    POS: "1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b",
    GSJ: "3830052ec65bedd60ee68a5aa9d74e4244b54b28d105d42302a06c0d53f4ee65",
    VENTS: "9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780",
    GROUPS: "64b505ccc5edc3c2e534a42d675c2b6f630077b5f2b4ed944a2947051e67aeae",
}
EPS = 1e-8
HOST = {"T1", "T7"}
DETAILS = {
    "L1": "Wavy top, two 2 m breaks, standing stump crossing the base, buried log, mixed clasts",
    "L2": "Log near base. Soil alteration at top",
    "L3": "Lithic near the basal pair. Soil alteration at top",
    "L4": "Detailed ties to T4. Soil alteration at top",
    "L5": "Clear outline. Soil alteration at top",
    "L6": "Clear outline. Soil alteration at top",
    "L7": "Very thin second band. Soil alteration at top",
    "T1": "Thin mixed clast row. Basal host depth only",
    "T2": "Clear outline. Soil alteration at top",
    "T3": "Top exceeds 200 cm ruler. Soil alteration at top",
    "T4": "Detailed ties to L4. Soil alteration at top",
    "T5": "Weak upper contacts. Soil alteration at top",
    "T6": "Weak upper contact. Soil alteration at top",
    "T7": "Coarse mixed row at approximate floor. Basal host depth only",
}


def load():
    for path, expected in FIXED.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Changed input {path.name}")
    return json.loads(SOURCE.read_text(encoding="utf-8"))


def centres(counts, threshold, offset):
    where = np.flatnonzero(counts >= threshold)
    return [float(offset+(r[0]+r[-1])/2)
            for r in np.split(where, np.flatnonzero(np.diff(where) > 1)+1) if len(r)]


def raw_checks(source, path):
    a = np.asarray(dict(pages(path, PAPER["sha256"], {4: MY84[4]}))[4]) < 128
    for name, ruler in source["rulers"].items():
        x0, y0, x1, y1 = ruler["x_window"]
        require(centres(a[y0:y1, x0:x1].sum(axis=0), 10, x0) == ruler["x_ticks"], f"{name} x ticks")
        x0, y0, x1, y1 = ruler["y_window"]
        require(centres(a[y0:y1, x0:x1].sum(axis=1), 13, y0) == ruler["y_cm_200_down_by_20"],
                f"{name} y ticks")
    for key, col in source["columns"].items():
        x = col["x"]
        y0, y1 = col["window_y"]
        require(centres(a[y0:y1, x-25:x+25].sum(axis=1), 37, y0) == col["strong"],
                f"{key} strong contact inventory")
        y0, y1 = col["base_window_y"]
        bars = np.flatnonzero(a[y0:y1, x-50:x+50].sum(axis=0) >= 42)+x-50
        require([bars[0], bars[-1]] == col["outer_x"], f"{key} flank interval")
        for v in col["visual"]:
            patch = a[int(v)-2:int(v)+3, x-36:x+36]
            require(patch.sum(axis=1).max() >= 8, f"{key} no ink around y={v}")


def nums(values):
    return " ".join(f"{x:.6f}".rstrip("0").rstrip(".") for x in values)


@dataclass(frozen=True)
class Section:
    name: str
    x: float
    horizontal: float
    low: float
    high: float
    ys: tuple
    ruler: float

    @property
    def heights(self):
        return tuple((self.ys[0]-v)*200/self.ruler for v in self.ys[1:])

    def band(self, k):
        pixels = self.ys[k]-self.ys[k+1]
        # Move the two contacts and both ruler endpoints ±2 px independently.
        return tuple(round(200*(pixels+shift)/(self.ruler-shift), 4) for shift in (-4, 0, 4))

    def report(self):
        upper = self.name not in HOST
        p = self.band(0)
        q = self.band(1) if upper else ("", "", "")
        return dict(section=self.name, base_x_px=self.x,
                    x_units="km" if self.name[0] == "L" else "degrees",
                    x_value=round(self.horizontal, 4), left=round(self.low, 4), right=round(self.high, 4),
                    y_bottom_up_px=nums(self.ys), heights_above_base_cm=nums(self.heights),
                    basal_interpretation="Ia" if upper else "host", basal_low_cm=p[0],
                    basal_cm=p[1], basal_high_cm=p[2], Ib_low_drawn_cm=q[0],
                    Ib_drawn_cm=q[1], Ib_high_drawn_cm=q[2],
                    whole_drawn_cm=round(self.heights[-1], 4),
                    Ib_with_added_break_cm=round(200+q[1], 4) if self.name == "L1" else "",
                    whole_with_added_breaks_cm=round(400+self.heights[-1], 4) if self.name == "L1" else "",
                    remarks=DETAILS[self.name])


def sections(source):
    result = {}
    require(set(source["columns"]) == set(DETAILS), "Expected seven sections per panel")
    for key, v in source["columns"].items():
        ruler = source["rulers"][key[0]]
        xs = ruler["x_ticks"]
        vertical = ruler["y_cm_200_down_by_20"]
        factor = (30 if key[0] == "L" else 50)/(xs[-1]-xs[0])
        origin = 0 if key[0] == "L" else 60
        x = sum(v["outer_x"])/2
        units = [origin+(q-xs[0])*factor for q in [x, *v["outer_x"]]]
        require(set(v["clasts"]) <= set(v["strong"]), f"Unknown clast at {key}")
        ys = [y for y in v["strong"] if y not in v["clasts"]]+v["visual"]
        require(len(ys) == len(set(ys)) and len(ys) >= 3, f"Contact issue at {key}")
        result[key] = Section(key, x, *units, tuple(sorted(ys, reverse=True)), vertical[-1]-vertical[0])
    return result


def section_pairs(cols):
    rows = []
    for left in (c for k, c in cols.items() if k[0] == "L"):
        for right in (c for k, c in cols.items() if k[0] == "T"):
            a, b = left.heights, right.heights
            ab = max(min(abs(x-y) for y in b) for x in a)
            ba = max(min(abs(y-x) for x in a) for y in b)
            diffs = [x-y for x, y in zip(a, b)] if len(a) == len(b) else []
            rows.append(dict(L=left.name, T=right.name, nL=len(a), nT=len(b), L_to_T_cm=round(ab, 6),
                             T_to_L_cm=round(ba, 6), distance_cm=max(ab, ba),
                             same_index_L_minus_T_cm=nums(diffs)))
    lo = min(row["distance_cm"] for row in rows)
    for row in rows:
        row["best_pair"] = row["distance_cm"] <= lo+EPS
        row["distance_cm"] = round(row["distance_cm"], 8)
    return rows


def align(levels, contacts):
    """Minimax ordered subsequence, fixed first two positions, then all optimal ties.

    Count ties in a second pass. An expensive prefix can still be part of a
    global optimum if a later gap dominates.
    """
    n, m = len(levels), len(contacts)
    if m < n:
        return None
    require(2 <= n and all(x > 0 for x in (*levels, *contacts)), "Nonpositive height")
    require(all(a < b for seq in (levels, contacts) for a, b in zip(seq, seq[1:])), "Unordered height")
    cost = [[abs(x-y) for y in contacts] for x in levels]
    best = [math.inf, max(cost[0][0], cost[1][1])]+[math.inf]*(m-2)
    for line in cost[2:]:
        prev, best = best, [math.inf]*m
        minimum = math.inf
        for j in range(2, m):
            minimum = min(minimum, prev[j-1])
            best[j] = max(minimum, line[j])
    optimum = min(best)
    count = [0, 1]+[0]*(m-2)
    path = [1, 2]
    for line in cost[2:]:
        count = [s if line[j] <= optimum+EPS else 0 for j, s in enumerate(accumulate([0]+count[:-1]))]
        # The first feasible contact at each step leaves all later options open.
        j = next(k for k in range(path[-1], m) if line[k] <= optimum+EPS)
        path.append(j+1)
    return optimum, sum(count), path


def prefixes(stations):
    result = {}
    audit = []
    for key, r in stations.items():
        values = []
        stop = why = ""
        for phase in "ABCDEFG":
            v = literal(r, phase)
            if not numeric(v):
                stop = phase
                why = ("unreported" if not v else "zero" if v == "0" else
                       "grouped" if v.startswith("(") else "qualitative")
                break
            values.append(float(v))
        result[key] = values
        audit.append(dict(loc_id=key, site=r["site"], n=len(values), prefix_cm=nums(values),
                          leading_cumulative_cm=nums(accumulate(values)), stopped_before=stop, reason=why))
    return result, audit


def score_row(key, name, values, col):
    levels = list(accumulate(values))
    best = align(levels, col.heights)
    gap, count, indices = best if best else ("", 0, [])
    drawn = [col.heights[j-1] for j in indices]
    return dict(loc_id=key, section=col.name, through=name, n_drawn=len(col.heights),
                cumulative_cm=nums(levels), largest_gap_cm=gap, n_best=count,
                indices=" ".join(map(str, indices)), chosen_heights_cm=nums(drawn),
                drawn_minus_expected_cm=nums(y-x for x, y in zip(levels, drawn)))


def station_scores(stations, cols):
    available, audit = prefixes(stations)
    scores = []
    per = defaultdict(list)
    for key, values in available.items():
        for n in (2, 4, 7):
            if len(values) < n:
                continue
            phase = "ABCDEFG"[n-1]
            for name, col in cols.items():
                if name in HOST:
                    continue
                result = score_row(key, phase, values[:n], col)
                scores.append(result)
                result.update(station_rank="", section_rank="")
                if result["n_best"]:
                    per[phase, "station", name].append(result)
                    per[phase, "section", key].append(result)
    for (_, label, _), subset in per.items():
        vals = [row["largest_gap_cm"] for row in subset]
        for row in subset:
            row[label+"_rank"] = 1+sum(v < row["largest_gap_cm"]-EPS for v in vals)
    for row in scores:
        if row["n_best"]:
            row["largest_gap_cm"] = round(row["largest_gap_cm"], 8)
    return audit, scores


def kst04(stations, cols, pos):
    """Independent of ranks. Test nominal, map, plot and grouped conventions."""
    site = stations["15"]
    plotted = {r["phase"]: float(r["cm_from_axis"]) for r in read_csv(PHASE_PLOT) if r["loc_id"] == "15"}
    group = next(r for r in read_csv(GROUPS) if r["loc_id"] == "15")
    require(set(plotted) == set("ABCDEFGJMN") and group["distinct_sum"] == "25", "KST04 phase set")
    require([literal(site, v) for v in "HIKL"] == ["(k-l;7)"]*2+["(n-o:18)"]*2, "KST04 groups")
    direct = {p: float(literal(site, p)) for p in "ABCDEFGMN"}
    direct["J"] = plotted["J"]
    result = []
    for section in ("L4", "T4"):
        col = cols[section]
        for a in ("KML", "B042"):
            first = float(pos["B042"]["reading"]) if a == "B042" else direct["A"]
            for end in ("ABCDEFG", "ABCDEFGJMN", "ABCDEFGhJkMN"):
                values = [direct.get(p, 7 if p == "h" else 18) for p in end]
                measured = [plotted.get(p, 7 if p == "h" else 18) for p in end]
                values[0] = first
                if a == "B042":
                    measured[0] = first
                seq = end.replace("h", "[HI]").replace("k", "[KL]")
                rec = score_row("15", seq, values, col)
                rec["largest_gap_cm"] = round(rec["largest_gap_cm"], 8)
                result.append(dict(**rec, basal_from=a, numeric_sum_cm=round(math.fsum(values), 6),
                                   plot_sum_cm=round(math.fsum(measured), 6),
                                   drawn_top_less_numeric_cm=round(col.heights[-1]-math.fsum(values), 6),
                                   drawn_top_less_plot_cm=round(col.heights[-1]-math.fsum(measured), 6)))
    return result


# Additional candidates for non-numerical comparisons, including alternatives at
# the same locality. The three nearest in each source are always retained.
SPECIAL = {
    "L1": {"B060", "B065", "B067", "40", "60", "61", "62"},
    "L2": {"B055", "B057", "B101", "B103", "2", "3", "85", "011130-1"},
    "L3": {"B044", "6"},
    "L4": {"B042", "15", "191211-2"},
    "L6": {"B046", "34"},
    "T3": {"B026", "12"},
    "T4": {"B042", "15", "191211-2"},
    "T5": {"B054", "20"},
    "T6": {"B063", "18"},
}


def ll(rec):
    return float(rec["longitude"]), float(rec["latitude"])


def spatial(stations, cols, pos):
    vents = {r["symbol"]: ll(r) for r in read_csv(VENTS) if r["symbol"] in ("opening", "II", "III")}
    vents["legacy"] = 138.75, 35+20/60
    hs = defaultdict(list)
    for r in read_csv(HS_PLOT):
        if r["loc_id"]:
            hs[r["loc_id"]].append(r["measured_axis_cm"])
    sets = {"KML": stations, "Fig4B": {k: r for k, r in pos.items() if k.startswith("B")},
            "GSJ": {r["site_id"]: r for r in read_csv(GSJ) if r["surviving_hoei_cm"]}}
    result = []
    for key, col in cols.items():
        for v, src in vents.items():
            routes = (("east", 90), ("T4", cols["T4"].horizontal)) if key[0] == "L" else (("chart", col.horizontal),)
            for scenario, angle in routes:
                axis = col.horizontal if key[0] == "L" else 12.0
                predicted = GEOD.fwd(*src, angle, axis*1000)[:2]
                for dataset, group in sets.items():
                    # Select by location and preread candidates only, including zero, + and blanks.
                    near = sorted((GEOD.inv(*predicted, *ll(rec))[2], ident) for ident, rec in group.items())
                    for rank, (d, ident) in enumerate(near, 1):
                        flag = ident in SPECIAL.get(key, set())
                        if rank > 3 and not flag:
                            continue
                        site = group[ident]
                        az, _, distance = GEOD.inv(*src, *ll(site))
                        if dataset == "KML":
                            label, a, b = site["site"], literal(site, "A"), literal(site, "B")
                            totals = " ".join(hs[ident])
                        elif dataset == "Fig4B":
                            label, a, b = site["paired_panel"], site["reading"], ""
                            totals = pos[label]["reading"] if label else ""
                        else:
                            label, a, b = site["locality"], site["trial_cm"], ""
                            totals = site["surviving_hoei_cm"]
                        result.append(dict(section=key, vent=v, bearing_choice=scenario,
                                           chart_km=round(axis, 5), chart_azimuth=round(angle, 5),
                                           source=dataset, key=ident, label=label, rank=rank,
                                           additional_check=flag, position_gap_m=round(d, 2),
                                           site_km=round(distance/1000, 5), site_azimuth=round(az % 360, 5),
                                           radial_gap_m=round(distance-axis*1000, 2),
                                           a_label_or_trial=a, b_label=b, total_or_plot_cm=totals))
    return result


def build(source):
    cols = sections(source)
    stations = {r["loc_id"]: r for r in read_csv(MATRIX)}
    require(len(stations) == 96, "Expected 96 KML site records")
    pos = {r["mark"]: r for r in read_csv(POS)}
    candidates, scores = station_scores(stations, cols)
    outputs = {
        "sections.csv": as_csv([col.report() for col in cols.values()]),
        "profile-pairs.csv": as_csv(section_pairs(cols)),
        "stations.csv": as_csv(candidates),
        "comparisons.csv": as_csv(scores),
        "kst04.csv": as_csv(kst04(stations, cols, pos)),
        "positions.csv": as_csv(spatial(stations, cols, pos)),
    }
    outputs["receipt.json"] = json_bytes(dict(
        protocol_commit="be7df34bd247ef90674ce56e3a3ed38f756e532d",
        article=PAPER, pdf_page=4, page=20, panel="Figure 3A and B",
        native_size=MY84[4][0], native_sha256=MY84[4][1],
        sha256_inputs={str(p.relative_to(ROOT)): h for p, h in FIXED.items()},
        sha256_results={n: sha256(data).hexdigest() for n, data in outputs.items()},
        scope="Section comparisons only. No additional field observations."))
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--article", type=Path, help="Optional 1984 PDF for native figure extraction")
    ap.add_argument("--verify", action="store_true", help="Check without overwriting derived tables")
    options = ap.parse_args()
    source = load()
    if options.article:
        raw_checks(source, options.article)
    for name, data in build(source).items():
        path = OUTPUT/name
        if options.verify:
            require(path.read_bytes() == data, f"Outdated table {path}")
        else:
            path.write_bytes(data)
    print("Checked 14 Miyaji sections against 96 KML records.")


if __name__ == "__main__":
    main()
