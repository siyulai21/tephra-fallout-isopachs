"""Test the grouped KML measurements under the frozen Hōei protocol.

No continuous value enters the mapping scores. J has a plotted layer but no
KML point file. Its disappearance from a printed interval may occur at either
end or in its interior.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import comb
import re

import numpy as np

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.pacific_hoei_magill import FOLDER, KMZ, PHASES, UNITS, literal, numeric, records
from benchmarks.pacific_hoei_miyaji import REVIEW, as_csv, require

OUTPUT = REVIEW/"grouped-labels"
MATRIX = REVIEW.parent/"fuji-1707/layer-table.csv"
PHASE_PLOT = REVIEW/"magill-review/phase-marks.csv"
HS_PLOT = REVIEW/"magill-review/whole-sequence.csv"
FIXED = {
    OUTPUT/"PROTOCOL.md": "10fdec7b0a72ca6f7dd844165115d9b7031916897c201972949fcddca6253f15",
    FOLDER/KMZ: "a293883b7026bd874ced3d3aaa08032cd9767ab3ad4ab655513ac6db76b310b2",
    MATRIX: "ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c",
    PHASE_PLOT: "9955f40fe823ba4b82bf06c5b2ffb5297d113a83b5a5792b6f718baa15611d73",
    HS_PLOT: "31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14",
}
REGISTRATION = "f706d56a71929187d39193121a1591d05658a0a3"
LEVELS = "abcdefghijklmnopqrstuvw"
ROMAN = {"III": "GHIJKLM", "IV": "NOPQ"}
EXPLORATION = ("right_only_complete", "right_only_partial", "impossible_K")


@dataclass(frozen=True)
class Group:
    number: int
    loc: int
    raw: str
    occupied: str
    code: str
    amount: int

    @property
    def lower(self):
        return self.code not in ROMAN

    @property
    def endpoints(self):
        letters = self.code.replace("-", "")
        return tuple(LEVELS.index(c) for c in letters)

    @property
    def pattern(self):
        return *sorted(self.endpoints), self.occupied

    @property
    def spelled(self):
        if not self.lower:
            return ROMAN[self.code]
        lo, hi = sorted(self.endpoints)
        return LEVELS[lo:hi+1].upper()


def sources():
    for path, expected in FIXED.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Changed input {path}")
    kmz = records()
    listed = [{k: str(v) for k, v in row.items()} for row in kmz.values()]
    require(len(listed) == 96 and listed == read_csv(MATRIX), "Printed matrix no longer matches point files")
    return kmz


def groups(kmz):
    result = []
    for loc, row in kmz.items():
        marks = defaultdict(str)
        for unit in UNITS:
            value = literal(row, unit)
            if not value:
                continue
            if value.startswith("("):
                marks[value] += unit
            else:
                require(value in ("0", "+") or numeric(value), f"Check code at {loc}, phase {unit}")
        for raw, occupied in marks.items():
            match = re.fullmatch(r"\(([a-w]-?[a-w]|III|IV)[:;](\d+)\)", raw)
            require(match and occupied in UNITS, f"Check group syntax or continuity at {loc}, {raw}")
            code, number = match.groups()
            result.append(Group(len(result)+1, loc, raw, occupied, code, int(number)))
    counts = len(result), len({g.loc for g in result}), sum(len(g.occupied) for g in result), sum(g.lower for g in result)
    require(counts == (45, 27, 139, 38), "Grouped-label inventory changed")
    return result


def phase_matches(kmz):
    by_key = {}
    for row in read_csv(PHASE_PLOT):
        if not row["loc_id"]:
            continue
        key = int(row["loc_id"])
        title = kmz[key]
        require((key, row["phase"]) not in by_key, f"Duplicate plot point {key} {row['phase']}")
        require((row["locality"], row["longitude"], row["latitude"]) ==
                (title["site"], title["longitude"], title["latitude"]), "Check plot identity")
        by_key[key, row["phase"]] = row
    return by_key


def inventory(kmz, items, points):
    for g in items:
        row = kmz[g.loc]
        spelled = g.spelled
        positive = {k: literal(row, k) for k in spelled if k in UNITS and numeric(literal(row, k))}
        direct = sorted(k for k, v in positive.items() if float(v) > g.amount)
        visible = spelled.replace("J", "")
        plot = {k: points[g.loc, k] for k in spelled if (g.loc, k) in points}
        exact = {k: r for k, r in plot.items() if r["grid_candidates"] == str(g.loc) and r["cm_from_axis"]}
        excess = sorted(k for k, r in exact.items() if float(r["cm_from_axis"])-float(r["half_tick_cm"]) > g.amount)
        conflicts = {k: literal(row, k) for k in visible if k in UNITS
                     and literal(row, k).startswith("(") and literal(row, k) != g.raw}
        yield dict(group=g.number, loc_id=g.loc, site=row["site"], spelling=g.raw, files=g.occupied,
                   copies=len(g.occupied), kind="alphabet" if g.lower else "Roman",
                   reversed=g.endpoints[0] > g.endpoints[1] if g.lower else "", amount=g.amount,
                   literal_full=spelled, literal_valid=set(spelled) <= set(PHASES),
                   literal_panels=visible, literal_matches=visible == g.occupied,
                   other_groups=" ".join(f"{k}{s}" for k, s in conflicts.items()),
                   kml_singles=" ".join(f"{k}={v}" for k, v in positive.items()),
                   kml_exceeds="".join(direct),
                   plot_singles=" ".join(f"{k}={r['cm_from_axis']}" for k, r in exact.items()),
                   plot_unresolved="".join(sorted(set(plot)-set(exact))), plot_exceeds="".join(excess))


def station_checks(kmz, items, points):
    """Arithmetic diagnostics alone. Grouped sums are deliberately conditional."""
    later = read_csv(HS_PLOT)
    for loc in dict.fromkeys(g.loc for g in items):
        row = kmz[loc]
        here = [g for g in items if g.loc == loc]
        amount = sum(g.amount for g in here)
        direct = {u: float(literal(row, u)) for u in UNITS if numeric(literal(row, u))}
        all_plots = [r for (key, unit), r in points.items() if key == loc]
        use = [r for r in all_plots if r["grid_candidates"] == str(loc) and r["cm_from_axis"]]
        partial = round(sum(float(r["cm_from_axis"]) for r in use), 6)
        j = next((r for r in use if r["phase"] == "J"), None)
        combined = partial+amount
        hits = [r for r in later if r["loc_id"] == str(loc)]
        single = hits[0] if len(hits) == 1 else {}
        hs_value = single.get("measured_axis_cm", "")
        yield dict(loc_id=loc, site=row["site"], group_ids=" ".join(str(g.number) for g in here),
                   distinct_sum=amount, cell_sum=sum(g.amount*len(g.occupied) for g in here),
                   individual_letters="".join(direct), individual_sum=round(sum(direct.values()), 6),
                   hypothetical_individual_plus_groups=round(sum(direct.values())+amount, 6),
                   plot_letters="".join(r["phase"] for r in use),
                   plot_excluded="".join(r["phase"] for r in all_plots if r not in use),
                   plot_sum_cm=partial if use else "", plot_J_cm=j["cm_from_axis"] if j else "",
                   plot_overlap_files="".join(r["phase"] for r in use if any(r["phase"] in g.occupied for g in here)),
                   hypothetical_plot_plus_groups=round(combined, 6) if use else "",
                   HS_candidates=len(hits), HS_id=single.get("id", ""), HS_cm=hs_value,
                   HS_later_block=(int(single["ordinal"]) > 52) if single else "")


def plot_intersections(items, points, supports):
    """Where a proposed increment would reuse later plotted observations."""
    files = {r["group"]: r["agreeing_blocks"] for r in supports
             if r["names"] == PHASES and r["method"] == "complete"}
    for g in items:
        blocks = files[g.number] if g.lower else g.spelled
        possible = set(g.occupied+blocks)
        for unit in PHASES:
            r = points.get((g.loc, unit))
            if unit not in possible or r is None:
                continue
            valid = bool(r["cm_from_axis"] and r["grid_candidates"] == str(g.loc))
            exceeds = float(r["cm_from_axis"])-float(r["half_tick_cm"]) > g.amount if valid else ""
            yield dict(group=g.number, loc_id=g.loc, spelling=g.raw, files=g.occupied, agreed_upper=blocks,
                       phase=unit, observed_panel=unit in g.occupied, phase_ordinal=r["ordinal"],
                       unique_cell=r["grid_candidates"] == str(g.loc), x_tick=r["measured_x"],
                       figure5_x=r["fig5_x"], cm=r["cm_from_axis"] if valid else "",
                       half_tick_cm=r["half_tick_cm"] if valid else "", exceeds_group=exceeds)


def partitions(names):
    """Return inclusive lower and upper level indices for each capital phase."""
    n = len(names)
    count = comb(len(LEVELS)-1, n-1)
    cuts = np.fromiter(combinations(range(1, len(LEVELS)), n-1), dtype=(np.int8, n-1), count=count)
    lower = np.zeros((count, n), np.int8)
    upper = np.full((count, n), len(LEVELS)-1, np.int8)
    lower[:, 1:] = cuts
    upper[:, :-1] = cuts-1
    require(np.all(upper >= lower), "Non-positive bin")
    return lower, upper


def agreements(items, names, bins, method):
    """File support via interval endpoints. Both edges can absorb a hidden J."""
    lower, upper = bins
    whole = method in ("complete", "right_only_complete")
    require(method in ("complete", "partial", *EXPLORATION), "Unknown grouping test")
    require(names == PHASES or method not in EXPLORATION, "Wrong diagnostic configuration")
    hits = []
    for g in items:
        a, b, display = g.pattern
        i, j = names.index(display[0]), names.index(display[-1])
        require(names[i:j+1].replace("J", "") == display, "Check contiguous displayed labels")
        left_j = "J" in names and display.startswith("K") and method not in EXPLORATION
        right_j = "J" in names and display.endswith("I")
        if whole:
            left = (lower[:, i] == a) | (left_j & (lower[:, i-int(left_j)] == a))
            right = (upper[:, j] == b) | (right_j & (upper[:, j+int(right_j)] == b))
        else:
            # Deliberate inconsistent K bound in the third exploratory replay.
            end_i = i-1 if method == "impossible_K" and display.startswith("K") else i
            left = (lower[:, i-int(left_j)] <= a) & (a <= upper[:, end_i])
            right = (lower[:, j] <= b) & (b <= upper[:, j+int(right_j)])
        hits.append(left & right)
    return np.stack(hits)


def assignment(names, starts, stops):
    return " ".join(f"{u}={LEVELS[l:h+1]}" for u, l, h in zip(names, starts, stops, strict=True))


def compact_group(g, names, starts, stops):
    lo, hi = sorted(g.endpoints)
    return "".join(u for u, a, b in zip(names, starts, stops, strict=True) if a <= hi and lo <= b)


def evaluate(items, names, bins, method):
    hits = agreements(items, names, bins, method)
    locs = {k: [i for i, g in enumerate(items) if g.loc == k] for k in dict.fromkeys(g.loc for g in items)}
    patterns = list({g.pattern: i for i, g in enumerate(items)}.values())
    points = hits.sum(axis=0, dtype=np.int16)
    scores = dict(group=points, pattern=hits[patterns].sum(axis=0, dtype=np.int16),
                  station=sum(hits[idx].all(axis=0).astype(np.int16) for idx in locs.values()))
    design = dict(names=names, method=method)
    summary, winners, groups_report, omitted = [], [], [], []
    for scale, total in zip(("group", "pattern", "station"), (len(items), len(patterns), len(locs)), strict=True):
        score = scores[scale]
        summary.append(dict(**design, objective=scale, observations=total, tried=len(points), maximum=int(score.max()),
                            ties=int((score == score.max()).sum())))
    selected = np.flatnonzero(points == points.max())
    for rank, index in enumerate(selected, 1):
        lo, hi = (m[index] for m in bins)
        winners.append(dict(**design, rank=rank, assignment=assignment(names, lo, hi),
                            matched=int(points[index]), patterns=int(scores["pattern"][index]),
                            stations=int(scores["station"][index]),
                            conflicts=" ".join(str(g.number) for i, g in enumerate(items) if not hits[i, index])))
    for i, g in enumerate(items):
        use = selected[hits[i, selected]]
        spellings = sorted({compact_group(g, names, bins[0][k], bins[1][k]) for k in use})
        groups_report.append(dict(**design, group=g.number, loc_id=g.loc, spelling=g.raw, files=g.occupied,
                                  winners=len(selected), supports=len(use), fraction=round(len(use)/len(selected), 7),
                                  agreeing_blocks=" ".join(spellings)))
    for loc, ix in locs.items():
        held = hits[ix].sum(axis=0, dtype=np.int16)
        fit = points-held
        keep = fit == fit.max()
        omitted.append(dict(**design, loc_id=loc, groups=len(ix), training_matched=int(fit.max()),
                            training_ties=int(keep.sum()), held_min=int(held[keep].min()), held_max=int(held[keep].max())))
    return summary, winners, groups_report, omitted


def build():
    kmz = sources()
    items = groups(kmz)
    points = phase_matches(kmz)
    groups_file = list(inventory(kmz, items, points))
    require(all(r["literal_matches"] for r in groups_file if r["kind"] == "Roman"), "Roman group discrepancy")
    data = [g for g in items if g.lower]
    files = {
        "groups.csv": groups_file,
        "stations.csv": list(station_checks(kmz, items, points)),
        "preliminary.csv": [],
        "scores.csv": [], "winners.csv": [], "support.csv": [], "held-out.csv": [],
    }
    for names in (PHASES, UNITS):
        bins = partitions(names)
        if names == PHASES:
            for key in EXPLORATION:
                points_raw = agreements(data, names, bins, key).sum(axis=0, dtype=np.int16)
                files["preliminary.csv"].append(dict(method=key, maximum=int(points_raw.max()),
                                                     ties=int((points_raw == points_raw.max()).sum())))
        for method in ("complete", "partial"):
            result = evaluate(data, names, bins, method)
            for path, values in zip(("scores.csv", "winners.csv", "support.csv", "held-out.csv"), result, strict=True):
                files[path].extend(values)
    files["plot-intersections.csv"] = list(plot_intersections(items, points, files["support.csv"]))
    outputs = {OUTPUT/name: as_csv(rows) for name, rows in files.items()}
    meta = dict(registration=REGISTRATION, sources_sha256={p.name: s for p, s in FIXED.items()},
                outputs_sha256={p.name: sha256(b).hexdigest() for p, b in outputs.items()})
    outputs[OUTPUT/"provenance.json"] = json_bytes(meta)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            require(path.read_bytes() == data, f"Check {path.name}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
