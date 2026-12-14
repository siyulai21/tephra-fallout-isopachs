"""Post-registration stress tests for station identity on St Vincent.

Read source and map records only. No numerical model products or fitted values.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from math import hypot
from statistics import median

import numpy as np
from pyproj import Transformer

from benchmarks.st_vincent_crater import XY
from benchmarks.st_vincent_evidence import audit
from benchmarks.st_vincent_panels import (
    COLE, control_fit, inverse, point, read, station_xy, survey, ties,
)
from benchmarks.st_vincent_sources import AUDIT, csv_rows, json_bytes


def east_north(r):
    return float(r["map_E_m"]), float(r["map_N_m"])


def span(values):
    return [round(float(f(values)), 1) for f in (min, median, max)]


def paired(marks, positions):
    """Separate the empirical F1 offset groups. Do not move any station."""
    groups = {"west": [], "near": []}
    aliases = audit("survey-overlap.csv")
    districts = [m for m in marks if m["mark"].startswith("C2-S")]
    # Simulate reading coordinates in the St Vincent 1945 datum as WGS84.
    old = Transformer.from_crs(32620, 4607, always_xy=True, allow_ballpark=False)
    rows = []
    for r in marks:
        if not r["mark"].startswith("F1-S"):
            continue
        i, = ties(r)
        e, n = positions[i - 1]
        f1e, f1n = east_north(r)
        de, dn = f1e - e, f1n - n
        group = "west" if de < -100 else "near"
        groups[group].append(i)
        datum_e, datum_n = XY.transform(*old.transform(e, n))
        datum_err = hypot(f1e - datum_e, f1n - datum_n)
        c2 = [m for m in districts if ties(m) == [i]]
        matches = [a for a in aliases if int(a["nearest_S1"]) == i and float(a["separation_m"]) <= 5]
        rows.append(dict(S1=i, group=group, F1_dE_m=round(float(de), 1), F1_dN_m=round(float(dn), 1),
                         Vincent45_dE_m=round(float(datum_e-e), 1), Vincent45_dN_m=round(float(datum_n-n), 1),
                         Vincent45_residual_m=round(datum_err, 1),
                         C2_S1_separation_m=c2[0]["paired_distance_m"] if c2 else "",
                         alias_within_5m=" ".join(a["sample"] for a in matches),
                         alias_separation_m=matches[0]["separation_m"] if matches else ""))
    stats = {}
    for name, ids in groups.items():
        selected = [r for r in rows if r["S1"] in ids]
        c2 = [float(r["C2_S1_separation_m"]) for r in selected if r["C2_S1_separation_m"]]
        fields = ["F1_dE_m", "F1_dN_m", "Vincent45_dE_m", "Vincent45_dN_m", "Vincent45_residual_m"]
        stats[name] = dict(n=len(ids), n_C2_paired=len(c2), C2_paired_m=span(c2),
                           aliases=[r["S1"] for r in selected if r["alias_within_5m"]],
                           **{f: span([r[f] for r in selected]) for f in fields})
    return rows, stats


def single_changes(en):
    """One changed digit or a swap anywhere within one field. Keep field width."""
    options = set()
    for axis, value in enumerate(en):
        raw = str(int(value))
        substitutions = {raw[:i] + c + raw[i+1:] for i in range(len(raw)) for c in "0123456789"}
        transposes = set()
        for i, j in combinations(range(len(raw)), 2):
            digits = list(raw)
            digits[i], digits[j] = digits[j], digits[i]
            transposes.add("".join(digits))
        for code in (substitutions | transposes) - {raw}:
            xy = [int(v) for v in en]
            xy[axis] = int(code)
            options.add(tuple(xy))
    return sorted(options)


def disputed(marks, positions):
    original = [int(v) for v in positions[72]]
    options = single_changes(original)

    def nearest(group, coords):
        def distance(a, b, p, q):
            return hypot(a-p, b-q)
        gap, key, xy = min((distance(*east_north(m), *en), m["mark"], en)
                            for m in group for en in coords)
        return dict(distance_m=round(gap, 1), mark=key, test_m=xy)

    stats = {}
    for panel in ("F1", *COLE):
        cluster = [m for m in marks if m["mark"].split("-")[0] == panel]
        free = [m for m in cluster if not ties(m) or 73 in ties(m)]
        stats[panel] = dict(printed=nearest(cluster, [original]),
                            best_change=nearest(cluster, options),
                            best_change_no_other_S1=nearest(free, options))
    comparisons = []
    subset = [m for m in marks if m["mark"] in ("F1-X73", "C2-XN", "C2-XS")]
    for a, b in combinations(subset, 2):
        delta = np.array(east_north(a)) - np.array(east_north(b))
        comparisons.append(dict(first=a["mark"], second=b["mark"], distance_m=round(hypot(*delta), 1)))
    return dict(printed_m=original, distinct_alternatives=len(options), checks=stats, separations=comparisons)


def influence(marks, positions):
    controls = read("cole-map-controls.csv")
    summary = {}
    for panel in COLE:
        patch = [c for c in controls if c["figure"] == panel and c["role"] == "anchor"]
        if any(c["s1_row"] in ("28", "73") for c in patch):
            raise ValueError("A disputed station helped constrain its own location")
        fits = [control_fit(patch, positions)] + [
            control_fit(patch[:i] + patch[i+1:], positions) for i in range(len(patch))]
        keys = [panel + "-S28"] + (["C2-XN", "C2-XS"] if panel == "C2" else [])
        for key in keys:
            r, = [m for m in marks if m["mark"] == key]
            points = np.array([inverse(matrix, point(r)) for matrix in fits])
            distance = np.linalg.norm(points[:, None, :] - positions[None, :, :], axis=2)
            nearest = np.argmin(distance, axis=1) + 1
            if key.endswith("-S28") and any(nearest != 28):
                raise ValueError("Unstable assignment of S1-28")
            summary[key] = dict(n=len(points), largest_shift_m=round(float(
                np.linalg.norm(points-points[0], axis=1).max()), 1),
                nearest_S1=sorted(set(nearest.tolist())),
                largest_nearest_m=round(float(np.min(distance, axis=1).max()), 1),
                smallest_next_m=round(float(np.sort(distance, axis=1)[:, 1].min()), 1))
    return summary


def build():
    marks = audit("panel-matches.csv")
    positions = station_xy(survey())
    rows, offsets = paired(marks, positions)
    summary = dict(range_order=["min", "median", "max"], F1=offsets,
                   S1_73_coordinates=disputed(marks, positions),
                   full_and_anchor_deletions=influence(marks, positions))
    return {"locator-comparison.csv": csv_rows(rows), "locator-tests.json": json_bytes(summary)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, payload in build().items():
        path = AUDIT / name
        if args.write:
            path.write_bytes(payload)
        if payload != path.read_bytes():
            raise ValueError(f"Review field alignment at {path}")
        print(name)


if __name__ == "__main__":
    main()
