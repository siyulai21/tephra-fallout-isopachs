"""Recompute the ash census from every 32-position retained subset.

This independent check reads the reported-only CSV in file order. Bearings
run counterclockwise from east. Directly diagonalize each retained design.
There is no call to the original exclusion, gap, support or census routines.
"""
from __future__ import annotations

from collections import Counter
import csv
from itertools import combinations, islice
from pathlib import Path

import numpy as np

from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain

DATA = Path(__file__).resolve().parents[1] / "data"
REPORT = DATA / "inputs/aniakchak-1931-t1-nicholson-2003-reported.csv"
RESULTS = DATA / "audits/aniakchak-1931/ash"
ASH = {"66", "AC-02", "AC-03", "AC-04", "AC-05"}


def rows(p):
    with p.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def calc(indices, angles, z, w):
    a = np.sort(angles[indices], axis=1)
    g = np.degrees(np.diff(a, axis=1, append=a[:, :1]+2*np.pi).max(axis=1))
    u, weight = z[indices], w[indices]
    u -= np.sum(u*weight[:, :, None], axis=1)[:, None, :]/np.sum(weight, axis=1)[:, None, None]
    b = u*np.sqrt(weight[:, :, None])
    eigen = np.linalg.eigvalsh(np.swapaxes(b, -2, -1)@b)
    return g, np.maximum(np.sum(eigen/(eigen+2), axis=1)-1, 0)


def verify():
    table = rows(REPORT)
    ids = [r["EvidenceID"][4:] for r in table]
    lon, lat = (float(table[0][k]) for k in ("Vent Lon", "Vent Lat"))
    scale = EarthDomain.wgs84(lat).axis_scale
    to = make_laea_transform(lon, lat)[0].transform
    coords = np.array([to(float(r["Lon"]), float(r["Lat"])) for r in table])*[1/scale, scale]
    d = np.linalg.norm(coords, axis=1)
    z = coords/np.sqrt(d**2+9)[:, None]
    w = np.maximum(0, 1-d*d/144)**2
    angles = np.arctan2(coords[:, 1], coords[:, 0])
    ash = np.array([k in ASH for k in ids])
    ac = np.array([k.startswith("AC") for k in ids])
    fix = np.array([k in {"66", "47", "52"} for k in ids])
    intervals = np.array([r["Kind"] == "interval" for r in table])
    minima = np.array([r["Kind"] == "lower_limit" for r in table])
    g0, w0 = calc(np.flatnonzero(~ash)[None, :], angles, z, w)
    it = combinations(range(len(table)), 32)
    counts = Counter()
    matched = set()
    while block := list(islice(it, 2048)):
        kept = np.array(block)
        gap, support = calc(kept, angles, z, w)
        ge = gap >= g0-1e-8
        sw = support <= w0+1e-10
        disjoint = ash[kept].sum(1) == 5
        same = (intervals[kept].sum(1) == 6) & (minima[kept].sum(1) == 5)
        b = ac[kept].sum(1) == 1
        r = fix[kept].sum(1) == 2
        for tag, f in enumerate((np.ones(len(gap), bool), same, same & b, same & b & r)):
            for overlap, mask in enumerate((f, f & disjoint)):
                for k, j in enumerate((mask, mask & ge, mask & sw, mask & ge & sw)):
                    counts[tag, overlap, k] += int(j.sum())
        for i in np.flatnonzero(same & b):
            omitted = frozenset(ids[j] for j in set(range(len(ids)))-set(kept[i]))
            matched.add((omitted, int(ge[i]), int(sw[i]), int(r[i])))
    recorded = rows(RESULTS/"deletions.csv")
    groups = ("all", "classes", "classes+recorder", "classes+recorder+repair")
    for row in recorded:
        a = groups.index(row["group"])
        b = int(row["membership"] == "disjoint")
        keys = ("deletions", "gap_at_least", "support_at_most", "both")
        if any(counts[a, b, i] != int(row[k]) for i, k in enumerate(keys)):
            raise ValueError(f"Retained-set counts differ in {row}")
    expected = {(frozenset(r["omitted"].split()), int(r["gap_at_least"]),
                 int(r["support_at_most"]), int(r["repaired"])) for r in rows(RESULTS/"matched.csv")}
    if len(recorded) != 8 or len(matched) != 24 or expected != matched:
        raise ValueError("Review matched groups")


if __name__ == "__main__":
    verify()
