"""Count extreme angular gaps from retained endpoints, without enumerating the subsets.

Use ordinary spherical bearings from the reported coordinates and separately
the saved physical bearings from the frozen fit geometry. The optional third
check uses WGS84 forward azimuths. No forecast or input thickness enters.
"""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
from math import atan2, comb, cos, degrees, prod, radians, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = "data/inputs/aniakchak-1931-t1-nicholson-2003-reported.csv"
STUDY = "data/audits/aniakchak-1931/ash/"
HASHES = {
    REPORTS: "782780f98ecfab66a33efd7dd0309d2a711219622252a3ad1310837832ce1444",
    STUDY + "sites.csv": "41df3228cdd963a705fdc3afee580f3391b8a8063aba3e10245e2e24adb5243f",
    STUDY + "deletions.csv": "5d88b730f7a67d8ee8e982c93a454eab79ad3c8c7b14e8939539215200655fdb",
}
ASH = frozenset(["66", "AC-02", "AC-03", "AC-04", "AC-05"])


def require(passed, message):
    if not passed:
        raise ValueError(message)


def read(name, root):
    b = (root / name).read_bytes()
    require(hashlib.sha256(b).hexdigest() == HASHES[name], "Different edition of " + name)
    return list(csv.DictReader(b.decode("utf-8-sig").splitlines()))


def spherical(lon0, lat0, lon, lat):
    a, b, x, y = map(radians, (lon0, lat0, lon, lat))
    east = cos(y) * sin(x - a)
    north = cos(b) * sin(y) - sin(b) * cos(y) * cos(x - a)
    return degrees(atan2(east, north)) % 360


def gap(angle, omitted):
    values = sorted(a for key, a in angle.items() if key not in omitted)
    require(len(values) >= 2, "Need two surviving bearings")
    return max(y - x for x, y in zip(values, values[1:] + [values[0] + 360]))


@dataclass(frozen=True)
class Arc:
    start: str
    end: str
    width: float
    interior: frozenset
    completions: int
    matched: int


def arcs(angle, kind, removed):
    """All oriented gaps at least as wide as the reference deletion.

    Do not sum multiplicities until the disjointness check passes. With a
    different survey, multiple gaps might pass in one deletion.
    """
    n = len(angle)
    k = len(removed)
    require(removed <= angle.keys() and n >= k + 2 and angle.keys() == kind.keys(), "Invalid roster")
    require(
        len(set(angle.values())) == n and all(0 <= a < 360 for a in angle.values()),
        "Require distinct bearings on [0,360)",
    )
    order = sorted(angle, key=angle.get)
    target = gap(angle, removed)
    wanted = Counter(kind[key] for key in removed)
    result = []
    for i, start in enumerate(order):
        for m in range(k + 1):
            end = order[(i + m + 1) % n]
            width = (angle[end] - angle[start]) % 360
            if width < target - 1e-9:
                continue
            interior = frozenset((order * 2)[i + 1 : i + 1 + m])
            ways = comb(n - m - 2, k - m)
            free = angle.keys() - interior - {start, end}
            need = wanted.copy()
            need.subtract(kind[key] for key in interior)
            options = Counter(kind[key] for key in free)
            matches = prod(comb(options[c], count) if count >= 0 else 0 for c, count in need.items())
            result.append(Arc(start, end, width, interior, ways, matches))
    return result


def keep_station(angle, retained, k):
    """Any open gap omits a contiguous run of at most k sites.

    Break the circle at the retained bearing. Extend the interior of
    that gap to k consecutive omissions along the remaining sequence.
    This cannot shrink the gap. Enumerating these windows thus suffices.
    """
    require(retained in angle and 0 < k <= len(angle) - 2, "Invalid deletion budget")
    order = sorted(angle, key=angle.get)
    start = order.index(retained)
    free = order[start + 1 :] + order[:start]
    windows = [frozenset(free[i : i + k]) for i in range(len(free) - k + 1)]
    return max(((gap(angle, window), window) for window in windows), key=lambda pair: pair[0])


def counts(found):
    # A deleted bearing cannot be strictly inside two different consecutive gaps.
    require(
        bool(found) and all(a.interior & b.interior for a, b in combinations(found, 2)),
        "Distinct gap events could overlap",
    )
    return sum(r.completions for r in found), sum(r.matched for r in found)


def recover(root=ROOT, geodesic=False):
    rows = read(REPORTS, root)
    fitted = read(STUDY + "sites.csv", root)
    source = {r["EvidenceID"].removeprefix("N03-"): r for r in rows}
    modeled = {r["site"]: r for r in fitted}
    require(
        len(source) == len(rows) == len(fitted) == len(modeled) == 37 and source.keys() == modeled.keys(),
        "Station IDs differ",
    )
    require({k for k, row in modeled.items() if int(row["ash"])} == ASH, "Omission differs")
    kind = {k: r["Kind"] for k, r in source.items()}
    require(
        Counter(kind[k] for k in ASH) == Counter(measurement=3, lower_limit=1, interval=1), "Unexpected kinds"
    )
    places = {
        k: tuple(float(r[v]) for v in ("Vent Lon", "Vent Lat", "Lon", "Lat")) for k, r in source.items()
    }
    methods = {
        "fitted": {k: float(r["bearing_deg"]) for k, r in modeled.items()},
        "sphere": {k: spherical(*p) for k, p in places.items()},
    }
    if geodesic:
        from pyproj import Geod

        ellipsoid = Geod(ellps="WGS84")
        methods["WGS84"] = {k: ellipsoid.inv(*p)[0] % 360 for k, p in places.items()}
    original = {
        r["group"]: int(r["gap_at_least"])
        for r in read(STUDY + "deletions.csv", root)
        if r["membership"] == "all"
    }
    check = None
    for name, bearings in methods.items():
        found = arcs(bearings, kind, ASH)
        count, same = counts(found)
        limit, drop = keep_station(bearings, "AC-05", len(ASH))
        require(
            drop == {"51", "31", "52", "53", "30"} and limit < gap(bearings, ASH),
            "Unexpected maximum while retaining AC-05",
        )
        require((count, same) == (original["all"], original["classes"]), "Different gap counts")
        common = frozenset.intersection(*(r.interior for r in found))
        require(common == {"AC-05"}, "Different common omissions")
        keys = {(r.start, r.end, r.interior, r.completions, r.matched) for r in found}
        if check is not None:
            require(check == keys, "Changed endpoints or interior")
        else:
            for r in found:
                print(f"{r.start} to {r.end}  {r.width:.4f}°  {r.completions} total, {r.matched} matched")
            check = keys
        print(
            f"{name}  {gap(bearings, set()):.4f}° to {gap(bearings, ASH):.4f}°  retaining AC-05 at most {limit:.4f}°"
        )
    print(f"{len(check)} arcs, {count} omissions, {same} matched. All require AC-05.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wgs84", action="store_true", help="Also compute geodesic bearings with pyproj")
    recover(geodesic=parser.parse_args().wgs84)
