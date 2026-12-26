"""Independent geometry and width checks on the three frozen Crater Peak campaigns.

This test reads no forecasts. It uses the signed CSVs directly, no production
partition, eligibility or likelihood implementation. Only distinct sites are
handled here. Repeated or linked records require a separate grouping protocol.
"""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import io
import itertools
import json
import math
from pathlib import Path
import statistics

from pyproj import Geod, Proj

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "data/audits/spurr-1992/design"
PLACES = ("CP92-J-FL", "CP92-J-MHS")
FRACTIONS = (1., .5, .25, 0.)
SCENARIOS = {"all": (), "no_finger": PLACES[:1], "no_manley": PLACES[1:], "no_communities": PLACES}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def encode(rows):
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return target.getvalue().encode()


def interval(r):
    if r["Kind"] != "interval":
        return None
    a, b = Decimal(r["Lower_cm"]), Decimal(r["Upper_cm"])
    if not (a.is_finite() and b.is_finite() and 0 < a < b):
        raise ValueError("Expected two finite ordered positive endpoints")
    return b/a


def measured(r):
    return r["Kind"] == "measurement" and not r.get("Reported_lower_limit_cm")


def curvature(width, scale):
    """Point-normalized negative log curvature of a centered Gaussian interval."""
    if width <= 0 or scale <= 0:
        raise ValueError("Width and scale must both be positive")
    h = width/(2*scale)
    return math.sqrt(2/math.pi)*h*math.exp(-h*h/2)/math.erf(h/math.sqrt(2))


def two_dimensional(points):
    """At least one triangle has nonzero area, allowing for roundoff on a line."""
    for (x, y), (u, v), (a, b) in itertools.combinations(points, 3):
        d = abs((u-x)*(b-y) - (a-x)*(v-y))
        if d > 1e-12 * math.dist((x, y), (u, v)) * math.dist((x, y), (a, b)):
            return True
    return False


def support(data, xy, ids):
    direct = {xy[k] for k in ids if measured(data[k])}
    if len({xy[k] for k in ids}) != len(ids):
        raise ValueError("Group colocated rows before testing support")
    bracket = {k: interval(data[k]) for k in ids if data[k]["Kind"] == "interval"}
    widths = list(bracket.values())
    n = len(direct)
    enough = n >= 4 and two_dimensional(direct)
    record = dict(measured=n, measured_spread=int(enough), intervals=len(widths), finite=n+len(widths),
                  maximum_ratio=format(max(widths), ".6f") if widths else "",
                  strict=int(enough and n >= 6), mixed=int(enough and n+len(widths) >= 6))
    for name, threshold in (("1p5", "1.5"), ("2", "2"), ("3", "3")):
        count = sum(w <= Decimal(threshold) for w in widths)
        record["intervals_le_"+name] = count
        record["mixed_le_"+name] = int(enough and n+count >= 6)
    return record


def recursive_split(ids, xy):
    def halves(group):
        x, y = zip(*(xy[k] for k in group))
        use_x = max(x)-min(x) >= max(y)-min(y)
        ordered = sorted(group, key=lambda k: xy[k] if use_x else xy[k][::-1])
        return ordered[:len(ordered)//2], ordered[len(ordered)//2:]
    return [set(side) for branch in halves(ids) for side in halves(branch)]


def masks(month, data):
    vent, = {(float(r["Vent Lon"]), float(r["Vent Lat"])) for r in data.values()}
    projection = Proj(proj="laea", lon_0=vent[0], lat_0=vent[1], datum="WGS84", units="km")
    geod = Geod(ellps="WGS84")
    coords = {k: (float(r["Lon"]), float(r["Lat"])) for k, r in data.items()}
    xy = {k: projection(*p) for k, p in coords.items()}
    radius = {k: geod.inv(*vent, *p)[2] for k, p in coords.items()}
    ids = set(data)
    if len(set(xy.values())) != len(ids):
        raise ValueError("Expected unique Crater Peak sites")
    spacing = statistics.median(min(math.dist(xy[k], xy[j]) for j in ids - {k}) for k in ids)
    # Positive axis rescaling cannot change the quadrant. The Crater Peak
    # tracks contain no sites on an axis.
    if any(x == 0 or y == 0 for x, y in xy.values()):
        raise ValueError("Review quadrant boundary")
    quadrant = {k: {(True, True): 0, (True, False): 1, (False, False): 2,
                    (False, True): 3}[x > 0, y > 0] for k, (x, y) in xy.items()}
    # All three sample sizes are multiples of four, all distances distinct.
    if len(ids) % 4 or len(set(radius.values())) != len(ids):
        raise ValueError("Check upper-quartile threshold for tied or uneven data")
    groups = {
        "geographic": recursive_split(ids, xy),
        "quadrants": [{k for k in ids if quadrant[k] == q} for q in range(4)],
        "distal": [set(sorted(ids, key=radius.get)[-len(ids)//4:])],
    }
    if month == "june":
        groups["location"] = [{k} for k in sorted(ids, key=xy.get)]
    for fraction in FRACTIONS:
        gap = spacing * fraction
        for name, cells in groups.items():
            for i, test in enumerate(cells):
                train = {k for k in ids-test if test and all(math.dist(xy[k], xy[j]) > gap for j in test)}
                yield (name, f"{fraction:g}", str(i)), gap, xy, train, test


def build():
    receipt = json.loads((DESIGN / "receipt.json").read_bytes())
    masks_path = DESIGN / "masks.csv"
    if sha256(masks_path.read_bytes()).hexdigest() != receipt["output_sha256"]["masks.csv"]:
        raise ValueError("Recheck frozen preflight")
    earlier = {(r["month"], r["design"], r["fraction"], r["fold"]): r
               for r in read(masks_path) if r["design"] != "inner"}
    rows, widths = [], []
    for month, digest in receipt["inputs"].items():
        path = ROOT / f"data/replay/spurr-1992-{month}-mcgimsey-2001-fitting.csv"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected {month} input")
        lines = read(path)
        data = {r["EvidenceID"]: r for r in lines}
        if len(data) != len(lines):
            raise ValueError("Repeated evidence ID")
        for k, r in data.items():
            ratio = interval(r)
            if ratio is not None:
                width = math.log(float(ratio))
                result = dict(month=month, id=k, ratio=f"{ratio:.6f}", log_width=f"{width:.6f}")
                for s in (.1, .25, .5, 1.):
                    result[f"curvature_s{s:.2f}"] = f"{curvature(width, s):.8g}"
                widths.append(result)
        for key, gap, xy, train, test in masks(month, data):
            prior = earlier.pop((month, *key))
            if (f"{gap:.6f}" != prior["buffer_km"] or set(prior["train"].split()) != train or
                    set(prior["test"].split()) != test):
                raise ValueError(f"Disagreement on {month}, {key}")
            for label, omit in SCENARIOS.items():
                if omit and month != "june":
                    continue
                checks = support(data, xy, train-set(omit))
                if not omit and (checks["strict"] != int(prior["measured_eligible"])
                                 or checks["finite"] != int(prior["finite_n"])):
                    raise ValueError(f"Support mismatch for {month}, {key}")
                rows.append(dict(month=month, design=key[0], fraction=key[1], fold=key[2],
                                 buffer_km=prior["buffer_km"], counting=label, status=prior["status"],
                                 **checks))
    if earlier:
        raise ValueError("Some partitions were never re-examined")
    return {DESIGN / "support.csv": encode(rows), DESIGN / "widths.csv": encode(widths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise SystemExit(f"Recheck {path}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
