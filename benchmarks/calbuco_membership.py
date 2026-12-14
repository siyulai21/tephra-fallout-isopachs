"""Independent scalar check of the 50% Calbuco split with only standard Python.

Uses the two public feeds by Mingari et al. (CC BY 4.0) already in the archive.
See comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler.
"""

import csv
from decimal import Decimal
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
from math import atan2, cos, dist, exp, hypot, log, radians, sin
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler"
ZIP = ROOT / "data/sources/calbuco-2015/calbuco2015.zip"
SOURCE_SHA256 = "9b271e1a114167fca6e41bac14cc088b1783913b7a22f13e092041399bc619ac"
OMIT = {"V-Cz.18", "V-CAL002", "V-Cz.n.a.2", "R-C22"}
EPS = 1e-9


def require(test, reason):
    if not test:
        raise ValueError(reason)


def inputs():
    body = ZIP.read_bytes()
    require(sha256(body).hexdigest() == SOURCE_SHA256, "Wrong feed archive")
    keys, locations, depths = [], [], []
    with zipfile.ZipFile(BytesIO(body)) as z:
        for prefix, name in (("V-", "grl54177"), ("R-", "reckziegel")):
            data = z.read("calbuco2015-master/POST_DATA/" + name + ".csv")
            for r in csv.DictReader(StringIO(data.decode())):
                key = prefix + r["label"]
                if key in OMIT:
                    continue
                lat, lon = map(radians, map(float, [r["latitude"], r["longitude"]]))
                locations.append((cos(lon) * cos(lat), sin(lon) * cos(lat), sin(lat)))
                depths.append(float((Decimal(r["thickness_min"]) + Decimal(r["thickness_max"])) / 2))
                keys.append(key)
    require(len(keys) == len(set(keys)) == len(set(locations)) == 204, "Invalid stations")
    return keys, locations, depths


def spatial(v, w):
    # Angle between unit vectors from their half-angle tangent.
    return (2 * 6371 / 75 * atan2(dist(v, w), hypot(*(x + y for x, y in zip(v, w, strict=True))))) ** 2


def affinity(s, t, d):
    q = log(max(s, 0.1) / max(t, 0.1)) / log(10.0)
    return exp(-0.5 * (d + q * q))


def fixed(scores, k):
    # Boundaries of the two groups directly, without individual rank intervals.
    ordered = sorted(scores)
    require(ordered[-1] < 1 - EPS, "Unit sentinel can tie")
    train = {i for i, x in enumerate(scores) if x < ordered[k] - 2 * EPS}
    test = {i for i, x in enumerate(scores) if x > ordered[k - 1] + 2 * EPS}
    return train, test


def validate(keys, locations, depths):
    n = len(keys)
    indices = range(n)
    d = [[spatial(v, w) for w in locations] for v in locations]
    original = [
        [affinity(s, t, d[i][j]) if i != j else -1 for j, t in enumerate(depths)]
        for i, s in enumerate(depths)
    ]
    maximum = [max(row) for row in original]
    a, b = fixed(maximum, 102)
    require(len(a) == len(b) == 102, "Half split undetermined")
    spatial_only = [max(exp(-0.5 * x) for j, x in enumerate(row) if j != i) for i, row in enumerate(d)]
    aa, bb = fixed(spatial_only, 102)
    require(len(aa) == len(bb) == 102 and len(a ^ aa) == 52, "Location-only check")
    checks, examples = {}, {}
    for i, s in enumerate(depths):
        for name, factor in (("double", 2.0), ("half", 0.5)):
            row = [affinity(s * factor, t, d[i][j]) if i != j else -1 for j, t in enumerate(depths)]
            scores = maximum.copy()
            scores[i] = max(row)
            # Every edge that can change touches i. Keep the best alternative
            # partner of j when i shared the previous maximum.
            for j in indices:
                if j == i:
                    continue
                best = maximum[j]
                if original[j][i] == best:
                    best = max(original[j][:i] + original[j][i + 1 :])
                scores[j] = max(row[j], best)
            c, h = fixed(scores, 102)
            lost, gained = a & h, b & c
            lower = 2 * max(len(lost), len(gained))
            upper = 2 * min(102 - len(c & a), 102 - len(b & h))
            witness = i in b & h and lower > 0
            pair = (keys[i], name)
            checks[pair] = dict(
                k=102,
                train=len(c),
                test=len(h),
                open=n - len(c) - len(h),
                changes_lower=lower,
                changes_upper=upper,
                witness=int(witness),
                forced_out=len(lost),
                forced_in=len(gained),
                before=int(i in a) - int(i in b),
                after=int(i in c) - int(i in h),
            )
            if witness:
                examples[pair] = ({keys[j] for j in lost}, {keys[j] for j in gained})
    return checks, examples


def verify(folder=STUDY):
    checks, examples = validate(*inputs())
    with gzip.open(folder / "masks.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["percent"] == "50" and float(r["epsilon"]) == EPS and r["method"] in ("double", "half"):
                pair = (r["focal"], r["method"])
                require(pair in checks, "Unexpected comparison")
                for label, value in checks.pop(pair).items():
                    require(int(r[label]) == value, f"Mask disagreement {pair} {label}")
    require(not checks, "Missing comparisons")
    with (folder / "primary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = {
        (r["focal"], r["method"]): (
            set(filter(None, r["lose"].split("|"))),
            set(filter(None, r["gain"].split("|"))),
        )
        for r in rows
    }
    require(len(rows) == len(expected) and expected == examples, "Changes in the example stations")
    return examples


if __name__ == "__main__":
    matches = verify()
    print("Checked 408 paired comparisons and the location-only split")
    print(len(matches), "examples at", len({i for i, _ in matches}), "validation stations")
