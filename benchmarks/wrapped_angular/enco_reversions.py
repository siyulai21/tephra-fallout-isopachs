"""Independent summation and a loss-of-improvements check for Enco.

Only the three fixed public result files are needed. Numerical sensitivity
is conditional on the same historical model and earlier spatial bounds.
"""

from array import array
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from math import erfc, exp, fsum, isfinite, sqrt
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/enco-projection"
HASH = {
    "population.npz": "e3464a1d262a1b57316883fa173e51dfb35a4cb5a18342b634c6d1aaba34b908",
    "labels.csv.gz": "2b498eb58f854098b2c10a2bfff9e952da2e2fa2af654c03c53a1e4d42e2510a",
    "decisions.csv": "6c99b3bd8e7a33c248f2d132bdba1479f5ab42c09d2428cd1c23ce9e672454d7",
}
COUNT, SIZE = 225792, 4096
TOL = 1e-12
TARGET = 0.025 - 1e-8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def near(a, b):
    require(abs(a - float(b)) < TOL, f"{a} differs from {b}")


def vector(archive, name, format="d"):
    # Read a single fixed numeric vector, with no pickle or evaluated header.
    data = archive.read(name + ".npy")
    require(data[:8] == b"\x93NUMPY\x01\x00", "Unexpected array version")
    header = 10 + int.from_bytes(data[8:10], "little")
    kind = {"d": "<f8", "i": "<i4", "b": "|b1"}[format]
    expected = f"{{'descr': '{kind}', 'fortran_order': False, 'shape': ({COUNT},), }}"
    require(data[10:header].rstrip() == expected.encode("ascii"), "Unexpected array shape or type")
    result = array(format)
    result.frombytes(data[header:])
    require(len(result) == COUNT, "Vector length")
    if sys.byteorder != "little":
        result.byteswap()
    return result


def read_case(path=HERE):
    for file, key in HASH.items():
        require(sha256((path / file).read_bytes()).hexdigest() == key, "Different bytes for " + file)
    with ZipFile(path / "population.npz") as z:
        data = {
            k: vector(z, k)
            for k in ("sector_log", "nominal_weight", "nominal_cap", "adverse_weight", "adverse_cap")
        }
        rank = vector(z, "rank", "i")
        present = vector(z, "sector_present", "b")
    require(sorted(rank) == list(range(1, COUNT + 1)), "Bad permutation")
    with gzip.open(path / "labels.csv.gz", "rt", encoding="utf-8") as stream:
        items = list(csv.DictReader(stream))
    rows = {int(r["index"]): r for r in items}
    require(len(rows) == len(items) == SIZE, "Repeated or missing label")

    def score(i):
        lo = exp(data["sector_log"][i]) if present[i] else 0.0
        return exp(data["nominal_weight"][i]) * max(0.0, exp(data["nominal_cap"][i]) - lo)

    order = sorted(range(COUNT), key=score, reverse=True)[:SIZE]
    require(set(order) == set(rows), "Different refinement set")
    for r, i in enumerate(order, 1):
        x = rows[i]
        require(int(x["rank"]) == rank[i] == r, "Ranking")
        require(divmod(i, 882) == (int(x["group"]), int(x["shape"])), "Coordinates")
    with (path / "decisions.csv").open(encoding="utf-8") as f:
        settings = list(csv.DictReader(f))
    require([r["target"] for r in settings] == ["nominal", "adverse"], "Settings")
    return data, rows, order, settings


def local(row, tag, cap):
    # Use erfc in place of the producer's log normal survival.
    shift = 0.5 * erfc(float(row[tag + "_z_shift"]) / sqrt(2))
    near(shift, row[tag + "_shift"])
    choices = [
        float(row[f"{x}_{tag}_{y}"])
        for x in ("gradient", "vertex")
        for y in ("coarse", "fine")
        if row[x + "_active"] == "True"
    ]
    projection = min(choices + [1.0])
    near(projection, row[tag + "_projection"])
    near(min(projection, shift), row[tag + "_new"])
    return tuple(min(cap, max(exp(-700.0), v)) for v in (shift, projection, min(shift, projection)))


def counts(gain, baseline):
    """Largest count guaranteed, last success, first failure, worst block ID."""
    require(all(isfinite(v) and v >= 0 for v in gain.values()), "Negative or invalid change")
    keys = sorted(gain, key=lambda k: (-gain[k], k))
    vals = [gain[k] for k in keys]

    def level(k):
        return fsum([baseline] + vals[:k])

    lo, hi = 0, len(keys)
    require(level(0) < TARGET - TOL and level(hi) > TARGET + TOL, "No decision transition")
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if level(mid) < TARGET:
            lo = mid
        else:
            hi = mid
    require(level(lo) < TARGET - TOL and level(hi) > TARGET + TOL, "Ambiguous transition")
    return lo, level(lo), level(hi), keys[0]


def aggregate(changes, keys):
    group = defaultdict(list)
    for i, v in changes.items():
        group[keys[i]].append(v)
    return {k: fsum(vals) for k, vals in group.items()}


def evaluate(data, rows, order, setting):
    tag = setting["target"]
    w = data[tag + "_weight"]
    cap = data[tag + "_cap"]
    untouched = fsum(exp(w[k]) * exp(cap[k]) for k in range(COUNT) if k not in rows)
    prior = fsum(exp(a) * exp(b) for a, b in zip(w, cap, strict=True))
    near(untouched, setting["unattempted_upper"])
    near(prior, setting["p_direct"])
    guard = float(setting["allowance"])
    require(guard == (1e-8 if tag == "adverse" else 0.0), "Incorrect adverse allowance")
    require(float(setting["p_reserve"]) < 1e-280, "Tiny-term assumption")
    require(int(setting["labels"]) == COUNT and int(setting["unattempted"]) == COUNT - SIZE, "Missing labels")
    changes = {k: {} for k in ("shift", "projection", "combined")}
    for i in order:
        weight = exp(w[i])
        original = exp(cap[i])
        candidate = local(rows[i], tag, original)
        for name, c in zip(changes, candidate, strict=True):
            changes[name][i] = weight * (original - c)
    prefixes = {}
    for name, delta in changes.items():
        # Combine the unchanged labels and conditional bounds before comparing
        # this to subtraction from the earlier full-law aggregate.
        total = untouched + fsum(exp(w[i]) * exp(cap[i]) - delta[i] for i in order)
        near(total, setting[name])
        near(total, prior - fsum(delta.values()))
        if name == "combined":
            near(total + guard, setting["upper"])
        vals = list(delta.values())
        for j in range(1, SIZE + 1):
            if prior + guard - fsum(vals[:j]) < TARGET:
                require(
                    prior + guard - fsum(vals[:j]) < TARGET - TOL
                    and prior + guard - fsum(vals[: j - 1]) > TARGET + TOL,
                    "Ambiguous prefix",
                )
                prefixes[name] = j
                break
    require(len(prefixes) == 3, "Missing prefix")
    gain = changes["combined"]
    baseline = prior - fsum(gain.values()) + guard
    outcome = {"label": counts(gain, baseline)}
    for key in ("group", "shape"):
        values = aggregate(gain, {i: int(rows[i][key]) for i in order})
        near(fsum(values.values()), fsum(gain.values()))
        outcome[key] = counts(values, baseline)
    return prefixes, outcome


def main():
    data, rows, order, settings = read_case()
    for setting in settings:
        name = setting["target"]
        pre, out = evaluate(data, rows, order, setting)
        print(name, "prefixes", pre)
        for unit, (k, last, first, worst) in out.items():
            print(f"{unit} restored ≤ {k} · last {last:.10f} · next {first:.10f} · largest gain at {worst}")


if __name__ == "__main__":
    main()
