"""Separate replay of the diffuse reporting decisions and binomial calculations.

This module does not import the reporting score, evidence, interval or checkpoint
code. Geometry, physical field volumes and reference centres are shared inputs.
"""

import argparse
import base64
import csv
import json
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import exp, fsum, isclose, lgamma, log, log1p
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, roots_hermitenorm

from .calibration_identifiability import pair
from .volume_diffuse_calc import volume_pair
from .volume_proposal import reference_centres

SEEDS = 72437, 191411, 333667
MASKS = "truncated", "uncensored"
REPORTS = "exact", "floor", "both"
MODELS = "oracle", "shared", "independent"
KEYS = tuple("/".join(t) for t in product(MASKS, REPORTS, MODELS))
BATCH, N = 1024, 65536
HERE = (
    Path(__file__).resolve().parents[2]
    / "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting"
)


def require(flag, hint):
    if not flag:
        raise ValueError(hint)


def same(a, b, tol=2e-12):
    require(isclose(a, float(b), rel_tol=0, abs_tol=tol), f"{a} and {b} differ")


def blocks(path):
    with (path / "blocks.jsonl").open(encoding="utf-8") as fh:
        for s, batch in product(SEEDS, range(N // BATCH)):
            line = fh.readline()
            require(line, "Missing block")
            raw = json.loads(line)
            x = raw["block"]
            require((x["layout"], x["batch"]) == (s, batch), "Unexpected block roster")
            require([r["truth"] for r in x["truths"]] == [0, 1], "Truth roster")
            yield x
        require(not fh.read(), "Extra blocks")


def decisions(row):
    """Decode entire rows as Python integer masks in survey order."""
    d = row["decisions"]
    wrong = base64.b64decode(d["wrong"], validate=True)
    require(len(wrong) * 8 == len(KEYS) * BATCH, "Wrong vector length")
    size = BATCH // 8
    uncertain = bytearray(len(wrong))
    require(not d["ties"], "A tie needs separate review in this fixed experiment")
    seen = set()
    for i in d["unresolved"]:
        require(type(i) is int and 0 <= i < len(wrong) * 8 and i not in seen, "Bad index")
        seen.add(i)
        uncertain[i // 8] |= 128 >> (i % 8)
    for j, k in enumerate(KEYS):
        ix = slice(j * size, (j + 1) * size)
        yield k, (int.from_bytes(wrong[ix], "big"), int.from_bytes(uncertain[ix], "big"))


def events(path):
    """Assemble 65,536-bit columns and all report counts."""
    columns = defaultdict(lambda: (0, 0))
    counts = defaultdict(int)
    for x in blocks(path):
        for row in x["truths"]:
            key = str(x["layout"]), str(row["truth"])
            for name, (y, u) in decisions(row):
                a, b = columns[key + (name,)]
                columns[key + (name,)] = (a << BATCH) | y, (b << BATCH) | u
            for label, totals in row["reports"].items():
                for kind, n in totals.items():
                    counts[key + (label, kind)] += n
    return columns, counts


def binomial_tail(k, p):
    """P(X>=k) at a lower confidence endpoint, by binomial recurrence."""
    if k == 0:
        require(p == 0, "Bad boundary probability")
        return
    require(0 < p < k / N, "Bad endpoint")
    logp = lgamma(N + 1) - lgamma(k + 1) - lgamma(N - k + 1) + k * log(p) + (N - k) * log1p(-p)
    # Start at the observed count. Successive term ratios decrease.
    terms = [exp(logp)]
    for i in range(k, N):
        ratio = p * (N - i) / ((i + 1) * (1 - p))
        terms.append(terms[-1] * ratio)
        if terms[-1] < 1e-22:
            break
    same(fsum(terms), 0.05 / (2 * 504), tol=2e-13)


def tally(r, mask, low, high, prefix=""):
    point, left, right = (v.bit_count() for v in (mask, low, high))
    for key, val in zip(("count", "minimum", "maximum"), (point, left, right), strict=True):
        require(val == int(r[prefix + key]), "Wrong " + prefix + key)
    a, b = float(r[prefix + "lo"]), float(r[prefix + "hi"])
    same(point / N, r[prefix + "estimate"])
    binomial_tail(left, a)
    binomial_tail(N - right, 1 - b)
    return point / N, a, b


def compare(r, first, second, average=False):
    if average:
        t = tuple((x + y) / 2 for x, y in zip(first, second, strict=True))
    else:
        t = first[0] - second[0], first[1] - second[2], first[2] - second[1]
    for k, v in zip(("estimate", "lo", "hi"), t, strict=True):
        same(v, r[k])
    return t


def switches(r, columns, key, tag, other):
    y, u = columns[key + (r[tag],)]
    w, v = columns[key + (r[other],)]
    return tally(r, y & ~w, (y & ~u) & ~(w | v), (y | u) & ~(w & ~v), tag + "_")


def catalogue():
    r = {}
    for i, key in enumerate((MASKS, REPORTS, MODELS)):
        for first in KEYS:
            a = first.split("/")
            j = key.index(a[i])
            if j == 0:
                continue
            a[i] = key[j - 1]
            r[first, "/".join(a)] = ("extent", "report", "prior")[i]
    return r


def audit(path):
    cols, reports = events(path)

    def table(name):
        with (path / (name + ".csv")).open(encoding="utf-8") as f:
            yield from csv.DictReader(f)

    def key(r):
        return r["layout"], r["truth"]

    def forecast(r):
        return "/".join(r[k] for k in ("mask", "report", "model"))

    for r in table("readings"):
        for tag in ("upper", "points", "lower"):
            n = reports.pop(key(r) + (r["mask"] + "/" + r["report"], tag))
            require(n == int(r[tag]), "Different report counts")
    require(not reports, "Missing readings")

    estimates = {}
    for r in table("risks"):
        ident = key(r) + (forecast(r),)
        y, u = cols[ident]
        require(ident not in estimates and int(r["n"]) == N and int(r["ties"]) == 0, "Invalid rosters")
        require(int(r["unresolved"]) == u.bit_count(), "Uncertainty mask")
        estimates[ident] = tally(r, y, y & ~u, y | u)
    require(len(cols) == len(estimates) == 108, "Missing risks")
    edges = catalogue()
    effects = {}
    for r in table("contrasts"):
        k = key(r)
        edge = r["first"], r["second"]
        require(k in {a[:2] for a in cols} and r["axis"] == edges[edge], "Unknown directed edge")
        require(k + edge not in effects and int(r["n"]) == N, "Invalid contrast roster")
        plus = switches(r, cols, k, "first", "second")
        minus = switches(r, cols, k, "second", "first")
        effects[k + edge] = compare(r, plus, minus)
    require(len(effects) == 198, "Missing pairs")
    mix = set()
    for r in table("averages"):
        name = r["layout"], forecast(r)
        require(name not in mix, "Duplicate average")
        mix.add(name)
        compare(r, *(estimates[name[0], t, name[1]] for t in ("0", "1")), average=True)
    require(len(mix) == 54, "Missing average")
    reach = set()
    for r in table("reach"):
        s, t = key(r)
        m = r["model"]
        require((s, t, m) not in reach, "Duplicate reach")
        reach.add((s, t, m))
        compare(r, *(effects[s, t, f"uncensored/{a}/{m}", f"truncated/{a}/{m}"] for a in ("floor", "exact")))
    require(len(reach) == 18, "Missing reach")
    return sum(u.bit_count() for _, u in cols.values())


def revalue(y, fields, floor, cap, nodes, weights, anchors, centres):
    """Alternative quadrature conditional only on exact readings (flat base measure)."""
    low, high = y < floor, y > cap
    measured = ~(low | high)
    n = measured.sum(axis=1)
    require(np.all(n > 0), "This check requires at least one exact reading per survey")
    # Given the measured residual mean under a flat amplitude law, integrate
    # the proper prior and any half lines by normal quadrature. Each row has
    # a different centre and standard deviation. Shared constants cancel.
    out = []
    for i, field in enumerate(fields):
        residual = (y - field) * measured
        avg = residual.sum(axis=1) / n
        a = avg[:, None] + (0.4 / np.sqrt(n))[:, None] * nodes
        rhs = np.broadcast_to(weights, a.shape).copy()
        obs = -0.5 * np.square(residual / 0.4).sum(axis=1)
        resid0 = -0.5 * np.square((residual - avg[:, None] * measured) / 0.4).sum(axis=1)
        for cond, sign, bound in ((low, -1, floor), (high, 1, cap)):
            u, j = cond.nonzero()
            if len(u):
                z = sign * (field[j] - bound)
                obs += np.bincount(u, weights=log_ndtr(z / 0.4), minlength=len(avg))
                # Process each censored site as a direct tail factor.
                for k in np.where(cond.any(axis=0))[0]:
                    ix = cond[:, k]
                    rhs[ix] *= np.exp(log_ndtr((sign * (field[k] - bound) + sign * a[ix]) / 0.4))
        values = [obs]
        for origin in (anchors[0], anchors[i]):
            b = 0.0
            for c in centres:
                b += np.exp(-((a + origin - c) ** 2) / 32.0)
            evidence = np.einsum("ij,ij->i", rhs, b)
            require(np.all(evidence > 0), "Degenerate prior or vanishing censor integrals")
            values.append(resid0 + np.log(evidence))
        out.append(np.array(values))
    result = out[1] - out[0]
    require(np.isfinite(result).all(), "Non-finite control")
    return result, (int(measured.sum()), int(low.sum()), int(high.sum()))


def bits(z):
    """Read independently of the nominal decision bit packing routine."""
    return int("".join("1" if b else "0" for b in z), 2)


def replay_block(x, fields, order=48, limit=BATCH):
    s = x["layout"]
    noise = np.random.default_rng([241214, 4387, s, x["batch"]]).standard_normal((BATCH, 96))
    require(sha256(noise.astype("<f8").tobytes()).hexdigest() == x["noise"], "Seed mismatch")
    nodes, weights = roots_hermitenorm(order)
    centres = reference_centres()
    anchors = volume_pair(2)
    total = deferred = flips = 0
    for row in x["truths"]:
        truth = row["truth"]
        y = fields[truth] + 0.4 * noise
        d = dict(decisions(row))
        for (m, k), (rule, lo, hi) in product(
            zip(MASKS, (72, 96), strict=True),
            (("exact", -np.inf, np.inf), ("floor", log(0.2), np.inf), ("both", log(0.2), log(100.0))),
        ):
            z, q = revalue(y[:limit, :k], fields[:, :k], lo, hi, nodes, weights, anchors, centres)
            if limit == BATCH:
                reports = row["reports"][f"{m}/{rule}"]
                require(q == tuple(reports[n] for n in ("points", "upper", "lower")), "Report counts")
            for label, a in zip(MODELS, z, strict=True):
                yr, u = d[f"{m}/{rule}/{label}"]
                yr >>= BATCH - limit
                u >>= BATCH - limit
                v = bits(np.abs(a) <= 1e-7)
                changed = bits((a > 0) != truth) ^ yr
                require(v == u, "Different numerical ambiguity")
                require(changed & ~u == 0, f"Resolved decision changed at {s}/{x['batch']}/{label}/{rule}")
                total += len(a)
                deferred += u.bit_count()
                flips += changed.bit_count()
    return total, deferred, flips


def independent(path, order=48, sample=False):
    fields = {s: np.array(pair(2.0, s)[:2]) for s in SEEDS}
    tally = np.zeros(3, dtype=np.int64)
    for x in blocks(path):
        if sample and x["batch"]:
            continue
        tally += replay_block(x, fields[x["layout"]], order, limit=3 if sample else BATCH)
        if (x["batch"] + 1) % 8 == 0:
            print(x["layout"], x["batch"] + 1, *tally, flush=True)
    return tuple(map(int, tally))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=HERE)
    parser.add_argument("--replay", choices=["sample", "all"])
    parser.add_argument("--order", type=int, default=48)
    args = parser.parse_args()
    n = audit(args.path)
    print(f"All 504 rates checked, including {n} uncertain decisions")
    if args.replay:
        t, u, f = independent(args.path, args.order, args.replay == "sample")
        print(f"{t} decisions, {u} uncertain, {f} nominal sign changes within uncertainty")


if __name__ == "__main__":
    main()
