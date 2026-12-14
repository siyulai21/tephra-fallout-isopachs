"""Independent arithmetic on the released artificial saturation footprints.

Standard Python only. Reconstruct exact dyadic areas from the original
weights and compare the compact masks at the four released levels. The
ordinal archive does not determine CDF values, the surface between levels,
or the true continuous area. No source model or scored table enters scoring.
"""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from fractions import Fraction as Q
import gzip
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite, log
from pathlib import Path
from struct import iter_unpack
from typing import NamedTuple
from zipfile import ZipFile

ROOT = (
    Path(__file__).resolve().parent.parent.parent
    / "comparisons/wrapped-angular-covariance/calibration/instrument/lattice"
)
EXPECTED = "1ea026f486aa5f6dba4004f786c8cd3d56d1e8353beb473c3f695583def4c6b2"
SHAPES = ("single", "fork", "secondary", "diffuse")
LAYOUTS = (72437, 191411, 333667)
BLOCKS = tuple(f"{s}-{i}" for s in SHAPES for i in LAYOUTS)
ARMS = ("censored", "capped", "inspected")
LEVELS = (0.5, 1.0, 8.0, 32.0)
SEEDS = {
    "sobol2048": (75109, 91397),
    "lattice2048": tuple(range(389017991, 389017999)),
    "lattice8192": tuple(range(389018001, 389018009)),
}
SHIFTS = tuple(x for s in list(SEEDS)[1:] for x in SEEDS[s])
N = 86016


def check(test, why):
    if not test:
        raise ValueError(why)


def mean(values):
    a = tuple(values)
    if not a:
        raise ValueError("Empty comparison")
    return sum(a, Q()) / len(a)


def sign(x):
    return (x > 0) - (x < 0)


def pairs(seq):
    check(len(seq) % 2 == 0, "Missing shift")
    return tuple((x + y) / 2 for x, y in zip(seq[::2], seq[1::2], strict=True))


class Area(NamedTuple):
    hit: Q
    extra: Q
    missed: Q

    @property
    def union(self):
        return self.hit + self.extra + self.missed

    @property
    def iou(self):
        check(self.union > 0, "No union")
        return self.hit / self.union


def integer_weights(weights):
    """An integer scale shared within a grid, with no fractional rounding."""
    check(weights and all(isfinite(x) and x > 0 for x in weights), "Weight")
    nd = [x.as_integer_ratio() for x in weights]
    scale = max(d for n, d in nd)
    return scale, [n * (scale // d) for n, d in nd]


def area_table(weights, truth, arms):
    """Tabulate by simultaneous mask membership before choosing any level."""
    check(len(arms) == len(ARMS), "Arm count")
    scale, w = integer_weights(weights)
    levels = tuple(map(log, LEVELS))
    groups = Counter()
    for mass, t, *m in zip(w, truth, *arms, strict=True):
        check(isfinite(t) and min(m) >= 0 and max(m) <= len(levels), "Tier or truth")
        groups[bisect_right(levels, t), *m] += mass
    out = {}
    for i, level in enumerate(LEVELS, 1):
        for j, arm in enumerate(ARMS, 1):
            counts = [0] * 4
            for key, mass in groups.items():
                counts[2 * (key[0] >= i) + (key[j] >= i)] += mass
            _, extra, missed, hit = counts
            out[arm, level] = Area(Q(hit, scale), Q(extra, scale), Q(missed, scale))
    return out


def read_archive(root):
    file = root / "ordinal.zip"
    check(
        file.stat().st_size == 11431860 and sha256(raw := file.read_bytes()).hexdigest() == EXPECTED,
        "Unexpected edition of ordinal.zip",
    )
    with ZipFile(BytesIO(raw)) as f:
        meta = json.loads(f.read("metadata.json"))
        check(
            meta["format"] == "saturation-footprints-v1"
            and meta["nominal_equals_both_perturbations"] is True,
            "Scope of archive",
        )
        check(
            tuple(meta["levels_cm"]) == LEVELS
            and tuple(meta["blocks"]) == BLOCKS
            and tuple(meta["arms"]) == ARMS,
            "Reordered blocks, levels or arms",
        )
        check(meta["nodes_columns"][-1] == "area_km2", "Missing weights")
        grid = [(g["geometry"] + str(g["size"]), g["seed"], g["shift"], g["pair"]) for g in meta["grids"]]
        check(
            grid == [(s, seed, i, i // 2) for s, seeds in SEEDS.items() for i, seed in enumerate(seeds)],
            "Shift order",
        )
        nodes = [t[-1] for t in iter_unpack("<5d", f.read("nodes.f64"))]
        truths = f.read("truth.f64")
        bands = f.read("bands.u8")
    check(
        len(nodes) == N and len(truths) == 8 * len(BLOCKS) * N and len(bands) == len(BLOCKS) * len(ARMS) * N,
        "Dimensions",
    )
    results = {}
    for b, block in enumerate(BLOCKS):
        truth = [q for (q,) in iter_unpack("<d", truths[8 * N * b : 8 * N * (b + 1)])]
        start = 0
        for g in meta["grids"]:
            end = start + g["size"]
            offsets = [N * (len(ARMS) * b + j) for j in range(len(ARMS))]
            arms = [bands[i + start : i + end] for i in offsets]
            results[block, g["seed"]] = area_table(nodes[start:end], truth[start:end], arms)
            start = end
        check(start == N, "Missing points")
    return results


def table(root, name, expected):
    path = root / "tables" / name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    check(len(rows) == expected, f"{name} length")
    return rows


def contrast(scores, block, seed, level, arm):
    x = scores[block, seed]
    return x[ARMS[0], level].iou - x[arm, level].iou


def strict(values):
    return set(map(sign, values)) >= {1, -1}


def verify_value(row, key, value):
    """Do not let a floating tolerance turn a zero into a signed change."""
    stored = float(row[key])
    check(abs(stored - float(value)) < 5e-15 and sign(value) == sign(stored), f"Check {key} of {row}")


def verify_counts(row, prefix, vals):
    counts = Counter(map(sign, vals))
    for j, name in [(-1, "negative"), (0, "zero"), (1, "positive")]:
        key = prefix + "_" + name
        check(int(row[key]) == counts[j], key)


def verify(root, scores):
    """Compare every nominal shift and pair and every block and pooled sign."""
    # Equal case weights. Preserve within-grid pairing across arms.
    d = {
        (b, seed, level, arm): contrast(scores, b, seed, level, arm)
        for b, seed in scores
        for level in LEVELS
        for arm in ARMS[1:]
    }
    used = set()
    for row in table(root, "shift_changes.csv.gz", len(d)):
        block = row["shape"] + "-" + row["layout"]
        seed = int(row["grid_seed"])
        level, arm = float(row["level_cm"]), row["comparator"]
        index = block, seed, level, arm
        check(index not in used, "Repeated shift contrast")
        used.add(index)
        i = SEEDS[row["scheme"]].index(seed)
        check(i == int(row["shift"]) and i // 2 == int(row["pair"]), "Broken shift pair")
        for key in ("change", "floor", "ceiling"):
            verify_value(row, key, d[index])

    used.clear()
    for row in table(root, "pair_changes.csv", len(d) // 2):
        block = row["shape"] + "-" + row["layout"]
        level, arm = float(row["level_cm"]), row["comparator"]
        s = row["scheme"]
        i = int(row["pair"]) * 2
        a, b = int(row["seed_a"]), int(row["seed_b"])
        check(i >= 0 and (a, b) == SEEDS[s][i : i + 2], "Broken seed pair")
        index = block, level, arm, a
        check(index not in used, "Repeated pair")
        used.add(index)
        value = (d[block, a, level, arm] + d[block, b, level, arm]) / 2
        for key in ("change", "floor", "ceiling"):
            verify_value(row, key, value)

    used.clear()
    for row in table(root, "sensitivity.csv", len(BLOCKS) * len(LEVELS) * 2):
        block = row["shape"] + "-" + row["layout"]
        level, arm = float(row["level_cm"]), row["comparator"]
        index = block, level, arm
        check(index not in used, "Repeated sensitivity")
        used.add(index)
        means = []
        for s, seeds in SEEDS.items():
            shifts = [d[block, k, level, arm] for k in seeds]
            means.append(mean(shifts))
            verify_value(row, s + "_mean", means[-1])
            check(
                int(row[s + "_shift_reversal"]) == strict(shifts)
                and int(row[s + "_pair_reversal"]) == strict(pairs(shifts)),
                "Within-design signs",
            )
        all_shifts = [d[block, k, level, arm] for k in SHIFTS]
        for name, vals in (("shift", all_shifts), ("pair", pairs(all_shifts)), ("resolution", means[1:])):
            verify_counts(row, name, vals)
            check(
                int(row[name + "_both_signs"]) == strict(vals)
                and int(row[name + "_opposite_original"]) == any(x * means[0] < 0 for x in vals),
                "Cross-design signs",
            )

    used.clear()
    for row in table(root, "persistence.csv", len(LEVELS) * 2):
        level, arm = float(row["level_cm"]), row["comparator"]
        check((level, arm) not in used, "Repeated persistence")
        used.add((level, arm))
        fresh = []
        for s, seeds in SEEDS.items():
            blocks = [mean(d[b, k, level, arm] for k in seeds) for b in BLOCKS]
            shifts = [mean(d[b, k, level, arm] for b in BLOCKS) for k in seeds]
            verify_counts(row, s, blocks)
            for col in ("change", "floor", "ceiling"):
                verify_value(row, s + "_" + col, mean(blocks))
            verify_value(row, s + "_pair_min", min(pairs(shifts)))
            verify_value(row, s + "_pair_max", max(pairs(shifts)))
            if s != "sobol2048":
                fresh.extend(shifts)
        verify_counts(row, "fresh_shift", fresh)
        verify_counts(row, "fresh_pair", pairs(fresh))
        # Require the reported sign in every pair for the two primary results.
        if arm == "capped" and level in (1, 32):
            target = -1 if level == 1 else 1
            check(
                all(sign(x) == target for x in pairs(fresh)) and row["primary"] == "stable across pairs",
                "Primary result",
            )
        else:
            check(row["primary"] == "secondary", "Secondary label")


def aggregate(scores, arm, level, seeds, blocks=BLOCKS):
    """Average by block and shift first. Pooling areas answers another question."""

    def pool(which):
        a = [scores[b, k][which, level] for b in blocks for k in seeds]
        return Area(*(mean(col) for col in zip(*a, strict=True)))

    x = pool(ARMS[0])
    y = pool(arm)
    check(x.hit + x.missed == y.hit + y.missed, "Changed truth")
    return (
        mean(contrast(scores, b, k, level, arm) for b in blocks for k in seeds),
        x.iou - y.iou,
        x.extra - y.extra,
        x.missed - y.missed,
    )


def summary(scores, arm, level):
    delta = {
        s: [mean(contrast(scores, b, k, level, arm) for k in seeds) for b in BLOCKS]
        for s, seeds in SEEDS.items()
    }
    means = [mean(vals) for vals in delta.values()]
    shifts = [[contrast(scores, b, k, level, arm) for k in SHIFTS] for b in BLOCKS]
    blocks = [pairs(v) for v in shifts]
    cohort = [mean(v) for v in zip(*blocks, strict=True)]
    return dict(
        arm=arm,
        level=level,
        means=means,
        pair_range=(min(cohort), max(cohort)),
        flip_shift=sum(map(strict, shifts)),
        flip_pair=sum(map(strict, blocks)),
        flip_resolution=sum(strict(row) for row in zip(*list(delta.values())[1:], strict=True)),
        new_opposite_old=sum(any(v * a < 0 for v in (e, f)) for a, e, f in zip(*delta.values(), strict=True)),
    )


def report(scores):
    print("IoU change, event minus comparator. Each block has equal weight.")
    print(
        "comparison  cm    old        new 2048    new 8192    min pair    max pair    reversals between shifts/pairs/sizes, sizes vs old"
    )
    for arm in ARMS[1:]:
        for level in LEVELS:
            r = summary(scores, arm, level)
            values = "  ".join(f"{float(x):+.8f}" for x in (*r["means"], *r["pair_range"]))
            counts = " ".join(
                str(r[k]) for k in ("flip_shift", "flip_pair", "flip_resolution", "new_opposite_old")
            )
            print(f"{arm:<10} {level:4g}   {values}    {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory with ordinal.zip and tables/")
    args = parser.parse_args()
    scores = read_archive(args.root)
    verify(args.root, scores)
    print("All 1728 individual and 864 paired contrasts and 96 case and 8 overall sign summaries agree.")
    report(scores)


if __name__ == "__main__":
    main()
