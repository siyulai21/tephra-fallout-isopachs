"""Change only target weights in the frozen measured-bed comparison.

Replay the original scores two ways and keep the three later surveys out of
the historical aggregates. See idw-control/balance/DESIGN.md.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product
import io
import json
from math import fsum, isfinite, log
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/idw-control"
OUT = BASE / "balance"
TOL = 1e-8
RECEIPTS = {
    "historical": (".", "bc6ffb6d0543515cd95c0b04bcdcbcfd1fca328be345283523474681fd35e355"),
    "calbuco": (
        "additional/calbuco-2015-082379dba0d4",
        "dcfb239bb73c9d9d7d04e06d0843f6342b81ee6dae0e7dcf358acc86caf7670c",
    ),
    "helens-revised": (
        "additional/mount-st-helens-1980-220e8829c503",
        "b17e8af748eef881add3926e3da83063481a051d509639e98e6a44db507145ef",
    ),
    "tajogaite": (
        "additional/tajogaite-2021-e6b56d96e9bb",
        "c8e001a1be7e2038b76a6df3c637c07eae825171c647253115677bfd28d698e0",
    ),
}
CONTROLS = ("arithmetic", "geometric", "constant")
POLICIES = ("fitted", "measured")
DESIGNS = ("geographic", "quadrants", "distal")
METHODS = ("bed", *CONTROLS)


def mean(values):
    seq = list(values)
    return fsum(seq) / len(seq)


def sign(x):
    return 1 if x > TOL else -1 if x < -TOL else 0


def agree(x, y, label):
    if not abs(float(x) - float(y)) <= TOL:
        raise ValueError(f"{label}: {x} differs from {y}")


def system(slug):
    if slug.startswith("mocho-"):
        return "mocho-choshuenco"
    if slug.startswith("sakurajima-"):
        return "sakurajima"
    return slug


def identity(row):
    return row["slug"], row["design"], row["fold"]


def unique(rows, fields):
    indexed = {tuple(r[k] for k in fields): r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate keys {fields}")
    return indexed


def checked(path, expected):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen input changed at {path}")
    return data


def load(edition):
    relative, expected = RECEIPTS[edition]
    folder = BASE / relative
    record = json.loads(checked(folder / "receipt.json", expected))
    tables = {}
    for name, digest in record["uncompressed_sha256"].items():
        data = checked(folder / name, digest)
        tables[name] = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    if record["original_edition"] != (edition == "historical"):
        raise ValueError("Edition mismatch")
    return record, tables


def slots(edition, record, folds):
    keyed = unique(folds, ("slug", "design", "fold"))
    slugs = sorted({r["slug"] for r in folds})
    expected = {(s, d, str(j)) for s, d in product(slugs, DESIGNS) for j in range(1 if d == "distal" else 4)}
    passed = [r for r in folds if r["status"] == "passed"]
    population = dict(
        cases=len(slugs),
        archived_folds=len(passed),
        heldout=sum(int(r["test"]) for r in passed),
        measured=sum(int(r["test_measured"]) for r in passed),
    )
    if (
        expected != keyed.keys()
        or Counter(r["status"] for r in folds) != record["status_counts"]
        or population != record["population"]
    ):
        raise ValueError("Broken fold accounting")
    # In these four immutable editions every archived fold passed. Do not
    # quietly delete a failure if the inputs change.
    if set(record["status_counts"]) - {"absent", "passed"} or record[
        "invalid_pairs_by_policy"
    ] != dict.fromkeys(POLICIES, 0):
        raise ValueError("Unaccounted failure in the frozen comparison")
    rows = []
    for row in folds:
        missing = row["status"] == "absent"
        n = int(row["test_measured"])
        if missing and (n or row["reason"] != "slot_not_archived"):
            raise ValueError("Unexpected missing-fold reason or target")
        if not missing:
            if (
                row["bad_forecasts"] != "0"
                or row["problems"]
                or row["design_passed"] != "True"
                or sum(int(row["test_" + k]) for k in ("measured", "minimum", "upper", "interval"))
                != int(row["test"])
            ):
                raise ValueError("Inconsistent or failed held-out slot")
        status = "absent" if missing else "scored" if n else "no_measurement"
        rows.append({"edition": edition, "target_status": status, **row})
    return slugs, rows


def losses(pairs):
    by_fold = defaultdict(list)
    shared = {}
    for r in pairs:
        key = (*identity(r), r["policy"])
        pair = (*identity(r), r["row_id"])
        common = tuple(r[k] for k in ("code", "measured_cm", "bed_cm", "primary_cm"))
        if pair not in shared:
            shared[pair] = (common, set())
        reference, seen = shared[pair]
        if reference != common or r["policy"] in seen:
            raise ValueError(f"Changed or duplicated paired outcome {pair}")
        seen.add(r["policy"])
        if r["invalid"] or r["status"] != "passed":
            raise ValueError(f"Unpaired forecast {pair}")
        value = float(r["measured_cm"])
        prediction = {m: float(r[m + "_cm"]) for m in METHODS}
        if any(not isfinite(v) or v <= 0 for v in (value, *prediction.values())):
            raise ValueError("Measured and predicted thickness must be finite and positive")
        by_fold[key].append({m: abs(log(x) - log(value)) for m, x in prediction.items()})
    if any(seen != set(POLICIES) for _, seen in shared.values()):
        raise ValueError("Missing training policy")
    return by_fold


def audit_pairs(tables, slot_rows):
    pairs = losses(tables["pairs.csv.gz"])
    saved = unique(tables["fold-scores.csv"], ("slug", "design", "fold", "policy"))
    expected = {
        (*identity(row), p): int(row["test_measured"])
        for row in slot_rows
        if row["target_status"] == "scored"
        for p in POLICIES
    }
    if expected.keys() != pairs.keys() or saved.keys() != pairs.keys():
        raise ValueError("Mismatch in paired fold identities")
    for key, n in expected.items():
        rr = saved[key]
        if (
            len(pairs[key]) != n
            or int(rr["targets"]) != n
            or int(rr["paired"]) != n
            or rr["status"] != "passed"
        ):
            raise ValueError(f"Incomplete measured fold {key}")
        for m in METHODS:
            agree(mean(r[m] for r in pairs[key]), rr[m + "_log_abs"], (key, m))
        for m in CONTROLS:
            agree(mean(r["bed"] - r[m] for r in pairs[key]), rr["bed_minus_" + m], (key, m))
    return pairs, saved


def weighted(values, counts):
    if len(values) != len(counts) or any(n <= 0 for n in counts):
        raise ValueError("Each populated fold needs one positive target count")
    return fsum(v * n for v, n in zip(values, counts, strict=True)) / sum(counts)


def concentration(counts):
    """Ratio of largest to smallest weight and inverse squared-weight sum."""
    if not counts or min(counts) <= 0:
        raise ValueError("Only populated folds enter weight concentration")
    return max(counts) / min(counts), len(counts) ** 2 / fsum(1 / n for n in counts)


def crossing(region, bed):
    """First common bed weight at a zero of the line, with ties at endpoints."""
    if not sign(region):
        return 0.0
    if not sign(bed):
        return 1.0
    if sign(region) == sign(bed):
        return None
    return region / (region - bed)


def case_rows(edition, slugs, slots, pairs, folds, scores):
    by_case = defaultdict(list)
    for row in slots:
        by_case[row["slug"], row["design"]].append(row)
    for slug, design, policy in product(slugs, DESIGNS, POLICIES):
        block = by_case[slug, design]
        keys = [(*identity(r), policy) for r in block if r["target_status"] == "scored"]
        counts = [len(pairs[k]) for k in keys]
        n = sum(counts)
        original = scores[slug, design, policy, "clean"]
        if (
            int(original["paired"]) != n
            or int(original["targets"]) != n
            or int(original["folds"]) != len(keys)
        ):
            raise ValueError(f"Scored fold denominator differs for {slug} {design}")
        if not n:
            continue
        ratio, inv = concentration(counts)
        common = dict(
            edition=edition,
            slug=slug,
            system=system(slug),
            design=design,
            policy=policy,
            scored=len(counts),
            slots=len(block),
            beds=n,
            smallest=min(counts),
            largest=max(counts),
            weight_ratio=ratio,
            inv_weight_sq=inv,
        )
        raw = [r for k in keys for r in pairs[k]]
        region = {}
        bed = {}
        for m in METHODS:
            region[m] = mean(mean(r[m] for r in pairs[k]) for k in keys)
            bed[m] = mean(r[m] for r in raw)
            values = [float(folds[k][m + "_log_abs"]) for k in keys]
            agree(region[m], original[m + "_log_abs"], (slug, design, m))
            agree(bed[m], weighted(values, counts), (slug, design, m, "bed"))
            if min(counts) == max(counts):
                agree(region[m], bed[m], "balanced region")
                bed[m] = region[m]
        for c in CONTROLS:
            d0, d1 = region["bed"] - region[c], bed["bed"] - bed[c]
            agree(d0, original["bed_minus_" + c], (slug, design, c))
            agree(d1, weighted([float(folds[k]["bed_minus_" + c]) for k in keys], counts), (slug, design, c))
            yield dict(
                **common,
                control=c,
                region_wrapped=region["bed"],
                region_control=region[c],
                region=d0,
                bed_wrapped=bed["bed"],
                bed_control=bed[c],
                bed=d1,
                reversal=sign(d0) * sign(d1) < 0,
                zero_weight=crossing(d0, d1),
            )


def aggregate(block, rule):
    """Means are always taken on losses, never on point forecasts."""
    if rule == "pooled":
        return weighted([r["bed"] for r in block], [r["beds"] for r in block])
    grouping, target = rule.split("_")
    if grouping not in ("survey", "system") or target not in ("bed", "region"):
        raise ValueError(rule)
    key = "system" if grouping == "system" else "slug"
    groups = defaultdict(list)
    for r in block:
        groups[r[key]].append(r[target])
    return mean(mean(values) for values in groups.values())


def bounds(block):
    return (mean(min(r["bed"], r["region"]) for r in block), mean(max(r["bed"], r["region"]) for r in block))


def contrast(block, pairs, scores):
    """One historical design, training policy and local predictor."""
    d, p, c = (block[0][k] for k in ("design", "policy", "control"))
    common = dict(design=d, policy=p, control=c)
    systems = sorted({r["system"] for r in block})
    region, bed = aggregate(block, "survey_region"), aggregate(block, "survey_bed")
    row = scores["all", d, p, "clean"]
    agree(region, row["bed_minus_" + c], (d, p, c))
    for key, m in (("region_wrapped", "bed"), ("region_control", c)):
        agree(mean(r[key] for r in block), row[m + "_log_abs"], (d, p, c, key))
    lower, upper = bounds(block)
    if lower - TOL > min(region, bed) or upper + TOL < max(region, bed):
        raise ValueError("Mixture endpoints outside sharp bounds")
    by_source = defaultdict(list)
    for (slug, design, _, policy), values in pairs.items():
        if design == d and p == policy:
            by_source[system(slug)].extend(r["bed"] - r[c] for r in values)
    n = sum(len(g) for g in by_source.values())
    if (
        len(block) != int(row["represented"])
        or n != int(row["paired"])
        or n != sum(r["beds"] for r in block)
        or by_source.keys() != set(systems)
    ):
        raise ValueError("Catalogue weighting lost measured forecasts")
    mix = dict(
        **common,
        surveys=len(block),
        systems=len(systems),
        beds=n,
        region=region,
        bed=bed,
        zero_weight=crossing(region, bed),
        reversal=sign(region) * sign(bed) < 0,
        sharp_min=lower,
        sharp_max=upper,
        case_reversals=sum(r["reversal"] for r in block),
    )
    summaries = []
    removals = []
    for rule in ("survey_region", "survey_bed", "system_region", "system_bed", "pooled"):
        estimate = aggregate(block, rule)
        reduced = {}
        for omitted in [None, *systems]:
            kept = [r for r in block if r["system"] != omitted]
            value = aggregate(kept, rule)
            if rule == "pooled":
                agree(
                    value,
                    mean(x for s, vs in by_source.items() if s != omitted for x in vs),
                    (d, p, c, rule, omitted),
                )
            if omitted is None:
                continue
            reduced[omitted] = value
            removals.append(
                dict(
                    **common,
                    rule=rule,
                    omitted_system=omitted,
                    kept_surveys=len(kept),
                    kept_beds=sum(r["beds"] for r in kept),
                    delta=value,
                    change=value - estimate,
                    sign_change=sign(value) != sign(estimate),
                )
            )
        lo, hi = min(reduced.values()), max(reduced.values())
        summaries.append(
            dict(
                **common,
                rule=rule,
                delta=estimate,
                minimum=lo,
                omit_for_min="|".join(s for s in systems if abs(reduced[s] - lo) <= TOL),
                maximum=hi,
                omit_for_max="|".join(s for s in systems if abs(reduced[s] - hi) <= TOL),
                sign_changes=sum(sign(v) != sign(estimate) for v in reduced.values()),
            )
        )
    return mix, summaries, removals


def build():
    measurements, ledger, mixes, summaries, omissions = [], [], [], [], []
    for edition in RECEIPTS:
        record, tables = load(edition)
        slugs, rows = slots(edition, record, tables["folds.csv"])
        ledger.extend(rows)
        pairs, folds = audit_pairs(tables, rows)
        scores = unique(tables["scores.csv"], ("slug", "design", "policy", "scope"))
        cases = list(case_rows(edition, slugs, rows, pairs, folds, scores))
        measurements.extend(cases)
        if edition == "historical":
            for d, p, c in product(DESIGNS, POLICIES, CONTROLS):
                block = [r for r in cases if (r["design"], r["policy"], r["control"]) == (d, p, c)]
                mix, summary, excluded = contrast(block, pairs, scores)
                mixes.append(mix)
                summaries.extend(summary)
                omissions.extend(excluded)
    return {
        "slots.csv": ledger,
        "cases.csv": measurements,
        "mixtures.csv": mixes,
        "sensitivity.csv": summaries,
        "omissions.csv": omissions,
    }


def encode(rows):
    f = io.StringIO(newline="")
    out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: format(v, ".10f") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    results = build()
    if not args.verify:
        args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        body = encode(rows)
        path = args.output / name
        if args.verify:
            if path.read_bytes() != body:
                raise ValueError(f"Changed target sensitivity: {path}")
        else:
            path.write_bytes(body)
        print(name, len(rows))


if __name__ == "__main__":
    main()
