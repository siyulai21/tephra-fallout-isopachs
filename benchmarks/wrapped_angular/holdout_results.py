"""Reduce all catalogue challenges only after complete per-survey verification.

The independent geometry is evaluated from the original locations. No model
is fitted here. No held-out score enters any choice.
"""

import argparse
from collections import Counter
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from . import holdout_challenge as direct
from . import holdout_response as h
from .holdout_support import Geometry, compare

require = h.require
MINIMA = "08d94a44dd108240465abadfa126d9fd00e7e3969ff7a9822c249367ff016a5d"
SCRIPTS = {
    "benchmarks/wrapped_angular/holdout_response.py": "81af3ce7e6e1214ea411b4a1f92c60ff89516512ca9367f10478612772844cf7",
    "benchmarks/wrapped_angular/holdout_challenge.py": "244c9fa4819613d6824b279db4537fb2005250294ee8e17043509a8c529f9be0",
    "src/empirical_isopach/core/validation.py": "bb89811bbbdea3b8530f18fcc2180483df874100d02a555c75691e5e2a8f6798",
    "src/empirical_isopach/models/wrapped_angular/validation.py": "5334c2c07b3d3fe45ffc0655ffe252f39a27a915f990f171ea0c71f900e12235",
}


def unchanged():
    require(h.digest(h.STUDY / "MINIMA.md") == MINIMA, "Supplement changed")
    for path, digest in SCRIPTS.items():
        require(h.digest(h.ROOT / path) == digest, "Check frozen edition " + path)


def changes(original, alternative, targets):
    """Identify moving rosters and any fixed-test targets whose training data move."""
    if alternative.fraction is None:
        return dict(unavailable=True, lost=sorted(original.available()))
    out = []
    for key, a in original.blocks.items():
        b = alternative.blocks[key]
        if a == b:
            continue
        held = a.test & b.test & targets
        out.append(
            dict(
                block=key,
                before=a.available,
                after=b.available,
                training_added=sorted(b.train - a.train),
                training_removed=sorted(a.train - b.train),
                test_added=sorted(b.test - a.test),
                test_removed=sorted(a.test - b.test),
                held_affected=sorted(held) if a.train != b.train else [],
            )
        )
    return dict(unavailable=False, fraction=alternative.fraction, changes=out)


def row_challenge(data, meta, path, base, receipt, geometry):
    """Every critical removal must occur in the direct experiment, and conversely."""
    positions = {int(k): i for i, k in enumerate(data.row_ids)}
    require(receipt["comparisons"] == 3 * len(positions), "Threshold probes missing")
    for name in h.DESIGNS:
        observed = Counter()
        for key, block in base.blocks.items():
            if key.startswith(name + "-"):
                observed.update(h.kind(data, positions[i]) for i in block.test)
        require(dict(observed) == receipt["opportunities"][name], "Wrong exposure denominator")
    positive = geometry.challenged()
    events = receipt["events"]
    require(all(e["change"] == "type" for e in events), "Investigate magnitude dependence")
    require(
        len(positive) == len(events) and set(positive) == {r["row"] for r in events}, "Critical set disagrees"
    )
    details = []
    for event in events:
        target = event["row"]
        index = positions[target]
        changed = h.intervention(data, index, "type")
        replay = h.actual(changed, meta, path)
        fraction = geometry.resolve(geometry.exact - {target})
        independent = geometry.masks(fraction, meta, path)
        compare(replay, independent, f"one event at {target}")
        delta = direct.difference(base, replay, target)
        require(
            event == dict(change="type", row=target, kind=h.kind(data, index), **delta), "Reproduction failed"
        )
        details.append(
            dict(row=target, failed_training=positive[target], **changes(base, independent, {target}))
        )
    return details


def modify(data, targets, restore):
    if restore:
        d = data.reported_bounds()
    else:
        d = data.subset(np.arange(len(data.xy)))
        hit = np.isin(data.row_ids, sorted(targets))
        require(not d.censored[hit].any(), "A stress target was not a point")
        d.censored[hit] = True
        d.reported_minimum[hit] = False
        d.lower_censored[hit] = False
        d.interval_log_upper[hit] = np.nan
    return d.subset(np.argsort(d.row_ids)).canonical()


def supplement(data, meta, path, base, geo):
    nested = geo.nested(1.0)
    counts = geo.counts(nested, geo.exact)
    require(len(counts) == 16 and min(counts.values()) >= 6, "Baseline feasibility")
    weakest = min(counts, key=counts.get)
    breach = set(sorted(nested[weakest] & geo.exact)[: counts[weakest] - 5])
    out = dict(point_counts=counts, first_weakest=weakest)
    for key, targets in (("minima", geo.minimum), ("stress", breach)):
        new = modify(data, targets, key == "minima")
        exact = geo.exact - targets
        require(set(map(int, new.row_ids[~new.censored])) == exact, "Unexpected event assignment")
        require(
            set(map(int, new.row_ids[new.lower_censored]))
            == set(map(int, data.row_ids[data.lower_censored])) | (targets if key == "minima" else set()),
            "Lower-limit reversal",
        )
        fraction = geo.resolve(exact)
        after = h.actual(new, meta, path)
        alt = geo.masks(fraction, meta, path)
        compare(after, alt, key)
        if key == "stress":
            require(
                fraction != 1 and len(nested[weakest] & exact) == 5, "Stress witness did not force change"
            )
        if not targets:
            require(after == base, "Negative control")
        out[key] = dict(
            targets=sorted(targets),
            point_counts=geo.counts(nested, exact),
            failed_training=geo.failures(nested, exact),
            **changes(base, after, targets),
        )
    return out


def changed_totals(result):
    if result["unavailable"]:
        return ["none", len(result["lost"]), 0, 0, 0]
    events = result["changes"]
    return [
        result["fraction"],
        sum(x["before"] and not x["after"] for x in events),
        sum(x["after"] and not x["before"] for x in events),
        len(events),
        sum(len(x["held_affected"]) for x in events),
    ]


def csv_bytes(header, rows):
    sink = StringIO()
    writer = csv.writer(sink, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        require(len(row) == len(header), "Table width")
        writer.writerow(row)
    return sink.getvalue().encode()


def build(folder):
    unchanged()
    roster = h.population()
    require(
        set(folder.glob("*.json")) == {folder / (slug + ".json") for slug in roster},
        "Need exactly 31 receipts",
    )
    records = {slug: direct.survey(folder, slug, path, True) for slug, path in roster.items()}
    require(sum(r["comparisons"] for r in records.values()) == 12693, "Population changed")
    require(sum(r["identity"]["counts"].get("minimum", 0) for r in records.values()) == 637, "Minimum count")
    code = {
        **SCRIPTS,
        **{
            f.relative_to(h.ROOT).as_posix(): h.digest(f)
            for f in (Path(__file__).resolve(), Path(__file__).resolve().with_name("holdout_support.py"))
        },
    }
    report = dict(hashes=code, base=h.PLAN, supplement=MINIMA, surveys={})
    rows, changesets, designs = [], [], []
    for slug, path in sorted(roster.items()):
        data, meta, baseline, identity = h.check_original(slug, path)
        case = records[slug]
        g = Geometry(data)
        compare(baseline, g.masks(1.0, meta, path), slug)
        identified = row_challenge(data, meta, path, baseline, case, g)
        extended = supplement(data, meta, path, baseline, g)
        report["surveys"][slug] = dict(
            receipt=h.digest(folder / (slug + ".json")), rechecked=identified, **extended
        )
        min_count = min(extended["point_counts"].values())
        rows.append(
            [
                slug,
                len(g.ids),
                len(g.exact),
                len(g.minimum),
                len(baseline.available()),
                *[case["reordered"].get(k, 0) for k in h.CHANGES],
                len(identified),
                min_count,
                min_count - 6,
            ]
        )
        for key in ("minima", "stress"):
            res = extended[key]
            changesets.append(
                [
                    slug,
                    key,
                    len(res["targets"]),
                    min(res["point_counts"].values()),
                    len(res["failed_training"]),
                    *changed_totals(res),
                ]
            )
        for name in h.DESIGNS:
            held = case["opportunities"][name]
            test = [b for k, b in baseline.blocks.items() if k.startswith(name + "-")]
            diffs = [
                x
                for row in identified
                if not row["unavailable"]
                for x in row["changes"]
                if x["block"].startswith(name + "-")
            ]
            designs.append(
                [
                    slug,
                    name,
                    sum(b.available for b in test),
                    sum(bool(b.test) for b in test),
                    sum(held.values()),
                    sum(len(b.test) for b in test if b.available),
                    sum(len(x["held_affected"]) for x in diffs),
                    sum(x["before"] and not x["after"] for x in diffs),
                    sum(x["after"] and not x["before"] for x in diffs),
                    sum(r["unavailable"] for r in identified),
                ]
            )
        print("Compared", slug, flush=True)
    unchanged()
    return {
        "surveys.csv": csv_bytes(
            [
                "survey",
                "rows",
                "fitted_points",
                "reported_minima",
                "available_blocks",
                "half_reorders",
                "double_reorders",
                "type_reorders",
                "one_type_events",
                "fewest_nested_points",
                "removable_before_count_failure",
            ],
            rows,
        ),
        "designs.csv": csv_bytes(
            [
                "survey",
                "design",
                "available_blocks",
                "nonempty_tests",
                "nominal_targets",
                "targets_with_training",
                "one_type_held_changed",
                "one_type_lost",
                "one_type_gained",
                "whole_failures",
            ],
            designs,
        ),
        "collective.csv": csv_bytes(
            [
                "survey",
                "probe",
                "targets",
                "fewest_points_full_spacing",
                "failed_groups_full_spacing",
                "chosen_fraction",
                "lost_blocks",
                "gained_blocks",
                "changed_blocks_when_supported",
                "held_target_block_changes",
            ],
            changesets,
        ),
        "evidence.json": direct.encode(report),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=h.STUDY / "cases")
    parser.add_argument("--write-new", type=Path)
    args = parser.parse_args()
    results = build(args.cases)
    if args.write_new is not None:
        args.write_new.mkdir(parents=True, exist_ok=False)
    for name, content in results.items():
        if args.write_new is None:
            require((h.STUDY / name).read_bytes() == content, "Changed reduction " + name)
        else:
            (args.write_new / name).write_bytes(content)
        print(name, h.sha256(content).hexdigest())


if __name__ == "__main__":
    main()
