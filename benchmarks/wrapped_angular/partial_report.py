"""Recalculate the four-law contrasts using only the signed checkpoints and the standard library."""

import argparse
import csv
import gzip
import io
import itertools
import math
from pathlib import Path
import statistics

from .partial_archive import ARCHIVE, CASES, DESIGNS, EMPTY, HERE, LAWS, digest, need, read, roster

EXPERIMENT = "1c41e70fd84e01a71ce2e8ed8b23577a5952ceca6b26ef5dbafce640aac997a7"
KINDS = ("point", "minimum", "upper", "interval")


def completed(fits):
    need(set(fits) == set(roster()), "Complete all fits or withhold interpretation")
    for (s, f, law), x in fits.items():
        v = x["result"]
        need(v["checks"]["passed"] and (f != "all" or v["map_passed"]), "Numerical qualification required")
        b = fits[s, f, "point"]
        for field in ("training_rows", "target_rows"):
            need(x["identity"][field] == b["identity"][field], "Unpaired members")
        for field in ("kind", "observed"):
            need(v["predictions"][field] == b["result"]["predictions"][field], "Unpaired observations")
        d = v["detail"]
        yield dict(
            case=s,
            fold=f,
            law=law,
            train=len(x["identity"]["training_rows"]),
            target=len(x["identity"]["target_rows"]),
            proposed=d["proposed"],
            refined=d["refined"],
            retained=d["retained"],
            **v["checks"],
            max_map_refinement=max(v["refinement"]) if f == "all" else None,
            map_passed=v.get("map_passed"),
        )


def full(fits):
    summary, minima, regions = [], [], []
    for s, law in itertools.product(CASES, LAWS):
        x = fits[s, "all", law]
        r, ids = x["result"], x["identity"]["target_rows"]
        p = r["predictions"]
        lo, middle, hi = r["volumes"]
        point = fits[s, "all", "point"]["result"]
        out = dict(
            case=s,
            law=law,
            map25_km3=lo,
            map50_km3=middle,
            map75_km3=hi,
            integral_ratio=middle / point["volumes"][1],
            vent_primary_cm=math.exp(r["vent_log_cm"]),
        )
        pick = [j for j, k in enumerate(p["kind"]) if k == "minimum"]
        need(len(pick) == CASES[s][3], "Minimum count")
        out["minimum_count"] = len(pick)
        for field in ("primary", "bed"):
            values = []
            for j in pick:
                ratio = math.exp(p[field][j] - p["observed"][j])
                values.append(ratio)
                minima.append(
                    dict(
                        case=s,
                        law=law,
                        row_id=ids[j],
                        field=field,
                        minimum_cm=math.exp(p["observed"][j]),
                        median_cm=math.exp(p[field][j]),
                        ratio=ratio,
                        below=ratio < 1,
                    )
                )
            for a, v in zip(
                ("low", "median", "high", "below"),
                (min(values), statistics.median(values), max(values), sum(v < 1 for v in values)),
                strict=True,
            ):
                out[field + "_" + a] = v
        summary.append(out)
        need(r["annuli"] == point["annuli"], "Different annuli across laws")
        for a, b, w, z in zip(
            r["annuli"][:-1], r["annuli"][1:], r["maps"][-1], point["maps"][-1], strict=True
        ):
            regions.append(
                dict(
                    case=s,
                    law=law,
                    inner_km=a,
                    outer_km=b,
                    map25_km3=w[0],
                    map50_km3=w[1],
                    map75_km3=w[2],
                    difference_km3=w[1] - z[1],
                )
            )
    return summary, minima, regions


def average(values):
    return math.fsum(values) / len(values) if values else None


def at_fold(fits, case, design, fold, kind, law):
    name = f"{design}-{fold}"
    counts, scores, errors = [], [], []
    empty = (case, name) == EMPTY
    if not empty:
        r = fits[case, name, law]["result"]["predictions"]
        for j, k in enumerate(r["kind"]):
            if k != kind:
                continue
            counts.append(j)
            # Even in the point fit, a held minimum scores as the probability of a bed at least this thick.
            scores.append(r["score"][j])
            if kind == "point":
                errors.append(abs(r["bed"][j] - r["observed"][j]))
    return dict(
        case=case,
        design=design,
        fold=fold,
        kind=kind,
        law=law,
        sites=len(counts),
        status="empty fold" if empty else ("scored" if counts else "no reports of kind"),
        log_score=average(scores),
        abs_log_error=average(errors),
    )


def aggregate(group):
    rows = [v for v in group if v["sites"]]
    return dict(
        eligible_folds=len(rows),
        total_folds=len(group),
        sites=sum(v["sites"] for v in rows),
        log_score=average([v["log_score"] for v in rows]),
        abs_log_error=average([v["abs_log_error"] for v in rows if v["abs_log_error"] is not None]),
    )


def compare(a, b):
    if not a["sites"]:
        return None, None
    change = b["log_score"] - a["log_score"]
    reduction = None if a["abs_log_error"] is None else a["abs_log_error"] - b["abs_log_error"]
    return change, reduction


def validation(fits):
    by_fold, grouped, paired = [], [], []
    for s, design, kind in itertools.product(CASES, DESIGNS, KINDS):
        by_law = {}
        for law in LAWS:
            batch = [at_fold(fits, s, design, f, kind, law) for f in range(DESIGNS[design])]
            by_fold.extend(batch)
            group = dict(case=s, design=design, kind=kind, law=law, **aggregate(batch))
            grouped.append(group)
            by_law[law] = [*batch, group]
        for base, alternative in itertools.combinations(LAWS, 2):
            for a, b in zip(by_law[base], by_law[alternative], strict=True):
                need(a["sites"] == b["sites"], "Different denominators")
                change, reduction = compare(a, b)
                paired.append(
                    dict(
                        case=s,
                        design=design,
                        fold=a.get("fold", "mean"),
                        kind=kind,
                        base=base,
                        alternative=alternative,
                        sites=a["sites"],
                        log_score_gain=change,
                        abs_log_error_reduction=reduction,
                    )
                )
    return by_fold, grouped, paired


def table(records):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in records:
        need(r.keys() == records[0].keys(), "Column mismatch")
        for x in r.values():
            if isinstance(x, float):
                need(math.isfinite(x), "Non-finite output")
        writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue().encode()


def explore(fits, paired):
    """Post hoc sensitivity to the mix of validation blocks, without new fits."""
    details = []
    for (case, slot, law), x in fits.items():
        if slot == "all":
            continue
        p = x["result"]["predictions"]
        q = fits[case, slot, "point"]["result"]["predictions"]
        selected = [j for j, k in enumerate(p["kind"]) if k == "point"]
        cdf = [p["cdf"][j] for j in selected]
        difference = [p["score"][j] - q["score"][j] for j in selected]
        improvement = [
            abs(p["observed"][j] - q["bed"][j]) - abs(p["observed"][j] - p["bed"][j]) for j in selected
        ]
        details.append(
            dict(
                case=case,
                fold=slot,
                law=law,
                measured=len(selected),
                below=sum(v < 0.025 for v in cdf),
                above=sum(v > 0.975 for v in cdf),
                larger_score=sum(v > 0 for v in difference),
                smaller_score=sum(v < 0 for v in difference),
                smaller_error=sum(v > 0 for v in improvement),
                larger_error=sum(v < 0 for v in improvement),
                farther_median_better_score=sum(
                    a > 0 and b < 0 for a, b in zip(difference, improvement, strict=True)
                ),
                nearer_median_worse_score=sum(
                    a < 0 and b > 0 for a, b in zip(difference, improvement, strict=True)
                ),
            )
        )
    omissions = []
    for s, law in itertools.product(CASES, LAWS[1:]):
        eligible = [
            x
            for x in paired
            if x["case"] == s
            and x["design"] == "geographic"
            and x["kind"] == "point"
            and x["base"] == "point"
            and x["alternative"] == law
            and x["sites"]
            and x["fold"] != "mean"
        ]
        for omitted in eligible:
            others = [v for v in eligible if v is not omitted]
            omissions.append(
                dict(
                    case=s,
                    alternative=law,
                    omitted_fold=omitted["fold"],
                    other_blocks=len(others),
                    other_measured=sum(v["sites"] for v in others),
                    log_score_gain=average([v["log_score_gain"] for v in others]),
                    abs_log_error_reduction=average([v["abs_log_error_reduction"] for v in others]),
                )
            )
    return details, omissions


def match(fits):
    """Score exactly the same measured rows under geographic and outer holdouts."""
    output = []
    for case in CASES:

        def subset(name, law="point"):
            x = fits[case, name, law]
            ids = x["identity"]
            p = x["result"]["predictions"]
            measured = {
                i: j
                for j, (i, k) in enumerate(zip(ids["target_rows"], p["kind"], strict=True))
                if k == "point"
            }
            return set(ids["training_rows"]), measured, p

        dtrain, dtest, _ = subset("distal-0")
        for f in range(DESIGNS["geographic"]):
            g = "geographic-" + str(f)
            gtrain, gtest, _ = subset(g)
            common = sorted(dtest.keys() & gtest.keys())
            for name, law in itertools.product((g, "distal-0"), LAWS):
                tr, idx, p = subset(name, law)
                _, bidx, q = subset(name)
                order = [idx[i] for i in common]
                need(order == [bidx[i] for i in common], "Unpaired shared positions")
                gain = average([p["score"][j] - q["score"][j] for j in order])
                reduction = average(
                    [abs(q["observed"][j] - q["bed"][j]) - abs(p["observed"][j] - p["bed"][j]) for j in order]
                )
                output.append(
                    dict(
                        case=case,
                        geographic_block=f,
                        fit=name,
                        law=law,
                        shared_measured=len(order),
                        shared_training=len(dtrain & gtrain),
                        unique_training=len(tr - (dtrain & gtrain)),
                        log_score_gain=gain,
                        abs_log_error_reduction=reduction,
                    )
                )
    return output


def tables(path=HERE / ARCHIVE):
    need(digest(gzip.decompress(path.read_bytes())) == EXPERIMENT, "Use the recovered edition of all 116 fits")
    fits, checks = read(path)
    numerical = list(completed(fits))
    summary, minima, regions = full(fits)
    by_fold, grouped, paired = validation(fits)
    diagnostics, omissions = explore(fits, paired)
    return {
        name + ".csv": table(rows)
        for name, rows in dict(
            baselines=checks,
            numerics=numerical,
            maps=summary,
            minima=minima,
            annuli=regions,
            folds=by_fold,
            validation=grouped,
            paired=paired,
            diagnostics=diagnostics,
            omissions=omissions,
            overlap=match(fits),
        ).items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Write to a new directory. Otherwise verify the published tables."
    )
    args = parser.parse_args()
    result = tables()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    for name, content in result.items():
        if args.export:
            (args.export / name).write_bytes(content)
        else:
            need((HERE / name).read_bytes() == content, "Mismatch in " + name)
        print(name, len(content.splitlines()) - 1, "rows")


if __name__ == "__main__":
    main()
