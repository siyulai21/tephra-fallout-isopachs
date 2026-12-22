"""Score archived holdouts against the original field qualifiers, without refitting."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean

from benchmarks.wrapped_angular import wrapped_records

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path("comparisons/field-validation.csv")
KINDS = {"measurement": "point", "upper_limit": "upper", "interval": "interval"}
METRICS = ("measured_negative_log_score", "measured_coverage50",
           "measured_coverage95", "minimum_negative_log_score")


def input_kinds(raw):
    kinds = {}
    for row_id, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), 2):
        if (row.get("Pseudo") or "").strip().lower() in {"yes", "true", "1", "1.0"}:
            continue
        kind = (row.get("Kind") or "measurement").strip().lower()
        minimum = (row.get("Reported_lower_limit_cm") or "").strip()
        if minimum:
            threshold = float(minimum)
            if kind != "measurement" or not (0 < threshold < math.inf) or threshold != float(row["Thickness"]):
                raise ValueError(f"Row {row_id}: reported minimum must equal its fitted point thickness.")
        kinds[row_id] = (KINDS[kind], bool(minimum))
    return kinds


def mean_or_blank(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def holdout_summary(kinds, predictions):
    groups = defaultdict(list)
    seen = set()
    for row in predictions:
        row_id = int(row["row_id"])
        design, fold = row["design"], int(row["fold"])
        key = design, fold, row_id
        if key in seen:
            raise ValueError(f"Duplicate held-out forecast: {key}")
        seen.add(key)
        kind, minimum = kinds[row_id]
        cdf = float(row["cdf"])
        log_score = float(row["log_score"])
        if row["kind"] != kind or not 0 <= cdf <= 1 or not math.isfinite(log_score):
            raise ValueError(f"Invalid or mismatched held-out forecast: {key}")
        groups[design, fold].append((kind, minimum, cdf, log_score))
    if not groups:
        raise ValueError("No held-out forecasts to score.")

    for design in sorted({g[0] for g in groups}):
        summaries = []
        for (_, fold), rows in sorted((k, v) for k, v in groups.items() if k[0] == design):
            measured = [(cdf, score) for kind, minimum, cdf, score in rows if kind == "point" and not minimum]
            minima = [cdf for _, minimum, cdf, _ in rows if minimum]
            result = dict(
                design=design, fold=fold, held_out=len(rows), measured=len(measured), minima=len(minima),
                measured_negative_log_score=mean_or_blank(-s for _, s in measured),
                measured_coverage50=mean_or_blank(.25 <= cdf <= .75 for cdf, _ in measured),
                measured_coverage95=mean_or_blank(.025 <= cdf <= .975 for cdf, _ in measured),
                minimum_negative_log_score=mean_or_blank(-math.log1p(-p) if p < 1 else math.inf for p in minima),
                minimum_cdf_at_one=sum(p == 1 for p in minima),
            )
            summaries.append(result)
        totals = {k: sum(s[k] for s in summaries) for k in ("held_out", "measured", "minima", "minimum_cdf_at_one")}
        # Preserve the catalogue's equal-fold convention; empty groups do not count as zero.
        yield dict(design=design, fold="mean", **totals,
                   **{k: mean_or_blank(s[k] for s in summaries) for k in METRICS})
        yield from summaries


def catalogue(root):
    data = root / "data"
    records = json.loads((data / "datasets.json").read_text(encoding="utf-8"))["datasets"]
    for record in sorted(wrapped_records(records), key=lambda r: r["slug"]):
        slug = record["slug"]
        folder = root / "eruptions" / slug / "results" / "wrapped-angular-covariance"
        yield record, data, folder


def catalogue_rows(root):
    for triple in catalogue(root):
        yield from case_rows(*triple)


def checked_inputs(record, data, folder):
    slug = record["slug"]
    raw = (data / record["file"]).read_bytes()
    archived = (folder / "heldout.csv.gz").read_bytes()
    fit = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if (sha256(raw).hexdigest() != fit["input_sha256"]
            or sha256(archived).hexdigest() != fit["artifacts_sha256"]["heldout.csv.gz"]):
        raise ValueError(f"{slug}: fitted input or held-out archive does not match the fit receipt.")
    rows = csv.DictReader(io.StringIO(gzip.decompress(archived).decode("utf-8")))
    return raw, fit, rows


def case_rows(record, data, folder):
    """Rescore the signed holdout file of one case, preserving the field qualifiers."""
    slug = record['slug']
    raw, fit, rows = checked_inputs(record, data, folder)
    for summary in holdout_summary(input_kinds(raw), rows):
        yield dict(eruption=slug, input_sha256=fit["input_sha256"],
                   heldout_sha256=fit["artifacts_sha256"]["heldout.csv.gz"], **summary)


def matched_targets(kinds, predictions, partitions, validation):
    """Verify physical row identity and actual training membership before comparing designs."""
    # Reuse the four-kind, probability and finite-score checks on every prediction.
    predictions = list(predictions)
    list(holdout_summary(kinds, predictions))
    expected, losses = {}, defaultdict(list)
    for design, plan in validation.items():
        if plan["all_folds_passed"] is not True or not plan["folds"]:
            raise ValueError(f"Failed or missing validation: {design}")
        recorded = mean(f["negative_log_score"] for f in plan["folds"])
        if not math.isclose(recorded, plan["negative_log_score"], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Mean validation score differs: {design}")
        for fold in plan["folds"]:
            key = f"{design}-{fold['fold']}"
            if key in expected or fold["checks"]["passed"] is not True:
                raise ValueError(f"Repeated or failed validation fold: {key}")
            expected[key] = fold
    if expected.keys() != partitions.keys():
        raise ValueError("Validation folds and partitions differ")
    rosters = defaultdict(list)
    forecasts = defaultdict(dict)
    for row in predictions:
        design, i = row["design"], int(row["row_id"])
        key = f"{design}-{row['fold']}"
        if key not in partitions or i in forecasts[design]:
            raise ValueError(f"Unknown fold or repeated row within design: {key}, {i}")
        score = float(row["log_score"])
        # The log probability and CDF can round differently after averaging.
        if row["kind"] == "upper" and (score > 0 or abs(math.exp(score) - float(row["cdf"])) > 1e-10):
            raise ValueError(f"Inconsistent upper probability: {key}, {i}")
        losses[key].append(-score)
        rosters[key].append(i)
        forecasts[design][i] = row, partitions[key]["train"]
    for key, part in partitions.items():
        train, test = part["train"], part["test"]
        if (not train or not test or len(test) != expected[key]["sites"] or test != rosters[key]
                or len(set(train)) != len(train) or set(train) & set(test)
                or not set(train) <= kinds.keys() or train != part["fit"]["training_rows"]):
            raise ValueError(f"Invalid partition or held-out row order: {key}")
        if not math.isclose(mean(losses[key]), expected[key]["negative_log_score"], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Fold score differs: {key}")
    if not {"geographic", "distal"} <= forecasts.keys() <= {"geographic", "quadrants", "distal"}:
        raise ValueError("Unexpected validation designs")
    if any(table.keys() != kinds.keys() for k, table in forecasts.items() if k != "distal"):
        raise ValueError("Incomplete geographic or quadrant predictions")
    return forecasts


def depth_interval(row, kind):
    """Read the original depth constraint encoded in the fitted observation."""
    if kind == "interval":
        lower, upper = F(row["Lower_cm"]), F(row["Upper_cm"])
        if not 0 < lower < upper:
            raise ValueError("Invalid interval endpoints")
        return lower, upper
    if kind == "upper":
        return F(0), F(row["Limit_cm"])
    if kind == "minimum":
        if F(row["Reported_lower_limit_cm"]) != F(row["Thickness"]):
            raise ValueError("Reported minimum and fitted point differ")
        return F(row["Thickness"]), None
    return (F(row["Thickness"]),) * 2


def field_loss(row, kind):
    if kind != "minimum":
        loss = -float(row["log_score"])
        if kind != "point" and loss < 0:
            raise ValueError("A held event has probability above one")
        return loss
    p = float(row["cdf"])
    if p == 1:
        raise ValueError("Unresolved minimum score at CDF one. Recompute the direct log survival first.")
    return -math.log1p(-p)


def verify_evidence(record, data, raw, observations):
    """Regenerate fitting bytes from the registered field table and check report counts."""
    from src.empirical_isopach.core.fitting import fitting_bytes

    original = data / record.get("reported_file", record["file"])
    kinds = input_kinds(raw)
    counts = {event: list(kinds.values()).count(pair) for event, pair in (
        ("measured", ("point", False)), ("at_reported_minimum", ("point", True)),
        ("upper", ("upper", False)), ("interval", ("interval", False)))}
    if counts["at_reported_minimum"] and (not record.get("reported_file") or original == data / record["file"]):
        raise ValueError("Fitted minima need their reported table")
    if "reported_file" in record:
        with original.open(encoding="utf-8-sig", newline="") as stream:
            if any(row.get("Reported_lower_limit_cm") for row in csv.DictReader(stream)):
                raise ValueError("Reported table already contains fitting markers")
    if fitting_bytes(original) != raw or dict(sites=len(kinds), **counts) != observations:
        raise ValueError(f"{record['slug']}: reported evidence, fitted input or observation counts differ")
    return kinds


def paired_case(record, data, folder, factor):
    """Compare predictions on the same signed input rows, retaining report types and training sizes."""
    from benchmarks.target_robustness import Pair, report_extreme

    raw, fit, forecasts = checked_inputs(record, data, folder)
    source = (folder / "partitions.json").read_bytes()
    if (sha256(source).hexdigest() != fit["artifacts_sha256"]["partitions.json"]
            or fit["dataset"] != record["name"] or fit["family"] != "wrapped-angular-covariance"
            or fit["observation_model"] != "all-site"):
        raise ValueError(f"{record['slug']}: wrong partitions, dataset or model")
    kinds = verify_evidence(record, data, raw, fit["observations"])
    tables = matched_targets(kinds, forecasts, json.loads(source), fit["validation"])
    inputs = dict(enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), 2))
    for before, after in (("geographic", "distal"), ("geographic", "quadrants"), ("quadrants", "distal")):
        if before not in tables or after not in tables:
            continue
        pairs = []
        for i, (b, train_b) in sorted(tables[after].items()):
            a, train_a = tables[before][i]
            if train_a == train_b and any(a[k] != b[k] for k in ("bed_median_cm", "log_score", "cdf")):
                raise ValueError(f"Different forecasts with the same training rows for row {i}")
            event, minimum = kinds[i]
            kind = "minimum" if minimum else event
            report = F(a["bed_median_cm"]), F(b["bed_median_cm"]), *depth_interval(inputs[i], kind)
            lo, hi = (report_extreme([report], side)[0][0].ratio() for side in ("lower", "upper"))
            exact = lo if kind == "point" else None
            if exact is not None and factor != 1:
                lo, hi = Pair(*report[:3]).limits(1 / factor, factor)
            loss = field_loss(b, kind) - field_loss(a, kind)
            if not math.isfinite(loss):
                raise ValueError("Invalid score difference")
            pairs.append(dict(row=i, cell=(a["fold"], b["fold"]), kind=kind, loss=loss,
                              lo=lo, hi=hi, exact=exact, same=set(train_a) == set(train_b),
                              size=len(train_b) - len(train_a)))
        yield f"{after}-{before}", pairs, fit["protocol"], fit["engine_sha256"]


def mean_log_ratio(ratios):
    """Take the sign and ties from the exact product, then round the log for display."""
    if not ratios:
        return None
    # The sign needs two integer products. Reducing the growing fraction after
    # each row adds thousands of unnecessary greatest common divisor checks.
    num = math.prod(r.numerator for r in ratios)
    den = math.prod(r.denominator for r in ratios)
    lo, hi = sorted((num, den))
    # Scale into [1, 4) to avoid overflow or subtracting two large logarithms.
    bits = max(0, hi.bit_length() - lo.bit_length() - 1)
    scaled = lo << bits
    value = math.log1p((hi - scaled) / scaled) + bits * math.log(2)
    change = (-value if num < den else value) / len(ratios)
    if change == 0 and num != den:
        raise ArithmeticError("The nonzero change underflows in the log summary")
    return change


def paired_summary(rows):
    result = {"n": len(rows), "same_train": sum(r["same"] for r in rows)}
    for kind in ("point", "minimum", "upper", "interval"):
        group = [r for r in rows if r["kind"] == kind]
        result[kind] = len(group)
        result[kind + "_loss"] = mean_or_blank(r["loss"] for r in group)
    for key in ("lo", "hi"):
        result[key] = mean_log_ratio([r[key] for r in rows])
    point = [r for r in rows if r["kind"] == "point"]
    result["point_error"] = mean_log_ratio([r["exact"] for r in point])
    return result


def compare_surveys(surveys):
    """Report weights and case omissions explicitly. Empty groups never contribute a zero."""
    cases = {s: paired_summary(pairs) for s, pairs in surveys.items()}
    all_rows = [r for rows in surveys.values() for r in rows]
    points = [r for r in all_rows if r["kind"] == "point"]
    cells = defaultdict(list)
    for slug, rows in surveys.items():
        for r in rows:
            if r["kind"] == "point":
                cells[slug, r["cell"]].append(r["loss"])
    pooled = paired_summary(all_rows)
    changes = {}
    for field in ("point_loss", "minimum_loss", "upper_loss", "interval_loss", "point_error", "lo", "hi"):
        kind = field.split("_")[0] if "_" in field else "n"
        values = {s: (v[field], v[kind]) for s, v in cases.items() if v[kind]}
        if not values:
            continue
        omitted = {s: math.fsum(v * n for t, (v, n) in values.items() if t != s) / (pooled[kind] - count)
                   for s, (_, count) in values.items() if count < pooled[kind]}
        changes[field] = dict(eligible=len(values), equal_eruption=mean(v for v, _ in values.values()),
                              omit_eruption=omitted)
    sizes = {}
    for name, group in [("smaller", [r for r in points if r["size"] < 0]),
                        ("larger", [r for r in points if r["size"] > 0]),
                        ("equal_changed", [r for r in points if not r["size"] and not r["same"]]),
                        ("same", [r for r in points if r["same"]])]:
        sizes[name] = dict(n=len(group), point_loss=mean_or_blank(r["loss"] for r in group))
    return dict(pooled=pooled, sensitivity=changes, surveys=cases, measured_training_size=sizes,
                cells=len(cells), equal_cell_point_loss=mean_or_blank(mean(v) for v in cells.values()))


def paired(root, factor=F(1)):
    if not isinstance(factor, F) or factor < 1:
        raise ValueError("Use an exact measured-depth factor of at least one")
    comparisons, protocols, engines = defaultdict(dict), {}, {}
    for record, data, folder in catalogue(root):
        for design, pairs, protocol, engine in paired_case(record, data, folder, factor):
            if record["slug"] in comparisons[design]:
                raise ValueError("Duplicate survey")
            comparisons[design][record["slug"]] = pairs
            protocols[record["slug"]] = protocol
            engines[record["slug"]] = engine
    result = {}
    for design, surveys in comparisons.items():
        by_protocol = defaultdict(list)
        for slug, pairs in surveys.items():
            by_protocol[protocols[slug]].extend(pairs)
        result[design] = dict(
            **compare_surveys(surveys), measured_factor=str(factor),
            engines=len({engines[s] for s in surveys}),
            protocols={protocol: dict(eligible=sum(protocols[s] == protocol for s in surveys),
                                      **paired_summary(pairs)) for protocol, pairs in by_protocol.items()},
        )
    return result


def render(root):
    fields = ("eruption", "input_sha256", "heldout_sha256", "design", "fold",
              "held_out", "measured", "minima", *METRICS, "minimum_cdf_at_one")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in catalogue_rows(root):
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Root of the catalogue checkout to score")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Refresh the checked-in CSV")
    mode.add_argument("--verify", action="store_true", help="Check the checked-in CSV against the archived forecasts")
    mode.add_argument("--paired", nargs="?", type=F, const=F(1), metavar="FACTOR",
                      help="Compare designs on common targets. Optional measured-depth factor >= 1")
    args = parser.parse_args()
    if args.paired is not None:
        print(json.dumps(paired(args.root, args.paired), sort_keys=True, indent=2, allow_nan=False))
        return
    result = render(args.root)
    path = args.root / REPORT
    if args.write:
        path.write_text(result, encoding="utf-8", newline="\n")
    elif args.verify:
        if path.read_text(encoding="utf-8") != result:
            raise SystemExit(f"{REPORT} is stale; regenerate with --write.")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
