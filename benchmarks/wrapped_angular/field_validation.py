"""Score archived holdouts against the original field qualifiers, without refitting."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean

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


def catalogue_rows(root):
    data = root / "data"
    records = json.loads((data / "datasets.json").read_text(encoding="utf-8"))["datasets"]
    for record in sorted(records, key=lambda r: r["slug"]):
        slug = record["slug"]
        folder = root / "eruptions" / slug / "results" / "wrapped-angular-covariance"
        yield from case_rows(record, data, folder)


def case_rows(record, data, folder):
    """Rescore the signed holdout file of one case, preserving the field qualifiers."""
    slug = record["slug"]
    raw = (data / record["file"]).read_bytes()
    archived = (folder / "heldout.csv.gz").read_bytes()
    fit = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if (sha256(raw).hexdigest() != fit["input_sha256"]
            or sha256(archived).hexdigest() != fit["artifacts_sha256"]["heldout.csv.gz"]):
        raise ValueError(f"{slug}: fitted input or held-out archive does not match the fit receipt.")
    rows = csv.DictReader(io.StringIO(gzip.decompress(archived).decode("utf-8")))
    for summary in holdout_summary(input_kinds(raw), rows):
        yield dict(eruption=slug, input_sha256=fit["input_sha256"],
                   heldout_sha256=fit["artifacts_sha256"]["heldout.csv.gz"], **summary)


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
    args = parser.parse_args()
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
