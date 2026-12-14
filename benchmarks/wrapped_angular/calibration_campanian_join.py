"""Join the signed Campanian source inventory to historical geographic residuals."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from fractions import Fraction
from gzip import decompress
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isfinite, log
from pathlib import Path

from . import calibration_campanian_sources as sources
from .calibration_campanian_sources import require

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "comparisons/wrapped-angular-covariance/calibration"
LEDGER = BASE / "campanian/records.csv"
REPORTS = BASE / "distal/reports.csv.gz"
SOURCE_ID = "55ba4d3e8b638e3d2c6f7f982193bb75d7794581b07745fa6502d19224638151"
FORECAST_ID = "c462b980a4c4189e79092e931bc2ede5351cb803a098f645b22da695e6ca35e0"
SLUG = "campanian-ignimbrite"
PARTITIONS = ("trace", "setting", "quantity", "review_group", "doi_cluster")
TOLERANCE = 1.e-9


def frozen(root):
    data, audit = (sources.read_table(root, p) for p in (sources.FITTING, sources.LOCALITIES))
    source = LEDGER.read_bytes()
    require(sha256(source).hexdigest() == SOURCE_ID, "Source classification changed")
    records = sources.decisions(sources.eligible(data), audit)
    require(sources.manifest(records) == source, "Historical reconstruction changed")
    packet = REPORTS.read_bytes()
    require(sha256(packet).hexdigest() == FORECAST_ID, "Historical geographic predictions changed")
    archive = list(DictReader(StringIO(decompress(packet).decode())))
    indices = {(r["eruption"], int(r["row_id"])) for r in archive}
    require(len(archive) == len(indices) == 3718, "Missing or repeated forecasts")
    predictions = {int(r["row_id"]): r for r in archive if r["eruption"] == SLUG}
    require(set(predictions) == set(range(2, 222)) and len(data) == 220, "Changed case roster")
    require({int(r["fold"]) for r in predictions.values()} == {0, 1, 2, 3}, "Changed folds")
    return records, data, predictions


def tail(q):
    return int(q > .975) - int(q < .025)


def observation(point, report):
    require(point["Kind"] == "measurement" and not point["Reported_lower_limit_cm"], "Not a measurement")
    value, median = float(report["report_cm"]), float(report["bed_median_cm"])
    require(value == float(point["Thickness"]) and 0 < value < float("inf")
            and 0 < median < float("inf"), "Wrong observation or median")
    ratio = log(median) - log(value)
    require(abs(ratio - float(report["log_ratio_at_report"])) <= 1.e-12, "Log ratio changed")
    radius, edge = float(report["radius_km"]), float(report["max_train_km"])
    require(0 <= radius < float("inf") and 0 < edge < float("inf"), "Invalid radii")
    radial = "far" if radius > 1.25*edge else "near" if radius > edge else "rim" if radius > .8*edge else "inner"
    require(radial == report["radial"], "Invalid radius class")
    q = float(report["cdf"])
    require(q == float(report["cdf_lower"]) == float(report["cdf_upper"]) and 0 <= q <= 1, "Invalid point CDF")
    ambiguous = tail(max(0., q-TOLERANCE)) != tail(min(1., q+TOLERANCE))
    return dict(fold=int(report["fold"]), distal=int(radius > edge), cdf=q, high=int(tail(q) == 1),
                low=int(tail(q) == -1), ambiguous=int(ambiguous), log_ratio=ratio)


def crosswalk(records, data, predictions):
    index = {r["evidence_id"]: r for r in records}
    codes = [p["EvidenceID"] for p in data]
    require(len(index) == len(records) and len(set(codes)) == len(data), "Repeated ID")
    require(set(predictions) == set(range(2, 2+len(data))), "Unmatched forecast rows")
    aliases = {a for r in records for a in r["aliases"].split("|") if a}
    require(not aliases.intersection(codes), "A suppressed alias re-entered")
    rows = []
    for i, point in enumerate(data, 2):
        pred = predictions[i]
        kind = {"measurement": "minimum" if point["Reported_lower_limit_cm"] else "measurement",
                "upper_limit": "upper", "interval": "interval"}.get(point["Kind"])
        require(kind and kind == pred["kind"] and int(pred["row_id"]) == i, "Report class or index mismatch")
        code = point["EvidenceID"]
        require((code in index) == (kind == "measurement"), "Source roster mismatch")
        if code in index:
            source = index[code]
            fields = {k: source[k] for k in ("evidence_id", *PARTITIONS, "site_bed")}
            rows.append(dict(**fields, row_id=i, **observation(point, pred)))
    require(len(rows) == len(records), "Unmatched source labels")
    return sorted(rows, key=lambda r: r["evidence_id"])


def metrics(rows):
    n = len(rows)
    high, low = (sum(r[k] for r in rows) for k in ("high", "low"))
    log_sum = fsum(r["log_ratio"] for r in rows)
    require(isfinite(log_sum), "Nonfinite aggregate")
    return dict(count=n, folds=len({r["fold"] for r in rows}), clusters=len({r["doi_cluster"] for r in rows}),
                high=high, low=low, covered=n-high-low, ambiguous=sum(r["ambiguous"] for r in rows),
                imbalance=high-low, fraction=float(Fraction(high-low, n)) if n else None,
                mean_log_ratio=log_sum/n if n else None)


def groups(rows):
    named = [r for r in rows if r["trace"] == "named"]
    beds = [r for r in named if r["site_bed"]]
    yield "total", "all", rows
    for column in PARTITIONS:
        for value in sorted({r[column] for r in rows}):
            yield column, value, [r for r in rows if r[column] == value]
    yield "named_subset", "site-bed", beds
    yield "named_subset", "other", [r for r in named if not r["site_bed"]]
    for setting in sorted({r["setting"] for r in rows}):
        yield "site_bed_setting", setting, [r for r in beds if r["setting"] == setting]


def tabulate(rows):
    result = []
    for partition, group, cohort in groups(rows):
        for distal in (1, 0):
            selected = [r for r in cohort if r["distal"] == distal]
            result.append(dict(partition=partition, group=group, source_count=len(cohort),
                               distal=distal, **metrics(selected)))
    return result


def omissions(rows):
    def weighted(summary):
        return (summary["mean_log_ratio"] or 0.) * summary["count"]

    clusters = sorted({r["doi_cluster"] for r in rows})
    result = []
    for category in ("all", "named", "site-bed"):
        pool = [r for r in rows if r["distal"] and
                (category == "all" or category == "named" and r["trace"] == "named"
                 or category == "site-bed" and r["site_bed"])]
        base = metrics(pool)
        for omit in clusters:
            removed = [r for r in pool if r["doi_cluster"] == omit]
            retained = [r for r in pool if r["doi_cluster"] != omit]
            summary = metrics(retained)
            excluded = metrics(removed)
            for key in ("count", "high", "low", "covered", "ambiguous", "imbalance", "clusters"):
                require(summary[key] == base[key] - excluded[key], "Deletion identity failed")
            require(abs(weighted(summary) + weighted(excluded) - weighted(base)) <= 1.e-12, "Changed log sum")
            result.append(dict(category=category, omit=omit, removed=len(removed), **summary))
    return result


def independently_check(rows, data, predictions, summaries):
    """Recount every cell by original evidence ID and two direct CDF tests."""
    original = {r["EvidenceID"]: predictions[i] for i, r in enumerate(data, 2)
                if r["Kind"] == "measurement" and r["Reported_lower_limit_cm"] == ""}
    outside = {i for i, p in original.items() if p["radial"] in ("far", "near")}
    high = {i for i, p in original.items() if float(p["cdf"]) > .975}
    low = {i for i, p in original.items() if float(p["cdf"]) < .025}
    require((len(original), len(outside), len(outside & high), len(outside & low)) == (142, 21, 20, 0),
            "Known tail counts changed")
    labels = {r["evidence_id"]: r for r in rows}
    require(set(original) == set(labels), "Different eligible records")
    require({i for i, r in labels.items() if r["high"]} == high and
            {i for i, r in labels.items() if r["low"]} == low and
            {i for i, r in labels.items() if r["distal"]} == outside, "Crosswalk decision changed")
    # Count overlapping subgroups independently of the aggregation loop.
    expected = Counter()
    for code, record in labels.items():
        keys = [("total", "all"), *((k, record[k]) for k in PARTITIONS)]
        if record["site_bed"]:
            keys.extend([("named_subset", "site-bed"), ("site_bed_setting", record["setting"])])
        elif record["trace"] == "named":
            keys.append(("named_subset", "other"))
        for key in keys:
            for metric, active in (("count", True), ("high", code in high), ("low", code in low)):
                expected[key, int(code in outside), metric] += int(active)
    received = Counter()
    for cell in summaries:
        key = (cell["partition"], cell["group"]), cell["distal"]
        for metric in ("count", "high", "low"):
            require((*key, metric) not in received, "Duplicate subgroup")
            received[(*key, metric)] = cell[metric]
    require(received == expected, "Different subgroup counts")


def csv_bytes(rows):
    out = StringIO()
    writer = DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def run(root, output, verify):
    records, data, forecasts = frozen(root)
    rows = crosswalk(records, data, forecasts)
    profiles, deletions = tabulate(rows), omissions(rows)
    independently_check(rows, data, forecasts, profiles)
    require(len(deletions) == 39, "Missing citation sensitivity")
    tables = {"crosswalk.csv": csv_bytes(rows), "groups.csv": csv_bytes(profiles),
              "deletions.csv": csv_bytes(deletions)}
    metadata = dict(edition=sources.REVISION, source_sha256=SOURCE_ID, report_sha256=FORECAST_ID,
                    program_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    outputs={k: sha256(v).hexdigest() for k, v in tables.items()})
    tables["receipt.json"] = (json.dumps(metadata, indent=2, sort_keys=True)+"\n").encode()
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
        require(all(not (output / name).exists() for name in tables), "Use a fresh destination")
    for name, payload in tables.items():
        path = output / name
        if not verify:
            with path.open("xb") as f:
                f.write(payload)
        require(path.read_bytes() == payload, f"Replay disagrees for {name}")
    print(f"Verified 142 sources, {len(profiles)} cells and {len(deletions)} deletions.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Historical source directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output, args.verify)
