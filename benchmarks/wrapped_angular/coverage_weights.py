"""Which records do the point and field coverage statistics represent?

Recompute coverage on released geographic partitions with the standard library.
Historical comparison packets are read as evidence only. No model is fitted.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import io
import json
from math import isclose
from pathlib import Path

from . import wrapped_records
from .field_validation import input_kinds

ROOT = Path(__file__).resolve().parents[2]
RESULT = Path("comparisons/coverage-counts.csv")
MAIN = "wrapped-angular-covariance"
ARCHIVES = (
    "comparisons/wrapped-angular-covariance/campanian-flank/reference",
    "comparisons/wrapped-angular-covariance/chaiten-west/before",
)
LIMITS = {50: (0.25, 0.75), 95: (0.025, 0.975)}


def digest(b):
    return sha256(b).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def numbers(counts):
    """Exact fractions under equal populated folds and equal rows, respectively."""
    if any(not 0 <= k <= n for k, n in counts):
        raise ValueError("Invalid binomial counts")
    rates = [Fraction(k, n) for k, n in counts if n]
    if not rates:
        return None, None
    return sum(rates) / len(rates), Fraction(sum(k for k, _ in counts), sum(n for _, n in counts))


def compare(actual, expected, context):
    if actual is None or expected is None:
        require(actual is expected, f"{context} has different support")
    else:
        require(
            isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1.0e-11),
            f"{context} disagrees with counts",
        )


def summaries(rows, folds, plan, kinds=None):
    """Return per-block point counts. A lone minimum can be a point but never a measurement."""
    geo = {int(k.split("-")[-1]): v for k, v in plan.items() if k.startswith("geographic-")}
    require(len(geo) == len(folds) > 0 and set(geo) == {r["fold"] for r in folds}, "Geographic roster")
    events = {k: {} for k in geo}
    for r in rows:
        if r["design"] != "geographic":
            continue
        k, i = int(r["fold"]), int(r["row_id"])
        x = float(r["cdf"])
        require(
            k in events and i not in events[k] and 0 <= x <= 1, "Unknown, duplicate or invalid prediction"
        )
        kind = r["kind"]
        require(kind in ("point", "upper", "interval"), "Invalid report type")
        if kinds is not None:
            require(kind == kinds[i][0], "Field qualifier mismatch")
        events[k][i] = (kind, x)
    seen = set()
    for f in sorted(folds, key=lambda x: x["fold"]):
        k = f["fold"]
        ids = set(geo[k]["test"])
        require(
            ids == set(events[k])
            and len(ids) == f["sites"] == len(geo[k]["test"])
            and not seen & ids
            and not ids.intersection(geo[k]["train"]),
            "Wrong or overlapping held-out stations",
        )
        seen.update(ids)
        pt = {i: x for i, (kind, x) in events[k].items() if kind == "point"}
        row = dict(block=k, held_out=len(ids), points=len(pt))
        for level, (low, high) in LIMITS.items():
            inside = sum(low <= x <= high for x in pt.values())
            row[f"inside{level}"] = inside
            compare(
                Fraction(inside, len(pt)) if pt else None, f[f"coverage{level}_exact"], f"Fold {k} / {level}"
            )
        row.update(minima="", measurements="", measured_inside95="")
        if kinds is not None:
            ordinary = [x for i, x in pt.items() if not kinds[i][1]]
            row.update(
                minima=len(pt) - len(ordinary),
                measurements=len(ordinary),
                measured_inside95=sum(0.025 <= x <= 0.975 for x in ordinary),
            )
        yield row


def packet(folder):
    report = json.loads((folder / "report.json").read_bytes())
    receipt = json.loads((folder / "artifacts.json").read_bytes())
    require(report["input_sha256"] == receipt["identity"]["input_sha256"], "Different survey")
    for name in ("report.json", "partitions.json", "heldout.csv.gz", "README.md"):
        h = digest((folder / name).read_bytes())
        require(h == receipt["artifacts_sha256"][name], f"{folder}: {name} differs from the manifest")
        if name in ("partitions.json", "heldout.csv.gz"):
            require(h == report["artifacts_sha256"][name], f"{name} differs from the fit")
    return report


def cases(root):
    # A principal packet is paired to its own evidence. Never transfer row IDs
    # to an alternative edition merely because the eruption name matches.
    records = json.loads((root / "data/datasets.json").read_bytes())["datasets"]
    primary = set()
    for r in sorted(wrapped_records(records), key=lambda x: x["slug"]):
        folder = root / "eruptions" / r["slug"] / "results" / MAIN
        primary.add(folder)
        yield "principal", folder, root / "data" / r["file"]
    for folder in sorted((root / "eruptions").glob("*/results/*")):
        if folder not in primary and (folder / "artifacts.json").is_file():
            # These publications have their own measured and censored scores.
            # Preserve the complete historical wrapped denominator here.
            if folder.name in ("angular-reach+transport-trend", "angular-reach+smooth-narrow",
                               "angular-reach+gap-thinning", "angular-reach+regional-flanks",
                               "steered-phase-shapes"):
                identity = json.loads((folder / "artifacts.json").read_bytes())["identity"]
                require(identity.get("model") == folder.name, "Wrong single-field publication edition")
                continue
            require(folder.name != MAIN, "Unregistered principal packet")
            yield "alternative", folder, None
    for rel in ARCHIVES:
        yield "historical", root / rel, None


def audit(root=ROOT):
    measured = {}
    with (root / "comparisons/field-validation.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["design"] == "geographic":
                key = (r["eruption"], r["fold"])
                require(key not in measured, "Duplicate measurement fold")
                measured[key] = r
    results = []
    for role, folder, source in cases(root):
        report = packet(folder)
        val = report["validation"]["geographic"]
        kinds = None
        if source is not None:
            raw = source.read_bytes()
            require(digest(raw) == report["input_sha256"], "Wrong survey edition")
            kinds = input_kinds(raw)
        plan = json.loads((folder / "partitions.json").read_bytes())
        with gzip.open(folder / "heldout.csv.gz", "rt", encoding="utf-8", newline="") as f:
            blocks = list(summaries(csv.DictReader(f), val["folds"], plan, kinds))
        key = dict(
            edition=role,
            packet=folder.relative_to(root).as_posix(),
            input_sha256=report["input_sha256"],
            heldout_sha256=report["artifacts_sha256"]["heldout.csv.gz"],
        )
        for r in blocks:
            results.append({**key, **r})
        point95 = None
        for level in LIMITS:
            equal, pooled = numbers([(r[f"inside{level}"], r["points"]) for r in blocks])
            compare(equal, val[f"coverage{level}_exact"], f"{folder} / {level}")
            if level == 95:
                point95 = equal, pooled
        ordinary = (None, None)
        if kinds is not None:
            ordinary = numbers([(r["measured_inside95"], r["measurements"]) for r in blocks])
            for label, portion in [(str(r["block"]), [r]) for r in blocks] + [("mean", blocks)]:
                v = measured.pop((folder.parents[1].name, label))
                require(
                    v["heldout_sha256"] == key["heldout_sha256"] and v["input_sha256"] == key["input_sha256"],
                    "Field score identity differs",
                )
                for name, vname in [
                    ("measurements", "measured"),
                    ("minima", "minima"),
                    ("held_out", "held_out"),
                ]:
                    require(sum(r[name] for r in portion) == int(v[vname]), "Field score count differs")
                rate = numbers([(r["measured_inside95"], r["measurements"]) for r in portion])[0]
                compare(rate, v["measured_coverage95"] or None, "Measurement coverage")
        total = {
            field: sum(r[field] for r in blocks) if blocks[0][field] != "" else ""
            for field in blocks[0]
            if field != "block"
        }

        def show(x):
            return "" if x is None else format(float(x), ".14g")

        results.append(
            {
                **key,
                "block": "all",
                **total,
                "point_blocks": sum(r["points"] > 0 for r in blocks),
                "point_equal_block95": show(point95[0]),
                "point_equal_row95": show(point95[1]),
                "measurement_blocks": sum(r["measurements"] > 0 for r in blocks) if kinds is not None else "",
                "measurement_equal_block95": show(ordinary[0]),
                "measurement_equal_row95": show(ordinary[1]),
            }
        )
    require(not measured, "Unmatched field scores")
    return results


def render(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[-1]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def check_pages(root, rows):
    """Current reading copies describe the archived statistic. Historical originals stay frozen."""
    for row in rows:
        if row["block"] != "all" or row["edition"] == "historical":
            continue
        path = root / row["packet"]
        page = (path / "README.md").read_text(encoding="utf-8")
        coverage = json.loads((path / "report.json").read_bytes())["validation"]["geographic"][
            "coverage95_exact"
        ]
        require("of held-out point records." not in page, "Ambiguous weighting")
        if coverage is not None:
            require(
                f"mean coverage is {coverage:.1%} for held-out point records" in page
                and "Each geographic block with point records has equal weight" in page,
                f"{path}: check coverage interpretation",
            )
        else:
            require("mean coverage" not in page, "Empty point coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--verify", action="store_true")
    dest.add_argument("--output", type=Path, help="A new CSV file")
    args = parser.parse_args()
    rows = audit()
    data = render(rows)
    if args.verify:
        check_pages(ROOT, rows)
        require(data == (ROOT / RESULT).read_bytes(), "Coverage counts changed")
    else:
        with args.output.open("xb") as f:
            f.write(data)
    print(
        sum(r["block"] == "all" for r in rows),
        "packets and",
        sum(r["block"] != "all" for r in rows),
        "geographic blocks",
    )


if __name__ == "__main__":
    main()
