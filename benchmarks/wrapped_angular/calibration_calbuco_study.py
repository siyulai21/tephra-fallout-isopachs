"""Replay the Calbuco source ledger. This module does not call a fitting engine."""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

from .calibration_calbuco_ledger import station_rows
from .calibration_calbuco_positions import geometry
from .calibration_calbuco_public import release, verify_public
from .calibration_calbuco_sources import (
    EXTERNAL, FROZEN, MEMBERS, PIN, REFERENCE, ROOT, STUDY, Row, catalogue, digest,
    previous, require, workbooks,
)

RELEASE = ROOT / STUDY / "ledger"
FILES = ("stations.csv", "companion.csv", "decisions.csv", "alternatives.csv",
         "map-only.csv", "support.csv", "close.csv", "opposites.csv")
# Fingerprints of the four decision tables after dropping raw workbook fields.
FIRST = {
    "stations.csv": "ee3726debcfc4b49d26e8cc1a18bbec1763128ca1f7b714ae218ff029ce33cad",
    "companion.csv": "be94660bec7baeca47344493463601454f7df930c2f363b8481b6b72b76d600f",
    "decisions.csv": "86293c0f057f6dbf2e57ce1b4ca75266c7320c33a575f3add6ef3559819409a5",
    "alternatives.csv": "4d81772a55e2b16c4a0c8d54e8507666a3676a9edf1ec839df266276e07c651b",
}


def encoded(rows: list[Row]) -> bytes:
    out = io.StringIO(newline="")
    cols = list(rows[0])
    require(all(list(r) == cols and None not in r.values() for r in rows), "Table schema")
    writer = csv.DictWriter(out, cols, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def build(prior_root: Path, directory: Path) -> dict[str, bytes]:
    catalogue()
    s3, locs, grains = workbooks(directory)
    legacy = previous(prior_root)
    tables = station_rows(s3, locs, grains, legacy)
    geo, selection = geometry(tables, locs, legacy)
    tables = release(tables | geo, selection)
    files = {name: encoded(rows) for name, rows in tables.items()}
    require({p: digest(files[p]) for p in FIRST} == FIRST, "First station comparison changed")
    require(tuple(files) == FILES, "Unexpected output")
    options = tables["decisions.csv"]
    counts = Counter(x["candidate_kind"] for x in options if x["candidate_kind"] != "omit")
    counts.update(x["Kind"] for x in legacy.accepted if not x["EvidenceID"].startswith("V-"))
    require(counts == {"measurement": 123, "interval": 50, "upper": 6, "lower": 4},
            "Combined sensitivity")
    report = dict(
        attribution="Contains data supplied by UKRI.", revision=FROZEN,
        reference_revision=REFERENCE, external_sha256=EXTERNAL,
        input_sha256={str(p): x for p, x in PIN.items()}, post_data_sha256=MEMBERS,
        output_sha256={p: digest(x) for p, x in files.items()},
        n={name: len(rows) for name, rows in tables.items()}, positions=selection,
        comparisons=Counter(x["feed_vs_s3"] for x in tables["stations.csv"]),
        dates=Counter(x["date_group"] for x in tables["stations.csv"]),
        links=Counter(x["link"] for x in tables["companion.csv"]),
        map_only=Counter(x["evidence"] for x in tables["map-only.csv"]),
        candidate_v=Counter(x["candidate_kind"] for x in options),
        candidate_all=counts, omitted=Counter(x["omit_reason"] for x in options if x["omit_reason"]),
    )
    files["checks.json"] = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    return files


def receipt(directory: Path) -> None:
    """Check released CSVs against the recorded hashes even without the historical input."""
    catalogue()
    report = json.loads((directory / "checks.json").read_bytes())
    checks = {p: digest((directory / p).read_bytes()) for p in FILES}
    require(report["revision"] == FROZEN and
            report["reference_revision"] == REFERENCE and report["external_sha256"] == EXTERNAL and
            report["input_sha256"] == {str(p): x for p, x in PIN.items()} and
            report["post_data_sha256"] == MEMBERS and checks == report["output_sha256"] and
            all(checks[k] == v for k, v in FIRST.items()), "Release digest mismatch")


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    modes = args.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path, help="Generate a new, absent directory")
    modes.add_argument("--verify", action="store_true",
                       help="Public checks, plus complete regeneration if --workbooks supplied")
    modes.add_argument("--receipt", action="store_true", help="Only check the released hashes")
    args.add_argument("--prior-root", type=Path, default=ROOT,
                      help="Historical root containing data/ at " + FROZEN)
    args.add_argument("--workbooks", type=Path,
                      help="External directory with authorized s3.xlsx and locations-grains.xlsx")
    opt = args.parse_args(argv)
    if opt.receipt:
        if opt.workbooks:
            args.error("Use --verify with --workbooks for a source comparison")
        receipt(RELEASE)
        print("Calbuco ledger receipt verified. No source replay.")
        return
    if opt.verify:
        receipt(RELEASE)
        tables = {p: list(csv.DictReader(io.StringIO((RELEASE / p).read_text(encoding="utf-8"))))
                  for p in FILES}
        verify_public(tables, previous(opt.prior_root))
        print("Calbuco public decisions and selection checked with the recorded annotations.")
        if not opt.workbooks:
            print("Original workbooks not checked. Add --workbooks for complete source replay.")
            return
        files = build(opt.prior_root, opt.workbooks)
        for p, data in files.items():
            require((RELEASE / p).read_bytes() == data, f"Regeneration mismatch in {p}")
        print("Calbuco source replay verified", digest(files["checks.json"]))
    else:
        if not opt.workbooks:
            args.error("Generating the ledger requires --workbooks")
        files = build(opt.prior_root, opt.workbooks)
        opt.output.mkdir(parents=True, exist_ok=False)
        for p, data in files.items():
            with (opt.output / p).open("xb") as stream:
                stream.write(data)
        receipt(opt.output)
        print("Calbuco ledger written", digest(files["checks.json"]))


if __name__ == "__main__":
    main()
