"""Build and replay the historical signed-tail study without fitting a model."""

import argparse
import csv
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path

from .calibration_distal import require
from .calibration_distal_checks import (
    diagnostics, independent_measurements, network, reconcile, verify_deletions,
)
from .calibration_distal_inputs import CATALOGUE, EDITION, REFERENCES, extract, inventory, records, signed
from .calibration_distal_support import matched
from .calibration_distal_weights import primary


SOURCES = ("calibration_distal", "calibration_distal_inputs", "calibration_distal_checks",
           "calibration_distal_weights", "calibration_distal_support", "calibration_distal_report",
           "field_validation")
LARGE = ("reports", "cells", "profiles", "omissions", "contrast-omissions")
TEXT = {"eruption", "named", "broad", "kind", "radial", "status", "fold_passed", "fit_passed"}
INTS = {"fold", "row_id", "angular_support", "measured_support", "underflow"}


def digest(body):
    return sha256(body).hexdigest()


def protocol():
    return dict(edition=EDITION, catalogue=CATALOGUE, references=REFERENCES,
                sources={s+".py": digest(Path(__file__).with_name(s+".py").read_bytes()) for s in SOURCES})


def encode(rows):
    """Preserve the exact float round trip, including probabilities near ties."""
    results = StringIO(newline="")
    fields = tuple(rows[0])
    writer = csv.DictWriter(results, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(tuple(row) == fields, "Inconsistent record layout")
        writer.writerow(row)
    return results.getvalue().encode()


def compress(data):
    stream = BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as archive:
        archive.write(data)
    return stream.getvalue()


def read_inputs(body, folds=False):
    def parse(k, v):
        if v == "":
            return None
        if k in TEXT:
            return v
        if (folds and k != "max_train_km") or k in INTS:
            return int(v)
        return float(v)

    rows = [{k: parse(k, v) for k, v in r.items()} for r in records(body)]
    require(encode(rows) == body, "Different typed archive on round trip")
    if folds:
        # These are reconstructed from the fixed external ledgers on every replay.
        for r in rows:
            for key in ("beyond", "beyond_measured", "status", "fold_passed", "fit_passed"):
                del r[key]
    return rows


def calculate(sites, masks, sources):
    _, named, broad, _, _ = sources
    folds = reconcile(sites, masks, sources)
    known = independent_measurements(sites)
    tables = primary(sites)
    verify_deletions(tables, known, named)
    tables.update(matched(sites))
    require(len(tables["summaries"]) == 48 and len(tables["contrasts"]) == 144
            and len(tables["cells"]) == 7424, "Incomplete set of distal outcomes")
    return dict(reports=sites, folds=folds, systems=network(named, broad), checks=diagnostics(sites, masks),
                **tables)


def artifact(output, name):
    return output/(name+(".csv.gz" if name in LARGE else ".csv"))


def report(output, root=None):
    """Validate the entire historical edition, or replay only the compact archived ledgers."""
    receipt = output/"receipt.json"
    creating = root is not None
    signature = protocol()
    sources = inventory()
    if creating:
        sites, masks = extract(root, sources)
    else:
        previous = json.loads(receipt.read_text())
        require(previous["protocol"] == signature, "Different protocol or source digests")
        data = {}
        for label in ("reports", "folds"):
            path = artifact(output, label)
            data[label] = signed(path, previous["files"][path.name])
        sites = read_inputs(gzip.decompress(data["reports"]))
        masks = read_inputs(data["folds"], folds=True)
    tables = calculate(sites, masks, sources)
    files = {}
    if creating:
        output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = artifact(output, name)
        body = encode(table)
        if creating:
            path.write_bytes(compress(body) if name in LARGE else body)
        saved = path.read_bytes()
        files[path.name] = digest(saved)
        require((gzip.decompress(saved) if name in LARGE else saved) == body, f"Different distal table {name}")
    require(protocol() == signature, "Changed source during calculation")
    current = dict(protocol=signature, files=files, lengths={k: len(v) for k, v in tables.items()})
    if creating:
        receipt.write_text(json.dumps(current, indent=2, sort_keys=True)+"\n")
    require(current == json.loads(receipt.read_text()), "Different historical signatures")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--root", type=Path, help="Extracted 61df518 reference with forecasts and partitions")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tables = report(args.output, args.root)
    print(f"Verified {len(tables['reports'])} historical rows, {len(tables['folds'])} geographic folds, "
          f"{len(tables['cells'])} support cells including empty and sensitivity cells")


if __name__ == "__main__":
    main()
