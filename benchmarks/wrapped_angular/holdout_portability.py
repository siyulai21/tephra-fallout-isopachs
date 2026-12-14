"""Compare the complete second-environment replay to the first.

No tolerance on membership, point support or fallback choice. This script
compares sealed outputs. The direct experiment and the independent reduction
run as separate commands using the relevant native software stack.
"""

from argparse import ArgumentParser
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from . import holdout_receipts as r

require = r.require
SECOND = r.STUDY / "python311"
TABLES = ("surveys.csv", "collective.csv", "designs.csv")


def normalized(blob):
    return (json.dumps(blob, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def pair(first, second):
    """The only permitted raw difference is a tiny change in buffer length."""
    distances = []
    canonical = []
    for run in (first, second):
        identity = run["identity"].copy()
        km = identity.pop("buffer_km")
        require(type(km) is float and isfinite(km) and km > 0, "Invalid buffer")
        distances.append(Decimal(str(km)))
        canonical.append(normalized({**run, "identity": identity}))
    require(canonical[0] == canonical[1], "Different response in replay of " + first["identity"]["slug"])
    d = distances[1] - distances[0]
    require(abs(d) <= Decimal("1e-9"), "Buffer discrepancy above one micrometre")
    return [*distances, d]


def compare(cases, results):
    primary = json.loads(r.checked(r.STUDY / "evidence.json", r.FIRST))
    other_file = (results / "evidence.json").read_bytes()
    other = json.loads(other_file)
    require(normalized(other) == other_file, "Unexpected second reduction format")
    slugs = list(primary["surveys"])
    require(set(other["surveys"]) == set(slugs), "Different survey roster")
    require({p.stem for p in cases.glob("*.json")} == set(slugs), "Incomplete second run")
    for table in TABLES:
        require(
            (r.STUDY / table).read_bytes() == (results / table).read_bytes(), "Different reduction " + table
        )
    sink = StringIO()
    writer = csv.writer(sink, lineterminator="\n")
    writer.writerow(["survey", "primary_km", "repeat_km", "difference_km", "primary_sha256", "repeat_sha256"])
    deltas = {}
    for slug in slugs:
        a = primary["surveys"][slug]
        b = other["surveys"][slug]
        name = slug + ".json"
        f = r.receipt(r.STUDY / "cases" / name, a["receipt"])
        g = r.receipt(cases / name, b["receipt"])
        values = pair(f, g)
        writer.writerow([slug, *values, a["receipt"], b["receipt"]])
        deltas[slug] = values[2]
        # Compare all joint interventions, groups, exact line numbers and
        # methods after validating BOTH hashes. The documents in Git never change.
        a.pop("receipt")
        b.pop("receipt")
    require(normalized(primary) == normalized(other), "Different geometry or collective response")
    total = sum(v != 0 for v in deltas.values())
    peak = max(deltas, key=lambda k: abs(deltas[k]))
    print(
        f"{len(slugs)} paired surveys, {total} nonzero distance differences, largest at {peak} ({deltas[peak]:+} km)"
    )
    print("Checks passed for individual responses, group support, membership changes and all three tables")
    print("Second reduction SHA-256", sha256(other_file).hexdigest())
    return sink.getvalue().encode()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=SECOND / "cases")
    p.add_argument("--results", type=Path, default=SECOND)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--write-new", type=Path)
    group.add_argument(
        "--compare-only", action="store_true", help="Check another replay, whose distances may differ"
    )
    args = p.parse_args()
    r.recount()
    content = compare(args.cases, args.results)
    if args.write_new:
        with args.write_new.open("xb") as f:
            f.write(content)
    elif not args.compare_only:
        require(content == (r.STUDY / "portability.csv").read_bytes(), "Different distance record")


if __name__ == "__main__":
    main()
