"""Compute, resume and check the registered nine-unit diffuse-field comparison."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import scipy

from .volume_diffuse import rules
from .volume_diffuse_calc import (
    HERE,
    MASKS,
    ORDERS,
    REPORTS,
    SCALES,
    SEEDS,
    SHIFTS,
    SIGNED,
    SOURCE,
    check,
    deviation,
    inputs,
    unit,
)

JOBS = {f"{scale}-{seed}": (scale, seed) for scale, seed in product(SCALES, SEEDS)}
METHODS = tuple((r.model, r.shift) for r in rules((0.0, 1.0)))
TABLES = ("repeated", "paired", "risks", "profiles", "checks")
SOURCE_STEMS = ("", "_calc", "_profiles", "_direct", "_study")


def canonical(x):
    return (
        json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()


def identity():
    return dict(
        protocol="abc78b486983fe4a6f8e7388fc970c6df4382186",
        inputs={p.name: v for p, v in SIGNED.items()},
        orders=list(ORDERS),
        scripts={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [SOURCE / f"volume_diffuse{suffix}.py" for suffix in SOURCE_STEMS]
        },
    )


def atomic_new(path, content):
    """Close and sync the file first. A competing writer must not replace a completed unit."""
    with NamedTemporaryFile(dir=path.parent, prefix=".diffuse-", delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)


def keys(name, r):
    if name == "paired":
        return r["mask"], r["truth"], r["prior"]
    if name == "checks":
        return (r["mask"],)
    triple = (r["mask"], (r["model"], r["prior"]))
    if name == "risks":
        return triple
    key = (*triple, r["truth"])
    return (*key, r["report"]) if name == "profiles" else key


def expected(name):
    parts = {
        "paired": (MASKS, (0, 1), SHIFTS),
        "checks": (MASKS,),
        "risks": (MASKS, METHODS),
        "repeated": (MASKS, METHODS, (0, 1)),
        "profiles": (MASKS, METHODS, (0, 1), REPORTS),
    }
    return set(product(*parts[name]))


def roster(data, scale, seed):
    check(set(data) == set(TABLES), "Wrong tables")
    for name, rows in data.items():
        found = set()
        for r in rows:
            key = keys(name, r)
            check(
                key not in found
                and (r["scale_km"], r["layout"], r["sites"]) == (scale, seed, MASKS[r["mask"]]),
                f"Duplicate or misplaced {name} row",
            )
            if name == "profiles":
                check(sum(r[f] for f in ("points", "upper", "lower")) == r["sites"], "Profile accounting")
            found.add(key)
        check(found == expected(name), f"Incomplete {name} roster")


def job(path, number):
    scale, seed = JOBS[number]
    record = {"job": number, "identity": identity(), "numpy": np.__version__, "scipy": scipy.__version__}
    if path.exists():
        check(not path.is_symlink(), "Unexpected link for saved unit")
        saved = json.loads(path.read_bytes())
        verify = saved.pop("sha256")
        check(sha256(canonical(saved)).hexdigest() == verify, "Stale or damaged unit")
        data = saved.pop("data")
        check(saved == record, "This unit has different code, inputs or numerical dependencies")
        roster(data, scale, seed)
        return data
    data = unit(scale, seed)
    roster(data, scale, seed)
    record.update(data=data)
    record["sha256"] = sha256(canonical(record)).hexdigest()
    atomic_new(path, canonical(record))
    return data


def render(rows):
    # The first layout alone has the additional, direct log-volume integration.
    fields = sorted({k for r in rows for k in r})
    prefix = [
        k for k in ("scale_km", "layout", "mask", "sites", "truth", "model", "prior", "report") if k in fields
    ]
    buf = StringIO()
    writer = csv.DictWriter(buf, prefix + [k for k in fields if k not in prefix], lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (format(v, ".15g") if isinstance(v, float) else v) for k, v in r.items()})
    return buf.getvalue().encode()


def compare(data, before):
    current, stored = [list(csv.reader(StringIO(raw.decode()))) for raw in (data, before)]
    check(len(current) == len(stored) and current[0] == stored[0], "Different table")
    for i, (r, s) in enumerate(zip(current[1:], stored[1:], strict=True), 2):
        for key, v, w in zip(current[0], r, s, strict=True):
            if v == w:
                continue
            if (
                not v
                or not w
                or key
                in (
                    "scale_km",
                    "layout",
                    "mask",
                    "truth",
                    "model",
                    "prior",
                    "report",
                    "sites",
                    "upper",
                    "lower",
                    "points",
                    "difference_resolved",
                )
            ):
                raise ValueError(f"Changed result in row {i}, {key} ({v}, {w})")
            tol = 1.0e-7 if "odds" in key else 1.0e-6 if "log_above" in key or "log_below" in key else 1.0e-8
            deviation(float(v), float(w), tol)


def study(work, only=None):
    inputs()
    work.mkdir(parents=True, exist_ok=True)
    names = [only] if only else list(JOBS)
    tables = {t: [] for t in TABLES}
    for name in names:
        p = work / (name + ".json")
        data = job(p, name)
        for k, rows in data.items():
            tables[k].extend(rows)
        print("Checked", name, flush=True)
    return tables


def publish(tables, destination):
    check(all(len(tables[t]) == len(JOBS) * len(expected(t)) for t in TABLES), "Incomplete comparison")
    payloads = {k + ".csv": render(v) for k, v in tables.items()}
    info = dict(
        identity=identity(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        jobs=list(JOBS),
        rows={key: len(rows) for key, rows in tables.items()},
        sha256={k: sha256(v).hexdigest() for k, v in payloads.items()},
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, body in payloads.items():
        atomic_new(destination / name, body)
    atomic_new(destination / "receipt.json", canonical(info))


def verify(tables, home=HERE):
    info = json.loads((home / "receipt.json").read_bytes())
    check(info["identity"] == identity() and info["jobs"] == list(JOBS), "Different registered comparison")
    check(set(info["sha256"]) == {name + ".csv" for name in TABLES}, "Wrong file roster")
    for name, rows in tables.items():
        file = name + ".csv"
        blob = (home / file).read_bytes()
        check(
            len(rows) == info["rows"][name] == len(JOBS) * len(expected(name))
            and sha256(blob).hexdigest() == info["sha256"][file],
            "Wrong file identity",
        )
        compare(render(rows), blob)
    print("All registered comparisons match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, required=True, help="Fresh or previously verified unit directory"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--only", choices=list(JOBS))
    group.add_argument("--output", type=Path, help="Fresh table directory")
    group.add_argument("--verify", action="store_true", help="Compare against the published tables")
    args = parser.parse_args()
    tables = study(args.work, args.only)
    if args.output:
        publish(tables, args.output)
    if args.verify:
        verify(tables)


if __name__ == "__main__":
    main()
