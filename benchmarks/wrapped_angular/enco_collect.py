"""Combine completed numerical study runs without changing precision or rerunning fits."""

import argparse
from pathlib import Path

import pandas as pd


def merge(source, entries):
    """Require a unique receipt for every named computation, independent of order."""
    tables = []
    for slug, name in entries:
        paths = [p / name for p in source if (p / name).is_file()]
        if len(paths) != 1:
            raise ValueError(f"Found {len(paths)} files for {name}")
        data = pd.read_csv(paths[0], dtype=str, keep_default_na=False)
        if not len(data) or set(data.slug) != {slug}:
            raise ValueError(f"Inconsistent case receipt at {name}")
        tables.append(data)
    return pd.concat(tables, ignore_index=True)


def write_receipts(output, receipts):
    output.mkdir(parents=True, exist_ok=True)
    for suffix, table in receipts.items():
        table.to_csv(output / (suffix+".csv"), index=False)


def conditioning(source, output, *, extension=False):
    from .enco_ep_benchmark import EXTENSION, PRIMARY, REGIONS, SIZES
    from .enco_ep_pairs import PAIRED

    slugs = EXTENSION if extension else PRIMARY
    receipts = {}
    for suffix in ("groups", "blocks", "posterior", "pairs", "backend-groups", "backend-posteriors"):
        if suffix == "pairs" and extension:
            continue
        cases = PAIRED if suffix == "pairs" else slugs
        entries = [(s, s+"-"+suffix+".csv") for s in cases]
        receipts[suffix] = merge(source, entries)
    replay = receipts["posterior"]
    if tuple(replay.slug) != slugs:
        raise ValueError("Require one posterior receipt per case")
    mismatches = replay[replay.changed_assignments.astype(int) > 0]
    if len(mismatches):
        entries = [(s, s+"-labels.csv") for s in mismatches.slug]
        receipts["labels"] = merge(source, entries)
    elif (output / "labels.csv").exists():
        raise ValueError("A previous label trace exists. Use a fresh results directory.")
    # A fresh replay can change the posterior byte digest. Never combine
    # measurements from two different posterior files in the same analysis.
    identity = ["input_sha256", "posterior_sha256", "mode", "rows", "intervals", "upper_only"]
    for name, table in receipts.items():
        targets = replay.set_index("slug").loc[table.slug, identity]
        if not table[identity].equals(targets.reset_index(drop=True)):
            raise ValueError(f"Inconsistent survey or posterior digest in {name}")
    for slug in slugs:
        for key, column, expected in (("groups", "requested", SIZES), ("backend-groups", "requested", SIZES),
                                      ("blocks", "region", REGIONS)):
            table = receipts[key]
            if list(table.loc[table.slug == slug, column]) != list(map(str, expected)):
                raise ValueError(f"Incomplete {key} for {slug}")
        production = receipts["backend-posteriors"]
        controls = list(production.loc[production.slug == slug, "control"])
        if controls not in (["prototype"], ["prototype", "reference"]) or (
                slug in ("calbuco-2015", *EXTENSION) and "reference" not in controls):
            raise ValueError(f"Missing or duplicated full-solver controls for {slug}")
        count = int(replay.loc[replay.slug == slug, "changed_assignments"].item())
        if count and (receipts["labels"].slug == slug).sum() != count:
            raise ValueError(f"Incomplete label trace for {slug}")
        if not extension and slug in PAIRED:
            pairs = receipts["pairs"]
            if list(pairs.loc[pairs.slug == slug, "repeat"]) != ["1", "2", "3"]:
                raise ValueError(f"Incomplete paired repetitions for {slug}")
    write_receipts(output, receipts)


def tilt(source, output):
    from .enco_censored import CANDIDATES, CASES, CONTROLS

    receipts = {}
    for suffix in ("bounds", "bands"):
        entries = [(s, s+"-"+mode+"-"+suffix+".csv")
                   for s in CASES+CONTROLS for mode in ("archived", *CANDIDATES)]
        receipts[suffix] = merge(source, entries)
    write_receipts(output, receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("conditioning", "chaiten-control", "tilt"))
    parser.add_argument("--source", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.study == "tilt":
        tilt(args.source, args.output)
    else:
        conditioning(args.source, args.output, extension=args.study == "chaiten-control")


if __name__ == "__main__":
    main()
