"""Reconstruct wrapped validation membership from audited inputs before intervening.

Only public identities, masks and registered inputs enter this study. Folds are
compared by CSV row ID, not by an incidental canonical array position.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log
from pathlib import Path

import numpy as np

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets, data_directory
from src.empirical_isopach.core.validation import InsufficientNestedSupport
from src.empirical_isopach.models.wrapped_angular import validation as rules

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/fold-independence"
REGISTRY = "7681033c0780abcdc6ccd46cdfef8c22eae2fb8da9163bd6d33d1513122a050a"
PLAN = "aa003d03a5132621805e9f07905ef0b7ea01d1f7889b1c8ca76514fd345b9c23"
DESIGNS = ("geographic", "quadrants", "distal")
CHANGES = ("half", "double", "type")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def population():
    require(digest(STUDY / "PLAN.md") == PLAN, "Changed design")
    require(digest(data_directory() / "datasets.json") == REGISTRY, "Use the study registry")
    require(rules.DESIGNS == DESIGNS, "Changed designs")
    records = datasets()
    require(len({r["slug"] for r in records}) == len(records) == 31, "Survey count")
    require(not any(r.get("validation_design") for r in records), "Reassess sparse fallback")
    return {r["slug"]: r["path"] for r in records}


def kind(data, i):
    if data.reported_minimum[i]:
        return "minimum"
    if data.interval[i]:
        return "interval"
    if data.censored[i]:
        return "lower" if data.lower_censored[i] else "upper"
    return "measurement"


def intervention(data, i, change):
    # Change one record, then restore CSV order before the canonical sort.
    d = data.subset(np.arange(len(data.xy)))
    if change in ("half", "double"):
        delta = log(2) if change == "double" else -log(2)
        d.log_value[i] += delta
        if d.interval[i]:
            d.interval_log_upper[i] += delta
    elif change == "type":
        d.censored[i] = not d.censored[i]
        d.reported_minimum[i] = False
        d.lower_censored[i] = False
        d.interval_log_upper[i] = np.nan
    else:
        raise ValueError(change)
    return d.subset(np.argsort(d.row_ids)).canonical()


def ids(part):
    return frozenset(map(int, part.row_ids)) if part is not None else frozenset()


@dataclass(frozen=True)
class Block:
    train: frozenset
    test: frozenset

    @property
    def available(self):
        return bool(self.train and self.test)


@dataclass
class Sample:
    fraction: float | None
    buffer: float | None
    blocks: dict

    def available(self):
        return {k: v for k, v in self.blocks.items() if v.available}


def actual(data, meta, path):
    try:
        buffer, plan = rules.buffer_plan(data, meta, path)
    except InsufficientNestedSupport:
        return Sample(None, None, {})
    require("design" not in plan, "Unexpected sparse support")
    blocks = {}
    for name in DESIGNS:
        for k, train, test in rules.partitions(data, meta, path, name):
            item = Block(ids(train), ids(test))
            require(not item.train & item.test, "Reused row")
            blocks[f"{name}-{k}"] = item
    return Sample(plan["attempts"][-1]["fraction"], buffer, blocks)


def check_original(slug, path):
    data, meta = audited_data(path)
    require(len(ids(data)) == len(data.xy), "Duplicated row ID")
    base = ROOT / "eruptions" / slug / "results/wrapped-angular-covariance"
    manifest = json.loads((base / "artifacts.json").read_bytes())
    source = base / "partitions.json"
    require(
        digest(source) == manifest["artifacts_sha256"]["partitions.json"], "Changed archived split " + slug
    )
    require(meta["input_sha256"] == manifest["identity"]["input_sha256"], "Changed input " + slug)
    archived = {
        key: Block(frozenset(x["train"]), frozenset(x["test"]))
        for key, x in json.loads(source.read_bytes()).items()
    }
    sample = actual(data, meta, path)
    require(sample.available() == archived, "Production and archived splits differ for " + slug)
    for name in DESIGNS[:2]:
        held = Counter(i for k, b in sample.blocks.items() if k.startswith(name + "-") for i in b.test)
        require(held == Counter(map(int, data.row_ids)), name + " partition incomplete " + slug)
    summary = dict(
        slug=slug,
        rows=len(data.xy),
        input_sha256=meta["input_sha256"],
        reported_sha256=meta.get("reported_source_sha256"),
        split_sha256=digest(source),
        fraction=sample.fraction,
        buffer_km=sample.buffer,
        available=len(archived),
        counts=dict(Counter(kind(data, i) for i in range(len(data.xy)))),
    )
    return data, meta, sample, summary


if __name__ == "__main__":
    for slug, path in population().items():
        print(json.dumps(check_original(slug, path)[-1], sort_keys=True), flush=True)
