"""Paired model evaluation on the catalogue's buffered holdout designs."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.audit import audited_data
from ..core.catalog import datasets
from ..core.numerics import using_numerics
from . import Model
from .wrapped_angular.validation import DESIGNS, partitions

KINDS = ("measured", "minimum", "upper", "interval")
METRICS = [k + "_nll" for k in KINDS] + ["coverage50", "coverage95"]


def scores(field, test):
    """Separate densities, event probabilities and measured-only central coverage."""
    bed = field.distribution(test.xy, noise=True, log_sd=test.log_sd)
    loss = -bed.score(test.reported_bounds())
    cdf = bed.cdf(test.log_value)
    if not np.isfinite(loss).all() or not np.isfinite(cdf).all():
        raise ArithmeticError("Nonfinite held-out prediction")
    measured = ~test.censored & ~test.reported_minimum
    masks = (measured, test.reported_minimum, test.censored & ~test.lower_censored, test.interval)
    if not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("Each held-out row must have one supported observation kind")
    result = {}
    for kind, mask in zip(KINDS, masks, strict=True):
        result[kind] = int(mask.sum())
        result[kind + "_nll"] = float(loss[mask].mean()) if mask.any() else None
    for level, tail in [(50, .25), (95, .025)]:
        inside = (tail <= cdf) & (cdf <= 1 - tail)
        result[f"coverage{level}"] = float(inside[measured].mean()) if measured.any() else None
    return result


def check_reference(folder, meta, splits):
    """Check exact ordered IDs and receipt hashes without reading old forecasts."""
    folder = Path(folder)
    report = json.loads((folder / "report.json").read_bytes())
    raw = (folder / "partitions.json").read_bytes()
    if "identity" in report:
        from ..publication import MODEL, PROTOCOL

        manifest = json.loads((folder / "artifacts.json").read_bytes())
        identity = report["identity"]
        if (identity != manifest["identity"] or identity["model"] != MODEL or identity["protocol"] != PROTOCOL
                or sha256((folder / "report.json").read_bytes()).hexdigest() != manifest["artifacts_sha256"]["report.json"]):
            raise ValueError(f"Changed primary reference in {folder}")
    else:
        identity = manifest = report
    if (identity["input_sha256"] != meta["input_sha256"] or
            sha256(raw).hexdigest() != manifest["artifacts_sha256"]["partitions.json"]):
        raise ValueError(f"Changed input or partition receipt in {folder}")
    reference = json.loads(raw)
    if reference.keys() != splits.keys() or any(
        reference[name][role] != rows for name, split in splits.items() for role, rows in split.items()
    ):
        raise ValueError(f"Holdout membership changed in {folder}")


def evaluate(record, models: list[Model], reference=None):
    """Fit every predictor from scratch on the same eligible complements."""
    data, meta = audited_data(record["path"])
    folds = {}
    for design in DESIGNS:
        for k, train, test in partitions(data, meta, record["path"], design):
            if train is not None and len(train.xy) and len(test.xy):
                folds[design, k] = train, test
    splits = {f"{design}-{k}": {"train": train.row_ids.tolist(), "test": test.row_ids.tolist()}
              for (design, k), (train, test) in folds.items()}
    if reference is not None:
        from ..publication import MODEL

        results = Path(reference) / record["slug"] / "results"
        primary = results / MODEL
        # A pre-promotion checkout has only the archived wrapped partition record.
        check_reference(primary if primary.exists() else results / "wrapped-angular-covariance", meta, splits)
    for (design, k), (train, test) in folds.items():
        if np.intersect1d(train.row_ids, test.row_ids).size:
            raise ValueError("Training and test overlap")
        ids = json.dumps(splits[f"{design}-{k}"], sort_keys=True).encode()
        from . import steered_single

        for model in models:
            if model.name == steered_single.NAME and not steered_single.supported(train):
                continue
            fitted = model.fit(train, meta["vent_lonlat"][1])
            yield dict(eruption=record["slug"], design=design, fold=k, model=model.name,
                       training=len(train.xy), withheld=len(test.xy),
                       checks=model.check(fitted) if model.check else None,
                       **scores(fitted, test), input_sha256=meta["input_sha256"],
                       split_sha256=sha256(ids).hexdigest())
            del fitted


def summary(rows):
    """Equal weights across nonempty folds, then across eligible eruptions."""
    cases = rows.groupby(["design", "model", "eruption"])[METRICS].mean()
    return cases.groupby(["design", "model"]).mean()


def benchmark(models, output, cases=None, reference=None, numerics="accelerated"):
    records = {r["slug"]: r for r in datasets()}
    if cases and set(cases) - records.keys():
        raise ValueError("Unknown eruption slug")
    if Path(output).exists():
        raise FileExistsError(output)
    with using_numerics(numerics):
        rows = [row for slug in sorted(set(cases or records))
                for row in evaluate(records[slug], models, reference)]
    frame = pd.DataFrame(rows)
    frame.to_csv(output, mode="x", index=False, float_format="%.10g")
    return summary(frame)
