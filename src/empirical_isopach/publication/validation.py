"""Buffered evaluation of the primary fit, retaining the identity of every withheld row."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from ..core.earth import EarthDomain
from ..models.benchmark import DESIGNS, KINDS, METRICS, partitions, scores
from ..models.wrapped_angular.gap_thinning import Gap, NAME as GAP_THINNING
from ..models.footprints import supported
from ..models.steered_single import NAME as STEERED, supported as steered_supported
from ..models.wrapped_angular.parsimonious import NAME as REGIONAL, RegionalFlanks
from . import MODEL, predictor


def folds(path, data, meta, slug, *, signed=None, method=MODEL):
    """Fit fresh folds, or verify a complete, previously benchmarked set for this edition."""
    model = predictor(method)
    latitude = meta["vent_lonlat"][1]
    domain = EarthDomain.wgs84(latitude) if method in (REGIONAL, GAP_THINNING) else None
    groups = {}
    rows = []
    for design in DESIGNS:
        for k, train, test in partitions(data, meta, path, design):
            if train is None or not len(train.xy) or not len(test.xy):
                continue
            if np.intersect1d(train.row_ids, test.row_ids).size:
                raise ValueError("Training and test overlap")
            ids = dict(train=train.row_ids.tolist(), test=test.row_ids.tolist())
            groups[f"{design}-{k}"] = ids
            row = dict(eruption=slug, design=design, fold=k, model=method,
                       training=len(train.xy), withheld=len(test.xy),
                       input_sha256=meta["input_sha256"],
                       split_sha256=sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest())
            if domain is not None:
                row["gap_thinning_active"] = Gap.from_training(train.xy, domain) is not None
            if method == REGIONAL:
                prior = RegionalFlanks.from_training(train, latitude)
                row["flank_bands"] = len(prior.bands)
                row["flank_test_positions"] = int(np.count_nonzero(prior.pressure(test.xy) > 0.))
            measured = ~test.censored & ~test.reported_minimum
            masks = (measured, test.reported_minimum, test.censored & ~test.lower_censored, test.interval)
            if method == STEERED:
                row["supported"] = steered_supported(train)
                row["minimum_support"] = row["supported"] and not supported(train)
            available = row.get("supported", True)
            if signed is None:
                if available:
                    fit = model.fit(train, latitude)
                    row.update(checks=model.check(fit), **scores(fit, test))
                    if method == STEERED:
                        row["measured_absolute_log_error"] = (
                            float(abs(fit.median(test.xy[measured])-test.log_value[measured]).mean())
                            if measured.any() else None)
                    del fit
                else:
                    row.update(zip(KINDS, (int(mask.sum()) for mask in masks), strict=True))
                    row.update(dict.fromkeys([*METRICS, "measured_absolute_log_error"]))
                    row["checks"] = True
            else:
                selection = signed[(signed.design == design) & (signed.fold == k)]
                if len(selection) != 1 or any(selection.iloc[0][key] != v for key, v in row.items()):
                    raise ValueError(f"Forecast edition or partition mismatch at {slug} {design}-{k}")
                row = selection.iloc[0].to_dict()
                for kind, mask in zip(KINDS, masks, strict=True):
                    if row[kind] != mask.sum() or np.isfinite(row[kind + "_nll"]) != (available and mask.any()):
                        raise ValueError("Forecast observation classes do not match")
                if method == STEERED:
                    loss = row["measured_absolute_log_error"]
                    if np.isfinite(loss) != (available and measured.any()) or (np.isfinite(loss) and loss < 0.):
                        raise ValueError("Invalid absolute log error")
                for key in ("coverage50", "coverage95"):
                    if np.isfinite(row[key]) != (available and measured.any()) or (
                            np.isfinite(row[key]) and not 0 <= row[key] <= 1):
                        raise ValueError("Invalid measured coverage")
            rows.append(row)
    if not rows or (signed is not None and len(signed) != len(rows)):
        raise ValueError("Expected one score per populated buffered fold")
    frame = pd.DataFrame(rows).sort_values(["design", "fold"])
    hashes = ["input_sha256", "split_sha256"]
    return frame[[c for c in frame if c not in hashes] + hashes], groups


def summarize(frame):
    """Average scores only over folds with the corresponding type of observation."""
    result = {}
    for design, block in frame.groupby("design"):
        metrics = METRICS + (["measured_absolute_log_error"] if "measured_absolute_log_error" in block else [])
        fit = block[block.supported] if "supported" in block else block
        values = fit[metrics].mean()
        result[design] = {
            **{k: int(fit[k].sum()) for k in KINDS},
            **{k: float(v) if np.isfinite(v) else None for k, v in values.items()},
            "checks": bool(block.checks.all()),
        }
        if "supported" in block:
            result[design].update(unsupported_folds=len(block)-len(fit),
                                  minimum_support=int(fit.minimum_support.sum()))
    return result
