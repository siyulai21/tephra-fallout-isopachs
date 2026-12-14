"""Audit archived spatial separation and compare forecasts at the same outer sites."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.spatial.distance import cdist

from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.core.validation import automatic_buffer, valid_training
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from .calibration_runs import digest

GEOD = Geod(ellps="WGS84")
DESIGNS = ("geographic", "quadrants", "distal")


def distance_km(a, b):
    lon_a, lat_a, lon_b, lat_b = np.broadcast_arrays(a[..., 0], a[..., 1], b[..., 0], b[..., 1])
    return GEOD.inv(lon_a, lat_a, lon_b, lat_b)[2] * .001


def measured_scores(frame):
    """One score per measurement, excluding reported minima and bounded events."""
    subset = frame.loc[frame.measured].copy()
    subset["nll"] = -subset.log_score
    subset["coverage50"] = subset.cdf.between(.25, .75).astype(float)
    subset["coverage95"] = subset.cdf.between(.025, .975).astype(float)
    return subset


def paired_outer(frame):
    """Use the same sites and equal weights per populated geographic fold on both sides."""
    scored = measured_scores(frame)
    geographic = scored.loc[scored.design == "geographic"]
    outer = scored.loc[scored.design == "distal"]
    paired = geographic.merge(outer, on="row_id", suffixes=("_geographic", "_distal"), validate="one_to_one")
    if len(paired) != len(outer):
        raise ValueError("Outer measurements lack an unambiguous geographic counterpart.")
    # Distal forecasts have a single outer fold. Apply the geographic weights
    # to the matched distal rows so a change of weights cannot drive a delta.
    values = dict(measured=len(paired), geographic_folds=paired.fold_geographic.nunique(),
                  already_beyond=int(paired.beyond_geographic.sum()),
                  smallest_block=paired.groupby("fold_geographic").size().min() if len(paired) else 0)
    for key in ("nll", "coverage50", "coverage95", "nearest_km"):
        for design in ("geographic", "distal"):
            column = f"{key}_{design}"
            values[column] = paired.groupby("fold_geographic")[column].mean().mean()
            values[f"site_{column}"] = paired[column].mean()
        for prefix in ("", "site_"):
            values[f"{prefix}delta_{key}"] = values[f"{prefix}{key}_distal"] - values[f"{prefix}{key}_geographic"]
    return values


def load(root, record):
    path = root / "data" / record["file"]
    folder = root / "eruptions" / record["slug"] / "results/wrapped-angular-covariance"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if digest(path) != report["input_sha256"]:
        raise ValueError(f"Different fitted and registered inputs at {path}")
    for artifact in ("heldout.csv.gz", "partitions.json"):
        if digest(folder / artifact) != report["artifacts_sha256"][artifact]:
            raise ValueError(f"Archive receipt mismatch at {folder / artifact}")
    data, meta = read_observations(path)
    positions = pd.read_csv(path, encoding="utf-8-sig")
    positions.index += 2
    events = pd.read_csv(folder / "heldout.csv.gz")
    folds = json.loads((folder / "partitions.json").read_text(encoding="utf-8"))
    return path, data, meta, positions, events, folds, report


def audit_case(root, record):
    path, data, meta, positions, events, folds, report = load(root, record)
    slug = record["slug"]
    locations = positions.loc[data.row_ids, ["Lon", "Lat"]].to_numpy()
    radii = distance_km(locations, np.asarray(meta["vent_lonlat"]))
    radius = pd.Series(radii, index=data.row_ids)
    buffer, detail = automatic_buffer(data)
    names = positions.get("EvidenceID", pd.Series(positions.index, index=positions.index))
    events["nearest_km"] = np.nan
    events["beyond"] = False
    events["measured"] = events.row_id.isin(data.row_ids[~data.censored & ~data.reported_minimum])
    summary = []
    keys = set()
    for design in DESIGNS:
        for fold, train, test in partitions(data, meta, path, design):
            if train is None or not len(train.xy) or not len(test.xy):
                continue
            key = f"{design}-{fold}"
            keys.add(key)
            split = folds[key]
            if (split["train"] != train.row_ids.tolist() or split["test"] != test.row_ids.tolist()
                    or split["fit"]["training_rows"] != split["train"]):
                raise ValueError(f"Invalid saved split for {slug}/{key}")
            mask = (events.design == design) & (events.fold == fold)
            ids = events.loc[mask, "row_id"]
            if sorted(ids) != sorted(split["test"]) or len(set(split["train"]) & set(ids)):
                raise ValueError(f"Forecast and partition mismatch for {slug}/{key}")
            projected = cdist(train.xy, test.xy)
            if projected.min() <= buffer:
                raise ValueError(f"Buffer violation for {slug}/{key}")
            x = positions.loc[train.row_ids, ["Lon", "Lat"]].to_numpy()
            y = positions.loc[test.row_ids, ["Lon", "Lat"]].to_numpy()
            distances = distance_km(x[:, None, :], y[None, :, :])
            nearest = distances.min(axis=0)
            i, j = np.unravel_index(np.argmin(distances), distances.shape)
            end = radius.loc[train.row_ids].max()
            events.loc[mask, "nearest_km"] = pd.Series(nearest, index=test.row_ids).loc[ids].to_numpy()
            events.loc[mask, "beyond"] = radius.loc[ids].to_numpy() > end
            test_rows = events.loc[mask]
            summary.append(dict(
                eruption=slug, design=design, fold=fold, train=len(train.xy), test=len(test.xy),
                eligible_inner_training=int(valid_training(train)), proposed_km=detail["proposed_km"],
                buffer_km=buffer, min_projected_km=projected.min(), min_km=nearest.min(),
                nearest_train=names.loc[train.row_ids[i]], nearest_test=names.loc[test.row_ids[j]],
                below_buffer_geodesic=int((nearest < buffer).sum()), median_km=np.median(nearest),
                within_3km=int((nearest <= 3.).sum()), within_30km=int((nearest <= 30.).sum()),
                max_train_radius_km=end, beyond=int(test_rows.beyond.sum()),
                measured=int(test_rows.measured.sum()),
                measured_beyond=int((test_rows.beyond & test_rows.measured).sum()),
            ))
    if keys != folds.keys() or events.nearest_km.isna().any():
        raise ValueError(f"Unverified forecast at {slug}")
    geo = events.loc[events.design == "geographic"]
    if sorted(geo.row_id) != sorted(data.row_ids):
        raise ValueError(f"Geographic holdouts must cover each row once for {slug}")
    repeated = [key for key, split in folds.items() if key.startswith("geographic-")
                and set(split["test"]) == set(folds["distal-0"]["test"])
                and set(split["train"]) == set(folds["distal-0"]["train"])]
    match = dict(
        eruption=slug, same_outer_split=",".join(repeated), input_sha256=report["input_sha256"],
        predictions_sha256=report["artifacts_sha256"]["heldout.csv.gz"],
        partitions_sha256=report["artifacts_sha256"]["partitions.json"],
        **paired_outer(events),
    )
    return summary, match


def audit(root, output):
    records = json.loads((root / "data/datasets.json").read_text(encoding="utf-8"))["datasets"]
    blocks, pairs = [], []
    for record in sorted(records, key=lambda r: r["slug"]):
        splits, paired = audit_case(root, record)
        blocks.extend(splits)
        pairs.append(paired)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("folds", blocks), ("outer-pairs", pairs)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.output)
