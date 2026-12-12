"""Freeze new-bed forecasts or score an independent set of audited additions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from .gradient_probes import MODES, coordinates


def evidence(path, data):
    ids = pd.read_csv(path, dtype={"EvidenceID": str}).iloc[data.row_ids - 2].EvidenceID
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Require a unique EvidenceID for each accepted observation")
    return ids.to_numpy()


def additions(train, target, train_ids, target_ids, reviewed):
    """Require explicit IDs. A renamed or revised old record is not an independent test."""
    selected = np.isin(target_ids, reviewed)
    ids = target_ids[selected]
    if not reviewed or len(ids) != len(set(reviewed)) or set(ids) & set(train_ids):
        raise ValueError("Use only reviewed new EvidenceIDs present in the new edition")
    if set(map(tuple, train.xy)) & set(map(tuple, target.xy[selected])):
        raise ValueError("Coincident training locations cannot be new site tests")
    return target.subset(selected), ids


def forecasts(path, sha256, edition=None, reviewed=None):
    train, meta = audited_data(path)
    if meta["input_sha256"] != sha256:
        raise ValueError("Training edition changed")
    lat = meta["vent_lonlat"][1]
    axis = EarthDomain.wgs84(lat).axis_scale
    target = None
    if edition is None:
        radii, bearings = np.meshgrid([2, 3, 5, 7.5, 10, 12, 15, 20, 30, 50, 100, 200, 400, 800],
                                      np.arange(16) * 22.5)
        frame = pd.DataFrame(dict(radius_km=radii.ravel(), bearing_deg=bearings.ravel()))
        xy, sd = coordinates(frame.radius_km, frame.bearing_deg, axis), 0.
    else:
        data, new = audited_data(edition)
        if new["vent_lonlat"] != meta["vent_lonlat"]:
            raise ValueError("The vent changed. Reproject the additions before scoring.")
        target, ids = additions(train, data, evidence(path, train), evidence(edition, data), reviewed)
        xy, sd = target.xy, target.log_sd
        if np.any(target.lower_censored & ~target.interval):
            raise ValueError("Use the accepted fitting input with reported-minimum qualifiers")
        frame = pd.DataFrame(dict(
            EvidenceID=ids, row_id=target.row_ids, test_sha256=new["input_sha256"],
            kind=np.select([target.interval, target.censored, target.reported_minimum],
                           ["interval", "upper", "minimum"], default="measured"),
        ))
    for mode in MODES:
        # The only conditioning set is the original survey. In particular the
        # continuation and directional support know nothing about the new sites.
        dep, posterior, _, _ = fit(train, lat, continuation=mode)
        bed = posterior.distribution(xy, True, sd)
        row = frame.assign(mode=mode, input_sha256=sha256,
                           primary_median_cm=np.exp(dep.quantiles(xy, (.5,))[0]))
        for p, name in [(.025, "lo"), (.5, "median"), (.975, "hi")]:
            row[f"bed_{name}_cm"] = np.exp(bed.quantile(p))
        if target is not None:
            row["negative_log_score"] = -bed.score(target.reported_bounds())
            row["cdf"] = bed.cdf(target.log_value)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--edition", type=Path, help="New audited fitting CSV")
    parser.add_argument("--ids", nargs="+", help="Reviewed independent additions in that CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.edition) != bool(args.ids):
        parser.error("Supply --edition and --ids together")
    rows = forecasts(args.train, args.sha256, args.edition, args.ids)
    pd.concat(rows).to_csv(args.output, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
