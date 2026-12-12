"""Training-only reconstructions for Minoan angular holdouts and the An-ei additions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import BANDS, CROSSWIND_POLAR, LOCAL_DIRECTION
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks

OLD_ANEI = Path("data/inputs/sakurajima-anei-p2-observations.csv")
TRAIN_SHA = "55a8951a70a7bcf21e2c7f4cf7815682585a7dd559170d3b99d57db394fb7f10"


def identities(path, data):
    ids = pd.read_csv(path).iloc[data.row_ids - 2].EvidenceID
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Expected distinct field identifiers")
    return ids.to_numpy()


def challenges(octants):
    path = resolve_dataset("minoan")
    data, meta = audited_data(path)
    ids = identities(path, data)
    lat = meta["vent_lonlat"][1]
    axis = EarthDomain.wgs84(lat).axis_scale
    points = data.xy * [1 / axis, axis]
    near = np.linalg.norm(points, axis=1) < BANDS[1]
    azimuth = np.degrees(np.arctan2(*points.T)) % 360
    width = 45 if octants else 90
    for start in (range(0, 360, width) if octants else (90, 270)):
        mask = near & (azimuth >= start) & (azimuth < start + width)
        if mask.any():
            yield f"minoan-{start}-{start+width}", data.subset(~mask), data.subset(mask), ids[mask], lat
    if octants:
        return

    path = resolve_dataset("sakurajima-anei")
    data, meta = audited_data(path)
    train, original = audited_data(OLD_ANEI)
    ids = identities(path, data)
    old = identities(OLD_ANEI, train)
    mask = ~np.isin(ids, old)
    if (original["input_sha256"] != TRAIN_SHA or original["vent_lonlat"] != meta["vent_lonlat"]
            or len(ids[mask]) != 23 or not set(old) <= set(ids)
            or set(map(tuple, train.xy)) & set(map(tuple, data.xy[mask]))):
        raise ValueError("Reconcile the An-ei editions before scoring additions")
    yield "anei-additions", train, data.subset(mask), ids[mask], meta["vent_lonlat"][1]


def scores(octants):
    for name, train, target, ids, latitude in challenges(octants):
        for mode in (CROSSWIND_POLAR, LOCAL_DIRECTION):
            dep, posterior, rows, detail = fit(train, latitude, target=target, continuation=mode)
            bed = posterior.distribution(target.xy, True, target.log_sd)
            support = dep.regional.continuation.support
            yield pd.DataFrame(dict(
                challenge=name, model=mode, support=support, training=len(train.xy),
                passed=numerical_checks(detail)["passed"], EvidenceID=ids, row_id=target.row_ids,
                kind=np.select([target.interval, target.censored, target.reported_minimum],
                               ["interval", "upper", "minimum"], default="measured"),
                value_cm=np.exp(target.log_value), primary_median_cm=rows["primary_median_cm"],
                bed_median_cm=rows["bed_median_cm"], negative_log_score=-bed.score(target.reported_bounds()),
                bed_lo_cm=np.exp(bed.quantile(.025)), bed_hi_cm=np.exp(bed.quantile(.975)),
            ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--octants", action="store_true", help="Hold out every populated inner Minoan octant")
    args = parser.parse_args()
    pd.concat(scores(args.octants)).to_csv(args.output, index=False, float_format="%.12g")
