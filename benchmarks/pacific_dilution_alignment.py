"""Reconcile packet geometry with a local projection without querying any field."""
import argparse
from io import BytesIO

import numpy as np

from benchmarks.pacific_dilution_roster import payload, require, verify_roster
from benchmarks.pacific_inner_study import Archive, survey_arrays
from src.empirical_isopach.core.earth import EarthDomain


def alignment(points, axis, archived):
    """Use one exact expression for support and queries. Do not move stations."""
    r = np.linalg.norm(np.asarray(points)*[1./axis, axis], axis=1)
    rmin = float(np.min(r))
    require(np.isfinite(r).all() and rmin >= 0. and archived >= 0., "Invalid query radii")
    require(abs(rmin-archived) <= 1.e-8, "Projection discrepancy exceeds registration tolerance")
    return dict(archived_km=archived, projected_km=rmin, effective_km=min(rmin, archived),
                difference_km=rmin-archived, closest=np.flatnonzero(r == rmin).tolist())


def scan():
    archive = Archive()
    for slug, info in verify_roster().items():
        origin, _, index, data, _ = survey_arrays(archive, slug)
        with np.load(BytesIO(payload(slug, "posterior", info["posterior_sha256"])), allow_pickle=False) as packet:
            axis = float(packet["axis"])
            r0 = float(packet["inner_radius_km"])
        require(r0 == float(info["inner_km"]), "Map and packet radii differ")
        details = alignment(data.xy, axis, r0)
        details["axis_error"] = EarthDomain.wgs84(origin[1]).axis_scale-axis
        details["closest"] = [index[data.row_ids[i]] for i in details["closest"]]
        yield slug, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for slug, details in scan():
        if args.all or details["difference_km"] or details["axis_error"]:
            print(slug, details, flush=True)


if __name__ == "__main__":
    main()
