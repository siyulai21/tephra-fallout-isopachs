"""Locate the large conditional volumes in the published Aniakchak T1 draws."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.aniakchak_1931_distance import FITTING, PACKET
from benchmarks.aniakchak_1931_geodesy import table
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.report import digest


def shares(pieces, expected):
    """Compare the two populations jointly, conditioning only on integrated volume."""
    if (pieces.shape != (5, *expected.shape) or not np.all(pieces >= 0)
            or not np.all(expected > 0)
            or not np.allclose(pieces.sum(axis=0), expected, rtol=1e-9, atol=0)):
        raise ValueError("The annuli must recover each original volume draw")
    low, high, tail = np.quantile(expected, [.45, .55, .975])
    for label, keep in (("middle_10pct", (expected >= low) & (expected <= high)),
                        ("upper_2.5pct", expected >= tail)):
        for j, radius in enumerate(("survey_limit", "30_km", "300_km"), 2):
            fraction = pieces[j:, keep].sum(axis=0) / expected[keep]
            q = np.quantile(fraction, [.25, .50, .75])
            yield dict(group=label, beyond=radius, count=len(fraction),
                       majority=int((fraction > .5).sum()), q25_share=q[0],
                       median_share=q[1], q75_share=q[2])


def replay():
    data, meta = audited_data(FITTING)
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    report = json.loads((PACKET / "report.json").read_bytes())
    for f in ("posterior.npz", "earth-integrals.json"):
        if digest(PACKET / f) != report["artifacts_sha256"][f]:
            raise ValueError(f"Changed release file {f}")
    earth = json.loads((PACKET / "earth-integrals.json").read_bytes())
    expected = np.array(earth["joint_volume"]["final_draws_km3"])
    fitted = read(PACKET / "posterior.npz", meta)
    edges = [0., 3., float(max(domain.rho(data.xy))), 30., 300., domain.rho_max]
    if (fitted.source is not None or expected.shape != (2, 16384)
            or not np.allclose(earth["annulus_edges_km"], edges, rtol=1e-10, atol=0)):
        raise ValueError("Revisit draw design or survey radii")
    bank = fitted.regional.coherent(expected.shape[1], 72821)
    pieces = np.zeros((5, *expected.shape))
    for j, (points, area) in enumerate(earth_cells(domain, edges, 20, 144, 8., .25)):
        for start in range(0, len(points), 256):
            s = slice(start, start + 256)
            pieces[j] += np.exp(bank(points[s])) @ area[s] * 1e-5
    return table(shares(pieces, expected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = replay()
    with args.output.open("xb") as output:
        output.write(evidence)
