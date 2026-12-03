"""Coherent uncertainty in the distal northern sector and exceedance at named probes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.visualization.deposit_field import open_field
from .flank import CASE, HERE, RELEASED, STUDY_INPUT, probes, reference_folder


def areas(deposit, domain, count, nrad, nangle):
    bank = deposit.regional.coherent(count, 249011)
    edge = 2 * domain.authalic_radius_km * np.sin(200.0 / (2 * domain.authalic_radius_km))
    radii = np.geomspace(edge, domain.rho_max, nrad)
    points_r = radii.copy()
    points_r[-1] *= 1.0 - 1.0e-8
    width = np.pi / 2 / nangle
    bearings = np.deg2rad(292.5) + (np.arange(nangle) + 0.5) * width
    areas = np.zeros((2, count))
    for angles in np.array_split(bearings, int(np.ceil(nangle / 4))):
        rays = np.c_[np.sin(angles) * domain.axis_scale, np.cos(angles) / domain.axis_scale]
        xy = (points_r[:, None, None] * rays).reshape(-1, 2)
        if deposit.local(xy).any():
            raise ValueError("Distal diagnostic intersects the source component")
        z = bank(xy).reshape(2, count, nrad, len(angles))
        left, right = z[:, :, :-1], z[:, :, 1:]
        high, above = left >= 0, right >= 0
        crossing = high != above
        frac = np.divide(-left, right - left, out=np.zeros_like(left), where=crossing)
        r = radii[:, None]
        cut = r[:-1] + frac * np.diff(r, axis=0)
        area = np.where(high & above, np.diff(r**2, axis=0), 0.0)
        area += np.where(crossing, np.where(high, cut**2 - r[:-1] ** 2, r[1:] ** 2 - cut**2), 0.0)
        areas += width / 2 * area.sum(axis=(-1, -2))
    return areas


def run(output):
    _, meta = audited_data(STUDY_INPUT)
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    ledger = pd.read_csv("data/audits/Campanian-Ignimbrite/second-review/localities.csv").set_index("id")
    places = probes(ledger)
    transform = make_laea_transform(*meta["vent_lonlat"])[0]
    xy = np.column_stack(transform.transform(places.lon.to_numpy(), places.lat.to_numpy()))
    all_probes, results = [], []
    for mode, sub in [(RELEASED, "wrapped-angular-covariance"), ("two-reach", "wrapped-two-reach")]:
        folder = reference_folder(CASE) if mode == RELEASED else Path("eruptions", CASE, "results", sub)
        view, hashes = open_field(folder, meta)
        dep = view.deposit
        law = dep.regional.distribution(xy)
        for level in (0.5, 1.0, 2.0, 4.0, 8.0):
            all_probes.append(
                places.assign(transport=mode, level_cm=level, probability_above=1 - law.cdf(np.log(level)))
            )
        # Independent populations and doubled polar resolution expose the numerical
        # precision of this structural-sensitivity interval.
        for count, nrad, nangle in ((256, 97, 60), (2048, 193, 120), (4096, 193, 120)):
            samples = areas(dep, domain, count, nrad, nangle)
            for idx, group in [("both", samples), ("A", samples[0]), ("B", samples[1])]:
                stats = np.quantile(group, [0.025, 0.5, 0.975])
                results.append(
                    dict(
                        transport=mode,
                        posterior_sha256=hashes["posterior.npz"],
                        population=idx,
                        draws=group.size,
                        radial_nodes=nrad,
                        bearings=nangle,
                        level_cm=1,
                        min_arc_km=200,
                        start_bearing=292.5,
                        sector_width_deg=90,
                        area_q025_km2=stats[0],
                        area_median_km2=stats[1],
                        area_q975_km2=stats[2],
                    )
                )
    pd.concat(all_probes, ignore_index=True).to_csv(output / "campanian-exceedance.csv", index=False)
    pd.DataFrame(results).to_csv(output / "campanian-sector-uncertainty.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    run(parser.parse_args().output)
