"""Carry the all-component continuous disk enclosure and subset comparisons to Pollena."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .enco_censored import CANDIDATES, CROSSWIND_POLAR
from .enco_envelope import calculate
from .enco_filters import POPULATIONS, STUDIES, stage_mass
from .enco_tail import cases


CASE = "vesuvius-pollena-472"
INPUT = "8f4a996ee32fca3b9fbf7804c5f63ddecc0799256e8052d067d6e14590e72535"
# Reduce reused positive lower bounds to cover their 12-significant-figure output rounding.
REUSE = 1.-1.e-11


def transfer(levels, conditional_floor, retained, original_mass, ceiling, revised_mass):
    """Use a retained original probability floor and an unrestricted revised expectation ceiling."""
    t, p = np.asarray(levels, dtype=float), np.asarray(conditional_floor, dtype=float)
    if (t.ndim != 1 or t.size == 0 or p.shape != t.shape or not np.isfinite(t).all()
            or not (np.diff(np.r_[0., t]) > 0.).all() or not ((0. <= p) & (p <= 1.)).all()
            or np.any(np.diff(p) > 0.) or not 0. < retained <= original_mass <= 1.
            or not 0. < revised_mass <= 1. or not 0. <= ceiling < np.inf):
        raise ValueError("Expected ordered thresholds, survival floors, nested populations and a finite ceiling")
    lower = p * (retained/original_mass)
    upper = ceiling/revised_mass
    return lower, np.minimum(1., upper / t), np.diff(np.r_[0., t]) @ lower, upper


def verify_disk(coarse, fine, bands):
    """Check both global disk areas and the nested annular contributions separately."""
    if (coarse["level"], fine["level"]) != (0, 1) or (coarse["bearings"], fine["bearings"]) != (32, 64):
        raise ValueError("Expected both registered meshes in order")
    for row in (coarse, fine):
        radius = np.cbrt(3.*row["threshold_km3"]/(4.*np.pi))
        np.testing.assert_allclose(row["area_km2"], 4.*np.pi*radius**2, rtol=1.e-13)
        np.testing.assert_allclose([row["log_event_floor"], row["log_event_ceiling"]], 0., atol=1.e-10)
        part = [q for q in bands if q["level"] == row["level"]]
        if len(part) != row["radial"] or row["cells"] != len(part)*row["bearings"]:
            raise ArithmeticError("Wrong number of annuli")
        np.testing.assert_allclose(sum(q["upper_km3"] for q in part), row["upper_km3"], rtol=1.e-12)
        np.testing.assert_allclose([part[0]["low_km"], part[-1]["high_km"]], [0., 2.*radius], rtol=1.e-13)
        np.testing.assert_array_equal([q["high_km"] for q in part[:-1]], [q["low_km"] for q in part[1:]])
    for parent in (q for q in bands if q["level"] == 0):
        children = [q for q in bands if q["level"] == 1 and parent["low_km"] <= q["low_km"]
                    and parent["high_km"] >= q["high_km"]]
        if len(children) != 2:
            raise ArithmeticError("Missing fine annulus")
        np.testing.assert_array_equal([children[0]["low_km"], children[1]["high_km"]],
                                      [parent["low_km"], parent["high_km"]])
        if sum(q["upper_km3"] for q in children) > parent["upper_km3"]*(1.+1.e-9):
            raise ArithmeticError("Increased annular ceiling on subdivision")


def comparison(filters, ceilings, previous, tilt, sector):
    """Compare like populations across laws. Do not transfer full expectation floors to subsets."""
    for table in (filters, ceilings, previous, tilt, sector):
        if set(table.slug) != {CASE} or set(table.input_sha256) != {INPUT}:
            raise ValueError("Changed survey")
    filters = filters.set_index("mode")
    previous = previous.set_index("mode")
    tilt = tilt.set_index(["mode", "cells"])
    if not all(x.index.is_unique for x in (filters, previous, tilt)):
        raise ValueError("Unexpected duplicate posterior or mesh")
    thresholds = np.array([1.e4, 1.e6, ceilings.threshold_km3.iloc[0]])
    np.testing.assert_allclose(ceilings.threshold_km3, thresholds[-1], rtol=1.e-14)
    old = filters.loc[CROSSWIND_POLAR]
    if (len(sector) != 1 or sector.components.item() != old.retained_count
            or sector["mode"].item() != CROSSWIND_POLAR or sector.posterior.item() != "retained"):
        raise ValueError("Original retained sector calculation changed")
    survival = REUSE*np.array([sector["probability_floor_"+k].item() for k in ("1e4", "1e6", "planet")])
    bands = REUSE*previous.loc[CROSSWIND_POLAR, "bands_floor_km3"]
    low, high = (REUSE*tilt.loc[(CROSSWIND_POLAR, k), "best_floor_km3"] for k in (256, 512))
    prob, expectation = [], []
    for row in ceilings.itertuples(index=False):
        other = next(mode for mode in CANDIDATES if mode != row.mode)
        floor = REUSE*tilt.loc[(row.mode, 256), "best_floor_km3"]
        competing = REUSE*tilt.loc[(other, 256), "best_floor_km3"]
        if floor > row.upper_km3 or previous.loc[row.mode, "bands_floor_km3"]*REUSE > row.upper_km3:
            raise ArithmeticError("Lower bound exceeds matching upper bound")
        for population in POPULATIONS:
            full = population == "full"
            p = stage_mass(old, population)
            q = stage_mass(filters.loc[row.mode], population)
            left, right, step, cap = transfer(thresholds, survival, old.retained_mass, p, row.upper_km3, q)
            index = dict(slug=CASE, input_sha256=INPUT, mode=row.mode, level=row.level,
                         population=population, original_mass=p, revised_mass=q)
            for t, lo, hi in zip(thresholds, left, right, strict=True):
                prob.append(dict(**index, threshold_km3=t, original_lower=lo, revised_upper=hi,
                                 original_strictly_higher=lo > hi))
            expectation.append(dict(
                **index, original_step_floor_km3=step, revised_upper_km3=cap, step_exceeds_upper=step > cap,
                original_bands_floor_km3=bands if full else None,
                bands_exceeds_upper=(bands > cap) if full else None,
                original_tilt_256_km3=low if full else None, original_tilt_512_km3=high if full else None,
                original_strictly_higher=(max(step, bands, low, high) if full else step) > cap,
                revised_tilt_256_km3=floor if full else None,
                other_revised_mode=other if full else None,
                other_revised_tilt_256_km3=competing if full else None,
                other_revised_strictly_higher=(competing > cap) if full else None,
            ))
    return pd.DataFrame(prob), pd.DataFrame(expectation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tilt", type=Path, default=STUDIES / "enco-tilt/bounds.csv")
    args = parser.parse_args()
    record = cases(args.root)[CASE]
    previous = pd.read_csv(STUDIES / "enco-censored/bounded-surveys.csv")
    checks = previous.set_index(["slug", "mode"])
    sector = pd.read_csv(STUDIES / "continuous-volume/retained.csv")
    tilt = pd.read_csv(args.tilt)
    filters = pd.read_csv(args.output / "filters.csv", converters=dict(prefix_mass=float, retained_mass=float))
    outputs, bands = [], []
    for mode in CANDIDATES:
        result, layers = calculate(record, mode, (0, 1), checks)
        verify_disk(*result, layers)
        outputs.extend(result)
        bands.extend(layers)
        for name, rows in (("ceilings", outputs), ("annuli", bands)):
            pd.DataFrame(rows).to_csv(args.output / (name+".csv"), index=False, float_format="%.16g")
    prob, expectation = comparison(
        filters, pd.DataFrame(outputs), previous[previous.slug == CASE], tilt[tilt.slug == CASE],
        sector[(sector.slug == CASE) & (sector.cells == 4096)])
    for name, table in (("probabilities", prob), ("expectations", expectation)):
        table.to_csv(args.output / (name+".csv"), index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
