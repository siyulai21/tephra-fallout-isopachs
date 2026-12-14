"""One registered subdivision of the tapered Pollena disk, after the original comparison."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .enco_censored import CANDIDATES
from .enco_envelope import calculate
from .enco_filters import STUDIES
from .enco_pollena import CASE, INPUT
from .enco_tail import cases


BASE = STUDIES / "enco-pollena"
TABLES = {
    "ceilings": "19255383db8cb687d87c8bcc816ee133106c4ea98f85126e2e8ad52125fe9f67",
    "annuli": "977813344da76311f3b06fc1278046a4f79aa56a8df5603c7fb12d773f066e54",
    "expectations": "a009f4603573c8d1e137abf7b2393617c80117489ecfefae14995458b4ccd043",
    "probabilities": "4335bd861c8fba417893e61b9a97a1eba43bcc4467c1697753803ceafac677d7",
}


def previous(name):
    path = BASE / (name+".csv")
    if sha256(path.read_bytes()).hexdigest() != TABLES[name]:
        raise ValueError("The registered earlier calculation changed")
    rows = pd.read_csv(path)
    return rows[(rows["mode"] == CANDIDATES[1]) & (rows.level == 1)].copy()


def check(row, layers):
    """Compare to each earlier annulus, independent of its absolute contribution."""
    old = previous("ceilings").iloc[0]
    parent = previous("annuli")
    if (row["input_sha256"] != old.input_sha256 or old.input_sha256 != INPUT or row["slug"] != CASE
            or row["mode"] != CANDIDATES[1] or row["level"] != 2 or row["components"] != 225792
            or row["radial"] != len(layers) or len(layers) != 64 or len(parent) != 32
            or row["bearings"] != 128 or row["cells"] != 8192):
        raise ValueError("Wrong refinement or posterior")
    np.testing.assert_allclose([row["log_event_ceiling"], row["log_event_floor"]], 0., atol=1.e-10)
    np.testing.assert_allclose(row["inner_radius_km"], old.inner_radius_km, rtol=1.e-12)
    np.testing.assert_allclose(row["threshold_km3"], old.threshold_km3, rtol=1.e-12)
    low, high, upper = (layers[key].to_numpy() for key in ("low_km", "high_km", "upper_km3"))
    np.testing.assert_array_equal(low[1:], high[:-1])
    np.testing.assert_allclose(low[::2], parent.low_km, rtol=1.e-12)
    np.testing.assert_allclose(high[1::2], parent.high_km, rtol=1.e-12)
    np.testing.assert_allclose(high[::2], .5*(parent.low_km+parent.high_km), rtol=1.e-12)
    np.testing.assert_allclose([np.pi*high[-1]**2, row["area_km2"]], old.area_km2, rtol=1.e-12)
    np.testing.assert_allclose(upper.sum(), row["upper_km3"], rtol=1.e-12)
    np.testing.assert_allclose(parent.upper_km3.sum(), old.upper_km3, rtol=1.e-12)
    if (low[0] != 0. or not (high > low).all() or not (upper > 0.).all()
            or (upper.reshape(-1, 2).sum(axis=1) > parent.upper_km3.to_numpy()*(1.+1.e-9)).any()):
        raise ArithmeticError("Annular contribution increased on subdivision")


def conclusions(row):
    """Only the unrestricted point law admits the registered pairwise comparison."""
    earlier = previous("expectations")
    old = earlier[earlier.population == "full"].iloc[0]
    other = old.other_revised_tilt_256_km3
    u = row["upper_km3"]
    if old.other_revised_mode != CANDIDATES[0] or not (other > 8.203 and old.revised_tilt_256_km3 <= u):
        raise ValueError("Inconsistent revised lower bounds")
    summary = dict(**row, previous_upper_km3=old.revised_upper_km3,
                   tapered_lower_km3=old.revised_tilt_256_km3,
                   normalized_lower_km3=other, below_normalized_lower=u < other,
                   below_rounded_normalized_lower=u < 8.203)
    prior = previous("probabilities")
    if len(prior) != 9:
        raise ValueError("All earlier thresholds and populations are required")
    prior["level"] = 2
    prior["revised_upper"] = np.minimum(1., u/(prior.threshold_km3*prior.revised_mass))
    prior["original_strictly_higher"] = prior.original_lower > prior.revised_upper
    return summary, prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in TABLES:
        previous(name)
    args.output.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(STUDIES / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    rows, annuli = calculate(cases(args.root)[CASE], CANDIDATES[1], (2,), original)
    layers = pd.DataFrame(annuli)
    check(rows[0], layers)
    summary, probs = conclusions(rows[0])
    for name, table in (("refinement", pd.DataFrame([summary])), ("refinement-annuli", layers),
                        ("refinement-probabilities", probs)):
        table.to_csv(args.output / (name+".csv"), index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
