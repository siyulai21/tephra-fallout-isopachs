"""Compare both versions of the rearrangement experiment on a fixed reduced prior.

Run this file once against the archived sources and once against the current
checkout. The comparison is local and requires no historical survey packet.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from benchmarks.wrapped_angular import enco_rearrangement
from benchmarks.wrapped_angular.enco_censored import CANDIDATES


REFERENCE = "a00bf421b361ad2b607a6157a7ccc5055905e07fb587cf476e92f4b4155e7c64"


def replay(folder, *, original):
    """Save the archived arrays, or compare a current run against them."""
    module = Path(enco_rearrangement.__file__).resolve()
    root = module.parents[2]
    for name, loaded in tuple(sys.modules.items()):
        if not name.startswith(("benchmarks.wrapped_angular.", "src.empirical_isopach.", "empirical_isopach.")):
            continue
        path = getattr(loaded, "__file__", None)
        if path and not Path(path).resolve().is_relative_to(root):
            raise ValueError(f"Mixed archived and current sources at {name}")
    if original:
        if sha256(module.read_bytes()).hexdigest() != REFERENCE:
            raise ValueError("Require the unmodified archived enco_rearrangement.py at 2870a357")
        folder.mkdir(parents=True, exist_ok=True)
    elif module.parent != Path(__file__).resolve().parent or not hasattr(enco_rearrangement, "aggregate"):
        raise ValueError("Require the current rearrangement source for comparison")
    data = Observations(
        xy=[[2., 1.], [2., 1.], [7., 4.], [-8., 9.]], log_value=[.3, -.15, .7, -.6],
        log_sd=[.12, .1, .05, 0.], row_ids=np.arange(4), censored=[False]*4,
        lower_censored=[False]*4, reported_minimum=[False, False, True, False])
    domain = EarthDomain.wgs84(-39.)
    settings = dict(scales=(12., 48.), noises=(.55, .9), geometries=((1., 1.), (2., 2.)),
                    archives=((.5, 30., 1.),))
    for mode in CANDIDATES:
        actual = enco_rearrangement.envelope(data, domain, mode, 0, **settings)
        if actual["components"] != 7056 or len(actual) != 12:
            raise ArithmeticError("Different population or summary keys")
        path = folder/(mode+".npz")
        if original:
            np.savez(path, **actual)
        else:
            with np.load(path, allow_pickle=False) as expected:
                if set(expected) != set(actual):
                    raise ArithmeticError("The summary keys changed")
                for key in sorted(expected):
                    np.testing.assert_array_equal(actual[key], expected[key])
            print(mode, actual["components"], len(actual), "keys agree", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.output, original=args.original)
