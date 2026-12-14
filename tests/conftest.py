"""Use a single HiGHS worker for all linear programs in the same test process."""

from importlib.util import find_spec
import warnings

import pytest


@pytest.fixture(scope="session", autouse=True)
def serial_highs():
    # Keep source-only checks usable without the numerical stack.
    if find_spec("scipy") is None:
        return
    from scipy.optimize import OptimizeWarning, linprog

    # The pinned HiGHS backend keeps the first worker pool for the process.
    # A default solve first can make a later explicit threads=1 solve return
    # status 4 ("Not Set"). Exercise a known optimum under the required setting
    # before either the minimax or mixture search can initialize that pool.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        result = linprog([1.0], bounds=(2.0, None), method="highs", options={"threads": 1})
    if not result.success or result.fun != 2.0:
        raise RuntimeError(f"Single-threaded HiGHS initialization failed: {result.message}")
