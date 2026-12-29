"""Check the Chumildén measurement scale and replicate maxima."""

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from benchmarks import andes_chaiten_challenge as testbed

from src.empirical_isopach.core.distributions import Marginals


def test_village_normal_reference_and_explicit_mm_conversion():
    # Two lognormal point laws. A prediction of 0.2 cm has exactly half its mass >= 2 mm.
    mu, sd = np.log([.2, .001]), np.array([.7, .3])
    law = Marginals(np.ones(1), mu[None, :], sd[None, :]**2)
    x = testbed.fields(law)
    expected = 10*np.exp(mu[:, None] + sd[:, None]*ndtri(testbed.LEVELS))
    np.testing.assert_allclose(x[:, :3], expected, rtol=1e-8)
    thresholds_cm = np.array([.05, .1, .2, .4])
    tails = ndtr((mu[:, None]-np.log(thresholds_cm))/sd[:, None])
    np.testing.assert_allclose(x[:, 3:], tails, rtol=1e-12)
    assert x[0, 5] == pytest.approx(.5)
    assert 0 < x[1, 5] < 1e-30


def test_latent_maxima_keep_replicates_and_mm_scale():
    mm = np.array([[.2, .6, 1.1], [4.1, 2.1, 2.1]])
    a, b, all_rows = testbed.maximum_summary({("dummy", 250): np.log(mm/10)})
    assert (a["n_ge_0_5"], a["n_ge_1"], a["n_ge_2"], b["n_ge_2"]) == (2, 1, 0, 3)
    assert all_rows["n_ge_4"] == 1 and all_rows["n"] == 6
    assert all_rows["median_mm"] == pytest.approx(1.6)
    with pytest.raises(ValueError, match="Incomplete"):
        list(testbed.maximum_summary({("invalid", 0): np.array([[np.nan], [.2]])}))
