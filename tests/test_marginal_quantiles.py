"""Numerical regressions for mixtures of very different attenuation profiles."""

import numpy as np
from scipy.optimize import brentq

from src.empirical_isopach.core.distributions import Marginals


def test_separated_mixture_quantiles_match_their_probabilities_and_batch():
    # The unsafeguarded lower quartile stalled at CDF 0.334342 for column 0.
    law = Marginals(
        [.45713109, .08083475, .46203416],
        [[32.47111056, 1.], [-94.11594075, 0.], [-93.39585656, 2.]],
        [[.526291972, .7], [.0190500188, .8], [141.934305, 1.]],
    )
    quantiles = []
    for p in (.025, .25, .5, .75, .975):
        q = law.quantile(p)
        np.testing.assert_allclose(law.cdf(q), p, rtol=0., atol=2.1e-12)
        for j in range(2):
            single = Marginals(law.weights, law.means[:, [j]], law.variances[:, [j]])
            expected = brentq(lambda v: single.cdf(v)[0] - p, -200., 200.)
            np.testing.assert_allclose([q[j], single.quantile(p)[0]], expected, rtol=0., atol=1e-9)
        quantiles.append(q)
    assert np.all(np.diff(quantiles, axis=0) > 0)
