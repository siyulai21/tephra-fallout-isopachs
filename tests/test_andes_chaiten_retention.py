from itertools import permutations

import numpy as np

from scipy.stats import spearmanr

from benchmarks import andes_chaiten_retention as retention


def test_exact_permutation_reference_including_ties():
    y = np.array([1., 2., 2., 4., 5.])
    scores, frequency, norm = retention.exact_null(y)
    reference = np.array([spearmanr(x, y).statistic for x in permutations(range(len(y)))])
    values = np.repeat(scores, frequency)/np.sqrt(norm)
    np.testing.assert_allclose(np.sort(reference), values, atol=1e-12)
    # A strictly monotone sequence against a random permutation gives a
    # symmetric law and the two-sided probability 2/n! at perfect correlation.
    _, freq, _ = retention.exact_null(np.arange(6))
    assert freq[0] == freq[-1] == 1 and freq.sum() == 720
