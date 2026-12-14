"""Complete-roster and block rejection tests without any historical field input."""

from itertools import product

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_kostenki_unscreened_archive as a


def fixture():
    rows = []
    g = a.gaussian
    settings = product(g.geo.SCALES, g.GEOMETRIES, g.geo.NOISES, g.ARCHIVES)
    for i, (scale, (amplitude, power), noise, (fraction, length, prior)) in enumerate(settings):
        rows.append(dict(index=i, scale=scale, amplitude=amplitude, power=power, noise=noise,
                         fraction=fraction, length=length, prior=prior,
                         order=" ".join(map(str, np.arange(12)+3)), variance=1., floor_slack=.5,
                         untilted=14, zero=156, sequential=712, draws=8192, sampled=4,
                         event_mean_error=0., event_covariance_error=0., response_error=0.,
                         variance_error=0., mean_error=0.))
    counts = np.zeros((256, 882), dtype="<i4")
    counts[:, :4] = 2048
    blocks = dict(counts=counts, denominator=np.full(256, 4096.), square=np.zeros(256))
    blocks.update({k: np.zeros((256, 4)) for k in ("numerator", "constant", "cross")})
    diagnostics = dict(sampled_groups=256, sampled_labels=4*256, mean_ratio=.5)
    return rows, blocks, diagnostics


def test_reject_altered_groups_and_oversized_residual():
    rows, _, diagnostics = fixture()
    a.check_groups(rows, diagnostics)
    for edit in (dict(variance=-1.), dict(order="3"), dict(event_mean_error=1.2e-8),
                 dict(sequential=0), dict(length=12.), dict(sampled=3), dict(draws=8193)):
        with pytest.raises(ValueError):
            a.check_groups([dict(rows[0], **edit), *rows[1:]], diagnostics)
    with pytest.raises(ValueError):
        a.check_groups(rows[:-1], diagnostics)


def test_reject_incomplete_counts_and_probability_blocks():
    _, parts, diagnostics = fixture()
    a.check_parts(parts, diagnostics)
    for edit in (dict(denominator=np.zeros(256)), dict(square=np.zeros(257)),
                 dict(cross=np.zeros((256, 3))), dict(counts=parts["counts"].astype(float)),
                 dict(numerator=np.full((256, 4), np.nan))):
        with pytest.raises(ValueError):
            a.check_parts(dict(parts, **edit), diagnostics)
    with pytest.raises(ValueError):
        a.check_parts(parts, dict(diagnostics, sampled_labels=1025))
