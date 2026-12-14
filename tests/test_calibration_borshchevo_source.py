"""Source identity, ordered-array digests and historical median tracing without any refit."""

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_borshchevo_source as source
from src.empirical_isopach.core.distributions import Marginals


def test_engine_comparison_must_fail_only_for_the_archive():
    for commit, (n, checksum, engine, request) in source.SOURCES.items():
        matches = commit == source.PRODUCTION
        record = dict(commit=commit, source_files=n, source_sha256=checksum, engine_sha256=engine,
                      default=request, report_engine=source.SOURCES[source.PRODUCTION][2],
                      matches_report=matches)
        source.verify_identity(record)
        with pytest.raises(ValueError, match="Report identity"):
            source.verify_identity({**record, "matches_report": not matches})
        with pytest.raises(ValueError, match="historical"):
            source.verify_identity({**record, "source_sha256": "0"*64})


def test_scalar_type_endianness_and_order():
    x = np.arange(6)
    a = source.array_digest([("a", x), ("b", x)])
    assert source.array_digest([("a", x.astype(">i8")), ("b", x)]) == a
    for data in ([("b", x), ("a", x)], [("a", x), ("b", x[::-1])], [("a", x), ("b", x+0.)],
                 [("a", x), ("b", x.reshape(2, 3))]):
        assert source.array_digest(data) != a
    with pytest.raises(ValueError, match="Repeated"):
        source.array_digest([("same", x)]*2)


def test_gaussian_median_diagnostics():
    probs = np.array([.55, .35, .10])
    means = np.tile([[-1.3], [.6], [2.1]], (1, 55))
    law = Marginals(probs, means, .6*np.ones_like(means))
    return_value = np.exp(law.quantile(.5))
    result = source.median_diagnostic(law, return_value)
    assert 1 < result["evaluations"] <= 48 and result["stopped"]
    assert not result["fallback_candidates"] and result["max_log_shift"] < 1.e-14
    item = dict(commit=source.PRODUCTION, medians=dict(regional=result, bed=result))
    source.check_medians(item)
    with pytest.raises(ValueError, match="Repeated median"):
        source.median_diagnostic(law, return_value*1.00001)
    result["final_max"] = 1.e-8
    with pytest.raises(ValueError, match="residual"):
        source.check_medians(item)
