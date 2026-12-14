"""The frozen 328-site input is a superseded numerical control only."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_ep_benchmark import EXTENSION, INCOMING, PRIMARY, REGIONS, SIZES

BASE = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance/enco-conditioning"
CONTROL = BASE / "chaiten-328"


def test_fixed_chaiten_extension_is_separate_from_primary_seven():
    slug, = EXTENSION
    assert slug == "chaiten-2008" and slug not in PRIMARY
    filename, expected = INCOMING[slug]
    path = CONTROL / filename
    assert sha256(path.read_bytes()).hexdigest() == expected
    data = pd.read_csv(path)
    assert len(data) == data.EvidenceID.nunique() == 328
    assert data.Kind.eq("upper_limit").sum() == 10
    assert data.Kind.eq("interval").sum() == 4
    assert data.Reported_lower_limit_cm.notna().sum() == 5
    assert slug not in pd.read_csv(BASE / "posterior.csv").slug.to_list()


def test_frozen_chaiten_control_replays_include_independent_full_scalar_comparison():
    slug, = EXTENSION
    hashes = set()
    tables = {}
    for name in ("groups", "backend-groups", "blocks", "posterior", "backend-posteriors"):
        frame = pd.read_csv(CONTROL / (name+".csv"))
        assert set(frame.slug) == {slug}
        assert set(frame.input_sha256) == {INCOMING[slug][1]}
        assert frame.posterior_sha256.str.fullmatch("[0-9a-f]{64}").all()
        assert (frame.rows == 328).all() and (frame.intervals == 4).all() and (frame.upper_only == 10).all()
        hashes.update(frame.posterior_sha256)
        tables[name] = frame
    assert len(hashes) == 1
    blocks = tables["blocks"]
    assert list(blocks.region) == list(REGIONS) and (blocks.locations == 96).all()
    for name in ("groups", "backend-groups"):
        frame = tables[name]
        assert list(frame.requested) == list(SIZES)
        assert (frame.repeats == 3).all()
        assert (frame.filter(regex="changed_stops$").to_numpy() == 0).all()
        assert (frame.filter(regex="review_ratio$").to_numpy() < 1.).all()
    a, b = tables["groups"], tables["backend-groups"]
    np.testing.assert_array_equal(a.shapes, b.shapes)
    np.testing.assert_array_equal(a.group_id, b.group_id)
    np.testing.assert_allclose(b.scalar_cpu_s/b.production_cpu_s, b.scalar_speedup, rtol=1.e-10)
    production = tables["backend-posteriors"]
    assert list(production.control) == ["prototype", "reference"] and (production.probes == 96).all()
    for frame in (tables["posterior"], production):
        assert (frame.changed_assignments == 0).all()
        assert (frame.review_ratio < 1.).all()
        assert (frame.weight_total_variation < 1.e-8).all()
        assert (frame.log_mean_error < 1.e-8).all() and (frame.cdf_error < 1.e-8).all()
