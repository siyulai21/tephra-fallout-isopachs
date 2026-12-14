"""Audit published multi-site replays, timings and label explanations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.enco_collect import conditioning
from benchmarks.wrapped_angular.enco_ep_benchmark import (
    ACCELERATED_ENGINE, INCOMING, PRIMARY, REFERENCE_ENGINE, REGIONS, SIZES, check_packet_engine,
)
from benchmarks.wrapped_angular.enco_ep_labels import equivalent
from benchmarks.wrapped_angular.enco_ep_pairs import PAIRED

ROOT = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance/enco-conditioning"
SURVEYS = PRIMARY
IDENTITY = ["input_sha256", "posterior_sha256", "mode", "rows", "intervals", "upper_only"]


def read(name):
    return pd.read_csv(ROOT / (name+".csv"))


def assert_keys(table, dimension, keys, slugs=SURVEYS):
    actual = list(zip(table.slug, table[dimension], strict=True))
    assert sorted(actual) == sorted((s, k) for s in slugs for k in keys)


def test_collector_rejects_duplicated_workloads_and_mixed_packet_digests(tmp_path):
    source, output = tmp_path / "partial", tmp_path / "combined"
    source.mkdir()
    for name in ("groups", "blocks", "posterior", "pairs", "labels", "backend-groups", "backend-posteriors"):
        rows = pd.read_csv(ROOT / (name+".csv"), dtype=str, keep_default_na=False)
        for slug, block in rows.groupby("slug"):
            block.to_csv(source / f"{slug}-{name}.csv", index=False)
    with pytest.raises(ValueError, match="Found 2 files"):
        conditioning([source, source], output)
    name = source / "mocho-enco-blocks.csv"
    table = pd.read_csv(name, dtype=str)
    table.iloc[:-1].to_csv(name, index=False)
    with pytest.raises(ValueError, match="Incomplete blocks"):
        conditioning([source], output)
    table.assign(posterior_sha256="0"*64).to_csv(name, index=False)
    with pytest.raises(ValueError, match="Inconsistent survey"):
        conditioning([source], output)
    assert not output.exists()
    table.to_csv(name, index=False)
    conditioning([source], output)
    pd.testing.assert_frame_equal(read("blocks"), pd.read_csv(output / "blocks.csv"))


def test_fixture_does_not_accept_a_mislabeled_packet(tmp_path):
    path = tmp_path / "posterior.npz"
    old = dict(engine_sha256=REFERENCE_ENGINE, fit=dict(continuation="crosswind-polar"))
    later = dict(old, engine_sha256=ACCELERATED_ENGINE, numerical_backend="accelerated")
    np.savez(path, continuation="crosswind-polar")
    check_packet_engine("calbuco-2015", tmp_path, old)
    with pytest.raises(ValueError):
        check_packet_engine("chaiten-2008", tmp_path, later)
    np.savez(path, continuation="crosswind-polar", numerical_backend="accelerated")
    check_packet_engine("chaiten-2008", tmp_path, later)
    with pytest.raises(ValueError):
        check_packet_engine("chaiten-2008", tmp_path, dict(later, engine_sha256=REFERENCE_ENGINE))
    with pytest.raises(ValueError):
        check_packet_engine("calbuco-2015", tmp_path, old)


def test_replays_use_exact_inputs_and_every_planned_case():
    archive = read("posterior").set_index("slug")
    assert archive.index.is_unique
    assert set(archive.index) == set(SURVEYS)
    assert (archive.locations == 96).all()
    assert (archive.review_ratio < 1.).all()
    assert (archive.weight_total_variation < 1.e-8).all()
    for key in ("input_sha256", "posterior_sha256"):
        assert archive[key].str.fullmatch("[0-9a-f]{64}").all()
    for slug, (_, expected) in INCOMING.items():
        if slug in SURVEYS:
            assert archive.loc[slug].input_sha256 == expected
    for name in ("groups", "blocks", "pairs", "labels", "backend-groups", "backend-posteriors"):
        table = read(name).set_index("slug")
        pd.testing.assert_frame_equal(table[IDENTITY], archive.loc[table.index, IDENTITY])
        if "components" in table:
            pd.testing.assert_series_equal(table.components, archive.loc[table.index].components)
    blocks = read("blocks")
    assert_keys(blocks, "region", REGIONS)
    assert (blocks.repeats == 3).all() and (blocks.locations == 96).all()
    assert (blocks.min_radius_km > 0.).all() and (blocks.max_radius_km <= 12743.).all()
    assert (blocks.block_cpu_s >= blocks[["distribution_cpu_s", "quartiles_cpu_s"]].max(axis=1)).all()


def test_complete_label_trace_uses_identical_prior_and_conditional_law():
    changed = read("posterior").query("changed_assignments > 0")
    assert list(changed.slug) == ["hudson-1991"]
    labels = read("labels")
    assert set(labels.slug) == set(changed.slug)
    assert labels.draw.nunique() == len(labels) == changed.changed_assignments.sum() == 10
    assert (labels.scalar_shape == labels.batched_shape).all()
    assert labels.equal_priors.all() and labels.equal_law.all()
    assert (labels.eccentricity == 0.).all() and (labels.log_field_error == 0.).all()
    assert (labels.beta_error_batch == 0.).all() and (labels.beta_error_archive < 1.e-8).all()
    for row in labels.itertuples():
        assert equivalent(row.archived_shape, row.scalar_shape)


def test_group_replays_keep_stopping_steps_and_all_timing_sizes():
    old, production = read("groups"), read("backend-groups")
    for table in (old, production):
        assert_keys(table, "requested", SIZES)
        assert (table.repeats == 3).all()
        assert (table.scalar_cpu_s > 0.).all()
    assert (old.shapes == np.minimum(old.requested, old.max_group)).all()
    pd.testing.assert_frame_equal(old[["slug", "group_id", "shapes"]],
                                  production[["slug", "group_id", "shapes"]])
    assert (old.changed_stops == 0).all() and (old.review_ratio < 1.).all()
    np.testing.assert_allclose(old.speedup, old.scalar_cpu_s / old.batched_cpu_s, rtol=1.e-10)
    np.testing.assert_allclose(production.scalar_speedup, production.scalar_cpu_s / production.production_cpu_s,
                               rtol=1.e-10)
    for method in ("scalar", "prototype"):
        assert (production[method+"_changed_stops"] == 0).all()
        assert (production[method+"_review_ratio"] < 1.).all()
    scalar = (production.shapes == 1) | ((production.intervals + production.upper_only) <= 1)
    assert production.loc[scalar, "scalar_identical"].all()


def test_whole_posteriors_retain_draw_assignments_and_coefficients():
    pairs, integrated = read("pairs"), read("backend-posteriors")
    assert_keys(pairs, "repeat", (1, 2, 3), PAIRED)
    assert (pairs.scalar_first == (pairs.repeat != 2)).all()
    np.testing.assert_allclose(pairs.speedup, pairs.scalar_cpu_s / pairs.batched_cpu_s, rtol=1.e-10)
    assert set(integrated.control) == {"reference", "prototype"}
    assert list(integrated[integrated.control == "reference"].slug) == ["calbuco-2015"]
    assert_keys(integrated[integrated.control == "prototype"], "probes", (96,))
    for table in (pairs, integrated):
        assert (table.changed_assignments == 0).all()
        assert (table.weight_total_variation < 1.e-8).all()
        assert (table.review_ratio < 1.).all()
        assert (table.filter(regex="_error$").to_numpy() < 1.e-8).all()
