"""Independent checks on fit receipts and numerical-backend comparisons."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from benchmarks.wrapped_angular import backend_compare as compare
from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.core.numerics import REFERENCE
from src.empirical_isopach.models.wrapped_angular.report import verified_release, write_manifest

REFERENCE_CASE = "fuji-1707"


def publication(slug=REFERENCE_CASE):
    return Path(__file__).resolve().parents[1] / "eruptions" / slug / "results/wrapped-angular-covariance"


def test_retagging_a_release_cannot_change_the_model(tmp_path, published_artifacts):
    copytree(publication(), tmp_path, dirs_exist_ok=True)
    info = compare.load(tmp_path, "artifacts.json")["identity"]
    assert verified_release(tmp_path, info)
    for name, value in (
        ("numerical_backend", "accelerated"),
        ("observation_model", "unrecorded exclusions"),
        ("input_sha256", "different survey"),
        ("inventory_sha256", "different probes"),
        ("continuation", "different source"),
        ("name", "another eruption"),
        ("engine_sha256", "earlier algorithm"),
        ("protocol", "different model"),
        ("validation_design", "wrapped-outer-only-v1"),
        ("validation_sha256", "unexpected validation receipt"),
    ):
        changed = {**info, name: value}
        write_manifest(tmp_path, changed)
        assert not verified_release(tmp_path, changed), name
    # Re-labelling both JSON objects would still leave a reference posterior.
    changed = dict(info, numerical_backend="accelerated")
    path = tmp_path / "report.json"
    published = json.loads(path.read_text())
    path.write_text(json.dumps(dict(published, numerical_backend="accelerated")))
    write_manifest(tmp_path, changed)
    assert not verified_release(tmp_path, changed)


@pytest.mark.parametrize("slug", [REFERENCE_CASE, "tajogaite-2021"])
def test_current_real_packets_self_consistent(published_artifacts, slug):
    # Include a reference packet from before receipts named the numerical backend.
    folder = publication(slug)
    report, identity, sources, view = compare.signed(folder, REFERENCE)
    assert view.deposit.numerical_backend == REFERENCE
    assert report["input_sha256"] == identity["input_sha256"]
    assert sources["posterior.npz"] == report["artifacts_sha256"]["posterior.npz"]
    assert compare.contour_differences(folder, folder)["relative_volume"] == 0.0
    with pytest.raises(ValueError, match="Expected accelerated"):
        compare.signed(folder, "accelerated")


def test_a_different_engine_during_calculation_preserves_completed_release(tmp_path, monkeypatch, published_artifacts):
    from src.empirical_isopach.core.catalog import resolve_dataset
    from src.empirical_isopach.models.wrapped_angular import report

    copytree(publication(), tmp_path, dirs_exist_ok=True)
    expected = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def drifted(path, stage, *args):
        for key in report.RELEASE_FILES:
            (stage / key).write_bytes((tmp_path / key).read_bytes())
        changed = dict(compare.load(stage, "report.json"), engine_sha256="different revision")
        (stage / "report.json").write_text(json.dumps(changed))
        return changed

    monkeypatch.setattr(report, "_calculate", drifted)
    with pytest.raises(ValueError, match="changed during calculation"):
        report.wrapped_dataset(resolve_dataset(REFERENCE_CASE), tmp_path)
    assert all(p.read_bytes() == contents for p, contents in expected.items())
    assert not list(tmp_path.glob(".wrapped-fit-*"))


def test_normalized_mixture_rejects_percentile_drift():
    with pytest.raises(ValueError, match="normalized"):
        Marginals([0.5, 0.500009], [[0.0], [1.0]], [[1.0], [1.0]])
    assert Marginals([0.5, 0.5 + 1.0e-15], [[0.0], [1.0]], [[1.0], [1.0]]).cdf(np.inf)[0] == pytest.approx(
        1.0
    )


def test_probes_compare_tiny_depths_on_the_log_scale_and_keep_threshold_order():
    a = dict(
        sites=[dict(id="one", latent_cm=[0.0, 1.0e-15, 1.0]), dict(id="two", latent_cm=[0.1, 0.3, 1.0])],
        scenarios={"s": dict(effective_limit_cm={"one": 0.1, "two": 0.2}, probability_below=[0.7, 0.4])},
    )
    b = deepcopy(a)
    b["sites"][0]["latent_cm"][1] = 1.0e-8
    b["scenarios"]["s"]["probability_below"][0] += 5.0e-7
    diff = compare.archive_differences(a, b)
    assert diff["cdf"] > compare.CDF_TOL and diff["log_latent"] > 16.0 and diff["matching_zeros"] == 1
    b["scenarios"]["s"]["effective_limit_cm"] = {"two": 0.2, "one": 0.1}
    with pytest.raises(ValueError, match="position"):
        compare.archive_differences(a, b)
    b["sites"][0]["latent_cm"][0] = 1.0e-200
    with pytest.raises(ValueError, match="zero support"):
        compare.archive_differences(a, b)


def test_comparison_detects_discrete_differences_and_bad_values():
    for a, b in ((1, True), ([1], [1, 2]), (["left"], ["right"]), (1.0, np.inf), ({"x": 1}, {"y": 1})):
        with pytest.raises(ValueError):
            compare.same_structure(a, b)
    for a, b in (([1.0], [np.inf]), ([1.0], [2.0, 3.0]), ([-1.0], [0.0])):
        with pytest.raises(ValueError):
            compare.gap(a, b, relative=True)
    assert compare.gap([1.0e-20], [1.0e-19], relative=True) == pytest.approx(9.0)
    assert compare.positive_log_gap([0.0, 1.0e-60], [0.0, 1.0e-61]) == pytest.approx(np.log(10.0))
