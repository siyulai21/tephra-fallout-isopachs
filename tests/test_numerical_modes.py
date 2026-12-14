"""The model choice is separate from the implementation used to evaluate it."""
from contextvars import copy_context
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks.wrapped_angular.backend_survey import make_fixture
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.core.fitting import model_input
from src.empirical_isopach.core.numerics import BACKENDS, REFERENCE, current_backend, using_numerics
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import basis
from src.empirical_isopach.models.wrapped_angular.packet import protocol, write
from src.empirical_isopach.models.wrapped_angular import report
from src.empirical_isopach.visualization.deposit_field import open_field


def test_context_ownership_and_invalid_inputs():
    assert current_backend().name == REFERENCE
    with using_numerics("accelerated") as choice:
        assert choice.batched and choice.guarded
        with using_numerics("guarded-quantiles") as inner:
            assert inner.guarded and not inner.batched
            snapshot = copy_context()
        assert current_backend() == choice
        with pytest.raises(RuntimeError):
            with using_numerics("batched-conditioning") as alt:
                assert alt.batched and not alt.guarded
                raise RuntimeError("simulated fit failure")
        assert current_backend() == choice
    assert snapshot.run(current_backend) == inner
    assert current_backend().name == REFERENCE
    with pytest.raises(ValueError, match="Unknown numerical"):
        with using_numerics("misspelled"):
            pass


def test_solver_switch_changes_near_plateau_behavior():
    law = Marginals([.5, .5], [[0.], [300.]], [[1.], [4.]])
    assert abs(law.quantile(.5).item()-100.) > 1.
    with using_numerics("accelerated"):
        # At the root the standardized tails have equal magnitude.
        assert law.quantile(.5).item() == pytest.approx(100., abs=1.e-9)
        np.testing.assert_allclose(law.quantiles([.75, .5, .25, .5])[:, 0],
                                   [300., 100., 0., 100.], atol=1.e-9)
    for mode in BACKENDS:
        with using_numerics(mode):
            for invalid in (0., 1., -1.e-300, np.nan, np.inf):
                with pytest.raises(ValueError):
                    law.quantile(invalid)
            assert law.quantiles([]).shape == (0, 1)


def tiny_field():
    spec = (12., 1., 1.)
    n = basis(np.zeros((1, 2)), 1., *spec).shape[1]
    coefs = Coefficients(spec, np.arange(2), np.zeros(2, dtype=int),
                         np.zeros((2, n)), np.eye(n))
    regional = RegionalField(1., np.array([.5, .5]), [coefs])
    return Deposit(regional, None, regional.coherent(4, 72613))


@pytest.mark.parametrize("mode", BACKENDS)
def test_packet_replay_restores_its_own_backend(tmp_path, mode, monkeypatch):
    meta = dict(vent_lonlat=[0., 0.], input_sha256="test")
    packet = tmp_path / "posterior.npz"
    with using_numerics(mode):
        field = tiny_field()
    write(packet, field, meta)
    with np.load(packet, allow_pickle=False) as saved:
        assert ("numerical_backend" in saved) == (mode != REFERENCE)
    receipt = dict(input_sha256="test", protocol=protocol("original"),
                   artifacts_sha256={packet.name: sha256(packet.read_bytes()).hexdigest()})
    if mode != REFERENCE:
        receipt["numerical_backend"] = mode
    manifest = tmp_path / "report.json"
    manifest.write_text(json.dumps(receipt))
    other = "reference" if mode != REFERENCE else "accelerated"
    seen = []
    original = Marginals.quantiles

    def record(law, levels):
        seen.append(current_backend().name)
        return original(law, levels)

    monkeypatch.setattr(Marginals, "quantiles", record)
    with using_numerics(other):
        view, _ = open_field(tmp_path, meta)
        xy = np.array([[3., 5.], [11., -8.]])
        view.values(xy, [.25, .5, .75])
        assert seen == [mode]
        assert current_backend().name == other
        receipt["numerical_backend"] = other
        manifest.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match="numerical backends"):
            open_field(tmp_path, meta)


def test_fixed_four_class_fixture_and_resume_binding(tmp_path, monkeypatch):
    path = make_fixture(tmp_path)
    out = tmp_path / "fit"
    data, meta = audited_data(model_input(path, out))
    assert len(data.xy) == 47
    assert (data.reported_minimum.sum(), data.interval.sum(), data.censored.sum()) == (8, 2, 3)
    assert not np.any(data.reported_minimum & data.censored)
    observed = []
    class ReachedIdentity(Exception):
        pass

    def capture(folder, identity):
        observed.append(identity)
        raise ReachedIdentity

    monkeypatch.setattr(report, "verified_release", capture)
    for mode in BACKENDS:
        with pytest.raises(ReachedIdentity):
            report.wrapped_dataset(path, out, resume=True, numerics=mode)
        assert observed[-1]["input_sha256"] == meta["input_sha256"]
        assert observed[-1].pop("numerical_backend") == mode
        assert observed[-1] == observed[0]
        assert current_backend().name == REFERENCE
