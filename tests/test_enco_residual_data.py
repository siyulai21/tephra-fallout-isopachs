"""Check the all-reading intercept and the transfer joins without field archives."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular import enco_residual_study as study
from benchmarks.wrapped_angular.enco_overlap import Weights, transfer, variation


@pytest.mark.parametrize("bounds", [0, 2])
def test_all_reading_precision_including_a_duplicate(bounds):
    xy = np.array([0., 0., 1., 2.])
    basis = np.column_stack([np.full(4, 4.), xy, xy**2])
    local = .3*np.exp(-np.abs(xy[:, None]-xy))
    d = SimpleNamespace(censored=np.arange(len(xy)) >= 4-bounds, log_sd=np.linspace(0., .1, 4))
    h = SimpleNamespace(basis=basis, gram=basis@basis.T+local, independent=.22, scale=1., amplitude=2., power=1.)
    noise = local+np.diag(h.independent**2+d.log_sd**2+1.e-9)
    K = h.gram+np.diag(h.independent**2+d.log_sd**2+1.e-9)
    cholesky = np.linalg.cholesky(K)
    proj = np.linalg.solve(cholesky, basis)
    A, T = proj[~d.censored], proj[d.censored]
    g = SimpleNamespace(C=np.eye(3)-A.T@A, T=T, design=(1., 2., 1.))
    check = study.innovation(g, h, d)
    oracle = np.linalg.inv(np.eye(3)+basis.T@np.linalg.solve(noise, basis))[0, 0]
    assert check["remaining"] == pytest.approx(oracle, abs=1.e-14)
    assert check["direct_error"] < 1.e-14 and check["lower_limit"] < oracle
    assert (check["removed"] > 0.) == bool(bounds)
    g.T = np.ones_like(T) if bounds else np.ones((1, 3))
    with pytest.raises((ArithmeticError, ValueError)):
        study.innovation(g, h, d)


def test_absent_or_corrupt_checkpoint_is_never_recomputed(tmp_path):
    record = {"slug": "synthetic"}
    args = (tmp_path, record, None, None, None)
    with pytest.raises(FileNotFoundError):
        study.read_block(*args)
    path = tmp_path/"blocks/synthetic.npz"
    path.parent.mkdir()
    path.write_bytes(b"data")
    path.with_suffix(".sha256").write_text(sha256(b"other").hexdigest())
    with pytest.raises(ValueError, match="digest"):
        study.read_block(*args)
    assert path.read_bytes() == b"data"


@pytest.mark.parametrize("point", [False, True])
def test_two_directions_and_probability_ceiling_join(monkeypatch, point):
    a, b = np.log([.1, .35, .55]), np.log([.4, .12, .48])
    p, q = Weights.from_logs(a, a), Weights.from_logs(b, b)
    upper = np.array([.1, 1.5, .35])
    logs = np.repeat(np.array([a, b])[:, None, :, None], 6, axis=-1)
    slug, settings = (study.SLUG, [0]) if point else ("synthetic", [64, 256])
    tv = variation(p, q, upper, point=point)
    rows = [dict(subdivisions=k, **tv, **study.prior.ratios(logs, 1, 2)) for k in settings]
    table = pd.DataFrame(rows).set_index("subdivisions")
    source, target, direction = (q, p, "q_to_p") if point else (p, q, "p_to_q")
    r = np.array([.16, .03, .005, 1.e-5])
    monkeypatch.setattr(study.prior, "frozen", lambda _: (r, np.zeros(4)))
    rows = []
    for k in settings:
        for budget, t in zip(r, study.prior.LEVELS, strict=True):
            value, _ = transfer(source, target, upper, budget, tv["state_high"])
            rows.append(dict(subdivisions=k, direction=direction, threshold_km3=t, limit=budget,
                             best=value["best"], old_target_lower=0.))
    prior = pd.DataFrame(rows)
    lower = upper if point else .8*upper
    result = study.summarize(slug, logs, lower, table, prior)
    assert len(result["variation"]) == len(settings)
    assert len(result["decisions"]) == len(rows)
    for item in result["decisions"]:
        assert item["direction"] == direction
        assert item["source"] <= item["limit"]
        assert item["attainable"] <= item["state_upper"]+1.e-12
    prior.loc[0, "limit"] += .0001
    with pytest.raises(ValueError, match="budget"):
        study.summarize(slug, logs, lower, table, prior)
