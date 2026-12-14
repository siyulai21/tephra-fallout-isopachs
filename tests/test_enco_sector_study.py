"""Identity, checkpoint replay and complete-denominator tests for sector sums."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_ndtr

from benchmarks.wrapped_angular.enco_sector_study import (
    LEVELS, MODES, SLUG, checkpoint, compare, concatenate, publish, validate_block, verify_history,
)


def synthetic_block():
    repeated = np.tile(np.arange(882), 16)
    chosen = np.flatnonzero(repeated < 16)
    shape = (len(chosen), 2)
    mean = np.full(shape, 5.)
    high = np.ones(shape)
    return dict(log_weight=np.zeros(len(repeated)), old=np.full((len(repeated), 2), np.log(.2)),
                chosen=chosen, flags=np.ones((len(chosen), 3), dtype=bool),
                expansion=log_ndtr(mean-np.log(LEVELS)), method=np.full(shape, "median"),
                mean=mean, sd_low=high, sd_high=high, certificates=np.ones(len(chosen), dtype=int))


def test_frozen_dependent_ceilings_and_original_controls():
    old, top = verify_history()
    assert len(old) == len(top) == 6
    assert (np.exp(old) <= top.loc[old.index]).all()
    assert np.exp(old[MODES[0], LEVELS[0]]) < top[MODES[2], LEVELS[0]]
    assert np.exp(old[MODES[1], LEVELS[1]]) < top[MODES[2], LEVELS[1]]


def test_checkpoint_replays_only_a_matching_identity(tmp_path):
    path = tmp_path/"temp.npz"
    identity = (path, "abc", SLUG, MODES[0], (3., 1., 2.))
    old = checkpoint(*identity, synthetic_block, resume=False)
    fresh = checkpoint(*identity, None, resume=True)
    for key, value in old.items():
        np.testing.assert_array_equal(value, fresh[key])
    with pytest.raises(FileExistsError):
        checkpoint(*identity, synthetic_block, resume=False)
    with pytest.raises(ValueError):
        checkpoint(path, "abc", SLUG, MODES[1], identity[-1], None, resume=True)
    path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError):
        checkpoint(*identity, None, resume=True)


def test_inconsistent_selection_or_witness_is_rejected():
    for field in ("chosen", "mean", "sd_high", "certificates"):
        x = synthetic_block()
        x[field].flat[0] += 10
        with pytest.raises((AssertionError, ValueError)):
            validate_block(x)


def test_partial_coverage_improves_only_selected_labels_and_preserves_others():
    x = synthetic_block()
    blocks = [dict(x, chosen=x["chosen"]+16*882*k) for k in range(16)]
    raw = concatenate(blocks)
    prior = {(MODES[0], t): np.log(.2) for t in LEVELS}
    top = {key: 1. for key in prior}
    checks, totals, detail = publish(MODES[0], raw, prior, top)
    assert len(checks) == 256 and (checks.selected == 16).all()
    assert len(totals) == 2 and (totals.selected == 4096).all()
    assert len(detail) == 2*4096 and max(detail["shape"]) == 15
    np.testing.assert_allclose(totals.selected_mass, 16./882.)
    np.testing.assert_allclose(totals.previous, .2)
    expected = .2+(16./882.)*np.maximum(0., np.exp(x["expansion"][0])-.2)
    np.testing.assert_allclose(totals.updated, expected)
    assert totals.improved.tolist() == [4096, 0]
    assert set(detail[detail.threshold_km3 == LEVELS[1]].winning_rule) == {"previous"}


def test_decisions_retain_original_separation_and_withhold_a_close_call():
    frame = pd.DataFrame([
        dict(mode=mode, threshold_km3=t, previous=.05, updated=(.1+1.e-11, .16, .06)[i],
             upper=(.23, .2, .1)[i])
        for t in LEVELS for i, mode in enumerate(MODES)
    ])
    table = compare(frame)
    assert set(table.previous_larger) == {"unresolved"}
    assert table.updated_larger.tolist() == ["unresolved", "unresolved", MODES[1]]*2
    with pytest.raises(ValueError):
        compare(frame.iloc[:-1])
    frame.loc[0, "updated"] = .5
    with pytest.raises(ArithmeticError):
        compare(frame)
