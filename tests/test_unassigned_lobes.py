"""The lobe experiment is conditional on fixed published named fields."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import check_grad

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading
from src.empirical_isopach.joint_sps import evidence, lobes
from src.empirical_isopach.joint_sps.templates import EXCESS


def rings(count, bearings=18):
    """Known lobes sampled on eight rings, plus separate partial logs of A."""
    r, angle = np.meshgrid(np.geomspace(4, 125, 8), np.arange(bearings) * 2 * np.pi / bearings)
    r, angle = r.ravel(), angle.ravel()
    xy = r[:, None] * np.c_[np.sin(angle), np.cos(angle)]

    def bed(r):
        return 5 * np.exp(-r / 13)

    thickness = bed(r)
    for axis in np.arange(count) * 2 * np.pi / count:
        thickness += 70 * np.exp(-r / 58 - (1 - np.cos(angle - axis)) * r / 6)
    xx = np.vstack([xy, xy[::4] * .82])
    values = np.r_[thickness, bed(r[::4] * .82)]
    n = len(values)
    data = Observations(xx, np.log(values), np.zeros(n, bool), np.zeros(n), np.arange(n))
    rows = tuple(Reading(str(i), str(i), "ALL", "cumulative_all", "certain", (x,), "complete")
                 if i < len(r) else
                 Reading(str(i), str(i), "A", "single_phase", "certain", (x,), "partial")
                 for i, x in enumerate(values))
    return PhaseTable(data, rows, (0., 0.), "synthetic")


def test_insufficient_or_radially_separated_support():
    t = rings(2)
    d = t.data.subset(np.arange(8))
    repeated = d.subset(np.tile(np.arange(8), 10))
    assert lobes._groups(repeated, 1., 2)[1] == "few positions"
    rows = np.r_[np.arange(24), np.arange(72, 96)]
    d = t.data.subset(rows)
    xy = d.xy.copy()
    xy[24:] *= 100.
    assert lobes._groups(replace(d, xy=xy), 1., 2)[1] == "different distance bands"
    assert lobes.compare(t, None, None)[0] is None
    assert lobes.overlap(t, None, None).model is None


@pytest.mark.parametrize("count", (1, 2, 3))
def test_conditioning_and_selection(count):
    t = rings(count)
    sections, _, _, current, _ = evidence.reconstruct(t, resolution=(161, 240))
    original = current.log_total(t.data.xy)
    chosen, trials = lobes.compare(t, sections, current)
    extra = lobes.overlap(t, sections, current)
    accepted = [x for x in trials if not x.reason]
    if accepted:
        assert chosen is max(accepted, key=lambda x: x.gain - x.penalty).model
    else:
        assert chosen is current
    assert any(x.model is not None for x in trials)
    for trial in (*trials, extra):
        model = trial.model
        if model is None:
            assert trial.reason
            continue
        assert model.owners.count(EXCESS) == trial.count
        assert len(model.volumes) == len(model.components)
        assert model.named_km3 == pytest.approx(current.named_km3)
        np.testing.assert_array_equal(model.total_grid(named_only=True).log10_cm,
                                      current.total_grid(named_only=True).log10_cm)
        total = np.exp(model.log_components(t.data.xy)).sum(axis=1)
        np.testing.assert_allclose(total, np.exp(model.log_total(t.data.xy)))
        cost, _ = lobes._section_term(t, sections, model)
        x = np.linspace(-.1, .1, len(model.components))
        assert check_grad(lambda a: cost(a)[0], lambda a: cost(a)[1], x) < 1.e-3
        if not trial.reason:
            assert trial.overrun_change <= 1.e-10 and trial.gain > trial.penalty
        with pytest.raises(ValueError, match="one segmented"):
            lobes.compare(t, sections, model)
    np.testing.assert_array_equal(original, current.log_total(t.data.xy))
