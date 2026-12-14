"""End-to-end label accounting with two independent censored observations."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.enco_convex_study import (
    EXACT, HISTORY, component_table, load, save, signature, summarize,
)
from benchmarks.wrapped_angular.enco_convex_verify import residual
from benchmarks.wrapped_angular.enco_envelope import Mesh


def labels():
    # Two omitted labels followed by two retained-only and two occupied labels.
    # The reading pair is independent of the log field in each label.
    category = np.array([0, 1, 2, 2, 3, 3])
    event = np.full((6, 2), -np.log(4.))
    group = SimpleNamespace(mu=np.zeros((6, 2)), H=np.eye(2), lo=np.full(2, -np.inf), hi=np.zeros(2),
                            T=np.zeros((2, 1)), C=np.array([[.4]]), b=np.arange(-2., 4.)[:, None]*.2)
    # Four equal cells with a constant log Gaussian field and total area factor one.
    grid = Mesh(np.array([0., 1.]), 4, None, None, None, None, np.full(4, 25000.))
    c, d = np.ones((4, 1)), np.zeros((4, 1))
    base = np.zeros((4, 6))
    geometry = base, base-np.log(4.), c, d, c, d
    return category, event, group, grid, geometry, np.array([1., 8., 32., 1.e4])


def test_native_survey_resume_retains_bounds_and_rejects_changed_inputs(tmp_path):
    category, event, group, grid, geometry, levels = labels()
    integrals, values, counts = component_table(category, event, group, grid, geometry, levels)
    path = tmp_path/"survey.npz"
    codes = [signature(name) for name in HISTORY]
    assert len(set(codes)) == 2
    groups = [dict(group=0, **counts)]
    save(path, codes[0], category, event, integrals, values, groups, levels)
    restored, mass, outcomes, diagnostics = load(path, codes[0], category, levels)
    np.testing.assert_array_equal(restored, event)
    np.testing.assert_array_equal(mass, integrals)
    assert groups == diagnostics and set(outcomes) == set(values)
    for field in values:
        np.testing.assert_array_equal(outcomes[field], values[field])
    for inputs in ((codes[1], category, levels), (codes[0], category[::-1], levels),
                   (codes[0], category, levels*2.)):
        with pytest.raises(ValueError, match="Different study"):
            load(path, *inputs)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Changed survey"):
        load(path, codes[0], category, levels)


def test_unsorted_ratio_residual_checks_both_signs_and_rare_masses():
    # The first two labels are omitted with unit probability ceiling. The
    # optimum puts both at their upper weights and a zero-value label at low.
    lo = np.log([1., 2., 7.])-80000.
    hi = np.log([3., 4., 19.])-80000.
    values = np.array([0., 0., -np.inf])
    q = np.log(.5)
    assert abs(residual(lo, hi, values, q)) < 1.e-10
    assert residual(lo, hi, values, q-.01) > 0. > residual(lo, hi, values, q+.01)
    assert residual([-np.inf]*3, hi, values, 0.) == 0.
    assert residual(lo, hi, values, -np.inf) == np.inf
    assert residual(lo, hi, [-np.inf]*3, -np.inf) == 0.
    assert residual(lo, hi, [-np.inf]*3, q) == -np.inf
    with pytest.raises(ValueError):
        residual(hi, lo, values, q)


def test_disjoint_omitted_labels_are_given_ceiling_one_for_every_method():
    category, event, group, grid, geometry, levels = labels()
    membership = category[None, :]
    integrals, values, counts = component_table(category, event, group, grid, geometry, levels)
    assert not counts["unresolved"] and not counts["fallback"] and not counts["capped"]
    # The old probability cap for two independent readings is min(.5,.5)=.5,
    # twice the exact joint probability and the matched Gaussian's mean factor.
    expected = group.b[2:, 0]+.2
    np.testing.assert_allclose(integrals, expected-np.log(2.), atol=1.e-12)
    theoretical = np.minimum(0., expected[:, None]-np.log(levels))
    np.testing.assert_allclose(values["cells_first"], theoretical, atol=1.e-12)
    np.testing.assert_allclose(values["vertices_first"], theoretical, atol=1.e-12)
    np.testing.assert_array_equal(values["cells_combined25"], values["vertices_combined25"])
    observations = []
    for j in range(4):
        n = int((category >= j).sum())
        mean = 2.*np.exp(group.b[category >= j, 0]+.2).mean() if j > 0 else np.nan
        val = np.log(.25*n/len(category))
        observations.append(dict(components=n, log_evidence_lower=val, log_evidence_upper=val,
                                 log_evidence_order128=val, upper_2048_km3=mean, best_upper_km3=mean))
    previous = pd.DataFrame(observations, index=EXACT)
    evidence = np.zeros((1, 6, 4))
    evidence[:, :, 1:] = -np.log(4.)
    result = summarize(membership, evidence, integrals, values, previous, levels)
    assert len(result["bounds"]) == 4*4*18 and len(result["decisions"]) == 16
    decisions = pd.DataFrame(result["decisions"])
    for j, row in enumerate(result["populations"]):
        panel = decisions[decisions.population == EXACT[j]]
        unseen = int(((category >= j) & (category < 2)).sum())
        assert row["unit_ceiling"] == unseen
        assert row["components"] == unseen+row["analyzed"]
        fraction = unseen/row["components"]
        np.testing.assert_allclose(row["excluded_upper"], fraction, atol=1.e-12)
        remain = np.exp(values["combined"][category[2:] >= j]).mean(axis=0)
        np.testing.assert_allclose(panel.combined, fraction+(1.-fraction)*remain, atol=1.e-12)
        assert (panel.best <= panel.combined).all()
    assert all(x["prefix_blocks"] <= 5 for x in result["bounds"])
    previous.loc["prefix", "best_upper_km3"] = np.nan
    with pytest.raises(ArithmeticError):
        summarize(membership, evidence, integrals, values, previous, levels)


def test_unresolved_mass_retains_the_unit_upper_and_uninformative_chord():
    category, event, group, grid, geometry, levels = labels()
    event[2:, 0] = -np.inf
    _, values, counts = component_table(category, event, group, grid, geometry, levels)
    assert counts["unresolved"] == 4
    for key, val in values.items():
        np.testing.assert_array_equal(val, -np.inf if "chord" in key else 0.)
    assert component_table(category*0, event, group, grid, geometry, levels) is None
