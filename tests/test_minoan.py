"""Audit arithmetic and right-censoring checks independent of the implementation."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.special import log_ndtr

from benchmarks.minoan import prepare_inputs, source_rows, classify
from src.empirical_isopach.core.observations import Observations, read_observations
from src.empirical_isopach.core.likelihood import censored_terms
from src.empirical_isopach.core.distributions import LogMixture
from src.empirical_isopach.core.audit import audited_data


@pytest.mark.parametrize('z', [-30., -3., 0., 4.])
def test_lower_bound_likelihood_derivatives_and_survival_probability(z):
    f, limit, sd = np.array([z*.7]), np.array([0.]), np.array([.7])
    loss, gradient, hessian = censored_terms(f, limit, sd, lower=True)
    np.testing.assert_allclose(loss, -log_ndtr(z))
    numeric_g = approx_derivative(lambda a: censored_terms(a, limit, sd, True)[0], f).ravel()
    numeric_h = approx_derivative(lambda a: censored_terms(a, limit, sd, True)[1], f).ravel()
    np.testing.assert_allclose(gradient, numeric_g, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(hessian, numeric_h, rtol=2e-4, atol=1e-7)


def test_censor_scores_use_correct_tail_in_mixture():
    data = Observations([[0,0],[1,1],[2,2]],[2,2,2],[False,True,True],[0,0,0],[1,2,3],[False,False,True])
    mean, variance = np.zeros(3), np.ones(3)
    expected = np.array([-.5*(np.log(2*np.pi)+4),log_ndtr(2),log_ndtr(-2)])
    distribution = LogMixture([1],mean[None,:],variance[None,:])
    np.testing.assert_allclose(distribution.log_score(data.log_value,data.censored,data.lower_censored),expected)
    assert data.subset([2,0]).lower_censored.tolist()==[True,False]
    with pytest.raises(ValueError,match='also be marked censored'):
        Observations([[0,0]],[0],[False],[0],[1],[True])


def test_combined_audit_sums_fallout_removes_flow_and_keeps_bounds():
    provenance = prepare_inputs()
    assert provenance['cases']['combined']['n_measurements']==92
    assert provenance['cases']['combined']['n_lower_limits']==9
    rows = {r['map_id']:r for r in source_rows()}
    assert classify(rows[11])[:2]==('measurement',34.)  # 25 + 9, not 49 incl. flow
    assert classify(rows[14])[:2]==('measurement',16.)  # 12 + 4, not 25
    assert classify(rows[10])[:2]==('lower_limit',31.) # incomplete, not exact
    assert classify(rows[13])[:2]==('lower_limit',46.) # 40 + 6 recovered fallout
    assert classify(rows[63])[:2]==('measurement',2.)  # explicit total, uncertain partition
    assert classify(rows[83])[0] is None
    assert classify(rows[85])[0] is None
    assert classify(rows[89])[0] is None
    assert classify(rows[9])[0] is None                # not reached, not zero
    assert classify(rows[85],'component_conflicts')[:2]==('measurement',5.)
    assert classify(rows[85],'total_conflicts')[:2]==('measurement',15.)
    data,meta=read_observations('data/eruptions/Minoan_tephra.csv')
    assert meta['n_measurements']==92 and meta['n_lower_limits']==9 and meta['n_upper_limits']==0
    assert data.lower_censored.sum()==9


def test_published_minoan_minima_are_point_events_at_the_audited_values():
    home = Path(__file__).resolve().parents[1]
    from src.empirical_isopach.core.catalog import datasets

    record = next(r for r in datasets() if r["slug"] == "minoan")
    reported, _ = read_observations(home / "data" / record["reported_file"])
    fitting, _ = audited_data(record["path"])
    minima = reported.lower_censored & ~reported.interval
    row_ids = reported.row_ids[minima]
    audit = json.loads((home / "data" / record["audit"]).read_text())
    assert len(row_ids) == audit["reported_events"]["lower_limit"]
    assert reported.interval.sum() == audit["reported_events"]["interval"]
    survey = pd.read_csv(home / "data" / record["reported_file"])
    precursor, = survey.index[survey.EvidenceID == "EV-S36"] + 2
    assert precursor in row_ids and survey.loc[precursor - 2, "Limit_cm"] == 3.5
    np.testing.assert_array_equal(fitting.row_ids[fitting.reported_minimum], row_ids)
    np.testing.assert_allclose(fitting.log_value[fitting.reported_minimum], reported.log_value[minima])
    sites = pd.read_csv(home / "eruptions/minoan/results/wrapped-angular-covariance/measured-sites.csv.gz")
    # The archived wrapped fit predates the four-pulse section.
    earlier = next(r for r in record["previous_inputs"] if "pre-pulse-overlay" in r["file"])
    prior, _ = read_observations(home / "data" / earlier["reported_file"])
    original = prior.row_ids[prior.lower_censored & ~prior.interval]
    previous = pd.read_csv(home / "data" / earlier["reported_file"])
    old_minima = set(previous.EvidenceID.iloc[original - 2])
    assert len(original) == 63
    # Check the signed Poseidon edition before Teos and the four Vema split logs.
    from benchmarks.phase_sources import encode, index, rows

    prior = next(r for r in record["previous_inputs"] if "pre-poseidon" in r["file"])
    prior_rows = index(rows(home / "data" / prior["reported_file"]), "EvidenceID")
    later = {"D26-129", "K23-056", "K23-057", "K23-058", "K23-059"}
    stations = rows(home / "data" / record["reported_file"])
    signed = [prior_rows[r["EvidenceID"]] if r["EvidenceID"] in later else r for r in stations]
    digest = "c4592e39e751dfb60db1f0506966d7493933ddc9213ae8bc44a0ff01f5bbde2e"
    assert sha256(encode(signed)).hexdigest() == digest
    overlay = pd.DataFrame(signed)
    assert set(overlay.loc[overlay.Kind == "lower_limit", "EvidenceID"]) == old_minima | {
        "EV-S36", "K23-041", "K23-057"}
    assert (overlay.Kind == "interval").sum() == 12
    assert survey.EvidenceID.is_unique and survey.Kind.value_counts().to_dict() == audit["reported_events"]
    assert "K23-049" in set(previous.EvidenceID) - set(survey.EvidenceID)
    assert (sites.set_index("row_id").loc[original, "kind"] == "point").all()
    current = pd.read_csv(home / "eruptions/minoan/results/steered-phase-shapes/sites.csv")
    assert current.row_id.is_unique and set(current.row_id) == set(fitting.row_ids)
