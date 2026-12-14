"""Verify direction, interval pairing, matched public policy and fit receipts."""

from hashlib import sha256
import json
from math import erfc, exp, pi, sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import calbuco_qualifier_fits as fits
from benchmarks.wrapped_angular import calbuco_qualifiers as design
from src.empirical_isopach.core.likelihood import normal_log_event


@pytest.fixture(scope="module")
def inputs():
    return design.scenarios()[0]


def test_roster_and_public_policy(inputs):
    assert tuple(inputs) == tuple(design.COUNTS)
    original = inputs["inherited"][1]
    hashes = set()
    for case, (body, data) in inputs.items():
        assert design.counts(data) == design.COUNTS[case]
        hashes.add(sha256(body).hexdigest())
        assert not data.reported_minimum.any() or case == "extra-public"
        assert set(data.row_ids[data.interval]) == set(original.row_ids[original.interval])
        row_ids = {
            i: r["EvidenceID"] for i, r in enumerate(design.tab(design.ROOT / design.archive.ACCEPTED), 2)
        }
        row_ids.update({207: "V-Cz.18", 208: "V-CAL002"})
        limits = lambda mask: {row_ids[i] for i in data.row_ids[mask]}
        assert limits(data.lower_censored & ~data.interval) == (
            set(design.LOWER) if case in ("lower", "signed", "extra") else set()
        )
        expected = set(design.UPPER) if case not in ("inherited", "lower") else set()
        assert limits(data.censored & ~data.lower_censored) == (
            expected | (set(design.EXTRA) if case.startswith("extra") else set())
        )
    assert len(hashes) == 6
    assert inputs["extra-public"][1].reported_minimum.sum() == 4
    for a, b in (("signed", "upper"), ("lower", "inherited"), ("extra", "extra-public")):
        x, y = inputs[a][1], inputs[b][1]
        assert len(set(x.row_ids[x.lower_censored]) ^ set(y.row_ids[y.lower_censored])) == 4
        with pytest.raises(ValueError, match="fingerprint"):
            design.numerical_identity(x, y)


def test_mixed_event_density_and_masses():
    # Independent probability integrals under two sets of Gaussian means.
    y = np.array([0.8, -1, 2, -0.25])
    sigma = np.array([2, 0.75, 0.3, 0.5])
    mu = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 2.0, 0.8]])
    censored = np.array([False, True, True, True])
    lower = np.array([False, False, True, True])
    upper = np.array([np.nan, np.nan, np.nan, 0.25])
    scores = normal_log_event(y, mu, sigma, censored, lower, upper)
    for row, actual in zip(mu, scores, strict=True):
        z = (y - row) / sigma
        hi = (upper[-1] - row[-1]) / sigma[-1]
        expected = [
            exp(-0.5 * z[0] ** 2) / (sqrt(2 * pi) * sigma[0]),
            erfc(-z[1] / sqrt(2)) / 2,
            erfc(z[2] / sqrt(2)) / 2,
            (erfc(-hi / sqrt(2)) - erfc(-z[-1] / sqrt(2))) / 2,
        ]
        np.testing.assert_allclose(np.exp(actual), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("bad", ["lower", "upper", "interval_low", "interval_high", "exact"])
def test_all_completions_and_both_interval_ends(inputs, bad):
    original = inputs["signed"][1]
    d = original.canonical()
    values = np.tile(d.log_value, (8, 1))
    values[:, d.interval] = 0.5 * (values[:, d.interval] + d.interval_log_upper[d.interval])
    posterior = SimpleNamespace(data=d, parts=[(None, None, row) for row in values])
    margins = fits.completions(original, posterior, 2)["minimum_margin_log_cm"]
    assert margins["lower"] == margins["upper"] == 0 < margins["interval_low"]
    mask = {
        "lower": d.lower_censored & ~d.interval,
        "upper": d.censored & ~d.lower_censored,
        "interval_low": d.interval,
        "interval_high": d.interval,
        "exact": ~d.censored,
    }[bad]
    i = np.flatnonzero(mask)[0]
    values[-1, i] = (
        d.interval_log_upper[i] + 1e-7
        if bad == "interval_high"
        else d.log_value[i] + (1e-7 if bad == "upper" else -1e-7)
    )
    with pytest.raises(ValueError, match="violates|exact"):
        fits.completions(original, posterior, 2)


def test_masks_cannot_change_on_reuse(tmp_path):
    target = tmp_path / "a.json"
    identity = {"input": "abc", "power": 12}
    data = dict(identity=identity, passed=True, volume=0.1)
    fits.seal(tmp_path, target.name, data)
    assert fits.recover(target, identity) == data
    with pytest.raises(FileExistsError):
        fits.seal(tmp_path, target.name, data)
    with pytest.raises(ValueError, match="identity"):
        fits.recover(target, dict(identity, power=13))
    wrapper = json.loads(target.read_bytes())
    wrapper["record"]["volume"] = 0.2
    target.write_bytes(fits.encode(wrapper))
    with pytest.raises(ValueError, match="digest"):
        fits.recover(target, identity)
    fits.seal(tmp_path, "failed.json", dict(data, passed=False))
    with pytest.raises(ValueError, match="Unresolved"):
        fits.recover(tmp_path / "failed.json", identity)


def test_annular_and_historical_controls():
    table = dict(
        volumes_km3=[2, 4, 6],
        annulus_edges_km=[0, 3, 30],
        farthest_station_radius_km=3,
        rules=[dict(annulus_quartile_volumes_km3=[[1, 3, 4], [1, 1, 2]])],
        relative_refinement=[0.001] * 3,
        passed=True,
    )
    assert fits.check_maps(table)["quartile_maps_km3"] == [2, 4, 6]
    with pytest.raises(ValueError, match="closure"):
        fits.check_maps(dict(table, volumes_km3=[2, 4, 7]))
    reference = design.tab(design.AUDIT / "wrapped-sensitivity.csv")[0]
    maps = dict(quartile_maps_km3=[float(reference[k]) for k in fits.ENDPOINTS])
    probe = {
        k: float(v) for k, v in reference.items() if k.endswith(("_last_km", "_median_cm", "_azimuth_deg"))
    }
    assert len(fits.control(maps, dict(legacy=probe))) == 17
    probe["junin_1cm_last_km"] += 5
    with pytest.raises(ValueError, match="Ray mismatch"):
        fits.control(maps, dict(legacy=probe))
