"""End-to-end mixed-covariance checks on a manufactured repeated-site design."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular import enco_precision_study as study
from benchmarks.wrapped_angular.enco_precision import NORMAL_WIDTH
from benchmarks.wrapped_angular.enco_precision_study import (
    BEARINGS, LABELS, PROBES, RADII, RATIOS, all_labels, archived_intervals, check_order, layout,
)
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry as geo


def experiment():
    domain = EarthDomain.wgs84(-32.)
    axis = domain.axis_scale
    points = np.array([[1., 0.], [1., 0.], [-1., -1.], [2., 8.], [40., -8.], [4., -3.]])
    data = SimpleNamespace(xy=points*[axis, 1./axis], row_ids=np.array([7, 4, 9, 12, 2, 3]),
                           log_sd=np.linspace(.01, .1, num=len(points)))
    law = geo.Continuation(geo.LOCAL_DIRECTION, 1., (.25,)*16, .6)
    groups = []
    for j, code in enumerate((0, 131, 247)):
        scale, a, p, sd, f, length = LABELS[code]
        B = geo.basis(data.xy, axis, scale, a, p, "wrapped", law)
        kernel = geo.local_kernel(points, points, length)
        K = sd**2*((1.-f)*np.eye(len(points))+f*kernel)+np.diag(data.log_sd**2+1.e-9)
        C = np.eye(B.shape[1])-B.T@np.linalg.solve(K+B@B.T, B)
        groups.append(SimpleNamespace(design=(scale, a, p), covariance=C,
                                      index=np.array([2*j, 2*j+1]), shape=np.array([0, 1]),
                                      beta=np.zeros((2, B.shape[1]))))
    field = SimpleNamespace(axis=axis, continuation=law, groups=groups, covariance="wrapped",
                            weights=np.array([.05, .3, .25, .15, .25, 0.]))
    return data, domain, field


def test_layout_uses_arc_east_north_axes_and_fitting_row_tie_breaks():
    data, domain, field = experiment()
    config = layout(data, domain)
    n = len(data.xy)
    assert len(config.rows) == n+1+len(BEARINGS)*(len(RADII)+len(RATIOS))
    expected = ["vent", "site", "site", "site", "ring", "ring", "ratio", "ratio"]
    assert [config.rows[k]["kind"] for k in config.probes] == expected
    assert [config.rows[k]["fitting_row"] for k in config.probes[1:4]] == [4, 9, 2]
    values = config.values(config.xy)
    # The bearing origin is north. Four more increments give east.
    north, east = values[n+1], values[n+5]
    assert abs(north[0]) < 1.e-15 and north[1] > 0. and east[0] > 0. and abs(east[1]) < 1.e-15
    np.testing.assert_allclose(north[1]*field.axis**2, east[0], atol=1.e-14, rtol=0.)
    radii = domain.rho_max*np.sin(np.array([1., 3., 100., 300.])/domain.rho_max)
    np.testing.assert_allclose(values[config.probes[-2:], 1]*field.axis,
                               [radii[1]-radii[0], radii[3]-radii[2]], atol=1.e-12, rtol=0.)


def test_full_reduction_and_independent_inventory_match_on_fixed_geometry():
    data, domain, field = experiment()
    config = layout(data, domain)
    result, features, checks = all_labels(data, field, config)
    assert result.shape == (256, len(config.rows)+1)
    assert checks["direct_error"] < 1.e-11 and checks["covariance_error"] < 1.e-11
    np.testing.assert_array_equal(result[:, 0], result[:, 1])
    subset = [i for i, row in enumerate(LABELS) if row[1] == 1. and row[3] == .3]
    assert len(subset) == 32
    minimum = result.min(axis=0)
    np.testing.assert_allclose(result[subset].min(axis=0), minimum, atol=1.e-12)
    limits, intervals = archived_intervals(field, config, features)
    assert len(intervals.low) == len(PROBES)
    assert np.all(NORMAL_WIDTH*np.sqrt(minimum) <= limits.lower+1.e-10)
    assert np.all(limits.lower[config.probes] <= intervals.high-intervals.low+1.e-10)
    # A perturbed setting cannot silently violate the ordering check.
    result[0] = 1.e5
    with pytest.raises(ArithmeticError):
        check_order(result)


def test_ledger_and_paired_angular_summary_keep_identical_survey_medians(monkeypatch):
    data, domain, field = experiment()
    report = {"conditional_interval95_km3": [2., 16.]}
    expected = SimpleNamespace(input_sha256="fixture", posterior_sha256="packet", components=6)
    details = study.check_archive(field, field.continuation, domain, expected.components)
    monkeypatch.setattr(study, "prepare", lambda *args: (data, field, domain, report, details))
    tables = study.study("fixture", {}, expected)
    assert (tables["checks"].distinct == 5).all()
    assert tables["checks"].components.item() == 6 and tables["checks"].zero_weight_components.item() == 1
    assert tuple(tables["intervals"].probe) == PROBES
    df = tables["variables"]
    assert len(df) == len(data.xy)+2+16*(len(RADII)+len(RATIOS))
    assert df.min_ties.iloc[-1] >= 16
    repeated = pd.concat([df.assign(slug=f"layout-{j:02d}") for j in range(29)], ignore_index=True)
    summary = study.summarize(repeated)
    for group in ("min", "stored"):
        name = group+"_factor"
        rows = summary["summary"]
        np.testing.assert_array_equal(rows[name+"_min"], rows[name+"_max"])
        assert all(len(x.split()) == 29 for x in rows[name+"_min_surveys"])
    assert len(summary["bearings"]) == 29*(len(RADII)+len(RATIOS))


def test_checkpoint_hash_detects_changes_to_any_input_or_output(tmp_path):
    record = dict(slug="trial", folder=tmp_path, path=tmp_path/"input.csv")
    tables = {k: tmp_path/(k+".csv") for k in ("checks", "intervals", "variables")}
    inputs = [record["path"], *(tmp_path/name for name in ("report.json", "posterior.npz", "earth-integrals.json"))]
    files = [*inputs, *tables.values()]
    for path in files:
        path.write_bytes(path.name.encode())
    code = study.digest()
    expected = study.fingerprint(code, record, tables)
    assert expected == study.fingerprint(code, record, dict(reversed(list(tables.items()))))
    assert expected != study.fingerprint(code, {**record, "slug": "other"}, tables)
    assert expected != study.fingerprint(code+"!", record, tables)
    for path in files:
        path.write_bytes(b"altered")
        assert expected != study.fingerprint(code, record, tables)
        path.write_bytes(path.name.encode())
