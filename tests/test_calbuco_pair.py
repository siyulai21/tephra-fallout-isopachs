"""The nine Calbuco scenarios preserve station identity and an unaltered background."""

import csv
import io
import json
from itertools import product

import numpy as np
import pytest

from benchmarks.wrapped_angular import calbuco_pair as p


@pytest.fixture(scope="module")
def grid():
    return p.prepare()[0]


def test_historical_runners_reject_other_engines(grid):
    from benchmarks.wrapped_angular import calbuco_selection, calbuco_withheld

    assert p.fit.report.engine_sha256() != p.design.ENGINE
    with pytest.raises(ValueError, match="registered revision"):
        p.identity("PP", 12, *grid["PP"])
    with pytest.raises(ValueError, match="Engine changed"):
        calbuco_selection.split("signed")
    with pytest.raises(ValueError, match="Engine edition"):
        calbuco_withheld.split()


def test_cases_round_trip_without_fitting(grid, monkeypatch, calbuco_metadata_engine):
    # Metadata checks do not run a fit. Exercise the explicit thread guard
    # before round-tripping the supported environment without relying on CI.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    with p.fit.using_numerics("accelerated"), pytest.raises(ValueError, match="thread count"):
        p.identity("PP", 12, *grid["PP"])
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    assert set(grid) == {"".join(s) for s in product("OUP", repeat=2)} | {"historical-OO", "historical-PP"}
    with p.fit.using_numerics("accelerated"):
        for name, (blob, data) in grid.items():
            for power in (12, 13):
                ident = p.identity(name, power, blob, data)
                assert ident["engine_sha256"] == calbuco_metadata_engine
                assert ident["case"] == p.REUSE.get(name, name)
                assert json.loads(json.dumps(ident, allow_nan=False)) == ident
                assert sum(ident["events"]) == len(data.xy)


def test_crossed_site_identity(grid):
    seen = set()
    for name, (blob, data) in grid.items():
        sites = list(csv.DictReader(io.StringIO(blob.decode())))
        rows = {r["EvidenceID"]: r for r in sites}
        assert len(rows) == len(sites) == len(data.xy)
        for code, key in zip(name[-2:], ("V-Cz.18", "V-CAL002"), strict=True):
            if code == "O":
                assert key not in rows
                continue
            r = rows[key]
            if code == "U":
                assert (r["Kind"], r["Limit_cm"], r["Thickness"]) == ("upper_limit", "1", "")
            else:
                assert (r["Kind"], r["Limit_cm"], r["Thickness"]) == ("measurement", "", "1")
        if not name.startswith("historical-"):
            baseline = grid["OO"][1]
            keep = data.row_ids <= 206
            np.testing.assert_array_equal(data.censored[keep], baseline.censored)
            np.testing.assert_array_equal(data.lower_censored[keep], baseline.lower_censored)
            assert np.count_nonzero(data.interval) == 60
        seen.add(p.design.evidence_fingerprint(data))
    assert len(seen) == len(grid)


def test_prior_and_locations_checked_separately(grid):
    settings = {name: p.settings(data) for name, (_, data) in grid.items()}
    assert len({v["xy_sha256"] for v in settings.values()}) == 4
    for name in ("PP", "PU", "UP", "historical-PP"):
        assert settings[name] == settings["UU"]
    assert settings["PO"] == settings["UO"]
    assert settings["PO"] != settings["OU"]


def test_cannot_reinterpret_a_changed_source():
    inputs, _ = p.design.scenarios()
    data, d = inputs["extra"]
    assert b"upper_limit,1," in data
    inputs["extra"] = (data.replace(b"upper_limit,1,", b"upper_limit,2,"), d)
    with pytest.raises(ValueError, match="Source relation"):
        p.make_table(inputs, "PU")
