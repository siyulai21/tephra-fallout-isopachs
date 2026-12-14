"""Observed targets, angular gaps, repeated locations and released numerical guards."""
from __future__ import annotations

from collections import Counter
import csv
import math

import numpy as np
import pytest
from pyproj import Geod

from benchmarks import st_vincent_geography as geo
from benchmarks import st_vincent_geographic_sources as source
from benchmarks.wrapped_angular.idw_control import Site


def read(name):
    with (source.OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_neighbourhood_rejects_moved_or_substituted_stations():
    from benchmarks import st_vincent_weights as weights

    cases = source.verify()
    unit = "U1"
    slot = next(s for s in cases[unit]["slots"] if s["design"] == "geographic" and s["fold"] == 0)
    sites, _ = weights.idw.parse_sites(source.path(unit).read_bytes())
    target = sites[slot["forecasts"][0][0]]
    train = [sites[i] for i in slot["train"]]
    saved = weights.load()["geographic", 0, target.code]
    entry = {k: saved[k] for k in weights.KEYS}
    entry.update(neighbours=len(saved["metres"]), zero_distance=False)
    entry["effective_k"] += 1e-11
    assert weights.replay(target, train, entry, saved)["effective_k"] == saved["effective_k"]
    bad = dict(saved["metres"])
    key = next(iter(bad))
    bad[key] += .00001
    with pytest.raises(ValueError, match="micrometre"):
        weights.replay(target, train, entry, dict(saved, metres=bad))
    bad["other"] = bad.pop(key)
    with pytest.raises(ValueError, match="identities"):
        weights.replay(target, train, entry, dict(saved, metres=bad))
    with pytest.raises(ValueError, match="calculation"):
        weights.replay(target, train, entry, dict(saved, geometric_cm=2*saved["geometric_cm"]))
    with pytest.raises(ValueError, match="control"):
        weights.replay(target, train, dict(entry, arithmetic_cm=entry["arithmetic_cm"]+.01), saved)


def test_source_and_replay():
    geo.run()
    catalog = source.verify()
    assert {key: v["slug"] for key, v in catalog.items()} == {
        "U1": "soufriere-st-vincent-2021-u1", "U2": "soufriere-st-vincent-2021-u2"}
    assert len(read("predictions.csv")) == 133+160
    assert Counter(r["status"] for r in read("folds.csv")) == {"absent": 2, "passed": 16}


def test_replay_distance_is_separate_from_membership():
    km = 0.5697454819174186

    def attempt(delta):
        return {"fraction": 1.0, "buffer_km": km + delta, "feasible": True}

    near = attempt(-2e-12)
    assert geo.buffer_record("U1", near["buffer_km"], [near]) == (km, [attempt(0)])
    far = attempt(2e-9)
    for record in ([far], [dict(near, feasible=False)], [near, near], [dict(near, fraction=.5)]):
        with pytest.raises(ValueError, match="projected buffer"):
            geo.buffer_record("U1", record[0]["buffer_km"], record)


def test_geodesic_roundoff_keeps_the_original_artifact(monkeypatch, tmp_path):
    from hashlib import sha256
    dest = tmp_path / "support.csv"
    raw = b"nearest_m,nearest_deg_u1,sample,cdf\n6659.93019683,53.6026082007,3,0.42\n"
    close = raw.replace(b"9683", b"9684").replace(b"2007", b"2008")
    dest.write_bytes(raw)
    monkeypatch.setitem(geo.GEOMETRY_TABLES, dest.name, sha256(raw).hexdigest())
    assert geo.original_geometry(dest, close) == raw
    for changed in (
        close.replace(b"9301", b"9302"), close.replace(b"2608", b"2609"),
        close.replace(b",3,", b",4,"), close.replace(b"0.42", b"0.42000000001"),
        close.replace(b"53.6026082008", b"nan"), close.splitlines(keepends=True)[0],
    ):
        with pytest.raises(ValueError):
            geo.original_geometry(dest, changed)
    dest.write_bytes(close)
    with pytest.raises(ValueError, match="Changed reference"):
        geo.original_geometry(dest, close)


def test_circular_support():
    across = geo.angular_support(359, [2, 320, 180])
    assert (across["nearest_deg"], across["gap_deg"], across["within15"], across["within45"]) == (3, 42, 1, 2)
    exact = geo.angular_support(0, [0, 15, 45, 314])
    assert (exact["nearest_deg"], exact["gap_deg"], exact["within15"], exact["within45"]) == (0, 0, 2, 3)


def test_chain_and_exact_repeats():
    # Exact repeat plus two 200 m links. Endpoints of the chain are 400 m apart.
    lonlat = [Geod(ellps="WGS84").fwd(0, 0, 90, x)[:2] for x in (0, 0, 200, 400, 651)]
    stations = {i: Site(i, f"S-{i}", "measured", *xy, 1.) for i, xy in enumerate(lonlat)}
    groups, edges = geo.proximity(stations, 250)
    assert groups[0]["size"] == 4 and groups[4]["size"] == 1
    assert groups[3]["diameter_m"] == pytest.approx(400)
    assert set(edges[0]) == {1, 2}


def test_balanced_and_pooled_are_distinct():
    rows = read("weighting.csv")
    picks = {(r["unit"], r["design"], r["weighting"]): r for r in rows}
    assert len(rows) == 24
    raw, balanced = [picks["U1", "geographic", key] for key in ("row", "fold")]
    assert float(raw["cover95"]) == pytest.approx(47/59)
    assert float(balanced["cover95"]) == pytest.approx((5/14+1+12/15+1)/4)
    assert float(picks["U2", "quadrants", "fold"]["cover95"]) == pytest.approx((1+1+14/26)/3)
    for unit, groups in (("U1", 49), ("U2", 59)):
        assert int(picks[unit, "geographic", "component"]["groups"]) == groups
        for design in geo.idw.SLOTS:
            for key in geo.VARS:
                assert picks[unit, design, "row"][key] == picks[unit, design, "location"][key]


def test_frozen_idw_numerically():
    # Direct inverse-square calculation for both point-only studies.
    geod = Geod(ellps="WGS84")
    masks = {(r["unit"], r["design"], r["fold"]): geo.number_set(r["train_samples"]) for r in read("folds.csv")}
    rows = read("predictions.csv")
    by_sample = {(r["unit"], int(r["sample"])): r for r in rows if r["design"] == "geographic"}
    for r in rows:
        stations = masks[r["unit"], r["design"], r["fold"]]
        assert int(r["sample"]) not in stations
        neighbours = []
        for target in stations:
            other = by_sample[r["unit"], target]
            d = geod.inv(float(r["lon"]), float(r["lat"]), float(other["lon"]), float(other["lat"]))[2]
            neighbours.append((d, float(other["observed_cm"])))
        neighbours.sort()
        assert len(neighbours) >= 15
        selected = [(d, z) for d, z in neighbours if d <= neighbours[14][0]+1e-6]
        normalizer = sum(d**-2 for d, z in selected)
        assert normalizer > 0
        arithmetic = sum(z*d**-2 for d, z in selected)/normalizer
        geometric = math.exp(sum(math.log(z)*d**-2 for d, z in selected)/normalizer)
        constant = math.exp(float(np.median([math.log(z) for d, z in neighbours])))
        assert int(r["neighbours"]) == len(selected)
        np.testing.assert_allclose([float(r[k+"_cm"]) for k in ("arithmetic", "geometric", "constant")],
                                   [arithmetic, geometric, constant], rtol=2e-8)


def test_same_targets_and_quadrant_absence():
    points = read("predictions.csv")
    common = read("common-sites.csv")
    assert Counter(r["design"] for r in common) == {"geographic": 58, "quadrants": 58, "distal": 8}
    assert not any(int(r["same_train"]) for r in common)
    assert sum(r["same_label"] == "1" for r in common if r["design"] == "geographic") == 21
    assert all(r["train_within250"] == "0" for r in points)
    assert all((r["fold"], r["design"]) == ("3", "quadrants") for r in read("folds.csv") if r["status"] == "absent")
    for unit in ("U1", "U2"):
        q = [r for r in points if r["unit"] == unit and r["design"] == "quadrants" and r["fold"] == "2"]
        assert all(180 <= float(r["bearing_deg"]) < 270 for r in q)
        assert sum(1-int(r["cover95"]) for r in q) == (0 if unit == "U1" else 12)
    sw = read("matched-southwest.csv")
    assert len(sw) == 12 and len({r["samples"] for r in sw if r["group"] == "common_SW"}) == 1


def test_divergent_power_laws_remain_visible():
    rows = read("volumes.csv")
    fits = [r for r in rows if r["method"] == "power law"]
    assert len(fits) == 5
    assert all(r["infinite_tail_diverges"] == "True" and float(r["power_exponent"]) < 2 for r in fits)
    principal = [r for r in fits if r["selected"] == "True"]
    assert len(principal) == 2
    assert all(float(r["method_over_direct_grid"]) > 290 for r in principal)
