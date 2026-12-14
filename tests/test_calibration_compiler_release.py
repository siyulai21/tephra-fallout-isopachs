"""Reconstruct v2 sensitivity decisions from the small archived Calbuco challenge tables."""
from collections import Counter
import csv
import gzip
import hashlib
from io import StringIO
import json

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_compiler_source import (
    DESIGN, FROZEN, OUT, PRIOR, ROOT, sites,
)

N = 204
CASES = 2 + 4*N
PERCENTS = np.arange(5, 100, 5)
CUTS = PERCENTS*N // 100
PRIMARY = ("half", "double")
RULES = ("original", "positions", *PRIMARY, "floor", "high")


@pytest.fixture(scope="module")
def tables():
    doc = json.loads((OUT / "checks.json").read_bytes())
    assert doc["method_revision"] == DESIGN and doc["input_revision"] == PRIOR
    assert doc["registration"] == FROZEN
    assert doc["greedy_sequences"] == 80
    assert doc["largest_affinity"] < 1. - 1.e-9
    assert doc["largest_scalar_error"] < 1.e-12
    assert doc["largest_distance_error_km"] < 1.e-10
    assert doc["primary"] == dict(epsilon=1.e-9, percent=50, status="witness",
                                  unique_stations=21, witnesses=22)
    fields = {}
    for file, record in doc["tables"].items():
        body = (OUT / file).read_bytes()
        if file.endswith(".gz"):
            body = gzip.decompress(body)
        assert record["csv_sha256"] == hashlib.sha256(body).hexdigest()
        reader = csv.DictReader(StringIO(body.decode()))
        rows = list(reader)
        assert len(rows) == record["rows"]
        fields[file.split(".")[0]] = rows
    assert set(fields) == {"cases", "roster", "masks", "ranks", "summary", "primary"}
    return fields


@pytest.fixture(scope="module")
def stations(tables):
    data = sites(ROOT)
    assert [{k: str(v) for k, v in item.items()} for item in data.records] == tables["roster"]
    assert np.sum(data.value < .1) == 33 and np.sum(data.value == 0.) == 5
    rules = list(RULES[:2]) + list(RULES[2:])*N
    stations = ["", ""] + [name for name in data.key for _ in range(4)]
    assert [int(x["scenario"]) for x in tables["cases"]] == list(range(CASES))
    assert [x["method"] for x in tables["cases"]] == rules
    assert [x["focal"] for x in tables["cases"]] == stations
    return data


@pytest.fixture(scope="module")
def expanded(tables):
    # Sparse updates are relative to the original, not relative to the preceding case.
    cols = ("maximum", "lo_12", "hi_12", "lo_9", "hi_9")
    rows = tables["ranks"]
    index = np.array([(r["scenario"], r["site"]) for r in rows], dtype=int)
    keys = index[:, 0]*N + index[:, 1]
    assert np.all(np.diff(keys) > 0)
    assert np.array_equal(keys[:N], np.arange(N))
    v = np.array([[row[k] for k in cols] for row in rows], dtype=float)
    result = np.tile(v[None, :N], (CASES, 1, 1))
    assert np.all((v[N:] != v[index[N:, 1]]).any(axis=1))
    result[index[:, 0], index[:, 1]] = v
    return result


def test_independent_station_maxima(stations, expanded, tables):
    # Alternate Cartesian distance calculation via Haversine and atan2. For a
    # changed response i update other sites via max(best excluding i, new edge).
    phi = np.radians(stations.lat)
    dphi = phi - phi[:, None]
    dlambda = np.radians(stations.lon - stations.lon[:, None])
    h = np.sin(dphi/2)**2 + np.outer(np.cos(phi), np.cos(phi))*np.sin(dlambda/2)**2
    d = 2*6371*np.arctan2(np.sqrt(h), np.sqrt(1. - h))
    geo = np.exp(-.5*(d/75.)**2)
    np.fill_diagonal(geo, 0.)
    x = np.maximum(stations.value, .1)
    baseline = geo * np.exp(-.5*np.log10(x[:, None]/x)**2)
    maxima = [baseline.max(axis=1), geo.max(axis=1)]
    for i, y in enumerate(stations.value):
        other = np.delete(baseline, i, axis=1).max(axis=1)
        for t in (y/2, y*2, .1, 58.):
            edge = geo[:, i]*np.exp(-.5*np.log10(x/max(.1, t))**2)
            m = np.maximum(other, edge)
            m[i] = edge.max()
            maxima.append(m)
    assert np.max(np.abs(np.array(maxima) - expanded[:, :, 0])) < 1.e-12
    assert [float(r["max_affinity"]) for r in tables["cases"]] == expanded[:, :, 0].max(1).tolist()


def test_all_masks_and_primary_changes(stations, expanded, tables):
    assert len(tables["masks"]) == CASES*38
    primary = []
    mask = tables["masks"]
    for index, eps in enumerate((1.e-12, 1.e-9)):
        selected = np.arange(CASES)[:, None]*38 + index*19 + np.arange(19)
        rows = [mask[j] for j in selected.ravel()]
        assert all(float(r["epsilon"]) == eps for r in rows)
        assert all((r["focal"], r["method"]) == (c["focal"], c["method"])
                   for r, c in zip(rows, (c for c in tables["cases"] for _ in range(19))))

        def column(col):
            return np.array([r[col] if r[col] else "0" for r in rows], dtype=int).reshape(CASES, 19)

        assert np.all(column("scenario") == np.arange(CASES)[:, None])
        assert np.all(column("k") == CUTS) and np.all(column("percent") == PERCENTS)
        low, high = (expanded[:, :, 1 + 2*index + d] for d in (0, 1))
        for start in range(0, CASES, 16):
            block = slice(start, start + 16)
            x = expanded[block, :, 0]
            gap = x[:, :, None] - x[:, None, :]
            assert np.array_equal(low[block], 1 + np.sum(gap > 2*eps, axis=2))
            assert np.array_equal(high[block], np.sum(gap >= -2*eps, axis=2))
        train = high[:, None, :] <= CUTS[:, None]
        hold = low[:, None, :] > CUTS[:, None]
        assert not np.any(train & hold)
        unresolved = ~(train | hold)
        entry = np.repeat(np.arange(N), 4)
        case = np.arange(2, CASES)
        state = train.astype(int) - hold
        assert np.array_equal(column("before")[2:], state[0].T[entry])
        assert np.array_equal(column("after")[2:], state[case, :, entry])
        for key, values in (("train", train), ("test", hold), ("open", unresolved)):
            assert np.array_equal(column(key), values.sum(2))
        lose = train[0] & hold
        gain = hold[0] & train
        lo = 2*np.maximum(lose.sum(2), gain.sum(2))
        hi = 2*np.minimum(CUTS - (train & train[0]).sum(2), N - CUTS - (hold & hold[0]).sum(2))
        assert np.array_equal(column("forced_out"), lose.sum(2))
        assert np.array_equal(column("forced_in"), gain.sum(2))
        assert np.array_equal(column("changes_lower"), lo)
        assert np.array_equal(column("changes_upper"), hi)
        good = (column("before") == -1) & (column("after") == -1) & (lo > 0)
        assert np.array_equal(column("witness"), good)
        if index:
            for i, j in zip(*np.where(good)):
                if PERCENTS[j] == 50 and tables["cases"][i]["method"] in PRIMARY:
                    primary.append({
                        **mask[selected[i, j]],
                        "lose": "|".join(k for k, v in zip(stations.key, lose[i, j]) if v),
                        "gain": "|".join(k for k, v in zip(stations.key, gain[i, j]) if v),
                    })
    assert primary == tables["primary"]
    assert Counter(int(r["changes_lower"]) for r in primary) == {2: 19, 4: 3}
    assert all(x["changes_upper"] == x["changes_lower"] for x in primary)
    assert len(set(x["focal"] for x in primary)) == 21
    certified = {r["scenario"] for r in primary}
    orders = [18 if i < 2 else (2 if str(i) in certified else 0) for i in range(CASES)]
    assert orders == [int(c["greedy_orders"]) for c in tables["cases"]]


def test_counts_by_perturbation_and_site(tables):
    rows = tables["masks"]
    summaries = {(r["method"], float(r["epsilon"]), int(r["percent"])): r for r in tables["summary"]}
    assert len(summaries) == len(tables["summary"]) == 228
    for source in (rows, tables["summary"]):
        a, b = ([{k: v for k, v in r.items() if k != "epsilon"}
                 for r in source if float(r["epsilon"]) == e] for e in (1.e-12, 1.e-9))
        assert a == b
    subset = [r for r in rows if float(r["epsilon"]) == 1.e-9]
    for rule in RULES:
        for p in PERCENTS:
            s = summaries[rule, 1.e-9, p]
            g = [r for r in subset if r["method"] == rule and int(r["percent"]) == p]
            assert int(s["cases"]) == len(g)
            assert int(s["witnesses"]) == sum(int(r["witness"]) for r in g)
            assert int(s["test_both"]) == sum(r["before"] == r["after"] == "-1" for r in g)
            assert int(s["test_to_train"]) == sum((r["before"], r["after"]) == ("-1", "1") for r in g)
    for methods, answer in ((PRIMARY, (361, 86, 109, 18)), (RULES[-2:], (179, 60, 65, 11))):
        ok = [r for r in subset if r["method"] in methods and r["witness"] == "1"]
        assert (len(ok), *(len(set(r[k] for r in ok)) for k in ("focal", "scenario", "percent"))) == answer
    main = [r for r in subset if r["method"] in PRIMARY and r["percent"] == "50"]
    assert len(main) == 408
    status = Counter((r["before"], r["after"]) for r in main)
    assert status["-1", "-1"] == 106 and status["-1", "1"] == 98
    assert summaries["positions", 1.e-9, 50]["max_lower"] == "52"
    assert summaries["positions", 1.e-9, 50]["max_upper"] == "52"


def test_posthoc_interpretation(stations, expanded, tables):
    # Bounds for this edition and these masks only.
    original = expanded[0, :, 0]
    left, right = np.sort(original)[[101, 102]]
    assert right - left > .0001625
    diameter = np.sqrt(-2.*np.log(right - 1.e-9))
    assert 75*diameter < 9.09 and 10.**diameter < 1.322
    trio = [stations.key.index(x) for x in ("V-Cz.7", "V-CAL059", "R-C30")]
    assert stations.value[trio].tolist() == [2.5, 1.5, 1.3]
    assert expanded[[0, 247, 755]][:, trio, 3:].tolist() == [
        [[44, 45], [119, 120], [119, 120]],
        [[112, 113], [112, 113], [59, 59]],
        [[189, 190], [80, 80], [189, 190]],
    ]
    active = [r for r in tables["masks"] if r["epsilon"] == "1e-09" and r["percent"] == "60"]
    w = [r for r in active if r["method"] in PRIMARY and r["witness"] == "1"]
    assert len(w) == 21 and len({r["focal"] for r in w}) == 20
    s = next(r for r in active if r["method"] == "positions")
    assert s["changes_lower"] == s["changes_upper"] == "38"
