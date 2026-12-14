"""Independent controls of Calbuco's symmetric-affinity selection rule."""
from itertools import combinations, permutations

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_compiler_order as order
from benchmarks.wrapped_angular import calibration_compiler_source as source
from benchmarks.wrapped_angular import calibration_compiler_study as study


def test_station_registry_and_wrong_version():
    data = source.sites(source.ROOT)
    assert len(data.key) == 204 and len(data.records) == 208
    assert sum(k.startswith("R-") for k in data.key) == 44
    excluded = {x["evidence_id"] for x in data.records if x["v2_index"] == ""}
    assert excluded == {"V-Cz.18", "V-CAL002", "V-Cz.n.a.2", "R-C22"}
    assert len({(u, v) for u, v in zip(data.lat, data.lon)}) == 204
    with pytest.raises(ValueError, match="digest"):
        source.sites(source.ROOT, source.ROOT / source.REFERENCE)


def test_distance_floor_and_response_replacement():
    lat = np.array([0., 0., 0., 90.])
    lon = np.array([0., 1., 2., 19.])
    readings = np.array([0., .01, 1., 10.])
    d = order.cartesian(lat, lon)
    assert np.max(np.abs(d - order.haversine(lat, lon))) < 1.e-10
    assert d[0, 1] == pytest.approx(6371 * np.pi / 180)
    a = order.affinity(d, readings)
    assert a[0, 1] == order.affinity(d)[0, 1]
    assert a[1, 2] / a[0, 1] == pytest.approx(np.exp(-.5))
    assert np.array_equal(order.replace_row(a, d, readings, 1, .1), a)
    y = readings.copy()
    y[1] = 58.
    assert np.max(np.abs(order.replace_row(a, d, readings, 1, 58.) - order.affinity(d, y))) < 1e-15
    assert readings[1] == .01
    with pytest.raises(ValueError, match="affinity disagreement"):
        order.verify_edge(d, readings, order.affinity(d))


def test_manufactured_repeated_index_and_two_routes():
    report = order.manufactured()
    assert report["permutations"] == 120
    assert report["duplicate_sentinel"] == [0, 3, 4, 0]
    assert report["duplicate_active"] == [0, 3, 4, 1]
    assert report["states"] == [[-1, -1, 1, 1], [-1, 1, -1, 1]]
    np.testing.assert_allclose(report["moments"], [[1., .3, .3], [4/3, 3**-.5, 3**.5 / 4]])


def test_greedy_order_on_ties_and_reversed_rank():
    def direct(matrix, perm):
        live = list(perm)
        out = []
        while len(live) > 1:
            first = min(live, key=lambda i: max(matrix[i, j] for j in live if j != i))
            out.append(first)
            live.remove(first)
        return out + live

    # Two tied maxima, followed by a nonmutual nearest neighbour between blocks.
    a = np.array([[1., .2, .0, .1, .2], [.2, 1., .2, .0, .0],
                  [.0, .2, 1., .5, .1], [.1, .0, .5, 1., .4], [.2, .0, .1, .4, 1.]])
    exact = order.scores(a)
    assert exact.tolist() == [.2, .2, .5, .5, .4]
    for perm in permutations(range(5)):
        ids = direct(a, perm)
        assert exact[ids].tolist() == sorted(exact.tolist())
        for sentinel in (True, False):
            assert order.greedy(a, np.array(perm), sentinel=sentinel)[0].tolist() == ids[:-1]
    with pytest.raises(ValueError, match="outside ranges"):
        order.certify(a, np.arange(5), order.ranges(-exact))


@pytest.mark.parametrize("failure", ["asymmetry", "self", "negative", "nan", "close", "same"])
def test_unsafe_affinity(failure):
    a = np.eye(4)
    if failure == "asymmetry":
        a[2, 0] = .5
    elif failure == "self":
        a[0, 0] = .5
    else:
        a[1, 3] = a[3, 1] = {"negative": -1., "nan": np.nan, "close": 1. - .5e-9, "same": 1.}[failure]
    with pytest.raises(ValueError):
        order.scores(a)


def test_threshold_equality_and_unequal_tolerance():
    x = np.array([.125, .25, .375, .625])
    broad = order.bands(x, .0625)
    assert broad.lo.tolist() == [1, 1, 2, 4]
    assert broad.hi.tolist() == [2, 3, 3, 4]
    assert broad.state([2, 3]).tolist() == [[1, 0, 0, -1], [1, 1, 1, -1]]
    narrow, wide = order.ranges(np.array([.125, .125 + 1.e-10, .25, .25]))
    assert narrow.state(1).tolist() == [[1, -1, -1, -1]]
    assert wide.state(1).tolist() == [[0, 0, -1, -1]]


def test_distance_bounds_cover_all_completions():
    def choices(state, k):
        return [frozenset(c) for c in combinations(range(len(state)), k) if all(
            (i in c) == (s == 1) for i, s in enumerate(state) if s)]

    cuts = np.arange(1, 6)
    x = order.ranges(np.array([.8, .8, .4, .2, .6, .6]))[1].state(cuts)
    y = order.ranges(np.array([.3, .7, .4, .7, .5, .2]))[1].state(cuts)
    for a, b, k, (_, _, lo, hi) in zip(x, y, cuts, order.distance_bounds(x, y, cuts)):
        differences = [len(i ^ j) for i in choices(a, k) for j in choices(b, k)]
        assert lo <= min(differences) <= max(differences) <= hi
        assert lo % 2 == hi % 2 == 0


def test_cli_avoids_clobbering_or_confusing_zip_versions(tmp_path):
    path = tmp_path / "keep.txt"
    path.write_text("present")
    with pytest.raises(SystemExit):
        study.main(["--output", str(tmp_path)])
    assert path.read_text() == "present"
    with pytest.raises(ValueError, match="replay|Replay"):
        study.compare(tmp_path, {"keep.txt": b"changed"})
