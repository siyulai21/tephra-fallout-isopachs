"""Tests of the independent check on consecutive pairs of surviving bearings."""

from itertools import combinations
import pytest
from benchmarks import aniakchak_1931_arcs as a


def test_wrap_and_class_count_against_exhaustive_subsets():
    angles = dict(A=355, B=5, C=15, D=25, E=35, F=45, G=250)
    classes = dict(A=0, B=0, C=1, D=1, E=0, F=0, G=1)
    missing = {"B", "G"}
    target = a.gap(angles, missing)
    assert target == 310
    for site in angles:
        width, omitted = a.keep_station(angles, site, 2)
        expected = max(a.gap(angles, pair) for pair in combinations(angles, 2) if site not in pair)
        assert width == expected and site not in omitted
    large = [x for x in combinations(angles, 2) if a.gap(angles, x) >= target]
    pairs = a.arcs(angles, classes, missing)
    assert any(r.start == "F" and r.end == "B" for r in pairs)
    assert a.counts(pairs) == (len(large), sum(classes[x] != classes[y] for x, y in large))


def test_refuse_possible_double_counts_and_ties():
    square = dict(A=0, B=90, C=180, D=270)
    classes = dict.fromkeys(square, 0)
    with pytest.raises(ValueError, match="overlap"):
        a.counts(a.arcs(square, classes, {"A", "C"}))
    with pytest.raises(ValueError, match="distinct"):
        a.arcs(dict(square, B=0), classes, {"A", "C"})
    with pytest.raises(ValueError, match="roster"):
        a.arcs(square, classes, {"X"})


def test_geodesic_and_spherical_checks(capsys, tmp_path):
    a.recover(geodesic=True)
    out = capsys.readouterr().out
    assert "WGS84  53.1025° to 142.5009°" in out
    assert "sphere  53.0169° to 142.5258°" in out
    assert "30 to AC-01  142.5092°  31 total, 6 matched" in out
    assert "8 arcs, 98 omissions, 6 matched. All require AC-05." in out
    path = tmp_path / a.REPORTS
    path.parent.mkdir(parents=True)
    path.write_bytes((a.ROOT / a.REPORTS).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Different edition"):
        a.recover(tmp_path)
