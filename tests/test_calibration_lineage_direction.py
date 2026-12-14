"""Manufactured direction checks independent of every volcanic survey."""

from math import cos, pi, radians, sin, sqrt

import pytest

from benchmarks.wrapped_angular import calibration_lineage_direction as geometry


def radial(n, r=4.):
    return [(r*cos(2*pi*j/n), r*sin(2*pi*j/n)) for j in range(n)]


def test_authalic_origin_and_equator():
    assert geometry.disk((45., -21.), (45., -21.)) == (0., 0.)
    for delta in (-120., -0.0001, 0., .1, 95.):
        x, y = geometry.disk((0., 0.), (delta, 0.))
        assert x == pytest.approx(2*geometry.RADIUS*sin(.5*radians(delta)), abs=1e-10)
        assert y == 0.
    assert geometry.disk((0., 90.), (0., 0.))[1] == pytest.approx(-sqrt(2)*geometry.RADIUS)
    with pytest.raises(ValueError, match="antipodal"):
        geometry.disk((0., 0.), (180., 0.))


def test_translation_and_three_points():
    # Scatter determinant = w1*w2*w3*det([v2-v1,v3-v1])**2 / W.
    for d in (0., 3., -8.):
        sites = [(d, d, 1.), (d+2, d, 3.), (d, d+1, 2.)]
        a, b, t = geometry.information(sites)
        assert a == pytest.approx(4.) and b == pytest.approx(4.)
        assert t == pytest.approx(22/3)
    assert geometry.information([]) == (0., 0., 0.)
    assert geometry.information([(1., 0., 2.), (0., 1., 2.)])[:2] == (0., 0.)


@pytest.mark.parametrize("n", [3, 6, 7, 8, 14])
def test_regular_polygon_activation(n):
    pts = radial(n)
    repeated = geometry.activation(pts + pts + [(25., 0.)])
    eigen = n/2*(4/5)**2*(1-(4/12)**2)**2
    assert repeated["determinant"] == pytest.approx(eigen**2)
    assert repeated["triangles"] == pytest.approx(eigen**2)
    assert repeated["local_support"] == pytest.approx(max(0., (eigen-2)/(eigen+2)))
    assert repeated["interior"] == n and repeated["distinct"] == n+1
    assert not repeated["near_pair"] and not repeated["near_edge"]


def test_sensitive_thresholds_and_duplicate_guard():
    lo, hi = 0., 4.
    for _ in range(64):
        r = .5*(lo+hi)
        if 4*r*r/(9+r*r)*(1-(r/12)**2)**2 > 2:
            hi = r
        else:
            lo = r
    assert geometry.activation(radial(8, r))["near_threshold"]
    assert geometry.activation([(1., 0.), (12., 0.)])["near_edge"]
    assert geometry.activation([(1., 0.), (1.+1e-8, 0.)])["near_pair"]


def test_model_default_and_recorded_mode_are_different_claims():
    xy = dict(enumerate(radial(8)))
    record = dict(training_rows=list(xy), inner_radius_km=4., continuation=geometry.POLAR)
    old = geometry.audit("toy", "full", record, xy, geometry.POLAR)
    assert old["local_support"] > 0
    assert old["status"] == "consistent"
    new = geometry.audit("toy", "full", record, xy, geometry.LOCAL)
    assert new["status"] == "discrepancy" and new["expected_mode"] != new["recorded_mode"]
    changed = dict(record, continuation=geometry.LOCAL, directional_support=old["local_support"])
    assert geometry.audit("toy", "full", changed, xy, geometry.LOCAL)["status"] == "consistent"


def test_coordinates_only_and_no_spurious_repeats():
    rows = "Lon,Lat,Vent Lon,Vent Lat,Pseudo\n1,2,3,4,no\n0,0,,,yes\n1,2,,,\n"
    report = dict(vent_lonlat=[3., 4.], fit=dict(training_rows=[4, 2]))
    points = geometry.points(rows.encode(), report)
    assert len(points) == 2 and points[2] == points[4]
    with pytest.raises(ValueError, match="vent"):
        geometry.points(rows.replace("3,4,no", "3,4.1,no").encode(), report)


def test_platform_tolerance_never_hides_a_changed_guard():
    rows = [dict(status="sensitive", determinant=4.)]
    geometry.compare(rows, [dict(status="sensitive", determinant="4.000000000001")])
    with pytest.raises(ValueError, match="status"):
        geometry.compare(rows, [dict(status="consistent", determinant="4.")])
    with pytest.raises(ValueError, match="Floating"):
        geometry.compare(rows, [dict(status="sensitive", determinant="4.1")])
