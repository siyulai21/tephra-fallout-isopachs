from io import BytesIO

import numpy as np
import pytest

from benchmarks import andes_chaiten_encounters as encounter
from benchmarks import andes_chaiten_path_domain as domain
from benchmarks import andes_chaiten_phase as phase
from benchmarks import andes_chaiten_paths as adv


def synthetic():
    heights = np.arange(1000, 5000, 500)
    grid = (85, 8, 7, 7)
    z = np.broadcast_to(heights[None, :, None, None]*adv.G, grid).copy()
    return {"u": np.zeros(grid), "v": np.full(grid, 2.), "z": z, "sp": np.full((85, 7, 7), 96000.)}


def test_vertical_then_horizontal_and_temporal_interpolation():
    fields = synthetic()
    t, p, y, x = np.indices(fields["u"].shape)
    h = 1000+500*p+10*t+10*y+20*x
    fields.update(z=adv.G*h, u=2*t+3*x-4*y+.01*h, v=1+t*x)
    profile = adv.Profile(fields)
    xx, yy, hh, tt = 2.15, 1.7, 3150., 3.8
    points = [np.full(3, v) for v in (-73.5+.25*xx, -42.-.25*yy, hh, tt)]
    for stride in (1, 6):
        u, v, status = profile.at(*points, stride=stride)
        assert not status.any()
        assert np.allclose(u, 2*tt+3*xx-4*yy+.01*hh)
        assert np.allclose(v, 1+tt*xx)
    u, v, status = profile.at(*points, nearest=True)
    assert not status.any()
    assert np.allclose(u, 2*tt+6-8+.01*hh)
    assert np.allclose(v, 1+tt*2)


def test_off_grid_and_below_surface_cannot_propagate():
    f = synthetic()
    f["sp"][2, 3, 3] = 87000.
    profile = adv.Profile(f)
    x = np.array([-72.75, -72.75, -72.75, -72.75, -72.75, -71.95])
    h = np.array([1300., 1600., 1300., 200., 5500., 1600.])
    t = np.array([2., 2., 3., 2., 2., 2.])
    u, v, stop = profile.at(x, np.full(6, -42.75), h, t)
    assert stop.tolist() == [adv.PRESSURE_MASK, 0, 0, adv.HEIGHT, adv.HEIGHT, adv.HORIZONTAL]
    assert np.all(u == 0.)
    assert np.array_equal(v, [0., 2., 2., 0., 0., 0.])
    # A small contributor with an unsupported lower level excludes the whole interpolation.
    _, _, stop = profile.at(x[:2]-.249, np.full(2, -42.75), np.full(2, 1300.), np.array([1., 1.01]))
    assert stop.tolist() == [0, adv.PRESSURE_MASK]


def test_synthetic_ridge_and_grazing_cells():
    upper = np.zeros((300, 300))
    upper[12, 13] = 2390.
    xx = lambda i: domain.WEST+np.array(i)*domain.STEP
    yy = lambda i: domain.NORTH-np.array(i)*domain.STEP
    touched = adv.terrain_max(upper, xx([10., 14., 14., 11., 11.]), yy([12.5, 10., 10., 10., 10.]),
                              xx([16., 14., 14., 13., 13.]), yy([12.5, 14., 11.9, 12., 11.5]))
    assert np.array_equal(touched, [2390., 2390., 0., 2390., 0.])
    # In the track test place a narrower obstacle strictly between the endpoints
    # of a proposed northward step, away from the launch and midpoint.
    x = int((adv.VENT[0]-domain.WEST)/domain.STEP)
    y = int((domain.NORTH-adv.VENT[1])/domain.STEP)
    upper[y-4, x] = 1800.
    fields = synthetic()
    fields["v"][:] = 50.
    profile = adv.Profile(fields)
    starts = np.array([4, 5]), np.array([1600., 1600.]), np.zeros(2)
    paths = adv.trace(profile, upper, False, 1, 60, launches=starts)
    assert np.all(paths.stop == adv.TERRAIN) and not paths.steps.any()


@pytest.mark.parametrize("north", [0., 2.])
def test_still_and_uniform_geodesic(north):
    fields = synthetic()
    fields["v"][:] = north
    starts = np.array([4, 75]), np.array([3500., 4000.]), np.array([1., .1])
    result = adv.trace(adv.Profile(fields), np.zeros((300, 300)), False, 1, 60, launches=starts)
    assert result.stop.tolist() == [adv.LOW_STOP, adv.HOUR_STOP]
    assert result.seconds.tolist() == [2000, 21600]
    assert result.steps.tolist() == [34, 360]
    for i, j in enumerate(result.steps):
        expected = adv.GEOD.fwd(*adv.VENT, 0., north*result.seconds[i])[:2]
        assert result.lon[i, j] == pytest.approx(expected[0], abs=1e-10)
        assert result.lat[i, j] == pytest.approx(expected[1], abs=1e-10)
    replay = adv.unpack(BytesIO(adv.packed(result)), 60, launches=starts)
    for name in ("lon", "lat"):
        np.testing.assert_allclose(getattr(replay, name), getattr(result, name), atol=5.1e-10, rtol=0.)


def test_closest_uses_full_segment_and_limits_short_step_time():
    x = np.array([[0., 100., 110.], [0., 50., np.nan], [0., np.nan, np.nan]])
    y = x*0
    tracks = adv.Tracks(x, y, np.array([2, 1, 0]), np.zeros(3, int), np.array([70, 60, 0]))
    distance, elapsed = encounter.closest(x, y, tracks, 60, (103., 4.))
    assert elapsed.tolist() == pytest.approx([63., 60., 0.])
    assert distance.tolist() == pytest.approx(np.hypot([0., 53., 103.], 4.))


def test_time_clip_excludes_a_closer_passage_outside_window():
    x = np.array([[0., 60., 70.], [0., 60., np.nan], [0., np.nan, np.nan]])
    y = x*0
    tracks = adv.Tracks(x, y, np.array([2, 1, 0]), np.zeros(3, int), np.array([70, 60, 0]))
    launches = np.array([0., 1., 0.]), np.full(3, 2500.), np.zeros(3)
    rows, gap, delay = phase.clipped(x, y, tracks, launches, 65, 78, 60, (20., 0.))
    assert rows.tolist() == [0] and gap.tolist() == pytest.approx([45.])
    assert delay.tolist() == pytest.approx([65.])
    rows, gap, delay = phase.clipped(x, y, tracks, launches, 80, 3599, 60, (20., 0.))
    assert len(rows) == len(gap) == len(delay) == 0


def test_angular_wgs84_rate_and_meridional_path():
    dx, dy = phase.angular_rate(0., 1., 1.)
    assert 1./dx == pytest.approx(111319.491, abs=.001)
    assert 1./dy == pytest.approx(110574.276, abs=.001)
    starts = np.array([4.25, 5.75]), np.array([3500., 1600.]), np.array([1., 0.])
    terrain = np.zeros((300, 300))
    track = phase.angular(adv.Profile(synthetic()), terrain, 60, starts)
    assert track.seconds.tolist() == [2000, 21600]
    for i, j in enumerate(track.steps):
        expected = adv.GEOD.fwd(*adv.VENT, 0., track.seconds[i]*2.)[:2]
        assert adv.GEOD.inv(*expected, track.lon[i, j], track.lat[i, j])[2] < 1.e-4
