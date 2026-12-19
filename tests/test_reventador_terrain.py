"""Check native registration across the equator and the 78° W tile seam."""
import numpy as np

from src.empirical_isopach.visualization import relief as terrain


def test_equator_and_78_w():
    for tile in terrain.ecuador_inventory()["tiles"]:
        w, s, e, n = tile["bounds"]
        steps = 3600 / tile["arcseconds"]
        assert terrain.grid(tile["file"], tile["key"]).shape == (round((n-s)*steps), round((e-w)*steps))

    def frame(lon, lat, span):
        with terrain.atlas_terrain("reventador-2002"):
            return terrain.elevation(lon, lat, np.ones_like(lon, bool), span)

    # Rounded values from the four native GLO-90 tile corners.
    step = np.arange(-1, 2)/1200
    lon, lat = np.meshgrid(-78 + step, -step)
    z = frame(lon, lat, 45.4)
    np.testing.assert_allclose(z, [[4663, 4698, 4729], [4641, 4691, 4677], [4650, 4646, 4599]], atol=.01)

    # ETOPO has a row on either side of the equator, half a cell away.
    step = np.array([-.5, .5])/240
    lon, lat = np.meshgrid(-78 + step, -step)
    z = frame(lon, lat, 130)
    np.testing.assert_allclose(z, [[4763, 4763], [4561, 4561]], atol=.01)
    assert not np.array_equal(frame(lon, lat, 366), z)
