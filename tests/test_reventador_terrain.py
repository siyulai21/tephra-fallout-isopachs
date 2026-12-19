"""Check native registration across the equator and the 78° W tile seam."""
import numpy as np

from benchmarks import reventador_terrain as terrain


def test_equator_and_78_w():
    for key, (w, s, e, n, dx, dy) in terrain.WINDOWS.items():
        assert terrain.layers()[key].shape == (round((n-s)*dy), round((e-w)*dx))

    # Rounded values from the four native GLO-90 tile corners.
    step = np.arange(-1, 2)/1200
    lon, lat = np.meshgrid(-78 + step, -step)
    z = np.full_like(lon, -1.)
    terrain.apply(lon, lat, z, 45)
    np.testing.assert_allclose(z, [[4663, 4698, 4729], [4641, 4691, 4677], [4650, 4646, 4599]], atol=.01)

    # ETOPO has a row on either side of the equator, half a cell away.
    step = np.array([-.5, .5])/240
    lon, lat = np.meshgrid(-78 + step, -step)
    z = np.full_like(lon, -1.)
    terrain.apply(lon, lat, z, 130)
    np.testing.assert_allclose(z, [[4763, 4763], [4561, 4561]], atol=.01)
    z.fill(-1.)
    terrain.apply(lon, lat, z, 366)
    assert (z == -1.).all()
