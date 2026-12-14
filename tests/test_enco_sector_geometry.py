"""Disjoint area, orientation, transport and basis checks for the sector pilot."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_sector_check import exact, spatial
from benchmarks.wrapped_angular.enco_sector_geometry import (
    AXES, DEGREES, EDGES, Geometry, Wedge, average_basis, conditional, partition, transport_floor,
)
from benchmarks.wrapped_angular.sector_probability import Sector, mean_basis, mean_transport_floor
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION, log_planar_amplification, SHAPES,
)


def test_area_wedges_have_exact_adjacent_edges_and_order():
    cells = partition()
    assert len(cells) == 240 and cells[0] == Wedge(12., 18., -90., -55.)
    assert cells[-1] == Wedge(1900., 2700., 55., 90.)
    assert cells[0].minimum_cosine == cells[-1].minimum_cosine == 0.
    for j in range(len(EDGES)-1):
        ring = cells[16*j:16*(j+1)]
        assert [x.left for x in ring] == list(DEGREES[:-1])
        assert all(a.right == b.left for a, b in zip(ring, ring[1:]))
    np.testing.assert_allclose(sum(r.area for r in cells), np.pi*.5*(2700.**2-12.**2), rtol=1.e-14)
    for edges in ((0., 1.), (1., 1., 2.), (1., 2., 1.)):
        with pytest.raises(ValueError):
            partition(radial=edges)
    for degrees in ((-91., 0.), (0., 92.), (0., 30., -30.)):
        with pytest.raises(ValueError):
            partition(angular=degrees)


@pytest.mark.parametrize("mode", [CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
def test_centred_special_case_matches_the_registered_sector_enclosure(mode):
    wedge, old = Wedge(250., 800., -9., 9.), Sector(250., 800., 9.)
    c, d = average_basis(wedge, (48., 1.4, 1), .65)
    b, e = mean_basis(old, (48., 1.4, 1), .65, 1024)
    np.testing.assert_allclose(c, b, atol=1.e-15, rtol=1.e-14)
    np.testing.assert_allclose(d, e, atol=1.e-15, rtol=1.e-14)
    direct = transport_floor(wedge, 48., mode)
    standard = mean_transport_floor(old, 48., 1024, mode)
    np.testing.assert_allclose(direct, standard, atol=1.e-11, rtol=1.e-14)


def test_planar_shift_is_constant_across_cells_and_shape_order():
    s = 48.
    reach, e, _ = np.array(SHAPES).T
    shift = np.tile(log_planar_amplification(s, reach, e), 3)
    for r in (Wedge(12., 18., 55., 90.), Wedge(1900., 2700., -2., 0.)):
        actual = transport_floor(r, s, CROSSWIND_POLAR)-transport_floor(r, s, NORMALIZED_TRANSPORT)
        np.testing.assert_allclose(actual, shift, atol=1.e-11, rtol=1.e-12)


def test_conditioning_uses_the_right_shape_and_bearing_and_rejects_duplicate_labels():
    c = np.arange(16*3*2.).reshape(16, 3, 2)/12.
    d = np.ones_like(c)*.1
    base = np.outer(np.arange(882), [1., 2., 3.])
    b = np.arange(882*2.).reshape(882, 2)/100.-5.
    C = np.array([[.6, -.2], [-.2, .4]])
    p = SimpleNamespace(beta=b, covariance=C, influence=())
    chosen = [767, 330, 1, 0]
    x = conditional(Geometry(c, d, base), p, chosen)
    for j, k in enumerate(chosen):
        a = c[AXES[k]]
        np.testing.assert_allclose(x.mean[j], base[k]+a @ b[k]-d[AXES[k]] @ abs(b[k]))
        np.testing.assert_allclose(x.centre[j] @ x.centre[j].T, a @ C @ a.T, atol=1.e-14)
    for ix in ([-1], [882], [], [1., 2.], [4, 4]):
        with pytest.raises(ValueError):
            conditional(Geometry(c, d, base), p, ix)
    p.influence = [[0., .5]]
    with pytest.raises(ValueError):
        conditional(Geometry(c, d, base), p, [0])


def test_exact_and_production_quadrature_controls():
    assert len(exact()) == 40
    assert len(spatial()) == 48
