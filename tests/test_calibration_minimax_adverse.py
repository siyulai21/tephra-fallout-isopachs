"""A plotted off-grid example must include the actual adverse rate and both neighbors."""

from fractions import Fraction as Q

import pytest

from benchmarks.wrapped_angular.calibration_minimax_adverse import gap


def test_rational_mesh_between_two_adjacent_nodes():
    nodes = list(map(Q, ("0", "1/10", "1/5", "1/3")))
    x = Q(7, 60)
    points = gap(nodes, x)
    assert len(points) == 130 and points[0] == nodes[1] and points[-1] == nodes[2]
    assert x in points
    for invalid in (Q(-1), *nodes, Q(1)):
        with pytest.raises(ArithmeticError, match="No off-grid"):
            gap(nodes, invalid)
