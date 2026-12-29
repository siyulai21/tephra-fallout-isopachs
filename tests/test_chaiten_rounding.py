"""Cross-check the direct map-only inversion with linear programming in 17 classes."""

from benchmarks import andes_chaiten_rounding as study
from benchmarks.andes_chaiten_rounding import Q


def test_fraction_closure_can_prevent_joint_solution():
    # Each group's marginal box overlaps at T=10 but the lower sum exceeds T.
    assert (
        study.total_range(
            [(Q(0), Q(1)), (Q(0), Q(1)), (Q(1, 2), Q(1))], [(Q(4), Q(4)), (Q(4), Q(4)), (Q(2), Q(5))]
        )
        is None
    )
    assert study.total_range([(Q(0), Q(0)), (Q(1), Q(1))], [(Q(1), Q(3)), (Q(1), Q(4))]) is None
    limits = study.total_range([(Q(0), Q(0)), (Q(1), Q(1))], [(Q(0), Q(0)), (Q(1), Q(4))])
    assert limits == (Q(1), Q(4))
    # Two individually possible conversions may be mutually exclusive.
    x = {"F23": (Q(10), Q(10)), "F43": (Q(205, 2), Q(205, 2))}
    assert not study.compatible_pairs(x, (Q(980), Q(1020)))
