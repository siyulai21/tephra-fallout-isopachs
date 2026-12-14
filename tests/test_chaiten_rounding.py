"""Cross-check the direct map-only inversion with linear programming in 17 classes."""

import json

import numpy as np
import pytest
from scipy.optimize import linprog

from benchmarks import andes_chaiten_rounding as study
from benchmarks.andes_chaiten_rounding import Q


def test_each_exact_total_range_against_raw_bin_program():
    # Variables are the seventeen mass loads, no total or grouped fraction variable.
    inputs, controls = study.inputs()
    assert len(controls) == 20
    for rule, (left, right) in study.RULES.items():
        for key, (percent, labels) in inputs.items():
            a, b = [], []
            vector = np.ones(17)
            for i, p in enumerate(percent):
                unit = np.eye(17)[i]
                a.extend(
                    [unit - ((float(p) + 0.005) / 100) * vector, -unit + ((float(p) - 0.005) / 100) * vector]
                )
                b.extend([0.0, 0.0])
            for i, (start, stop) in enumerate(((0, 5), (5, 10), (10, 17))):
                v = np.zeros(17)
                v[start:stop] = 1.0
                a.extend([v, -v])
                b.extend(
                    [
                        float(labels[i]) + (float(right) if i < 2 else 0.05),
                        -float(labels[i]) + (float(left) if i < 2 else 0.05),
                    ]
                )
            exact = study.loading(percent, labels, rule)
            for direction in (1.0, -1.0):
                res = linprog(direction * vector, A_ub=a, b_ub=b, bounds=(0.0, None), method="highs")
                if exact is None:
                    assert res.status == 2
                else:
                    assert res.success, (rule, key, res.message)
                    ix = 0 if direction > 0 else 1
                    assert res.fun * direction == pytest.approx(float(exact[ix]), abs=5.0e-7, rel=0.0)


def test_joint_coverage_and_control_deletions():
    tables = study.build()
    for key, text in tables.items():
        assert text.encode() == (study.FOLDER / key).read_bytes()
    rules = json.loads(tables["joint.json"])["rules"]
    assert rules["direct"]["common"] is None
    assert set(rules["direct"]["nominal_failures"]) == {"F12", "F13", "F20"}

    def pairs(items):
        return [(p["F23_mm"], p["F43_mm"]) for p in items]

    for k in ("double", "either"):
        assert pairs(rules[k]["pairs"]) == [(10, 170)]
        assert pairs(rules[k]["nominal_pairs"]) == [(10, 170)]
        lo, hi = map(Q, rules[k]["common"])
        assert lo < 1250 < hi
    assert all(pairs(rec["pairs"]) == [(10, 170)] for rec in rules["double"]["omit"].values())
    assert pairs(rules["either"]["omit"]["F07"]["pairs"]) == [(10, 169), (10, 170)]
    assert pairs(rules["one-unit"]["pairs"]) == [(10, i) for i in range(169, 173)]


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
