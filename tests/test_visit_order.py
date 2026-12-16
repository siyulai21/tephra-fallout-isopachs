"""Exact schedule comparisons and global checks, without field inputs."""

from decimal import Decimal
from fractions import Fraction as Q
from itertools import combinations, product
import subprocess
import sys

import pytest

from benchmarks import visit_order as order


VISITS = (Q(1, 10), Q(1, 4), Q(1, 2), Q(2, 3), Q(3, 4), Q(9, 10), Q(99, 100))


def schedules(v):
    lower = max(Q(0), 2 * v - 1)
    return sorted({lower, (lower + v * v) / 2, v * v, (v * v + v) / 2, v})


def factor(v, t, x, y):
    u = v * y
    w = u / (1 - u)
    k = v * x / (1 - v * x)
    delta = t / v**2 - 1
    return v / (x * (1 - v * x)) + w * v**2 / (1 - v * x) ** 3 * delta**2 / (
        (1 - k * delta) * (1 + w * k * delta)
    )


@pytest.mark.parametrize("v", VISITS)
def test_exact_curvature_changes(v):
    # Compare binary conditional probabilities directly vs the reduced
    # formula, including certainty or zero chance after the other report.
    z = v / (1 - v)
    C = max(0, z * (z - 1))
    small = Q(1, 10**10)
    probes = small, Q(1, 2), 1 - small
    for first, second in combinations(schedules(v), 2):
        a = 1 - first / v**2
        b = second / v**2 - 1
        always = order.universal(v, first, second)
        assert always == (a <= 0 or (b > 0 and b - a >= C * a * b))
        if v <= Q(1, 2):
            assert always == (first + second >= 2 * v**2)
        observed = []
        for x, y in product(probes, repeat=2):
            before, after = (order.curvature(v, t, x, y) for t in (first, second))
            assert before == factor(v, first, x, y)
            assert after == factor(v, second, x, y)
            observed.append(after > before)
            if a > 0 and b > 0:
                k, w = (v * s / (1 - v * s) for s in (x, y))
                sign = b - a + (1 - w) * k * a * b
                assert (after > before) == (sign > 0)
                assert (after == before) == (sign == 0)
            if b <= 0:
                assert after < before
        # Deliberately extreme probabilities witness all exceptions on this grid.
        # This is a test of the necessary curvature condition, not of the fitted loss.
        assert all(observed) == always


@pytest.mark.parametrize("v", VISITS)
def test_feasible_guarantee_and_strictness(v):
    lower = max(Q(0), 2 * v - 1)
    assert order.threshold(v, lower) == min(v, 2 * v**2)
    assert order.threshold(v, v * v) == v * v
    assert order.threshold(v, v) == v
    for first in schedules(v)[:-1]:
        bound = order.threshold(v, first)
        assert first <= bound <= v
        assert order.universal(v, first, v)
        if first >= v * v:
            assert bound == first
            assert order.universal(v, first, first + Q(1, 10**12))
        else:
            assert order.universal(v, first, bound)
            assert not order.universal(v, first, bound - Q(1, 10**12))


def test_unbalanced_reflections():
    assert order.threshold(Q(2, 3), Q(7, 18)) == Q(14, 27)
    assert not order.universal(Q(2, 3), Q(7, 18), Q(1, 2))
    assert order.universal(Q(1, 2), 0, Q(1, 2))
    assert not order.universal(Q(3, 4), Q(".50625"), Q(".675"))


def test_exact_input_domain():
    v = Q(3, 4)
    for u, t in [(0, 0), (1, 1), (v, Q(49, 100)), (v, Q(76, 100))]:
        with pytest.raises(ValueError):
            order.threshold(u, t)
    for t in (v, Q(5, 8)):
        with pytest.raises(ValueError):
            order.universal(v, v, t)
    with pytest.raises(TypeError):
        order.threshold(v, 0.5)
    with pytest.raises(TypeError):
        order.curvature(v, v, 0.5, v)
    for x, y in ((0, v), (v, 1)):
        with pytest.raises(ValueError):
            order.curvature(v, v, x, y)
    for args in [("3/4",), ("1/0", "0", "1"), ("2/3", "1/2", "1/2"), ("2/3", "7/18", "14/27", "--examples")]:
        p = run(*args)
        assert p.returncode == 2 and "Traceback" not in p.stderr


def run(*args):
    return subprocess.run(
        [sys.executable, "-IS", "benchmarks/visit_order.py", *args], text=True, capture_output=True
    )


def test_standalone():
    for t, expected in (("0.5", "Either order"), ("14/27", "Greater separation")):
        p = run("2/3", "7/18", t)
        assert p.returncode == 0, p.stderr
        assert expected in p.stdout and "14/27" in p.stdout
    p = run("--examples")
    assert p.returncode == 0, p.stderr
    assert "Four comparisons verified" in p.stdout
    lines = [s for s in p.stdout.splitlines() if s.startswith("   t=")]
    assert len(lines) == 12
    stated = """0.12588864 0.12539369 0.12698076
               0.10242785 0.11226663 0.11422267
               0.06274616 0.06257244 0.06307263
               0.01015094 0.01015056 0.01015135"""
    for line, approximation in zip(lines, stated.split(), strict=True):
        a, b = map(Decimal, line.split("[")[1].strip("]").split(", "))
        assert 0 < a <= b and b - a <= Decimal("2e-10")
        assert a.quantize(Decimal("1e-8")) == b.quantize(Decimal("1e-8")) == Decimal(approximation)
