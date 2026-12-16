"""Independent formula checks for the two-attempt archive comparison."""

from fractions import Fraction as Q
from itertools import product
from math import log

import pytest

from benchmarks.repeat_visits import (
    HALF, PLANNED, RETRY, archives, depths, examples, score,
)


def kl(p, q):
    return sum(a * log(a / b) for a, b in zip(p, q, strict=True) if a)


def thin(second, r):
    _, low, high = second
    return (1 - r * (low + high), r * low, r * high)


def final(pair, rule):
    (blank, low, high), (miss, lo, hi) = pair
    r0, r1 = rule
    w = blank * r0 + (1 - blank) * r1
    survives = 1 - r1 * (1 - miss)
    return (blank * (1 - r0 * (1 - miss)), low * survives + w * lo, high * survives + w * hi)


def test_chain_rule_and_atom_masses():
    for _, rows in examples():
        for (first, second), (alt1, alt2) in rows:
            for rule in product((0, Q(1, 4), HALF, Q(3, 4), 1), repeat=2):
                w = first[0] * rule[0] + (1 - first[0]) * rule[1]
                truth, rival = (first, second), (alt1, alt2)
                for pair in (truth, rival):
                    laws, _ = archives(pair, rule)
                    assert all(law.total() == 1 for law in laws)
                    assert tuple(laws[2][i] for i in range(3)) == final(pair, rule)
                costs, (full, tagged, last) = score([(truth, rival)], rule)
                assert costs[0] == 1 + w
                assert costs[1] == 1 + alt1[0] * rule[0] + (1 - alt1[0]) * rule[1]
                k1 = kl(first, alt1)
                assert full == pytest.approx(k1 + w * kl(second, alt2), abs=1e-14)
                gains = [kl(thin(second, r), thin(alt2, r)) for r in rule]
                expected = k1 + first[0] * gains[0] + (1 - first[0]) * gains[1]
                assert tagged == pytest.approx(expected, abs=1e-14)
                assert last == pytest.approx(kl(final(truth, rule), final(rival, rule)), abs=1e-14)
                assert full + 1e-14 >= tagged >= last - 1e-14
                _, plan = score([(truth, rival)], (w, w))
                assert plan[0] == pytest.approx(full, abs=1e-14)
                if rule[0] != rule[1]:
                    assert tagged > plan[1] + 1e-7


def test_equal_final_distributions_and_opposite_preferences():
    for name, rows in examples():
        retry_cost, retry = score(rows, RETRY)
        plan_cost, plan = score(rows, PLANNED)
        assert retry_cost == plan_cost == (3, 3)
        assert [archives(rival, RETRY)[1] for _, rival in rows] == [Q(8, 5), Q(7, 5)]
        assert retry[0] == pytest.approx(plan[0], abs=1e-14)
        assert retry[0] == pytest.approx(retry[1], abs=1e-14)
        assert retry[1] > plan[1] + 1e-7
        for truth, rival in rows:
            assert final(truth, RETRY) == (Q(1, 4), Q(7, 16), Q(5, 16))
            assert final(truth, PLANNED) == (Q(3, 8), Q(11, 32), Q(9, 32))
            for rule, identical in ((RETRY, name == "A"), (PLANNED, name == "B")):
                assert (archives(truth, rule)[0][2] == archives(rival, rule)[0][2]) == identical
        if name == "A":
            assert retry[2] == 0 and plan[2] == pytest.approx(0.013577235, abs=5e-10)
        else:
            assert plan[2] == 0 and retry[2] == pytest.approx(0.060426409, abs=5e-10)


def test_partial_retry_changes_sign_with_depth_mix_alone():
    first = depths(HALF, HALF)
    for t, u, expected in (
        (HALF, HALF, 0.000470885486),
        (Q(1, 10), Q(8, 9), -0.010007016535),
    ):
        row = ((first, depths(HALF, t)), (first, depths(Q(9, 20), u)))
        cost, retry = score([row], (Q(3, 4), Q(1, 4)))
        assert cost == (Q(3, 2), Q(3, 2))
        _, plan = score([row], PLANNED)
        assert retry[1] - plan[1] == pytest.approx(0.000177555520, abs=1e-12)
        assert retry[2] - plan[2] == pytest.approx(expected, abs=1e-12)


def test_matching_only_the_total_can_reverse_even_full_information():
    informative = depths(HALF, Q(1, 5)), depths(HALF, Q(4, 5))
    null = depths(HALF, HALF)
    for sign in (-1, 1):
        rows = []
        for side in (-1, 1):
            first = depths(HALF - side * Q(1, 4), HALF)
            t, u = informative if sign == side else (null, null)
            rows.append(((first, t), (first, u)))
        cost, retry = score(rows, (Q(3, 4), Q(1, 4)))
        assert cost == (3, 3)
        _, plan = score(rows, PLANNED)
        for i in (0, 1):
            assert retry[i] - plan[i] == pytest.approx(sign * 0.3 * log(4) / 8, abs=1e-14)
        assert sign * (retry[2] - plan[2]) > 1e-7
