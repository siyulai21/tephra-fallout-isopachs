"""Independent enumeration and moment tests for synthetic survey selection."""

from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod

import pytest

from benchmarks.report_selection import Law, events, selected_tail, eight, differences, matched, moment


def law_of_vectors(mixture):
    n = len(mixture[0].probabilities)
    cells = {
        v: sum(w * prod(p if x else (1 - p) for x, p in zip(v, ps, strict=True)) for w, ps in mixture)
        for v in product((0, 1), repeat=n)
    }
    assert min(cells.values()) >= 0 and sum(cells.values()) == 1
    return cells


def marginal(cells, sites):
    out = {}
    for v, x in cells.items():
        key = tuple(v[i] for i in sites)
        out[key] = out.get(key, 0) + x
    return out


def check_against_cells(mixture, k, sign):
    cells = law_of_vectors(mixture)
    n = len(sign)
    value = events(mixture, k)
    assert value.pattern == cells[(1,) * k + (0,) * (n - k)]
    assert value.tail == sum(v for c, v in cells.items() if sum(c) >= k)
    assert value.conditional == value.pattern / sum(v for c, v in cells.items() if not any(c[k:]))
    for count in range(n + 1):
        eligible = {
            c: v
            for c, v in cells.items()
            if sum((s if flip else -s) > 0 for s, flip in zip(sign, c, strict=True)) == count
        }
        expected = sum(v for c, v in eligible.items() if sum(c) >= k) / sum(eligible.values())
        assert selected_tail(mixture, k, tuple(s > 0 for s in sign), count) == expected
    return cells


def test_eight_field_and_tie():
    signs = (1, 1, 1, 1, -1, -1, -1, 1)
    control = eight(0, 0)
    shared = eight()
    tied = eight(b=F(44753, 400224))
    for law in (control, shared, tied, eight(b=0)):
        cells = check_against_cells(law, 7, signs)
        for j in range(8):
            assert marginal(cells, [j])[(1,)] == F(1, 5)
    assert events(control, 7) == (F(1, 78125), F(4, 390625), F(33, 390625))
    assert events(shared, 7) == (F(872576, 30517578125), F(3490304, 152587890625), F(9516128, 152587890625))
    assert (
        events(shared, 7).tail < events(control, 7).tail == events(tied, 7).tail < events(eight(b=0), 7).tail
    )
    sign = tuple(x > 0 for x in signs)
    assert selected_tail(shared, 7, sign, 4) == F(170288, 1143540907)
    assert selected_tail(control, 7, sign, 4) == F(1, 5729)


@pytest.mark.parametrize("proper", [True, False])
def test_all_projected_patterns_and_association(proper):
    n = 8
    base, new = matched(n, 7, proper=proper)
    signs = (1, 1, 1, 1, -1, -1, -1, 1)
    a, b = [check_against_cells(law, 7, signs) for law in (base, new)]
    order = n - 1 if proper else n - 2
    for sites in combinations(range(n), order):
        assert marginal(a, sites) == marginal(b, sites)
    for cells in (a, b):
        # Check exchangeability and strict log convexity of pattern probabilities,
        # which gives positive odds ratios at two sites given all other flags.
        by_size = [cells[(1,) * j + (0,) * (n - j)] for j in range(n + 1)]
        assert all(by_size[sum(v)] == x for v, x in cells.items())
        assert all(l * r > m * m for l, m, r in zip(by_size, by_size[1:], by_size[2:]))
    if proper:
        diff = b[(1,) * n] - a[(1,) * n]
        assert diff != 0
        assert all(b[v] - a[v] == (-1) ** (n - sum(v)) * diff for v in a)
    else:
        assert marginal(a, range(n - 1)) != marginal(b, range(n - 1))


def test_matching_threshold_for_every_count():
    for n in range(2, 12):
        for k in range(1, n):
            for proper in (False, True):
                base, new = matched(n, k, proper=proper)
                changes = [moment(new, i) - moment(base, i) for i in range(n + 1)]
                assert not any(changes[:-2])
                d = n - k
                m, h = changes[-2:]
                delta = differences(base, new, k)
                assert delta.pattern == (-1) ** d * (h - d * m) > 0
                assert delta.conditional > 0
                assert delta.tail == (-1) ** d * comb(n - 1, k - 1) * (h - F(n * d, n - 1) * m)
                if proper:
                    assert m == 0
                    assert delta.tail == comb(n - 1, k - 1) * delta.pattern
                else:
                    assert h / m == d + F(d, 2 * (n - 1))
                    assert delta.tail == -comb(n - 1, k - 1) * delta.pattern
    # A count of n and a specified set of n are the same event.
    x = events(eight(), 8)
    assert x.pattern == x.tail == x.conditional


def test_zero_mass_and_invalid_probabilities():
    with pytest.raises(ValueError):
        events([Law(1, (0, 1))], 1)
    with pytest.raises(ValueError):
        selected_tail([Law(1, (0, 0))], 1, (True, True), 1)
    for bad in [[], [Law(1, (0, F(-1, 3)))], [Law(1, (1, 0.3))], [Law(F(1, 2), (0, 1))]]:
        with pytest.raises(ValueError):
            events(bad, 1)
    for args in [(1, 1), (3, 0), (4, 4)]:
        with pytest.raises(ValueError):
            matched(*args)
    for a, h in [(F(0), F(1, 10)), (F(1, 5), F(1, 8)), (F(1, 8), F(0))]:
        with pytest.raises(ValueError):
            matched(5, 3, a=a, h=h)
