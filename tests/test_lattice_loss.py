"""Independent checks on footprint-area arithmetic and the allocation problem."""

from fractions import Fraction as Q
import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from benchmarks.wrapped_angular import lattice_loss as loss
from benchmarks.wrapped_angular import ordinal_audit as audit


@pytest.fixture(scope="module")
def scores():
    return loss.read(verify_archive=True)


def test_table_order_bounds_and_canonical_encoding(scores, tmp_path):
    raw = (audit.ROOT / "areas.csv").read_bytes()
    assert loss.area_rows(scores) == raw
    h, one, two, rest = raw.split(b"\n", 3)
    for bad in [
        raw[1:],
        raw + b"\n",
        b"\n".join([h, two, one, rest]),
        raw.replace(b",61,", b",2000,", 1),
        raw.replace(b",61,", b",061,", 1),
        raw.replace(b",61,", b",61,-", 1),
    ]:
        with pytest.raises(ValueError):
            loss.decode(bad)
    (tmp_path / "areas.csv").write_bytes(raw.replace(b",61,", b",63,", 1))
    with pytest.raises(ValueError, match="edition"):
        loss.read(tmp_path)
    assert len(scores) == 216
    for row in scores.values():
        truth = [row["capped", h].hit + row["capped", h].missed for h in audit.LEVELS]
        assert min(truth) > 0 and sorted(truth, reverse=True) == truth
        for arm in audit.ARMS:
            masks = [row[arm, h].hit + row[arm, h].extra for h in audit.LEVELS]
            assert sorted(masks, reverse=True) == masks


def test_strict_boundaries_and_unreachable_ties():
    assert loss.wins([(0, -2), (-3, 2), (4, -4)]) == (Q(2, 3), False, 1)
    assert loss.wins([(-1, 0)]) == (0, False, None)
    assert loss.wins([(0, -1)]) == (0, True, None)
    for lines in [[(1, 1)], [(0, 0)], [(-2, 1), (2, -1)]]:
        assert loss.wins(lines) is None
    assert loss.tie([-1, 1]) == (0, (Q(1, 2), Q(1, 2)))
    assert loss.tie([0, 0, 1])[0] == Q(1, 3)
    assert loss.tie([2, -1, 2, -1])[0] == Q(1, 6)
    assert loss.tie([-1, -2, -3]) is None
    assert loss.tie([-9, 1, -9])[0] == Q(17, 30)
    t = loss.designs()
    assert loss.margin_tie([0] * 12, t) == (0, (Q(1, 12),) * 12)
    assert loss.margin_tie([1] * 6 + [0] * 6, t) is None
    assert loss.margin_tie([1] + [0] * 11, t)[0] == Q(1, 6)
    with pytest.raises(ValueError):
        loss.dot([1], [1, 1])


def constraints(fixed):
    if not fixed:
        return np.ones((1, 12)), [1]
    index = np.arange(12)
    return (
        np.stack([index // 3 == i for i in range(4)] + [index % 3 == j for j in range(3)]).astype(float),
        [1 / 4] * 4 + [1 / 3] * 3,
    )


def lp_tie(values, fixed):
    """24-variable continuous LP with explicit absolute-deviation bounds."""
    a, b = constraints(fixed)
    a = np.vstack([a, np.asarray(values, float)])
    c = np.r_[np.zeros(12), np.full(12, 0.5)]
    both = np.vstack([np.eye(12), -np.eye(12)])
    return linprog(
        c,
        A_eq=np.c_[a, np.zeros_like(a)],
        b_eq=[*b, 0],
        A_ub=np.c_[both, -np.abs(both)],
        b_ub=both @ np.full(12, 1 / 12),
        method="highs",
    )


def test_ties_by_continuous_lp(scores):
    tables = loss.designs()
    assert len(set(tables)) == len(tables) == 415
    a, b = constraints(True)
    assert np.allclose(a @ np.array(tables).T / 12, np.array(b)[:, None])

    def spans():
        for arm, level, seeds in itertools.product(audit.ARMS[1:], audit.LEVELS, audit.SEEDS.values()):
            yield [
                audit.mean(audit.contrast(scores, block, k, level, arm) for k in seeds)
                for block in audit.BLOCKS
            ]
        yield [0] * 12
        yield [-2] * 3 + [1] * 6 + [0] * 3
        yield [3, 0, 0] * 4
        rng = np.random.default_rng(913)
        for _ in range(32):
            yield list(map(int, rng.integers(-5, 8, 12)))

    for values in spans():
        lo, hi, m, n = loss.extremes(values, tables)
        for target, direction, allocation in [(lo, 1, m), (hi, -1, n)]:
            ans = linprog(direction * np.asarray(values, float), A_eq=a, b_eq=b)
            assert ans.success and abs(float(target) - direction * ans.fun) < 1e-9
            assert loss.dot(allocation, values) == 12 * target
        for fixed in [False, True]:
            sol = lp_tie(values, fixed)
            exact = loss.margin_tie(values, tables) if fixed else loss.tie(values)
            if exact is None:
                assert sol.status == 2
                continue
            tv, w = exact
            assert sum(w) == 1 and min(w) >= 0 and loss.dot(w, values) == 0
            if fixed:
                assert all(sum(w[i : i + 3]) == Q(1, 4) for i in range(0, 12, 3))
                assert all(sum(w[i::3]) == Q(1, 3) for i in range(3))
            assert 2 * tv == sum(abs(x - Q(1, 12)) for x in w)
            assert sol.success and abs(sol.fun - float(tv)) < 1e-9


def test_joint_weight_certificate(scores):
    tables = loss.designs()
    joint = loss.paired_witness(scores, tables)
    x = np.array(
        [
            [sum(float(audit.contrast(scores, b, k, 1, "capped")) for k in seeds) / 2 for b in audit.BLOCKS]
            for seeds in loss.fresh_pairs()
        ]
    )
    a, b = constraints(True)
    bound = linprog(
        [0] * 12 + [-1],
        A_ub=np.c_[-x, np.ones(8)],
        b_ub=np.zeros(8),
        A_eq=np.c_[a, np.zeros(7)],
        b_eq=b,
        bounds=[(0, None)] * 12 + [(None, None)],
    )
    assert bound.success and abs(bound.fun + float(joint["best"])) < 1e-10
    assert joint["n"] == 7 and -0.00037115 < float(joint["best"]) < -0.00037114
    assert 0.04364356 < float(joint["min32"]) < 0.04364357
    witness = (0, 3, 0, 1, 1, 1, 0, 0, 3, 3, 0, 0)
    values = x @ witness / 12
    assert np.count_nonzero(values > 0) == 7 and min(np.mean(values.reshape(2, 4), axis=1)) > 0
    r, _, limit = loss.robust(scores, "capped", 32, tables)
    assert r[:2] == (0, True) and 2.11066 < float(r[-1]) < 2.11067 and float(limit) < -520
    s = loss.statistics(scores, "capped", 32, "lattice8192", tables)
    assert s["equal"][2] == -s["fn"] / s["fp"]
    assert [round(float(s[k][-1]), 5) for k in ["equal", "pair", "fixed", "blocks"]] == [
        6.18439,
        5.68146,
        2.78139,
        0.18122,
    ]
    assert s["fixed_tie"] is None
    assert round(float(s["zero"][0]), 6) == 0.379219


def test_ordinal_error_is_crossing_sum():
    tiers = (0, Q(1, 2), 1, 8, 32)
    for i, j in itertools.product(range(5), repeat=2):
        for increments, levels in [(loss.COUNTS, range(5)), (loss.WIDTHS, tiers)]:
            excess = sum(w for t, w in enumerate(increments, 1) if j < t <= i)
            assert excess == max(levels[i] - levels[j], 0)


def test_joint_losses(scores):
    for seeds in [*audit.SEEDS.values(), *loss.fresh_pairs()]:
        x = loss.crossings(scores, "capped", seeds)
        assert min(x.change, x.by_level) > 0 > x.pooled and x.fp > 0 and x.fn > 0
        y = loss.crossings(scores, "capped", seeds, loss.WIDTHS)
        assert y.cost < 0 and y.fp > 0 > y.fn
    seeds = audit.SEEDS["lattice8192"]
    x = loss.crossings(scores, "capped", seeds)
    y = loss.crossings(scores, "capped", seeds, loss.WIDTHS)
    assert [round(float(v), 6) for v in (x.change, x.event, x.other, x.pooled)] == [
        0.011972,
        0.795813,
        0.804579,
        -0.008766,
    ]
    assert [round(float(v), 2) for v in (x.fp, x.fn, y.cost)] == [3819.06, 599.68, -24549.52]
    for index, level in enumerate(audit.LEVELS):
        z = loss.crossings(scores, "inspected", seeds, [int(i == index) for i in range(4)])
        assert z.by_level == z.pooled
        assert (z.change, z.pooled, z.fp, z.fn) == audit.aggregate(scores, "inspected", level, seeds)
    for bad in [[0] * 4, [-1, 1, 1, 1], [1, 1]]:
        with pytest.raises(ValueError):
            loss.crossings(scores, "inspected", seeds, bad)


def test_area_only_spatial_limits():
    # Assign the same numbers of errors in all arrangements. There are
    # four cells inside the truth and enough outside for disjoint alarms.
    for n, m, p, q in itertools.product(range(5), range(5), range(3), range(3)):
        event = audit.Area(4 - n, p, n)
        capped = audit.Area(4 - m, q, m)
        result = loss.marginal(event, capped)
        losses = set()
        for i in itertools.combinations(range(4), m):
            for j in itertools.combinations(range(4, 8), q):
                a = set(range(n)) | set(range(4, 4 + p))
                b = set(i + j)
                losses.add(len(a - b))
        assert losses == set(range(result.low, result.high + 1))
        assert result.change == n - m + p - q
    with pytest.raises(ValueError, match="Common truth"):
        loss.marginal(event, audit.Area(7, 2, 0))
    assert loss.change_at_tie(-5, 3) == Q(8, 3)
    assert loss.change_at_tie(-5, 0) is None
    assert loss.change_at_tie(0, 0) == loss.change_at_tie(5, 2) == 1


def test_only_totals_leave_the_doubling_test_open(scores):
    tables = loss.designs()
    seeds = loss.fresh_pairs()[0]
    rows = loss.area_limits(scores, seeds)
    (a, w), (b, v) = loss.area_window(rows, tables)
    assert 1.11708 < a < 1.11710 and 2.07498 < b < 2.07499
    assert w != v
    for selected, x, chain in [(w, a, "high"), (v, b, "low")]:
        for t in tables:
            z = sum(y * (s.change + (x - 1) * getattr(s, chain)) for y, s in zip(t, rows, strict=True))
            assert z <= 0 and (t != selected or z == 0)
    # The spatial and price criteria can differ even using the same two shifts.
    assert b < loss.robust(scores, "capped", 32, tables)[0][-1]
    low, high = loss.area_window([loss.Margin(-1, 0, 0)] * 12, tables)
    assert low[0] is high[0] is None


def test_each_shift_has_a_different_price_requirement(scores):
    t = (3, 0, 0, 0, 2, 1, 0, 0, 3, 1, 2, 0)
    a, b = loss.fresh_pairs()[0]
    changes = []
    for k in [a, b]:
        [(p, n)] = loss.share_lines(scores, "capped", 32, (k,), [t])
        changes.append(n + 2 * p)
    assert changes[0] < 0 < changes[1] and sum(changes) < 0
    tables = loss.designs()
    worst = max(loss.additive_extrema(scores, (k,), loss.WIDTHS, tables)[1] for k in audit.SHIFTS)
    assert -3096.648 < worst < -3096.647
