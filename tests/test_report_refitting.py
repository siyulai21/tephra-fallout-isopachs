"""Independent finite checks for a synthetic prediction and exchangeability example."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, factorial, prod

import pytest

from benchmarks import report_extension as ex
from benchmarks import report_refitting as rf


def raw_mass(word, direction):
    # Direct product over reports instead of lookup by Hamming weight.
    total = F()
    for j in range(9):
        weight = F(10 - j, 54) + direction * F((-1) ** j * comb(8, j), 1024)
        assert weight > 0
        numer = prod((j + 1) if word & (1 << i) else (9 - j) for i in range(8))
        total += weight * F(numer, 10**8)
    return total


def omit_one(table, bit):
    return tuple(table[x] + table[x | bit] for x in range(len(table)) if not x & bit)


def test_marginals_and_sharp_endpoints():
    p = rf.reference()
    profile = rf.profile(p, [0] * 256)
    assert profile.low == -F(529111, 300_000_000)
    assert profile.high == F(183733, 100_000_000)
    assert (profile.low, profile.high) == ex.finite_window(8)
    for side in [-1, 0, 1]:
        q = tuple(raw_mass(i, side) for i in range(256))
        assert sum(q) == 1 and min(q) > 0
        assert q == rf.reference(side) == profile.at(side * F(63, 160_000_000))
        for i in range(8):
            assert omit_one(q, 1 << i) == omit_one(p, 1 << i)
    for extreme in [profile.low, profile.high]:
        q = profile.at(extreme)
        assert min(q) == 0 and sum(q) == 1
        for i in range(8):
            assert omit_one(q, 1 << i) == omit_one(p, 1 << i)
        with pytest.raises(ValueError):
            profile.at(extreme + extreme / 10**10)


def test_strict_modes_and_information_masks():
    for law in [rf.reference(side) for side in (-1, 1)]:
        for k in range(8):
            m = (1 << k) - 1
            # Each training input is feasible and gives the same strict mode.
            sums = defaultdict(F)
            for word, p in enumerate(law):
                sums[word & m] += p * (1 if word & (1 << 7) else -1)
            assert len(sums) == 2**k
            for z, difference in sums.items():
                assert difference != 0 and (difference > 0) == (2 * z.bit_count() > k)
    # Exchangeability fixes the other choices of site identities.
    for name, masks in rf.cases().items():
        forecasts = rf.majority(masks)
        for i, mask in enumerate(masks):
            assert not mask & (1 << i)
            for word, u in enumerate(forecasts):
                bits = [(word >> j) & 1 for j in range(8) if mask & (1 << j)]
                assert ((u >> i) & 1) == (bits.count(1) > bits.count(0))
                assert not (u ^ forecasts[word & mask]) & (1 << i)


def test_pooled_error_counts_and_patterns():
    expected = {
        "fixed": (-1, 1, -7, True),
        "eighth": (-1, -1, 5, False),
        "halves": (-2, 2, -14, False),
        "paired": (-2, 18, 2, False),
        "same counts": (-4, 0, 0, False),
        "leave-one-out": (0, 70, 70, False),
    }
    for name, training in rf.cases().items():
        predictions = rf.majority(training)
        result = rf.profile(rf.reference(), predictions)
        ratios = [0] * 9
        onset = tuple(1 << i for i in range(8))
        for side in [-1, 1]:
            table = rf.reference(side)
            joint = [F()] * 256
            for x, mass in enumerate(table):
                misses = sum(bit for bit in onset if bool(x & bit) != bool(predictions[x] & bit))
                joint[misses] += mass
            assert tuple(joint) == result.at(side * F(63, 160_000_000))
        all_fixed = all(not any(omit_one(result.slope, i)) for i in onset)
        assert all_fixed == result.fixed_projections()
        assert (result.slope[127], result.slope[255], result.tail(7)[1], all_fixed) == expected[name]
        if name == "same counts":
            for j, s in enumerate(result.slope):
                ratios[j.bit_count()] += s
            assert ratios == [0] * 9
        if name == "leave-one-out":
            assert all(not result.base[x] for x in range(256) if x.bit_count() == 7)
        if name == "paired":
            assert all(result.slope[255 ^ u] == -2 for u in onset)
            assert result.event(range(128))[0] == F(6416, 9375) and result.event(range(128))[1] == 0
            assert sum(x == 0 for x in predictions) == sum(x == 255 for x in predictions)
            assert sum(x ^ u == 255 for x, u in enumerate(predictions)) == 18
            assert (result.at(result.high)[127], result.at(result.low)[127]) == (
                F(2761, 3750000),
                F(4763, 600000),
            )


def test_pooled_properties_for_every_two_and_three_bit_self_free_map():
    # Forecast truth tables on the other n-1 reports give every self-free rule.
    for n in (2, 3):
        size = 2**n
        p = [F(1, size)] * size
        for rules in product(range(2 ** (size // 2)), repeat=n):
            table = []
            for x in range(size):
                f = 0
                for i, rule in enumerate(rules):
                    rest = (x & ((1 << i) - 1)) | ((x >> (i + 1)) << i)
                    f |= ((rule >> rest) & 1) << i
                table.append(f)
            errors = [x ^ u for x, u in enumerate(table)]
            v = rf.profile(p, table)
            same = all(not any(omit_one(v.slope, 1 << i)) for i in range(n))
            parity = len({u.bit_count() % 2 for u in table}) == 1
            assert (
                same == v.fixed_projections() == (not any(v.slope) or (parity and len(set(errors)) == size))
            )


def test_one_block_after_refitting_keeps_the_identity():
    # Hold out the first b sites. Each gets a possibly different prediction
    # determined from the rest. No error outside this block is counted.
    for b in range(2, 8):
        left = (1 << b) - 1
        for k in range(1, b + 1):
            d = [0] * (1 << b)
            for x in range(256):
                train = x >> b
                predictor = ((train**2 + 3 * train) ^ (train >> 1)) & left
                d[(x & left) ^ predictor] += (-1) ** x.bit_count()
            tail = sum(w for i, w in enumerate(d) if i.bit_count() >= k)
            assert all(comb(b - 1, k - 1) * w == tail for i, w in enumerate(d) if i.bit_count() == k)


def test_invalid_inputs_and_degenerate_line():
    for p, f in [
        ([F(1, 3)] * 3, [0, 0, 0]),
        ([1, 1], [0, 0]),
        ([-1, 2], [0, 0]),
        ([F(1, 2)] * 2, [0, 1]),
        ([1, 0], [2, 0]),
        ([1, 0], [0]),
        ([1, 0], [True, True]),
    ]:
        with pytest.raises(ValueError):
            rf.profile(p, f)
    for mask in [(1,), (), (4, 0), (0, -1), (False, 0)]:
        with pytest.raises(ValueError):
            rf.majority(mask)
    for raw, forecasts in [([1, 0], {0: 1, 1: 0}), ({0: 1, 1: 0}, [0, 0]), ({0, 1}, [0, 0])]:
        with pytest.raises(TypeError):
            rf.profile(raw, forecasts)
    with pytest.raises(TypeError):
        rf.majority({0: 1, 1: 0})
    with pytest.raises(TypeError):
        rf.profile([1.0, 0.0], [0, 0])
    z = rf.profile([1, 0, 0, 0], rf.majority((2, 0)))
    assert z.fixed_projections() and z.low == z.high == 0
    with pytest.raises(ValueError):
        z.event([-1])
    with pytest.raises(ValueError):
        z.event([1, True])
    with pytest.raises(ValueError):
        z.tail(3)
    with pytest.raises(ValueError):
        z.at(F(1, 100))
    with pytest.raises(TypeError):
        z.at(0.0)
    with pytest.raises(ValueError):
        rf.reference(2)


@pytest.mark.parametrize("m", [8, 9, 10, 11, 14, 15, 16, 19, 27, 50, 51, 64])
def test_finite_count_laws_project_to_every_eight_bit_cell(m):
    for upper in (False, True):
        cert = ex.extremum(m, upper)
        ex.check(cert)
        baseline = rf.reference()
        for s in range(9):
            # Draw without replacement. Check one named pattern, with no binomial multiplicity.
            val = sum(
                p * F(comb(m - 8, k - s), comb(m, k))
                for k, p in zip(cert.atoms, cert.masses, strict=True)
                if s <= k <= s + m - 8
            )
            assert val == baseline[(1 << s) - 1] + (-1) ** s * cert.shift

        # Independently integrate the monic polynomial under the starting law.
        def at_count(k):
            return prod(k - j for j in cert.atoms)

        ref = sum(at_count(k) * comb(m, k) * ex.pattern(m, k) for k in range(m + 1))
        assert cert.shift == -ref / (factorial(8) * comb(m, 8))
        # Lagrange interpolation of degree seven also determines every atom mass.
        sums = [comb(m, k) * ex.pattern(m, k) for k in range(m + 1)]
        for j, w in zip(cert.atoms, cert.masses, strict=True):
            numerator = sum(p * prod(k - r for r in cert.atoms if r != j) for k, p in enumerate(sums))
            assert w == numerator / prod(j - r for r in cert.atoms if r != j)


def test_certificate_rejects_bad_primal_and_false_sign():
    c = ex.extremum(50, True)
    for bad in [
        c._replace(upper=False),
        c._replace(shift=F(0)),
        c._replace(atoms=c.atoms[1:]),
        c._replace(masses=(F(-1),) + c.masses[1:]),
        c._replace(m=51),
        c._replace(atoms=(c.atoms[-1],) + c.atoms[1:]),
    ]:
        with pytest.raises(ArithmeticError):
            ex.check(bad)
    with pytest.raises(ValueError):
        ex.extremum(7, True)
    with pytest.raises(ValueError):
        ex.extremum(8, 0)


def test_transition_is_sharp_for_the_supplied_marginals():
    assert ex.mode_window() == (-F(13783, 25000000), F(2761, 75000000))
    assert ex.face_window() == (-F(6168591, 28562500000), F(16546673, 81187500000))
    assert ex.finite_window(50)[1] == F(1559885381, 41834700000000)
    assert ex.finite_window(51)[1] == F(124527707, 3405150000000)
    for m in [8, 14, 15, 50, 51]:
        lo, hi = ex.finite_window(m)
        strict = stable = True
        for step in (lo, hi):
            table = [ex.CELLS[j] + (-1) ** j * step for j in range(9)]
            strict &= all(a * c > b * b for a, b, c in zip(table[:7], table[1:8], table[2:], strict=True))
            stable &= all((table[i + 1] - table[i]) * (2 * i - 7) > 0 for i in range(8))
        assert strict == ex.inside((lo, hi), ex.face_window()) == (m >= 15)
        assert stable == ex.inside((lo, hi), ex.mode_window()) == (m >= 51)
    assert ex.support_window() == (-F(1, 1562500), F(1, 1500000))
    assert ex.mixing_window() == (-F(143, 25312500), F(143, 7500000))
    assert ex.inside(ex.support_window(), ex.mixing_window())
    assert ex.inside(ex.mixing_window(), ex.finite_window(51))


def test_law_specific_modes_and_sided_limits():
    pieces = list(ex.adaptive_segments())
    assert len(pieces) == 11
    upper = F(756217, 3750000)
    lower = F(19327, 468750)
    assert (pieces[-2].start, pieces[-2].end) == (upper, lower)
    assert pieces[-1].start == pieces[-1].end == lower
    assert pieces[-3].start == F(601601, 7500000) < upper
    assert all(lower <= p.start < upper and lower <= p.end < upper for p in pieces[:-2])
    line = rf.profile(rf.reference(), rf.majority((0,) * 8))
    for i, s in enumerate(pieces):
        assert (s.left == s.right) == (i % 2 == 0)
        if i:
            assert pieces[i - 1].right == s.left
        for t in (F(1, 4), F(3, 4)):
            shift = (1 - t) * s.left + t * s.right
            law = line.at(shift)
            # Direct enumeration of posterior-predictive modes. Never use the hidden label.
            total = F()
            layers = set()
            for x, w in enumerate(law):
                errors = 0
                for j in range(8):
                    bit = 1 << j
                    clear = x & ~bit
                    assert law[clear] + law[clear | bit] > 0
                    above = law[clear | bit] > law[clear]
                    errors += above != bool(x & bit)
                assert errors != 7
                if errors == 8:
                    total += w
                    layers.add(x.bit_count())
            assert total == (1 - t) * s.start + t * s.end and layers == set(s.layers)
    with pytest.raises(ValueError):
        ex.extreme_layers(F(-1))
    with pytest.raises(TypeError):
        ex.extreme_layers(0.0)


def test_shared_probability_limits_by_positive_moment_matrices():
    # Independent determinant check. PSD at both endpoints, obstruction beyond.
    def det(matrix):
        if not matrix:
            return 1
        return sum(
            (-1) ** i * v * det([r[:i] + r[i + 1 :] for r in matrix[1:]]) for i, v in enumerate(matrix[0])
        )

    low, high = ex.mixing_window()
    for shift in (low, high, F(0), 2 * low, 2 * high):
        moments = list(ex.MOMENTS)
        moments[-1] += shift
        a = [[moments[i + j] for i in range(5)] for j in range(5)]
        b = [[moments[i + j + 1] - moments[i + j + 2] for i in range(4)] for j in range(4)]
        for matrix in (a, b):
            for d in range(1, len(matrix)):
                assert det([r[:d] for r in matrix[:d]]) > 0
        assert (det(a) >= 0) == (shift >= low)
        assert (det(b) >= 0) == (shift <= high)
        assert (det(a) == 0) == (shift == low)
        assert (det(b) == 0) == (shift == high)


def test_regional_discrepancies_hidden_by_total_count_and_moments():
    """Recover every signed coefficient independently by multiplying polynomials."""
    from itertools import combinations
    from collections import Counter

    def word(*sites):
        return sum(1 << (i - 1) for i in sites)

    coefficients = Counter({word(3, 5, 6): 4, word(5, 6, 8): -4})
    for block in (word(1, 2), word(4), word(7)):
        coefficients.subtract({key | block: value for key, value in coefficients.items()})
    table = rf.profile(rf.reference(), rf.majority(rf.cases()["same counts"]))
    assert list(table.slope) == [coefficients[i] for i in range(256)]
    assert sum(1 for v in table.slope if v) == 16

    def losses(expensive, a, b, cut):
        power = [b * i.bit_count() + (a - b) * (i & expensive).bit_count() for i in range(256)]
        moment = lambda k: sum((v**k) * u for u, v in zip(table.slope, power, strict=True))
        v = [a if expensive & word(i) else b for i in range(1, 9)]
        assert all(moment(k) == 0 for k in (1, 2, 3))
        assert moment(4) == -96 * (v[2] - v[7]) * (v[0] + v[1]) * v[3] * v[6]
        full = Counter()
        for e, weight in enumerate(table.slope):
            full[power[e]] += weight
        assert any(full.values()) == bool(moment(4))
        return table.event(i for i, t in enumerate(power) if t >= cut)[1], bool(moment(4))

    for a, b in ((2, 1), (3, 1), (5, 4), (1, 0)):
        counts = Counter()
        for sites in combinations(range(1, 9), 4):
            contrast, changed = losses(word(*sites), a, b, 4 * a + 3 * b)
            if b:
                assert contrast == 4 * ((8 in sites) - (3 in sites))
                assert changed == bool(contrast)
            counts[contrast] += 1
        assert counts == (Counter({-4: 20, 0: 30, 4: 20}) if b else Counter({-4: 2, 0: 66, 4: 2}))
    assert [losses(word(1, 2, 3, 4), a, 1, 11)[0] for a in (2, 3, 4)] == [-4, 0, 4]
