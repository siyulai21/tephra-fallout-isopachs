"""Check the Enco bounds with exhaustive matches of small discrete samples."""

from decimal import Decimal
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations
from math import log
import subprocess
import sys

import pytest

from benchmarks.wrapped_angular import enco_coupling as c


def test_historical_extremes_with_witnesses():
    m = c.read()
    for r, floor in [
        (1, "0.014960478930206469"),
        (100, "0.008651980981209784"),
        (1_000_000, "0.00218441357152922808"),
    ]:
        pairs = tuple(m.ratio_witness(r))
        m.check(pairs)
        assert m.gap(r) == F(floor) == sum(w for w, x, y in pairs if x > r * y)
    assert Decimal("0.0701972324693190") < m.integral() < Decimal("0.0701972324693191")


def test_replay_without_any_installed_packages(tmp_path):
    run = subprocess.run(
        [sys.executable, "-IS", str(c.ROOT / "benchmarks/wrapped_angular/enco_coupling.py")],
        check=True,
        cwd=tmp_path,
        text=True,
        stdout=subprocess.PIPE,
    )
    assert "0.070197232469319" in run.stdout
    copy = tmp_path / "alternative.csv"
    copy.write_bytes(c.SOURCE.read_bytes().replace(b"mocho-enco", b"other"))
    with pytest.raises(ValueError, match="archived numerical bounds"):
        c.read(copy)


def test_exact_endpoint_tie_and_arbitrarily_close_gap():
    # X>2, Y<=1 forces a strict excess at a factor exactly two.
    m = c.Brackets((F(1), F(2)), (F(1), F(1)), (F(0), F(0)))
    assert m.gap(2) == 1
    above = F(2) + F(1, 10**36)
    assert m.gap(above) == 0
    law = tuple(m.ratio_witness(above))
    m.check(law)
    assert all(2 < x <= above * y for _, x, y in law)
    assert float(m.integral()) == pytest.approx(log(2))


def test_bad_assumptions_rejected():
    with pytest.raises(ValueError, match="ordered survival"):
        c.Brackets((F(10),), (F(1, 3),), (F(2, 3),))
    with pytest.raises(ValueError, match="nonincreasing"):
        c.Brackets((F(1), F(2)), (F(0), F(1)), (F(0), F(0)))


def test_every_matching_of_three_observations():
    # Observations are known only by interval. Force a mismatch only if every
    # value in the left interval beats every r-scaled value in the right.
    cuts = (F(1), F("1.1"), F(3))
    lo, hi = (F(0), *cuts), (*cuts, F(12))
    distributions = list(combinations_with_replacement(range(4), 3))

    def survival(bins):
        return tuple(F(sum(x > j for x in bins), 3) for j in range(3))

    for xs in distributions:
        for ys in distributions:
            if any(a < b for a, b in zip(xs, ys, strict=True)):
                continue
            m = c.Brackets(cuts, survival(xs), survival(ys))
            match = [list(zip(xs, p, strict=True)) for p in permutations(ys)]
            for r in (F(1), F("1.1"), F(3)):
                optimum = min(sum(lo[i] >= r * hi[j] for i, j in pairs) for pairs in match)
                law = tuple(m.ratio_witness(r))
                m.check(law)
                assert F(optimum, 3) == m.gap(r) == sum(w for w, x, y in law if x > r * y)
            log_cost = min(
                sum(log(max(1, lo[i] / hi[j], lo[j] / hi[i])) for i, j in pairs) / 3 for pairs in match
            )
            assert float(m.integral()) == pytest.approx(log_cost, abs=1e-12)
            witness = tuple(m.log_witness())
            m.check(witness)
            assert sum(float(w) * abs(log(x / y)) for w, x, y in witness) == pytest.approx(
                log_cost, abs=1e-12
            )
