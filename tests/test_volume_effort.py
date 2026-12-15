"""Synthetic controls for effort, clipping of reporting rates and global search."""

from itertools import product
from math import exp, fsum, log
from statistics import NormalDist

import numpy as np
import pytest

from benchmarks.wrapped_angular import volume_detection as known
from benchmarks.wrapped_angular import volume_effort as e
from benchmarks.wrapped_angular import volume_effort_direct as direct


def normal(z):
    return exp(known.logcdf(z))


def test_agreement_and_reversal():
    for level, offset in product((-0.7, 0, 2), (-0.8, 0.65)):
        for law in ("frame", "marks", "flexible"):
            x = e.position((level,), offset, 0.5, 0.2, law)
            assert e.station(x, offset) == pytest.approx((0.0, 0.0, 0.0), abs=1.0e-14)
            assert e.station(x, offset - 0.01).gradient < 0 < e.station(x, offset + 0.01).gradient
            assert e.profile([x]).shift == offset
    a = e.position((0.0,), 1.0, 1.0, 1.0)
    b = e.position((1.0,), -1.0, 1.0, 1.0)
    # Directed KL is asymmetric for 1/2 versus Phi(-1). Only the next
    # reverse pair swaps complementary report probabilities.
    assert e.station(a).status > e.station(b).status + 0.05
    c = e.position((-0.5,), 1.0, 1.0, 1.0)
    d = e.position((0.5,), -1.0, 1.0, 1.0)
    assert e.station(c).status == pytest.approx(e.station(d).status)
    assert e.station(c).depth != pytest.approx(e.station(d).depth)


def test_omitted_limit_is_recoverable_when_every_detection_is_saved():
    for z in (-17.0, -0.4, 0.5, 7.0):
        alternatives = [e.station(e.position((z,), 0.65, 1.0, p)) for p in (0.0, 0.5, 1.0)]
        for result in alternatives:
            assert result == pytest.approx(alternatives[0], abs=1e-12)
        full = e.station(e.position((z,), 0.65, 1.0, 1.0))
        half = e.station(e.position((z,), 0.65, 0.5, 0.5))
        assert np.array(half) == pytest.approx(np.array(full) / 2)
    # A blank at either of these designs is ambiguous.
    x = e.station(e.position((0.35,), -0.5, 0.5, 0.0))
    y = e.station(e.position((0.35,), -0.5, 0.5, 0.5))
    assert 0.0 < x.status < y.status and x.depth == y.depth


def test_no_signal_and_confounded_shift():
    for law in ("frame", "marks", "flexible"):
        a = e.position((1.0,), -10.0, 0.0, 0.0, law)
        b = e.position((1.0,), 10.0, 0.0, 0.0, law)
        assert e.profile([a, b]).score.total == 0.0
        informative = e.position((1.0,), 2.0, 0.4, 0.8, law)
        assert e.profile([a, b, informative]).shift == 2.0
    assert e.profile([e.position((z,), 0.5, 0.5, 0.0, "flexible") for z in (-1, 2)]).score.total == 0.0
    with pytest.raises(ValueError, match="Nonempty"):
        e.profile([])


def test_blanks_with_two_possible_thresholds():
    # Both design labels are equally likely. Unknown labels are lost even
    # when both cutoffs would have been exceeded by the measured thickness.
    lost = e.station(e.position((-0.8, 0.8), 1.0, 1.0, 0.0))
    retained = e.value(tuple(e.position((t,), 1.0, 1.0, 0.0, weight=0.5) for t in (-0.8, 0.8)))
    assert 0.0 < lost.total < retained.total
    assert e.station(e.position((0.3, 0.3), 1.0, 1.0, 0.0)) == pytest.approx(
        e.station(e.position((0.3,), 1.0, 1.0, 0.0))
    )
    with pytest.raises(ValueError, match="one threshold"):
        e.position((-0.8, 0.8), 1.0, 1.0, 0.0, "marks")


def test_frequency_likelihood_and_numerical_derivative():
    for a, b, z, gap, h in product((0.125, 0.5, 1.0), (0.0, 0.5, 0.9), (-2.0, 1.0), (-1.5, 0.5), (-1.0, 0.0)):
        for law in ("frame", "marks", "flexible"):
            x = e.position((z,), gap, a, b, law)
            score = e.station(x, h)
            dz = 1e-5
            gradient = (e.station(x, h + dz).total - e.station(x, h - dz).total) / (2 * dz)
            assert gradient == pytest.approx(score.gradient, abs=3e-9)
            assert score.gradient * (h - gap) >= -1e-12
            assert score.total >= -1e-12
        # A direct formula with losses only for a non-detection or blank
        # and the unnormalized detected-density integral.
        p, q = normal(z), normal(z + gap - h)
        u = (1 - b) * p + (1 - a) * (1 - p)
        w = (1 - b) * q + (1 - a) * (1 - q)
        expected = b * p * log(p / q) + (u * log(u / w) if u else 0)
        expected += a * ((gap - h) * known.density(z) + (1 - p) * (gap - h) ** 2 / 2)
        assert e.station(e.position((z,), gap, a, b), h).total == pytest.approx(expected, abs=1e-13)


def test_flexible_projection_against_independent_feasible_masses():
    for p, q, r in product((0.1, 0.2, 0.4), (0.13, 0.25, 0.45), (0.08, 0.3, 0.8)):
        actual = p, q, 1 - p - q
        optimum = e.project(p, q, r, 1 - r)
        assert fsum(optimum) == pytest.approx(1.0)
        assert min(optimum) >= 0 and optimum[0] <= r and optimum[1] <= 1 - r

        def divergence(trial):
            return fsum(x * log(x / y) for x, y in zip(actual, trial, strict=True))

        for a, b in product(range(1, 13), repeat=2):
            u, w = a * r / 12, b * (1 - r) / 12
            if u + w < 1:
                assert divergence(optimum) <= divergence((u, w, 1 - u - w)) + 1e-13
        # At this interior point even full visit probability cannot raise
        # either reported rate above the corresponding latent tail.
        z = 0.0
        x = e.position((z,), 0.0, 2 * p, 2 * q, "flexible")
        h = NormalDist().inv_cdf(r)
        assert e.station(x, h).status == pytest.approx(divergence(optimum), abs=1e-12)


def test_projection_when_tail_rounds_to_one():
    assert e.project(1.0, 0.0, 0.4, 0.6) == (0.4, 0.0, 0.6)
    assert e.project(0.0, 1.0, 0.4, 0.6) == (0.0, 0.6, 0.4)
    # One part in 2^54 remains blank. The other rescaled component
    # rounds to all the available mass, so do not subtract it from one.
    u = 2.0**-54
    for high, low, r, q in [(0.5, 0.5 - u, 0.75, 0.25), (0.5 - u, 0.5, 0.25, 0.75)]:
        x, y, blank = e.project(high, low, r, q)
        assert blank == pytest.approx(1.5 * u, rel=1.0e-15, abs=0.0)
        assert x <= r and y <= q and fsum((x, y, blank)) == 1.0
    for z in (-13.0, 13.0):
        result = e.station(e.position((z,), -z, 1.0, 1.0, "flexible"))
        assert result.status == pytest.approx(log(2))
        assert result.total == pytest.approx(e.station(e.position((z,), -z, 1.0, 1.0)).total)


@pytest.mark.parametrize("sign", [1, -1])
def test_flexible_constraint_binds_when_both_large_tails_round_to_one(sign):
    # At unit retention, select the category whose probability rounds to one.
    z = -9.0 * sign
    gap = 0.5 * sign
    a, b = (1.0, 0.0) if sign > 0 else (0.0, 1.0)
    x = e.position((z,), gap, a, b, "flexible")
    y = e.position((z,), gap, a, b)
    assert e.tails((-9.0,)).high == e.tails((-8.5,)).high == 1.0
    expected = e.station(y).status
    assert 8.0e-18 < expected < 9.0e-18
    assert e.station(x).status == pytest.approx(expected, rel=1.0e-12, abs=0.0)
    assert e.station(e.position((z,), -gap, a, b, "flexible")).status == 0.0


def test_finite_gradients_with_extreme_but_supported_tails():
    # With every result saved and true cutoff z=0 the derivative is
    # -phi(0) - d/2 + phi(d)/(2 Phi(d)). At +38 the last term is tiny.
    # At -38 use the Laplace fraction for phi(38)/Phi(-38).
    ratio = 38.0
    for k in range(48, 0, -1):
        ratio = 38.0 + k / ratio
    for law in ("frame", "flexible"):
        for step, correction in [(38.0, 0.0), (-38.0, ratio / 2)]:
            z = e.position((0.0,), step, 1.0, 1.0, law)
            expected = -known.density(0) - step / 2 + correction
            assert e.station(z).gradient == pytest.approx(expected, abs=1e-6)
        # A second failure mode is a small product underflowing before
        # division. At z=36 and gap=2 the full gradient is dominated
        # by the first two terms of -phi(z) - d Phi(-z) + Phi(z) phi(z+d)/Phi(z+d).
        x = e.position((36.0,), 2.0, 1.0, 1.0, law)
        expected = -known.density(36) - 2 * x.truth.high
        assert e.station(x).gradient == pytest.approx(expected, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match="Tail outside"):
        e.station(e.position((0.0,), 38.2, 1.0, 1.0))


def test_false_minimum_and_both_orders_of_retention():
    sites = [e.position((-2.5,), 0.0, 0.001, 0.5), e.position((0.0,), 5.0, 0.001, 0.5)]
    assert e.value(sites, 2.5).gradient > 0  # First bisection excludes the better well.
    winner = e.profile(sites)
    assert 4.85 < winner.shift < 4.86
    assert winner.score.total == pytest.approx(0.08795433045, abs=1.0e-10)
    assert winner.gap < 1.0e-10
    assert e.value(sites, 0.1229).total > winner.score.total + 0.05
    # Here the detections have the higher retention probability.
    for x, near_zero in ((-1.75, True), (-1.5, False)):
        current = [e.position((3.0,), 0.0, 0.5, 0.001), e.position((-x,), 7.0, 0.5, 0.001)]
        best = e.profile(current)
        assert (best.shift < 4.0) == near_zero
        assert best.gap < 1e-10
        duplicate = e.profile(current * 2)
        assert duplicate.score.total == pytest.approx(2 * best.score.total, abs=1e-10)


def test_depth_dependent_reporting_can_destroy_the_mark_contrast():
    # Equal recorded subdensities for two different means. Unit noise and
    # cutoff 0. The second rule saves fewer thick measurements.
    for y in (0.0, 0.5, 1.0, 2.0, 3.0, 6.0):
        f = known.density(y + 0.5)
        g = known.density(y - 1.5)
        assert 0.25 * f == pytest.approx(0.25 * exp(1 - 2 * y) * g, abs=1e-15)
        assert 0 < 0.25 * exp(1 - 2 * y) < 1


def test_archive_and_integrated_replay():
    tables = e.products()
    assert {name: len(part) for name, part in tables.items()} == dict(
        surveys=270, gains=90, gaps=360, caps=72
    )
    for name, table in tables.items():
        e.verify(name, table)
    assert direct.caps(known.fields(), e.HERE, depth=96) < 1.0e-8
    for row in tables["gaps"]:
        if row["mask"] in ("all", "gain"):
            assert row["profiled"] > e.MARGIN
        if row["truth"] == 1 and row["mask"] == "outer" and (row["left"], row["right"]) == (72437, 333667):
            assert (row["profiled"] > e.MARGIN) == (row["experiment"] == "limits")
    n, k, point, total, minimum = direct.replay(order=128)
    assert (n, k) == (34560, 270)
    assert point < 1.0e-9 and total < 1.0e-9 and minimum < 1.0e-8


def test_whole_survey_curvature_and_cost_at_nearby_shifts():
    # Analytic lower bounds in the exploratory uniqueness argument.
    k = known.density(1)
    for key, indices in known.DESIGNS.items():
        n = len(range(96)[indices])
        data = known.fields()
        for layout, t in data:
            for law in ("sparse", "missed", "some", "outer", "hidden"):
                sites = tuple(e.survey(data[layout, t], data[layout, 1 - t], key, law))
                mass = fsum(x.saved * x.truth.high for x in sites)
                if law == "hidden":
                    assert mass / n > 0.422 and mass - 2 * k * (n - mass) > 0
                else:
                    assert mass / n > 0.2002 and mass - k * (n - mass) > 0
    # The more separated threshold cannot upset the far-tail argument.
    c = log(4) / 0.4
    assert 2 * normal(-c) * c**2 < 0.007
    result = direct.rare_bounds(data, e.HERE, depth=96, precision=144)
    for layout, cost in [(72437, 2.93552140e-66), (191411, 9.43273036e-83), (333667, 4.29035402e-81)]:
        a, b = result[layout]
        assert float(a) == pytest.approx(cost, rel=1e-8, abs=0)
        assert a < b and float(b / a - 1) < 2e-10


def test_missing_and_tiny_costs_stay_distinct(tmp_path):
    import csv

    table = []
    with (e.HERE / "caps.csv").open(encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            if (r["experiment"], r["shift"], r["mask"], r["truth"]) == ("flexible", "profiled", "all", "1"):
                table.append(
                    dict(
                        layout=r["layout"],
                        detection_cost=float(r["detection_cost"]),
                        limit_cost=float(r["limit_cost"]),
                    )
                )
    assert len(table) == 3
    assert all(0 < r["limit_cost"] < 1e-60 for r in table)
    path = tmp_path / "caps.csv"
    path.write_bytes(known.encoded(table))
    e.verify("caps", table, tmp_path)
    path.write_bytes(known.encoded([dict(r, limit_cost=0.0) for r in table]))
    with pytest.raises(ValueError, match="relative precision"):
        e.verify("caps", table, tmp_path)


def test_two_panels_and_no_missing_rows(tmp_path):
    from xml.etree import ElementTree
    from benchmarks.wrapped_angular.volume_effort_figure import chart, LAYOUTS

    content = chart()
    assert content.encode() == (e.HERE / "effort.svg").read_bytes()
    tree = ElementTree.fromstring(content)
    for color in LAYOUTS.values():
        assert sum(t.get("fill") == color for t in tree.iter()) == 9
    text = (e.HERE / "surveys.csv").read_text().splitlines()
    (tmp_path / "surveys.csv").write_text(
        "\n".join(v for v in text if not v.startswith("72437,1,outer,visits,")) + "\n"
    )
    with pytest.raises(ValueError, match="24 distinct"):
        chart(tmp_path)
