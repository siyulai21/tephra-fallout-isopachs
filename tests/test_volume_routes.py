"""Check the grouped survey against visit histories and univariate quadrature."""
import csv
from itertools import combinations
from math import erfc, exp, fsum, log, pi, sqrt

import numpy as np
import pytest

from benchmarks.wrapped_angular import volume_routes as r


def direct(m, n, h, schedule, recorded=False):
    """Enumerate visited subsets, then detected subsets. Use moderate arguments."""
    z, w = -m, -n - h
    sites = tuple(range(len(z)))
    subsets = [s for k in range(len(sites) + 1) for s in combinations(sites, k)]
    visits = {"shared": [(), sites], "independent": subsets, "one": [(0,), (1,)]}[schedule]

    def law(cuts):
        out = {}
        for visited in visits:
            for k in range(len(visited) + 1):
                for positive in combinations(visited, k):
                    p = 1 / len(visits)
                    for i in visited:
                        p *= erfc((1 if i in positive else -1) * cuts[i] / sqrt(2)) / 2
                    key = (visited if recorded else None, positive)
                    out[key] = out.get(key, 0.) + p
        assert abs(fsum(out.values()) - 1.) < 1e-12
        return out

    def depth(a, b):
        # Integrate the conditional log ratio against the unnormalized density.
        offset = log(erfc(b / sqrt(2))) - log(erfc(a / sqrt(2)))
        lo = max(a, -14.)
        step = (14. - lo) / 4096

        def integrand(x):
            return exp(-x*x/2) * (offset + ((x + b - a)**2 - x*x)/2)

        mid = fsum((4 if j % 2 else 2) * integrand(lo + step*j) for j in range(1, 4096))
        return step * (integrand(lo) + mid + integrand(14.)) / (3 * sqrt(2*pi))

    p, q = law(z), law(w)
    status = fsum(v * (log(v) - log(q[k])) for k, v in p.items() if v)
    marks = .5 * fsum(depth(a, b) for a, b in zip(z, w, strict=True))
    return status + marks


@pytest.mark.parametrize("size", (2, 3))
def test_visit_histories(size):
    m = np.array([3.0, -0.7, 1.2])[:size]
    n = np.array([-1.5, 1.0, 0.4])[:size]
    single = np.arange(size).reshape(1, -1, 1)
    joint = np.arange(size).reshape(1, 1, -1)
    for rule in (["shared", "independent", "one"] if size == 2 else ["shared", "independent"]):
        law = "together" if rule == "shared" else rule
        groups = single if rule == "independent" else joint
        a = r.Survey(m, n, groups, law)
        b = r.Survey(m, n, single, "logged")
        assert a.loss([0], [.3])[0] == pytest.approx(direct(m, n, .3, rule), abs=1e-9)
        assert b.loss([0], [.3])[0] == pytest.approx(direct(m, n, .3, rule, True), abs=1e-9)
        if size == 2:
            # Signed error from treating the two blanks as independent.
            expected = np.prod(a.detect) * {"one": -.25, "shared": .25, "independent": 0}[rule]
            assert np.allclose(a.blank_delta, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("law", r.LAWS)
def test_coincident_and_confounded_fields(law):
    _, groups = r.itineraries(2, law)
    means = np.linspace(-8, 20, 24)
    for d in (0., -1.5, 2.):
        study = r.Survey(means, means - d, groups, law)
        ids = np.arange(len(groups))
        assert max(abs(study.loss(ids, np.full(len(ids), d)))) < 1e-12
        fixed, best, shift = r.profile(study)
        assert np.max(abs(best)) < 1e-9
        assert max(abs(study.loss(ids, shift) - best)) < 1e-12
        lo, hi = study.bracket(fixed)
        assert np.all((lo < d) & (d < hi))


def test_exhaustive_cyclic_matchings():
    names, groups = r.itineraries(8, "one")
    assert names[0] == "s00000000" and names[-1] == "s11111111"
    assert len(np.unique(groups, axis=0)) == len(set(names)) == 256
    assert np.all(groups[:, :, 0] // 12 == groups[:, :, 1] // 12)
    assert np.all((groups[:, :, 1] - groups[:, :, 0]) % 12 == 1)
    groups[0, 0, 0] = 1
    with pytest.raises(ValueError, match="exactly once"):
        r.Survey(np.ones(96), np.ones(96), groups, "one")


def test_all_summaries_and_sixth_ring():
    tables = r.products()
    assert len(tables["details"]) == 3960
    for name in ("gaps", "ranges"):
        assert len(tables[name]) == 216
        r.v.verify(tables[name], r.HERE / (name + ".csv"))
    for truth in (0, 1):
        rows = {(d["layout"], d["starts"]): d for d in tables["details"]
                if d["truth"] == truth and d["mask"] == "inner" and d["rule"] == "together"}
        assert len(rows) == 3 * 64
        for name in r.itineraries(6, "together")[0]:
            for metric in ("minimum", "fixed"):
                delta = rows[191411, name][metric] - rows[333667, name][metric]
                assert delta > r.MARGIN if name[-1] == "1" else delta < -r.MARGIN


def test_one_scale_for_two_routes_can_reverse_the_single_pair_preference():
    def scores(n):
        m = np.zeros_like(n)
        pairs = np.arange(len(n)).reshape(1, -1, 2)
        singles = np.arange(len(n)).reshape(1, -1, 1)
        return [r.profile(r.Survey(m, n, g, law))[1][0]
                for law, g in (("one", pairs), ("together", pairs), ("logged", singles))]

    identical = scores([1, 1, -1, -1])
    assert identical[0] == pytest.approx(identical[2], abs=1e-9)
    assert identical[0] > identical[1]
    n = [1.1, .9, -.9, -1.1]
    for pair in (n[:2], n[2:]):
        assert scores(pair)[:2] == pytest.approx([.00249757, .00408909], abs=5e-9)
    assert scores(n)[:2] == pytest.approx([.81230580, .58500547], abs=5e-9)


def test_route_figure():
    from benchmarks.wrapped_angular import volume_routes_figure as plot

    with (r.HERE / "ranges.csv").open(newline="", encoding="ascii") as stream:
        assert plot.draw(csv.DictReader(stream)) == (r.HERE / "routes.svg").read_bytes()
