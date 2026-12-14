"""Small direct sums, deletion witnesses and all matched-cell denominators."""

from fractions import Fraction
from itertools import combinations
from math import log

import pytest

from benchmarks.wrapped_angular.calibration_distal import endpoint
from benchmarks.wrapped_angular.calibration_distal_support import assignment, cells, matched
from benchmarks.wrapped_angular.calibration_distal_weights import (
    contrast, deletions, hierarchy, mean, primary, scored, summarize,
)


def row(slug, fold, q, *, band="near", present=1, kind="measurement", ratio=1.):
    return dict(eruption=slug, fold=fold, named=slug[0], broad="set" if slug[0] in "ab" else slug[0],
                angular_support=present, measured_support=0, kind=kind, radial=band,
                **endpoint(kind, q, log(q), ratio, 1.))


def test_unequal_structure_and_every_source_deletion():
    # Within a1 give equal weight to the four-row fold and the one-row fold.
    # The two surveys a1 and a2 then receive equal weight in group a.
    rows = [row("a1", 0, .99)]*4+[row("a1", 1, .01), row("a2", 0, .99),
                                  row("b", 1, .01), row("c", 1, .5)]
    samples = [scored(r, 0.) for r in rows]
    weighted = hierarchy(samples)
    assert [mean(weighted[k])["tails"][4] for k in ("row", "survey", "named", "broad")] == [
        Fraction(3, 8), 0, Fraction(-1, 6), 0,
    ]
    omissions = {(r["weight"], r["omitted"]): r for r in summarize(samples, rows, {})}
    assert omissions["row", "a"]["imbalance_lo"] == -.5
    assert omissions["survey", "b"]["imbalance_lo"] == pytest.approx(1/3)
    assert omissions["named", "b"]["imbalance_hi"] == .25
    assert omissions["named", "c"]["imbalance_lo"] == -.25
    assert omissions["broad", "set"]["imbalance_lo"] == 0.
    assert omissions["broad", "set"]["target"] == 1
    assert omissions["broad", None]["folds"] == 5
    assert omissions["broad", None]["named_groups"] == 3
    outputs = primary(rows)
    assert len(outputs["summaries"]) == 6*2*4
    blank = [r for r in outputs["summaries"] if r["population"] == "upper"]
    assert all(r["direction"] == "empty" and r["target"] == 0 for r in blank)


@pytest.mark.parametrize("values", [(), (1,), (0,), (-1, 1), (3, -1, 3, 1), (2, 2, 2, 2), (7, 2, -1, -1, 6)])
def test_equivalence_to_exhaustive_deletion(values):
    fractions = [Fraction(x, 7) for x in values]
    estimate = deletions(fractions)
    exact = [k for k in range(len(values))
             if any(sum(kept) <= 0 for kept in combinations(fractions, len(values)-k))]
    assert estimate == (min(exact) if exact else None)


def test_extreme_values_can_require_different_deletions():
    rows = [row("a", 0, .1, kind="minimum"), row("b", 0, .1, kind="upper"), row("c", 0, .99)]
    items = list(summarize([scored(r, 0.) for r in rows], rows, {}, weights=("named",)))
    assert items[0]["k_possible"] == 0 and items[0]["k_forced"] == 2
    assert items[0]["imbalance_lo"] == 0 and items[0]["imbalance_hi"] == pytest.approx(2/3)
    assert all(item["direction"] != "negative" for item in items)


def test_contrast_takes_opposite_extremes_and_drops_unsupported_denominators():
    a = mean([scored(row("a", 0, .5, kind="minimum"), 0.)])
    b = mean([scored(row("a", 0, .01, kind="minimum"), 0.)])
    diff = contrast(a, b)
    assert diff["tails"][4:] == (-1, 2)
    assert contrast(a, None) is None
    rows = [row("a", 0, .5, kind="minimum", present=0), row("a", 0, .01, kind="minimum"),
            row("b", 0, .99, present=0), row("b", 0, .01, band="far"),
            row("c", 1, .01, present=0), row("d", 1, .99)]
    ledger = list(cells(rows, "angular_support", 0.))
    assert len(ledger) == 4*2*2*4
    [eligible] = [p for record, p in ledger if record["eligible"]]
    assert eligible["kind"] == "minimum" and eligible["tails"][4:] == (-1, 2)
    assert eligible["log_ratio"] is None
    assert not any(p for _, p in cells(rows, "measured_support", 0.))


def test_fully_paired_measured_example_by_bearing_and_band():
    rows = [row("a", 0, .99, present=0, ratio=.5), row("a", 0, .01, ratio=2.),
            row("a", 0, .5, band="rim", ratio=1.),
            row("a", 0, .5, band="far", present=0), row("a", 0, .5, band="far")]
    assert list(assignment(row("a", 0, .5, present=None), "angular_support")) == []
    result = matched(rows)
    main = {(r["question"], r["band"]): r for r in result["contrasts"] if r["weight"] == "named"
            and r["view"] == "angular_support" and r["population"] == "measurement" and r["margin"] == 0.}
    assert main["angular", "near"]["imbalance_lo"] == 2
    assert main["angular", "near"]["log_ratio"] == pytest.approx(log(.25))
    assert main["angular", "far"]["imbalance_hi"] == 0
    assert main["angular", "combined"]["imbalance_hi"] == 1
    assert main["angular", "combined"]["matched_cells"] == 2
    assert main["radial", "supported"]["imbalance_hi"] == -1
    assert main["radial", "unsupported"]["direction"] == "empty"
    assert all(r["direction"] == "empty" for r in result["contrast-omissions"])
