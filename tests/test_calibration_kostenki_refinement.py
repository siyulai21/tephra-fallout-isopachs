"""Manufactured refinement signs and fixed comparator controls."""

import pytest

from benchmarks.wrapped_angular import calibration_kostenki_refinement as refine


def example():
    first = dict(plus_left=.02, plus_right=.03, thickness_cm=1.4, cells=8192)
    q, s = refine.bounds.widened(.02, .03)
    report = dict(quantity="plus", sign="unresolved", p_low=.023, p_high=.024,
                  q_low=q, q_high=s, thickness_cm=1.4, difference_low=.023-s, difference_high=.024-q)
    return report, first


def test_strict_differences_and_ties():
    ref, old = example()
    low = refine.compare(ref, old, dict(plus_left=.0201, plus_right=.022))
    high = refine.compare(ref, old, dict(plus_left=.025, plus_right=.029))
    tie = refine.compare(ref, old, dict(plus_left=.024+1.e-9, plus_right=.028))
    assert (low["sign"], high["sign"], tie["sign"]) == ("positive", "negative", "unresolved")
    assert low["difference_low"] == .023-(.022+1.e-9)
    assert high["difference_high"] == .024-(.025-1.e-9)
    assert tie["difference_high"] == 0.


def test_unchanged_first_comparison_required():
    ref, old = example()
    fine = dict(plus_left=.022, plus_right=.027)
    for change in (dict(sign="negative"), dict(quantity="single"), dict(p_high=.0241),
                   dict(q_high=.032), dict(thickness_cm=1.35), dict(difference_high=.0001)):
        with pytest.raises(ValueError):
            refine.compare(dict(ref, **change), old, fine)
    for change in (dict(cells=16384), dict(plus_left=.021), dict(plus_right=.029)):
        with pytest.raises(ValueError):
            refine.compare(ref, dict(old, **change), fine)
    for change in (dict(plus_left=.018), dict(plus_right=.031)):
        with pytest.raises(ValueError):
            refine.compare(ref, old, dict(fine, **change))


def test_preserved_input_receipts():
    a = refine.authenticated(refine.BASE, refine.ARCHIVED, refine.old)
    assert a["plan"] == refine.old.archive.protocol()
    b = refine.authenticated(refine.BASE/"unscreened", refine.UNSCREENED, refine.full)
    assert b["counts"]["comparisons"] == 4
    with pytest.raises(ValueError):
        refine.authenticated(refine.BASE, refine.UNSCREENED, refine.old)


def test_matching_the_original_noise_and_fraction_control_roster():
    original = [dict(thickness_cm=float(r["thickness_cm"]), sign=r["sign"],
                     packet_index=int(r["packet_index"]), normal_integral=float(r["normal_integral"]))
                for r in refine.rows(refine.BASE/"controls.csv") if float(r["thickness_cm"]) in refine.LEVELS]
    assert [r["packet_index"] for r in original] == [7104, 7104, 1595, 1595]*2
    refine.check_indices(original)
    for altered in (original[:-1], original*2, original[::-1],
                    [dict(original[0], normal_integral=.1), *original[1:]]):
        with pytest.raises(ValueError):
            refine.check_indices(altered)
