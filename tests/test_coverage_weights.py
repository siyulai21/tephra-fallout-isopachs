"""Equal-block and pooled rates answer different questions even on equal block sizes."""

from fractions import Fraction
import json

import pytest

from benchmarks.wrapped_angular import coverage_weights as c
from src.empirical_isopach.visualization.deposit import deposit_page


def example():
    rows = [
        dict(design="geographic", fold=k, row_id=i, kind=t, cdf=f)
        for i, (k, t, f) in enumerate(
            [
                (0, "point", 0.025),
                (0, "point", 0.975),
                (1, "point", 0.976),
                (1, "interval", 0.5),
                (2, "upper", 0.25),
            ]
        )
    ]
    plan = {
        f"geographic-{k}": dict(train=[], test=[r["row_id"] for r in rows if r["fold"] == k])
        for k in range(3)
    }
    saved = [
        dict(fold=k, sites=n, coverage50_exact=m, coverage95_exact=v)
        for k, n, m, v in [(0, 2, 0.0, 1.0), (1, 2, 0.0, 0.0), (2, 1, None, None)]
    ]
    return rows, saved, plan, {r["row_id"]: (r["kind"], r["row_id"] == 0) for r in rows}


def test_two_populations_and_empty_block():
    rows = list(c.summaries(*example()))
    assert [x["measured_inside95"] for x in rows] == [1, 0, 0]
    assert [x["inside95"] for x in rows] == [2, 0, 0]
    assert c.numbers([(r["inside95"], r["points"]) for r in rows]) == (Fraction(1, 2), Fraction(2, 3))
    assert c.numbers([(0, 0)]) == (None, None)
    with pytest.raises(ValueError):
        c.numbers([(2, 1)])


@pytest.mark.parametrize(
    "problem", ["duplicate", "training", "wrong_kind", "missing", "rate", "empty", "nan"]
)
def test_corrupt_reconstruction_fails(problem):
    rows, saved, plan, kinds = example()
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "training":
        plan["geographic-1"]["train"] = [2]
    elif problem == "wrong_kind":
        rows[1]["kind"] = "upper"
    elif problem == "missing":
        del rows[0]
    elif problem == "rate":
        saved[1]["coverage95_exact"] = 1.0
    elif problem == "empty":
        saved[2]["coverage95_exact"] = 0.0
    elif problem == "nan":
        rows[0]["cdf"] = float("nan")
    with pytest.raises(ValueError):
        list(c.summaries(rows, saved, plan, kinds))


def test_signed_folds_and_published_table(wrapped_root):
    rows = c.audit(wrapped_root)
    assert c.render(rows) == (c.ROOT / c.RESULT).read_bytes()
    c.check_pages(c.ROOT, rows)
    ytt = next(
        r for r in rows if r["edition"] == "principal" and "/ytt/" in r["packet"] and r["block"] == "all"
    )
    assert (ytt["points"], ytt["inside95"], ytt["measurements"], ytt["measured_inside95"]) == (74, 70, 71, 67)
    assert float(ytt["point_equal_block95"]) == pytest.approx((6 / 9 + 20 / 20 + 21 / 22 + 23 / 23) / 4)
    assert float(ytt["point_equal_row95"]) == pytest.approx(70 / 74)


def test_report_generation_handles_empty_points():
    p = c.ROOT / "eruptions/ytt/results" / c.MAIN
    receipt = json.loads((p / "deposit.json").read_bytes())
    report = json.loads((p / "report.json").read_bytes())
    render = lambda: deposit_page(report["dataset"], receipt, report)
    text = render()
    assert "mean coverage is 90.5% for held-out point records" in text
    assert "Each geographic block with point records has equal weight" in text
    assert "of held-out point records." not in text
    report["validation"]["geographic"]["coverage95_exact"] = None
    assert "mean coverage" not in render()
    assert "negative log score" in render()
