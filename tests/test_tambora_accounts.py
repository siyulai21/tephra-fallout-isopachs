"""Independent contrasts and damage checks for the 16 historical Tambora fits."""

import csv
from decimal import Decimal as D, localcontext
from io import StringIO
import json
from shutil import copytree

import pytest

from benchmarks.wrapped_angular import tambora_account_review as review


def test_conditional_ratios_and_frozen_roster():
    table = review.recover()
    assert len(table) == 16
    assert len({r["evidence"] for r in table.values()}) == 16
    assert {r["legacy_arm"] for r in table.values()} == {"", "factorial-07", "factorial-15"}
    for (b, f, j), row in table.items():
        assert (2 in row["lines"]) == bool(f)
        assert (19 in row["lines"]) == bool(j)
        assert (4 in row["lines"]) == (b != "omit")
        assert row["n"] == 19 + f + j + (b != "omit")
        assert 0.992 < row["core_192km"] < 0.996
    rendered = review.results(table)
    for name, content in rendered.items():
        assert (review.HOME / name).read_bytes() == content
    changes = list(csv.DictReader(StringIO(rendered["effects.csv"].decode())))
    assert len(changes) == 28
    assert all(
        r["coarse_over_ten"] == r["standard_over_ten"] == "False" and r["threshold_stable"] == "True"
        for r in changes
    )
    for name, lo, hi, n in [
        ("omit_foot", -1.41, -0.85, 8),
        ("omit_batavia", -0.35, -0.09, 8),
        ("bima_letter", -0.26, -0.23, 4),
        ("bima_later", 7.91, 8.63, 4),
        ("bima_omit", 8.21, 8.63, 4),
    ]:
        rows = [r for r in changes if r["change"] == name]
        assert len(rows) == n
        for r in rows:
            assert lo < float(r["standard_percent"]) < hi
            if name == "omit_foot":
                assert -33.49 < float(r["vent_percent"]) < -26.8
            if name == "omit_batavia":
                assert -719 < float(r["radius_change_km"]) < -718
    assert (
        sum(r["standard_larger_than_rounding"] == "True" for r in changes if r["change"] == "omit_batavia")
        == 4
    )


def test_decimal_effects_check_both_orderings():
    with localcontext() as ctx:
        ctx.prec = 40
        rows = json.loads((review.HOME / "accounts.json").read_bytes(), parse_float=D)["rows"]
        by_name = {r["survey"]: r for r in rows}
        for c in review.read(review.HOME / "effects.csv"):
            for rule in ("coarse", "standard"):
                log = D(0)
                for name, sign in (("start", -1), ("end", 1)):
                    log += sign * by_name[c[name]][rule + "_km3"].ln()
                assert abs(log - D(c[rule + "_log_change"])) < D("1e-11")
                assert abs(log.exp() - D(c[rule + "_ratio"])) < D("1e-9")
        for c in review.read(review.HOME / "orders.csv"):
            v = {(r["foot"], r["jakarta"]): r[c["rule"]].ln() for r in rows if r["bima"] == c["bima"]}
            joint = v[0, 0] - v[1, 1]
            contrast = v[0, 1] - v[1, 0]
            calc = {
                "log_interaction": sum((-1) ** (i + j) * y for (i, j), y in v.items()),
                "joint_log": joint,
                "mean_foot": (joint + contrast) / 2,
                "mean_batavia": (joint - contrast) / 2,
            }
            assert all(abs(value - D(c[k])) < D("1e-11") for k, value in calc.items())
            assert c["foot_dominant"] == "True"
            assert calc["mean_foot"] < calc["mean_batavia"] < 0 < calc["log_interaction"]


@pytest.mark.parametrize("part", ["data", "identity", "roster", "end", "margin"])
def test_reject_mixed_archive(part, tmp_path):
    home = copytree(review.HOME, tmp_path / "packet")
    sample = next((home / "checkpoints").glob("*.json"))
    if part == "end":
        p = home / "accounts.json"
        p.write_bytes(p.read_bytes()[:-11])
    elif part == "roster":
        (home / "checkpoints" / "duplicate.json").write_bytes(sample.read_bytes())
    elif part == "margin":
        row = json.loads((home / "accounts.json").read_bytes())["rows"][0]
        row["refinement"] = 0.015
        with pytest.raises(ValueError, match="refinement"):
            review.diagnose(row)
        return
    else:
        item = json.loads(sample.read_bytes())
        item[part]["extra"] = True
        sample.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        review.recover(home)
