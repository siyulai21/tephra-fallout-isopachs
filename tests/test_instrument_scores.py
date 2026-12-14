"""Check the paired saturation reduction and its separate, retrospective accuracy checks."""

from fractions import Fraction
from math import isclose

import pytest

from benchmarks.wrapped_angular import calibration_instrument_limits as bounds
from benchmarks.wrapped_angular import calibration_instrument_scores as report


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("j", [1, 39])
def test_cutoffs_are_strict_and_exact(j, power):
    # Independent rational form of the likelihood ratio. Include each side of the cutoff.
    for n in (20, 512, 2048, 8192):
        first = bounds.cutoff(n, j, power)
        for k in {0, n, first - 1, min(n, first)}:
            q = Fraction(k, n)
            a = Fraction(j, 40)
            ratio = (q / a) ** k * ((1 - q) / (1 - a)) ** (n - k)
            actual = q > a and ratio > 53000**power
            assert actual == bounds.clears(k, n, j, power)
            assert actual == (k >= first)


def test_strict_below_above_keep_ties_and_both_disagreement_directions():
    assert bounds.decide(0, 0, 2048, 1) == "open"
    assert bounds.decide(2048, 0, 2048, 1) == "above interval"
    assert bounds.decide(0, 2048, 2048, 2) == "below interval"
    assert bounds.decide(100, 1948, 2048, 1) == "inside"
    assert bounds.decide(100, 1948, 2048, 2) == "open"
    with pytest.raises(ValueError, match="strict counts"):
        bounds.decide(512, 1, 512, 2)


def test_empty_passing_subset_is_not_zero_and_duplicated_pairs_fail():
    rows = [
        dict(shape=s, seed=z, comparator=c, both=0, **{k: 0 for k in report.OUTCOMES})
        for s in report.design.FIELDS
        for z in report.design.SEEDS
        for c in report.CONTRASTS
    ]
    ledger = list(report.summary(rows))
    for r in ledger:
        if r["subset"] == "all":
            assert r["n"] == r["zero"] == 12 and r["mean"] == 0
        else:
            assert r["n"] == 0 and r["mean"] == r["minimum"] == r["maximum"] == ""
    with pytest.raises(ValueError, match="pair"):
        list(report.summary(rows[:-1] + [rows[0]]))


def test_replay_complete_study():
    tables = report.study(report.STUDY / "instrument.zip", report.trial.runs.STUDY / "synthetic")
    assert {k: len(rows) for k, rows in tables.items()} == dict(
        units=36, pairs=24, contrasts=52, counts=72, resolution=36
    )
    for k, values in tables.items():
        report.compare(values, (report.STUDY / (k + ".csv")).read_bytes())
    for r in tables["units"]:
        assert isclose(
            r["map_km3"] - r["truth_km3"], r["outside_error_km3"] + r["inside_error_km3"], abs_tol=1e-11
        )
    blocks = {(x["shape"], x["seed"], x["arm"]): x for x in tables["resolution"]}
    for r in tables["pairs"]:
        key = r["shape"], r["seed"]
        a = blocks[(*key, "event")]
        b = blocks[(*key, r["comparator"])]
        assert (
            a["abs_minimum"] - b["abs_maximum"] - 1e-12
            <= r["abs_log_error"]
            <= a["abs_maximum"] - b["abs_minimum"] + 1e-12
        )
        for name in ("coverage95", "iou_0.5", "iou_1", "iou_8", "iou_32"):
            avg = sum(a[f"{name}_{seed}"] - b[f"{name}_{seed}"] for seed in report.design.SCRAMBLES) / 2
            assert isclose(avg, r[name], abs_tol=1e-12)
    for arm in report.ARMS:
        for n in {"independent", "coupled"}:
            cases = [r for r in tables["counts"] if (r["arm"], r["populations"]) == (arm, n)]
            assert len(cases) == 12
            assert all(x["status"] == "open" or int(x["status"] == "inside") == x["reported"] for x in cases)


def test_short_calculation_matches_full_precision_replay(tmp_path, capsys):
    from benchmarks.wrapped_angular import instrument_audit as audit

    for name in ["units.csv", "resolution.csv"]:
        (tmp_path / name).write_bytes((report.STUDY / name).read_bytes())
    result = audit.audit(tmp_path)
    audit.report(result)
    output = capsys.readouterr().out
    assert "tie at diffuse weight 0.064540" in output
    assert "diffuse 333667 event total 0.010320  split 0.870226" in output
    rows = report.study(report.STUDY / "instrument.zip", report.trial.runs.STUDY / "synthetic")["units"]
    for row in rows:
        s, z = row["shape"], str(row["seed"])
        est = result[s, z, row["arm"]]
        assert isclose(est["log_loss"], row["abs_log_error"], abs_tol=1e-10)
        assert isclose(est["interval"], row["interval_score"], abs_tol=1e-9)
        split = (abs(row["inside_error_km3"]) + abs(row["outside_error_km3"])) / row["truth_km3"]
        assert isclose(est["split_loss"], split, abs_tol=1e-10)

    p = tmp_path / "units.csv"
    original = p.read_text()
    p.write_text(original + original.splitlines()[1] + "\n")
    with pytest.raises(ValueError):
        audit.audit(tmp_path)
    p.write_text(original.replace("single,72437,event", "lost,72437,event"))
    with pytest.raises(ValueError):
        audit.audit(tmp_path)
    field = "inside_error_km3"
    header, line, *other = original.splitlines()
    values = line.split(",")
    values[header.split(",").index(field)] = "0"
    p.write_text("\n".join([header, ",".join(values), *other]))
    with pytest.raises(ValueError):
        audit.audit(tmp_path)
