"""Independent checks of recovery, membership and denominators for the four field arms."""

import copy
import csv
import gzip
import io
import math

import pytest

from benchmarks.wrapped_angular import partial_archive as a
from benchmarks.wrapped_angular import partial_report as r


@pytest.fixture(scope="module")
def complete():
    return a.read(a.HERE / a.ARCHIVE)


def test_lossless_restore(complete, tmp_path):
    fits, checks = complete
    assert len(fits) == 116 and len(checks) == 29 and sum(v["test"] for v in checks) == 2653
    assert max(v["max_abs_error"] for v in checks) < 8e-12
    assert max(v["max_relative_volume_error"] or 0 for v in checks) < 4e-13
    assert a.pack(fits) == gzip.decompress((a.HERE / a.ARCHIVE).read_bytes())
    dest = tmp_path / "restored"
    a.restore(fits, dest)
    assert len(list(dest.rglob("*.json.gz"))) == 116
    with pytest.raises(FileExistsError):
        a.restore(fits, dest)


def test_reject_different_experiment(complete, tmp_path):
    fits, _ = complete
    key = next(iter(fits))
    raw = next(a.recorded(a.HERE / a.ARCHIVE))
    with pytest.raises(ValueError, match="Wrong experiment"):
        a.decode(raw, (*key[:2], "threshold"))
    with pytest.raises(ValueError, match="checkpoint digest"):
        a.decode(raw.replace(b'"law":"point"', b'"law":"high"'), key)
    path = tmp_path / "one.gz"
    path.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError, match="Truncated"):
        next(a.recorded(path))
    with pytest.raises(ValueError, match="recovered edition"):
        r.tables(path)
    path.write_bytes(gzip.compress(raw + b"\n"))
    with pytest.raises(ValueError):
        a.read(path)


def test_reject_failed_or_unpaired_arm(complete):
    fits, _ = complete
    case = next(iter(a.CASES))
    key = case, "all", "threshold"
    subset = fits.copy()
    del subset[key]
    with pytest.raises(ValueError, match="Complete all"):
        list(r.completed(subset))
    x = copy.deepcopy(fits[key])
    subset[key] = x
    x["result"]["map_passed"] = False
    with pytest.raises(ValueError, match="Numerical"):
        list(r.completed(subset))
    x["result"]["map_passed"] = True
    x["identity"]["target_rows"].reverse()
    with pytest.raises(ValueError, match="Unpaired members"):
        list(r.completed(subset))
    x["identity"]["target_rows"].reverse()
    x["result"]["predictions"]["observed"][0] += 0.01
    with pytest.raises(ValueError, match="Unpaired observations"):
        list(r.completed(subset))


def test_minima_use_survival_even_on_point_arm(complete):
    fits, _ = complete
    count, distinct = 0, 0
    for (s, f, l), x in fits.items():
        if f == "all":
            continue
        name, i = f.split("-")
        p = x["result"]["predictions"]
        mins = [j for j, k in enumerate(p["kind"]) if k == "minimum"]
        count += len(mins)
        item = r.at_fold(fits, s, name, int(i), "minimum", l)
        assert item["sites"] == len(mins)
        assert item["abs_log_error"] is None
        if not mins:
            assert item["log_score"] is None
            continue
        assert item["log_score"] == pytest.approx(
            sum(math.log1p(-p["cdf"][j]) for j in mins) / len(mins), abs=2e-8
        )
        if l == "point":
            distinct += sum(abs(p["historical_score"][j] - p["score"][j]) > 1e-6 for j in mins)
    assert count == 608 and distinct == 152


def test_equal_block_and_kind_only_denominator(complete):
    fits, _ = complete
    by_fold, means, pairs = r.validation(fits)
    assert len(by_fold) == 432 and len(means) == 144 and len(pairs) == 864
    assert sum(v["status"] == "empty fold" for v in by_fold) == 16
    assert sum(v["eligible_folds"] == 0 for v in means) > 0
    assert all((v["log_score"] is None) == (v["sites"] == 0) for v in means)
    m = r.aggregate(
        [
            dict(sites=5, log_score=1, abs_log_error=4),
            dict(sites=1, log_score=-3, abs_log_error=1),
            dict(sites=0, log_score=None, abs_log_error=None),
        ]
    )
    assert m == dict(eligible_folds=2, total_folds=3, sites=6, log_score=-1, abs_log_error=2.5)
    for v in means:
        rows = [
            q for q in by_fold if all(q[k] == v[k] for k in ("kind", "case", "design", "law")) and q["sites"]
        ]
        assert len(rows) == v["eligible_folds"]
        assert sum(q["sites"] for q in rows) == v["sites"]
        for k in ("log_score", "abs_log_error"):
            values = [q[k] for q in rows if q[k] is not None]
            if values:
                assert sum(values) / len(values) == pytest.approx(v[k], abs=2e-13)
            else:
                assert v[k] is None


def test_replay_each_table_and_exploratory_checks():
    tables = r.tables()
    assert len(tables) == 11
    for name, content in tables.items():
        assert (a.HERE / name).read_bytes() == content

    def rows(name):
        return list(csv.DictReader(io.StringIO(tables[name + ".csv"].decode())))

    assert len(rows("minima")) == 608
    assert len(rows("maps")) == 12
    assert len(rows("overlap")) == 96
    t = [
        v
        for v in rows("overlap")
        if v["case"] == "mount-st-helens-1980" and v["geographic_block"] == "3" and v["law"] == "threshold"
    ]
    assert len(t) == 2 and all(v["shared_measured"] == "51" and v["shared_training"] == "153" for v in t)
    assert float(t[0]["log_score_gain"]) > 0 > float(t[1]["log_score_gain"])
    assert len(rows("annuli")) == 60
    assert len(rows("diagnostics")) == 104
    assert len(rows("omissions")) == 36
    for v in rows("maps"):
        parts = [w for w in rows("annuli") if (w["case"], w["law"]) == (v["case"], v["law"])]
        assert len(parts) == 5
        for m in ("map25_km3", "map50_km3", "map75_km3"):
            assert sum(float(w[m]) for w in parts) == pytest.approx(float(v[m]), rel=1e-9)
    c = [v for v in rows("omissions") if (v["case"], v["alternative"]) == ("chaiten-2008", "threshold")]
    assert [v["omitted_fold"] for v in c if float(v["log_score_gain"]) < 0] == ["3"]
    assert all(float(v["abs_log_error_reduction"]) < 0 for v in c)


def test_figure_matches_table():
    from benchmarks.wrapped_angular.partial_plot import contrast

    fig = contrast(a.HERE)
    assert len(fig.axes) == 3
    assert len(fig.axes[0].collections) == 9
    assert all(len(ax.collections) == 18 for ax in fig.axes[1:])
