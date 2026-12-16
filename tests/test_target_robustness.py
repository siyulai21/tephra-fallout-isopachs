"""Independent finite checks for uncertainty in held target depths."""

import itertools
from fractions import Fraction as F

import pytest

from benchmarks.target_robustness import (
    Pair,
    factors,
    minimum_changes,
    point_masks,
    report_extreme,
    separate,
    shared_change,
    switches,
)


def product(rows, scales):
    # Use distances in both directions, without calling the candidate code.
    score = F(1)
    for row, scale in zip(rows, scales, strict=True):
        depth = scale * row.target
        old = max(row.before / depth, depth / row.before)
        new = max(row.after / depth, depth / row.after)
        score *= new / old
    return score


def test_shared_calibration_keeps_interval_order_but_separate_scales_can_reverse_it():
    reports = [(4, 2, 3, 4), (2, 4, 2, F(5, 2))]
    lower, free = report_extreme(reports, "lower")
    upper, other = report_extreme(reports, "upper")
    assert free == other == (0, 1)
    assert product(lower, (1, 1)) == F(36, 25)
    assert product(upper, (1, 1)) == 4
    assert switches(lower, free) == (("plateau", None, F(2, 3)), ("plateau", F(8, 5), None))
    (root,) = switches(lower, free, mode="lower")
    assert root[0] == "bracket" and root[1] ** 2 < F(6, 5) < root[2] ** 2
    assert separate(lower, F(11, 10), free)[0] < 1
    assert separate(lower, F(11, 10), [0])[0] > 1


def test_intervals_and_open_tails_by_independent_positive_witnesses():
    reports = [(4, 2, 0, 6), (2, 4, 1, None), (2, 4, 0, 3), (4, 2, 1, 6), (3, 3, 0, None)]
    for scale in [F(1, 100), F(2, 3), F(1), F(5, 2), F(100)]:
        candidates = []
        for i, (a, b, lo, hi) in enumerate(reports):
            s = scale if i != 3 else 1
            # Test finite positive witnesses beyond both predictions on each open tail.
            left = s * lo if lo else min(F(1, 1000), s * (hi or 1))
            right = s * hi if hi else max(1000, s * lo)
            candidates.append([Pair(a, b, y) for y in (left, (left + right) * F(1, 2), right)])
        totals = [product(rows, [1] * len(rows)) for rows in itertools.product(*candidates)]
        for side, expected in (("lower", min(totals)), ("upper", max(totals))):
            rows, ids = report_extreme(reports, side, [0, 1, 2, 4])
            assert product(rows, [scale if i in ids else 1 for i in range(len(rows))]) == expected


def test_finite_endpoint_can_leave_a_constant_tail():
    rows, free = report_extreme([(1, 4, 8, None)], "upper")
    assert free == (0,)
    assert product(rows, [1]) == F(1, 4)
    assert product(rows, [F(1, 8)]) == 4
    assert report_extreme([(1, 4, 8, None)], "lower")[1] == ()


def test_bad_report_specifications():
    for lo, hi in [(0, 0), (-1, 2), (4, 2), (None, 4), (False, 1), (1, True), (0.0, 1), (1, 2.0)]:
        with pytest.raises(ValueError):
            report_extreme([(1, 2, lo, hi)], "lower")
    with pytest.raises(ValueError):
        report_extreme([(1, 2, 1, 2)], "both")
    with pytest.raises(ValueError):
        report_extreme([], "upper")


def test_common_cannot_win_but_independent_can():
    rows = [Pair(4, 2, 4), Pair(2, 4, 2)]
    assert product(rows, [1, 1]) == 4
    assert separate(rows, 2) == (F(1, 4), 4)
    assert separate(rows, 2, [1]) == (1, 4)
    assert separate(rows, 2, []) == (4, 4)
    assert factors(rows) == ((F(1, 2), 1), (1, 4), (2, 1))
    assert switches(rows) == (("plateau", None, F(1, 2)), ("plateau", 2, None))
    ((kind, low, high),) = switches(rows, mode="lower")
    assert kind == "bracket" and low**2 < 2 < high**2
    assert high - low == F(1, 2**40)
    assert not switches(rows, mode="upper")
    assert switches(rows, [0], mode="lower") == (("plateau", 2, None),)
    assert switches(rows, []) == ()
    assert minimum_changes(rows) == (0,)
    assert minimum_changes(rows, factor=F(3, 2)) == (0, 1)
    assert minimum_changes(rows, factor=F(7, 5)) is None
    assert minimum_changes(rows, drop=True) is None


def test_exact_ties_tails_and_interior_extremum():
    ((kind, low, high),) = switches([Pair(4, 1, 1)])
    assert kind == "bracket" and low < 2 < high
    assert switches([Pair(4, 1, 1)], steps=0) == (("bracket", 1, 4),)
    assert switches([Pair(1, 1, 1)]) == (("plateau", None, None),)
    assert switches([Pair(1, 1, 2)], mode="upper") == (("plateau", 1, None),)
    assert switches([Pair(1, 4, 2)]) == (("tie", 1, 1),)
    assert switches([Pair(1, 4, 2)], mode="upper") == (("tie", 1, 1),)
    rows = [Pair(1, 2, 1), Pair(8, 4, 1)]
    assert switches(rows) == (("plateau", None, 1), ("plateau", 8, None))
    assert min(y for _, y in factors(rows)) == F(1, 4)
    assert separate(rows, 8) == (F(1, 4), 4)
    assert minimum_changes(rows, drop=True) == ()
    assert minimum_changes([Pair(1, 2, 1)], drop=True) is None
    assert minimum_changes([Pair(1, 2, 1)]) == (0,)


def test_many_crossings_and_permutations():
    rows = [Pair(4, 1, 1), Pair(5, 20, 1), Pair(96, 24, 1)]
    for (kind, a, b), root in zip(switches(rows), (2, 10, 48), strict=True):
        assert kind == "bracket" and a < root < b
        assert b - a < F(1, 2**33)
    for mode in ("common", "lower", "upper"):
        points = factors(rows, mode=mode)
        assert points == factors(rows[::-1], mode=mode)
        times = [Pair(q.before * 17, q.after * 17, 17) for q in rows]
        assert points == factors(times, mode=mode)
        inverse = [Pair(q.after, q.before, q.target) for q in rows]
        other = {"common": "common", "lower": "upper", "upper": "lower"}[mode]
        assert points == tuple((x, 1 / y) for x, y in factors(inverse, mode=other))


@pytest.mark.parametrize("cap", [F(1), F(5, 4), F(3), F(25)])
def test_every_corner(cap):
    rows = [Pair(3, 8, 7), Pair(17, 3, 2), Pair(1, 7, 1), Pair(4, 4, 2)]
    for size in range(5):
        for ids in itertools.combinations(range(4), size):
            grid = itertools.product(*[(cap, 1 / cap) if j in ids else (1,) for j in range(4)])
            scores = [product(rows, a) for a in grid]
            assert separate(rows, cap, ids) == (min(scores), max(scores))
            for mode, expected in zip(("lower", "upper"), (min(scores), max(scores)), strict=True):
                for scale, value in factors(rows, ids, mode=mode):
                    actual = separate(rows, scale, ids)[mode == "upper"]
                    assert value == actual
                assert separate(rows, cap, ids)[mode == "upper"] == expected


def possible(left, right, selected, cap, drop):
    # Enumerate common depths, independently of the gain representation.
    scales = {}
    for name in selected:
        rows = [mask[name] for mask in (left, right) if name in mask]
        scales[name] = (
            (None,)
            if drop
            else (
                (cap, 1 / cap)
                if cap
                else tuple(depth / row.target for row in rows for depth in (row.before, row.after))
            )
        )
    for values in itertools.product(*scales.values()):
        chosen = dict(zip(scales, values, strict=True))
        for mask in (left, right):
            keys = [k for k in mask if chosen.get(k, 1) is not None]
            if not keys or product([mask[k] for k in keys], [chosen.get(k, 1) for k in keys]) > 1:
                break
        else:
            return True
    return False


@pytest.mark.parametrize("cap, drop", [(None, False), (None, True), (F(2), False), (F(5), False)])
def test_against_exhaustive_joint_edits(cap, drop):
    left = {"x": Pair(8, 1, 8), "y": Pair(6, 3, 6), "a": Pair(2, 3, 3), "b": Pair(2, 2, 3)}
    right = {"x": Pair(8, 7, 8), "y": Pair(12, 1, 6), "a": Pair(3, 4, 3), "c": Pair(5, 1, 1)}
    keys = sorted(left.keys() | right.keys())
    winner = None
    for n in range(len(keys) + 1):
        if winner is None and any(
            possible(left, right, s, cap, drop) for s in itertools.combinations(keys, n)
        ):
            winner = n
        actual = shared_change(left, right, n, factor=cap, drop=drop)
        if winner is None:
            assert actual is None
        else:
            assert len(set(actual)) == len(actual) == winner
            assert possible(left, right, actual, cap, drop)


def test_common_edits_need_not_match_individual_minima():
    # Both gains move in the same direction, but their rank order differs.
    left = {"x": Pair(8, 1, 8), "y": Pair(8, 4, 8)}
    right = {"x": left["y"], "y": left["x"]}
    assert minimum_changes(list(left.values())) == (0,)
    assert minimum_changes(list(right.values())) == (1,)
    assert shared_change(left, right, 1) is None
    assert shared_change(left, right, 2) == ("x", "y")
    with pytest.raises(OverflowError):
        shared_change(left, right, 2, limit=2)


def test_do_not_delete_the_last_target_in_either_sample():
    left = {"x": Pair(4, 2, 4)}
    right = {"x": left["x"], "y": Pair(4, 2, 2)}
    assert shared_change(left, right, 2, drop=True) is None
    assert shared_change(left, right, 2) == ("x",)
    assert shared_change(right, right, 0, drop=True) == ()


def test_removing_a_site_can_hurt_the_other_score():
    left = {"x": Pair(4, 2, 4), "y": Pair(3, 3, 3)}
    right = {"x": Pair(2, 4, 4), "z": Pair(2, 1, 2)}
    assert shared_change(left, right, 3, drop=True) is None
    with pytest.raises(ValueError, match="Opposing"):
        shared_change(left, right, 2)
    with pytest.raises(ValueError, match="Inconsistent"):
        shared_change(left, {"x": Pair(1, 2, 3)}, 1, drop=True)


def test_paired_table_filters_and_validates(tmp_path):
    from hashlib import sha256

    path = tmp_path / "fixed.csv"
    header = (
        "fold,design,row_id,code,kind,legacy_bed_cm,revised_bed_cm,measured_cm,"
        "minimum_cm,lower_cm,upper_cm,joint_checks_passed\n"
    )
    rows = (
        "0,s,4,a,point,1e-2,2,3,,,,True\n"
        "0,s,5,b,minimum,1,4,,2,,,True\n"
        "0,s,6,c,interval,2,4,,,1,5,True\n"
        "1,t,4,a,point,1,3,3,,,,True\n"
    )
    masks = [("s", "0"), ("t", "1")]
    path.write_text(header + rows)
    digest = sha256(path.read_bytes()).hexdigest()
    first, other = point_masks(path, masks, expected_sha256=digest)
    assert first == {"a": Pair(F(1, 100), 2, 3)}
    assert other == {"a": Pair(1, 3, 3)}
    for edit in [
        header + rows.replace("point", "unspecified"),
        header + rows.replace("True", "False"),
        header + rows.replace("a,", "   ,"),
        header + rows + rows,
        header.replace("fold", "design") + rows,
        header + rows.replace("1e-2", "-1"),
        header + rows.replace("1e-2", ""),
        header + rows.replace("True", "True,0"),
        header + rows.replace("point", "minimum", 1),
        header + rows.replace(",,,1,5,True", ",,,5,1,True"),
        header + rows.replace(",,2,,,True", ",,,,,True"),
        header + rows.replace("1,t,4,", "1,t,7,"),
        header + rows.replace("1,t,4,", "1,t,04,"),
        header + rows.replace("1,t,4,a", "1,t,4,d"),
        header + rows.replace(",3,,,,True", ",0.3,,,,True", 1),
    ]:
        path.write_text(edit)
        with pytest.raises(ValueError):
            point_masks(path, masks)
    path.write_text(header + rows)
    for keys in ([], [masks[0]] * 2, [("missing", "1")]):
        with pytest.raises(ValueError):
            point_masks(path, keys)
    # A change to just one forecast preserves the station linkage.
    path.write_text(header + rows.replace("1e-2", "1e-1"))
    assert point_masks(path, masks)[0]["a"].before == F(1, 10)
    with pytest.raises(ValueError, match="SHA-256"):
        point_masks(path, masks, expected_sha256=digest)


def test_swapping_station_codes_at_equal_depth_cannot_hide(tmp_path):
    path = tmp_path / "fixed.csv"
    header = (
        "fold,design,row_id,code,kind,legacy_bed_cm,revised_bed_cm,measured_cm,"
        "minimum_cm,lower_cm,upper_cm,joint_checks_passed\n"
    )
    rows = (
        "0,s,1,x,point,8,1,8,,,,True\n"
        "0,s,2,y,point,8,4,8,,,,True\n"
        "1,t,1,x,point,8,4,8,,,,True\n"
        "1,t,2,y,point,8,1,8,,,,True\n"
    )
    path.write_text(header + rows)
    masks = [("s", "0"), ("t", "1")]
    left, right = point_masks(path, masks)
    assert shared_change(left, right, 1) is None
    assert shared_change(left, {"x": right["y"], "y": right["x"]}, 1) == ("x",)
    path.write_text(header + rows.replace("t,1,x", "t,1,y").replace("t,2,y", "t,2,x"))
    with pytest.raises(ValueError, match="Inconsistent source row"):
        point_masks(path, masks)


def test_default_table_matches_independent_receipt():
    import json
    from pathlib import Path

    from benchmarks.target_robustness import ARCHIVE_SHA256

    base = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
    folder = base / "idw-control/helens-fixed"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    assert receipt["uncompressed_sha256"]["pairs.csv"] == ARCHIVE_SHA256
    point_masks(folder / "pairs.csv", [("geographic", "3"), ("distal", "0")], expected_sha256=ARCHIVE_SHA256)


def test_inadmissible_inputs():
    row = Pair(1, 2, 3)
    mask = {"a": row}
    for value in [0, 0.5, -1, True]:
        with pytest.raises(ValueError):
            Pair(2, 1, value)
        with pytest.raises(ValueError):
            row.ratio(value)
    operations = [
        lambda: separate([]),
        lambda: separate([row], F(1, 2)),
        lambda: factors([row], [0, 0]),
        lambda: factors([row], [-1]),
        lambda: factors([row], [False]),
        lambda: switches([row], mode="other"),
        lambda: switches([row], steps=-1),
        lambda: row.limits(2, 1),
        lambda: minimum_changes([row], factor=1, drop=True),
        lambda: shared_change({}, mask, 0),
        lambda: shared_change(mask, mask, 2),
        lambda: shared_change(mask, mask, 1, factor=F(1, 2)),
        lambda: shared_change(mask, mask, 1, limit=0),
    ]
    for attempt in operations:
        with pytest.raises(ValueError):
            attempt()
