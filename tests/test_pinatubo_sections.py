"""Regression and counterexamples for the Pinatubo section audit."""
from dataclasses import replace

from benchmarks import pinatubo_sections as study
from benchmarks.pinatubo_layout import layout


def test_replay_and_numeric_filter():
    study.run()
    assert (study.STUDY / "marella.svg").read_text(encoding="utf-8") == layout()
    groups = study.marks()
    assert {k: len(v) for k, v in groups.items()} == {
        "K1": 52, "K2": 52, "P2": 12, "P7": 172, "P3": 48, "P6": 147, "P13": 67}
    sets = study.comparisons(groups)["sets.csv"]
    assert [r["anchor"] for r in sets if r["all_numeric"]] == ["P7-072", "P7-093"]
    mark = groups["P7"][0]
    assert mark.single
    for kind in ("total", "amb", "place", "no_reading"):
        assert not replace(mark, kind=kind).single
    for label in ("", "0", "5?", ">5", "0.1–1", "trace", "dash"):
        assert not replace(mark, label=label).single
    assert not groups["K1"][38].single  # >55 mm in C2


def test_equal_distances_and_reverse_competitor():
    def dot(name, lon):
        return study.Mark(name, (lon, 0), "1", "solid")
    a, b = dot("a", 0), dot("b", 0.002)
    x, y = dot("x", 0.001), dot("y", -0.001)
    assert not any(row[3] for row in study.match([a, b], [x, y]))
    # An unmeasured marker still competes. It must not be removed to force a link.
    z = replace(x, key="z", label="dash", xy=(0.0009, 0))
    first, second = study.match([a, b], [x, z])
    assert first[1] == z and first[3] and not second[3]


def test_position_screen_and_pixel_sensitivity():
    groups = study.marks()
    rows = study.comparisons(groups)
    assert [r["all_maps"] for r in rows["screen.csv"]] == [0, 1, 3, 0, 0, 5, 1, 8, 11, 0, 0, 2]
    assert [r["numeric_and_isolated"] for r in rows["screen.csv"]].count(1) == 1
    # A blank pixel in the original inventory sits just beyond the copied square.
    # Recentring it changes a reciprocal link at 400 m, never the surviving sets.
    groups["P7"] = [replace(p, xy=study.position("P7", 364, 594.5)) if p.key == "P7-090"
                    else p for p in groups["P7"]]
    revised = study.comparisons(groups)
    assert rows["screen.csv"][4]["P7"] == 16
    assert revised["screen.csv"][4]["P7"] == 15
    assert revised["sets.csv"] == rows["sets.csv"]


def test_photo_windows_and_local_offsets():
    data = study.products()
    assert [float(r["P6-077"]) < float(r["P6-078"]) for r in data["san-felipe.csv"]] == [
        False, True, True, True]
    for panel, count in zip(study.PHOTOS, [(5, 4), (5, 2), (1, 0), (10, 3)], strict=True):
        c = [r for r in data["photo-links.csv"] if r["panel"] == panel and r["frame"] in ("P7", "P2")]
        assert (len(c), sum(r["strict"] for r in c)) == count
    assert [r["P7-096"] for r in data["marella.csv"] if r["rank"] == 1] == [
        "P3-018", "P3-018", "P6-071", "P6-071", "P13-054", "P13-054"]
    left = [(0, 0), (1, 1), (2, 3)]
    moved = [(3, 4), (4, 5), (5, 7)]
    assert study.worst_offset(left, moved, False) == 5
    assert study.worst_offset(left, moved, True) == 0
    moved[-1] = (5, 9)
    # The last shift exceeds the mean of the first two by two metres.
    assert study.worst_offset(left, moved, True) == 2


def test_scoped_arithmetic():
    rows = list(study.seasons())
    assert [r["marker"] for r in rows if r["positive_same_season"]] == [
        "K-28", "K-31", "K-38", "K-42"]
    assert [r["marker"] for r in rows if r["C1_visit"] != r["C2_visit"]] == ["K-26", "K-41"]
    sums = list(study.subtotals(rows))
    assert [r["cm"] for r in sums if r["record"] == "4B"] == ["39.5–42", "42.5–46", "45.5–50"]
    assert [r["cm"] for r in sums if r["record"] == "K-31"] == ["16.8", "17.8"]
    assert [r["cm"] for r in sums if r["record"] == "K-39"] == [">12.4"]
    assert not any(r["record"].startswith("P") for r in sums)

    # Dropping all other cross-map requirements still supplies no later reading.
    targets = {r["record"] for r in sums if r["record"].startswith("K-")}
    groups = study.marks()
    for frame in ("K1", "K2"):
        close = {a.key: b.label for a, b, d, *_ in study.match(groups[frame], groups["P13"])
                 if a.key in targets and d <= 800}
        assert close == {"K-31": "dash", "K-38": "dash", "K-42": "dash"}
