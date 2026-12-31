"""Regression tests for the publication review, independent of any current eruption."""

import json
import sys

import numpy as np
import pytest

from scripts import publish_phases, visual_review
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.review import support
from src.empirical_isopach.visualization.deposit_field import PolarField


def test_same_bend_in_both_editions_still_needs_a_decision():
    r = np.linspace(0., 4., 401)
    angle = np.arange(240)*np.pi/120.
    band = np.exp(-.5*((r[:, None]-.875)/.07)**2)
    cm = np.exp(2.)
    z = 3.-r[:, None]-.1*band*np.exp((np.cos(angle)-1.)/.1**2)
    grid = PolarField(r, z/np.log(10.), 1.)
    data = Observations(np.array([[0., 1.]]), np.zeros(1), np.zeros(1, bool), np.zeros(1), np.array([17]))
    report = support(grid, data, {}, [cm, 10.])
    before = visual_review.collect(report, [cm])
    after = visual_review.collect(report, [cm])
    assert before == after
    assert set(after) == {"map", f"{cm:g} cm"}
    turns = after[f"{cm:g} cm"]
    assert any(t["scale"] == "2pct" and t["deep_runs"] == 1 and t["nearest_row"] == 17
               for t in turns if t["direction"] == "inward")


def test_review_is_read_only_and_bound_to_the_published_fit(tmp_path, monkeypatch):
    record = dict(slug="example", phases_file="input.csv")
    monkeypatch.setattr(visual_review, "ROOT", tmp_path)
    for file in ("data/input.csv", "docs/sections/example.json", "docs/fits/example.json",
                 "docs/fits/example.bin", "docs/phases/example.json"):
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(file)
    visual_review.write(record, {"Single": {"map": {}, "4 cm": ["unresolved"]}, "Joint": {"map": {}}})
    path = visual_review._sheet(record)
    sheet = json.loads(path.read_text())
    rows = sheet["reviews"]
    monkeypatch.setattr(publish_phases, "datasets", lambda: [record])
    monkeypatch.setattr(sys, "argv", ["publish_phases", "--check-review", "example"])
    monkeypatch.setattr(publish_phases, "publish", lambda _: pytest.fail("unexpected refit"))
    with pytest.raises(ValueError, match="Single / 4 cm.*Joint / map"):
        publish_phases.main()
    for row in rows.values():
        row.update(decision="supported", evidence="Review of the surrounding field sections")

    def check():
        path.write_text(json.dumps(sheet))
        publish_phases.main()

    flag = rows["Single / 4 cm"]
    flag["decision"] = "withhold"
    with pytest.raises(ValueError, match="Single / 4 cm"):
        check()
    flag.update(decision="supported", evidence=" ")
    with pytest.raises(ValueError, match="Single / 4 cm"):
        check()
    flag["evidence"] = "Independent grid refinement resolved the open loop"
    check()
    approved = path.read_bytes()
    del rows["Single / 4 cm"]
    with pytest.raises(ValueError, match="findings changed"):
        check()
    (tmp_path / "docs/phases/example.json").write_text("revised joint fit")
    with pytest.raises(ValueError, match="No visual review"):
        publish_phases.main()
    visual_review._sheet(record).write_bytes(approved)
    with pytest.raises(ValueError, match="findings changed"):
        publish_phases.main()



def test_thin_only_and_secondary_loop_flags_survive_aggregation():
    scale = dict(inward_20=0, inward_45=0, outward_90=2, max_outward_deg=102.,
                 outward_at={"nearest_row": None})
    loops = [{"by_scale": {}}, {"by_scale": {"5pct": scale}}]
    footprint = dict(status="resolved", vent_inside=True, detached=[{"area_km2": 4.}], pockets=[])
    rows = [dict(level_cm=.1, loop_metrics=loops, footprint=footprint),
            dict(level_cm=.25, loop_metrics=None, footprint=dict(status="rim"))]
    screen = dict(disposition="inspect", repeated_oscillation_cm=[], extreme_extension_cm=[],
                  review_lobes_cm=[], measured_reversals=[])
    sheet = visual_review.collect(dict(contours=rows, geological_screen=screen, grid_peak={}), [1.])
    topology, tip = sheet["0.1 cm"]
    assert topology["detached"] == footprint["detached"]
    assert (tip["scale"], tip["loop"], tip["runs"]) == ("5pct", 2, 2)
    assert sheet["0.25 cm"] == ["rim"]
