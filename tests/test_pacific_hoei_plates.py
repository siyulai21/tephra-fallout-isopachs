"""The ten public diagrams reveal positions and disagreements without redistributing scans."""
from collections import Counter
from hashlib import sha256
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import shapely

from benchmarks import pacific_hoei_plates as p


def test_source_coverage_and_decisions():
    rows = {r["mark"]:r for r in p.markers()}
    assert len(rows) == 470
    assert Counter(r["palette"] for r in rows.values()) == {
        "add":23, "repeat":41, "review":19, "context":309, "rejected":78}
    assert sum(bool(r["independent"]) for r in rows.values()) == 96
    assert (rows["B065"]["first"], rows["B065"]["independent"], rows["B065"]["read"]) == ("45","65","45")
    assert "unresolved" in rows["B067"]["note"]
    assert rows["B075"]["linked"] == "A047 D050 L064 M054"
    assert rows["A036"]["read"] == ">450"
    assert rows["R025"]["read"] == "+" and rows["V025"]["read"] == "0.5"
    assert rows["T011"]["alternative"] == "0.82"
    for key, row in rows.items():
        for peer in row["linked"].split():
            assert key in rows[peer]["linked"].split()
        assert row["pdf"].startswith(p.PAPER["url"]+f'#page={row["page"]}&zoom=900,')
        assert bool(row["accepted_id"]) == (row["outcome"] in {"add","repeat","cluster"})
        assert (row["accepted_id"] == "MY84-"+key) == (row["outcome"] == "add")


def test_public_rebuild_and_citations():
    outputs = p.build(list(p.markers()))
    assert len(outputs) == 22
    for target, expected in outputs.items():
        assert target.read_bytes() == expected
        assert target.suffix in (".csv",".svg",".md",".json")
    for target in [p.OUT/"README.md",*(path for path in outputs if path.suffix == ".md")]:
        page = target.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", page):
            if link.startswith("https://"):
                continue
            file, _, anchor = link.partition("#")
            other = target.parent/file
            assert other.is_file(), link
            if anchor:
                assert f'<a id="{anchor}"></a>' in other.read_text(encoding="utf-8")


def test_circles_labels_and_leaders_in_published_svg():
    by_id = {m["mark"]:m for m in p.markers()}
    for panel in p.PANEL:
        _, left, top, right, bottom = p.CROPS[panel]
        image = ET.parse(p.OUT/f"{panel}.svg")
        assert not image.findall(".//{*}image")
        points, boxes, radii = [], [], []
        for badge in image.findall(".//{*}g"):
            mark = badge.attrib["id"].split("-")[1]
            m = by_id.pop(mark)
            assert mark.startswith(panel) and badge.find("{*}text").text == mark
            point = badge.find("{*}circle").attrib
            x, y = float(point["cx"]),float(point["cy"])
            assert x+left-.5 == pytest.approx(m["x_px"])
            assert y+top-.5 == pytest.approx(m["y_px"])
            points.append((x,y))
            radii.append(float(point["r"]))
            rect = badge.find("{*}rect").attrib
            u, v = float(rect["x"]),float(rect["y"])
            w, h = float(rect["width"]),float(rect["height"])
            assert 0 < u < u+w < right-left and 0 < v < v+h < bottom-top
            boxes.append(shapely.box(u,v,u+w,v+h))
        leaders = []
        for path in image.findall(".//{*}path"):
            if path.attrib.get("stroke-width") == "1.7":
                vertices = np.asarray(re.findall(r"[0-9.]+",path.attrib["d"]),dtype=float).reshape(2,2)
                leaders.append(shapely.LineString(vertices))
        assert len(leaders) == len(points) == len(boxes)
        segments = np.asarray(leaders)
        assert np.array_equal(shapely.intersects(segments[:,None],boxes),np.eye(len(boxes)))
        assert not np.any(shapely.crosses(segments[:,None],segments))
        assert np.array_equal(shapely.intersects(np.asarray(boxes)[:,None],boxes),np.eye(len(boxes)))
        gaps = shapely.distance(segments[:,None], shapely.points(points))-np.asarray(radii)
        assert np.max(np.abs(np.diag(gaps))) < .01
        assert np.all(gaps[~np.eye(len(segments),dtype=bool)] > 1.9)
    assert not by_id


def test_local_display_separates_ink_and_numbered_layer():
    with pytest.raises(ValueError,match="inspection directory"):
        p.local_root(p.OUT/"local")
    windows = {r["mark"]:r for r in p.read_csv(p.WINDOWS)}
    assert sha256(p.WINDOWS.read_bytes()).hexdigest() == p.WINDOW_SHA
    rows = [m for m in p.markers() if m["mark"].startswith("T")]
    page = p.cards("T",rows,windows)
    assert "<script" not in page and "https://" not in page
    assert page.count("<section ") == len(rows) == 34
    assert page.count('class="crop"') == 68
    assert 'href="P.html#P009"' in page
    for m in rows:
        key = m["mark"]
        assert 'id="spot-'+key+'"' in page and f'<section id="{key}">' in page
        for mag in (1,3):
            l, t, r, b = p.window(m)
            assert f"{(r-l)*mag}px;height:{(b-t)*mag}px" in page
            assert f"page-9.png) -{l*mag}px -{t*mag}px/" in page
