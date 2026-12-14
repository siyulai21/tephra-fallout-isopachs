"""The Hōei relief replay must preserve geometry, source identity and split comparisons."""

import json
import math

import numpy as np
import pytest

from benchmarks import pacific_opening_relief as relief


def frozen():
    return json.loads((relief.AUDIT / "alignment.json").read_bytes())


def test_replay_and_retained_alternatives():
    data = frozen()
    for path, body in relief.tables(data).items():
        assert (relief.AUDIT / path).read_bytes() == body
    fits = data["alignments"]
    assert fits[1]["r"] > fits[0]["r"]
    assert fits[2]["r"] >= fits[1]["r"] - 1e-6
    assert all(r["other_r"] > 0.60 for r in fits[3:])
    assert len(relief.tables(data)["symbols.csv"].splitlines()) == 118


def test_dsm_cell_registration_and_axis_directions():
    x, y = np.meshgrid(np.arange(600), np.arange(520))
    e = np.array([0.0, relief.DX / 2])
    n = np.array([0.0, relief.DY])
    z = relief.sample(x + 3.0 * y, e, n)
    assert z == pytest.approx([relief.XI + 3 * relief.YI, relief.XI + 3 * relief.YI - 2.5])
    with pytest.raises(ValueError, match="left the DSM"):
        relief.sample(x, np.array([1e6]), n)
    assert relief.geographic(0, 0) == pytest.approx(relief.ORIGIN)
    assert relief.offsets(relief.X + 359, relief.Y + 359) == pytest.approx([1000, -1000])


def test_similarity_rotation_and_scale():
    p = relief.expand([4, 7, 3, -2])
    a = np.subtract(relief.transform(p, 1000.0, 0.0), [4, 7])
    b = np.subtract(relief.transform(p, 0.0, 1000.0), [4, 7])
    assert a == pytest.approx([1003.0, -2.0])
    assert b == pytest.approx([2.0, 1003.0])
    assert math.isclose(np.linalg.norm(a), np.linalg.norm(b))
    assert a @ b == pytest.approx(0, abs=1e-7)


def test_translation_recovery_without_the_paper():
    # Deliberately asymmetric bare patch with missing pixels and reversed contrast.
    steps = relief.METRES * relief.STEP
    e, n = np.meshgrid(np.arange(-12, 13) * steps, np.arange(15, -9, -1) * steps)
    rng = np.random.default_rng(129)
    height = rng.normal(size=(520, 600))
    delta = (steps * 6, -steps * 11)
    image = 9.0 - 4.0 * relief.sample(height, e + delta[0], n + delta[1])
    mask = rng.random(size=e.shape) > 0.35
    image[~mask] = 1e6
    assert relief.locate([height], e, n, image, mask) == pytest.approx(delta)
    with pytest.raises(ValueError, match="contrast"):
        relief.locate([height], e, n, np.zeros_like(image), mask)


def test_refuse_changed_edition_bad_geometry_and_displaced_solution(tmp_path):
    d = frozen()
    relief.compare(frozen(), d)
    d["alignments"][1]["parameters"][0] += 1
    with pytest.raises(ValueError, match="moved"):
        relief.compare(frozen(), d)
    d = frozen()
    d["alignments"][1]["parameters"][2] += 0.5
    with pytest.raises(ValueError, match="class changed"):
        relief.validate(d)
    d = frozen()
    d["alignments"][3]["n"] += 5
    with pytest.raises(ValueError, match="partition"):
        relief.validate(d)
    d = frozen()
    d["alignments"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        relief.validate(d)
    path = tmp_path / "unrelated.jpg"
    path.write_bytes(b"wrong figure")
    with pytest.raises(ValueError, match="edition"):
        relief.read_signed(path, relief.PICKS)


def test_crater_alternatives_and_common_symbol():
    from benchmarks.pacific_opening_plot import source_geometry

    alternatives, points = source_geometry()
    assert set(points) == set(relief.KINDS) | set(relief.SPLITS) | {"GSI"}
    norm = lambda pair: math.hypot(*pair)
    assert norm(points["similarity"]) < 1e-5
    assert norm(points["GSI"]) == pytest.approx(4.70, abs=0.02)
    assert max(norm(points[k]) for k in relief.SPLITS) == pytest.approx(9.23, abs=0.02)
    assert {k: round(norm(v)) for k, v in alternatives.items()} == {"I": 720, "II": 224, "III": 700}
