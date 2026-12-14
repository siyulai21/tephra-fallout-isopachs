"""Check the archived two-shape figure and numerical checks independent of plot libraries."""

from hashlib import sha256
import json
from xml.etree import ElementTree

import pytest

from benchmarks.wrapped_angular.volume_diffuse_figure import HERE, differences, render


def test_paired_replay_and_contrasts():
    d = differences()
    chart = render(d).encode("utf-8")
    assert chart == (HERE / "paired.svg").read_bytes()
    svg = ElementTree.fromstring(chart)
    assert len(svg.findall(".//{*}circle")) == 21
    for i in (72437, 191411, 333667):

        def delta(mask, truth, prior="reference"):
            return d[2500, i, mask, prior, truth]

        assert 15.9 < delta("truncated", 1) < 18.04
        assert 1.69 < delta("uncensored", 1) < 2.33
        assert delta("truncated", 0) < delta("uncensored", 0) < 0
        assert delta("truncated", 1, "large") < 0 < delta("truncated", 0, "large")
        assert 38 < delta("truncated", 1, "small") < 42


def test_bad_digest_incomplete_pairs_and_reversal(tmp_path):
    table = (HERE / "paired.csv").read_bytes()
    rows = table.splitlines(keepends=True)
    columns = rows[0].decode().strip().split(",")
    fields = rows[1].decode().strip().split(",")
    fields[columns.index("independent_minus_shared")] = "-0.1"
    bad_line = (",".join(fields) + "\n").encode()
    for i, raw in enumerate([table, b"".join(rows[:-1]), table + rows[1], table.replace(rows[1], bad_line)]):
        digest = sha256(raw).hexdigest() if i else "different"
        (tmp_path / "paired.csv").write_bytes(raw)
        (tmp_path / "receipt.json").write_text(json.dumps({"sha256": {"paired.csv": digest}}))
        with pytest.raises(ValueError):
            differences(tmp_path)
