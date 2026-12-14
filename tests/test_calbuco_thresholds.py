"""The light-weight Calbuco comparison should also work without site packages."""

from collections import Counter
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import pytest

from benchmarks import calbuco_thresholds as s


def test_reproduced_script(tmp_path):
    raw = subprocess.check_output(
        [sys.executable, "-IS", str(Path(s.__file__).resolve())], cwd=tmp_path, text=True
    )
    assert "163 stations" in raw
    assert "CAL052" in raw
    assert "<0.01" in raw and ">0.1-0.3" in raw
    assert len(raw.splitlines()) == 18


def test_signs_and_intervals():
    rows = s.check()
    assert Counter(r["kind"] for r in rows) == {"measurement": 97, "interval": 59, "omitted": 7}
    assert [r["site"] for r in rows if r["mismatch"]] == ["CAL052"]
    assert [(r["row"], r["site"], r["sign"], r["value"]) for r in rows if r["sign"]] == [
        (11, "Cz.9", ">", ">3"),
        (19, "Cz.17", "<", "<1"),
        (20, "Cz.18", "<", "<1"),
        (21, "Cz.19", "<", "<0.01"),
        (22, "Cz.n.a.1", "<", "<0.01"),
        (23, "Cz.n.a.2", ">", ">1"),
        (27, "CAL002", "<", "<1"),
        (32, "CAL022", "<", "<0.05"),
        (38, "CAL028", ">", ">0.1-0.3"),
        (39, "CAL029", ">", ">0.1-0.4"),
        (40, "CAL030", ">", ">0.1-0.5"),
        (48, "CAL039", ">", ">1.5"),
        (53, "CAL044", ">", ">1"),
    ]
    assert Counter((r["kind"], r["range"]) for r in rows if r["sign"]) == {
        ("measurement", False): 8,
        ("omitted", False): 2,
        ("interval", True): 3,
    }
    assert all(r["distance"] is None and r["next"] is None for r in rows)
    assert all(r["value"] is None for r in rows if not (r["sign"] or r["mismatch"]))


def test_local_workbook_requires_original_bytes(tmp_path):
    (tmp_path / "s3.xlsx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Different Table S3 bytes"):
        s.check(workbooks=tmp_path)


def test_signs_preserved_and_strings_rejected():
    assert s.thickness(">0.1-0.3") == (">", Decimal("0.1"), Decimal("0.3"))
    assert s.thickness("<0.01") == ("<", Decimal("0.01"), Decimal("0.01"))
    for wrong in ("<0", "0.3-0.1", "-", "1 mm", "3 cm", "3-", "0-0", "?", "0.1-0.3>", "0.10.3", "0-1-2"):
        with pytest.raises(ValueError):
            s.thickness(wrong)


def test_legacy_input_digests_are_exact(tmp_path):
    for path in s.DIGESTS:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((s.ROOT / path).read_bytes() + b" ")
        with pytest.raises(ValueError, match="frozen version"):
            s.source(tmp_path, path)
