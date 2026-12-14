"""Independent receipt, telescoping, paired subtraction and initial-failure checks."""

from csv import DictReader
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"kostenki"
OUT = BASE/"refinement"
TOL = 1.e-9


def rows(name, here=OUT):
    with (here/(name+".csv")).open(encoding="utf-8", newline="") as src:
        return list(DictReader(src))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_inputs_and_preliminary_guard_preserved():
    record = json.loads((OUT/"receipt.json").read_text())
    assert record["archive"] == digest(BASE/"receipt.json")
    assert record["full"] == digest(BASE/"unscreened"/"receipt.json")
    assert record["plan"] == digest(OUT/"PLAN.md")
    assert record["counts"] == dict(comparisons=2, controls=8, grids=4) and not record["warnings"]
    for name, expected in record["files"].items():
        assert digest(OUT/name) == expected
    assert digest(OUT/"initial"/"failure.json") == "ec322dec9f209a5a3e700984897db9b84c9bc104753841ba9eda0919bc8a44f6"
    assert digest(OUT/"initial"/"change.patch") == "5fad9d68bc13c29cf7d1adda43e75f573a6fa4680f1feebb6ee9699f3bfd6951"


def test_grid_widths_and_selected_adaptive_integrals():
    original = rows("grids", BASE)
    checks = rows("controls", BASE)
    current = rows("grids")
    assert len(current) == 4
    for size in (1.35, 1.4):
        low, high = (r for r in current if float(r["thickness_cm"]) == size)
        prior, = [r for r in original if float(r["thickness_cm"]) == size and int(r["cells"]) == 8192]
        assert (int(low["cells"]), int(high["cells"])) == (8192, 16384)
        for row in (low, high):
            n, p = int(row["cells"]), float(row["iid_limit"])
            for name, expected in (("minus", p), ("plus", 1.-p)):
                a, b = name+"_left", name+"_right"
                assert abs(float(row[b])-float(row[a])-expected/n) < 1.e-12
                assert float(prior[a])-TOL <= float(row[a]) <= float(row[b]) <= float(prior[b])+TOL
    for row in rows("controls"):
        t, i, k = float(row["thickness_cm"]), int(row["packet_index"]), row["sign"]
        old, = (v for v in checks if (float(v["thickness_cm"]), int(v["packet_index"]), v["sign"]) == (t, i, k))
        x = float(old["normal_integral"])
        assert isclose(x, float(row["normal_integral"]), abs_tol=TOL, rel_tol=0.)
        assert float(row["left"])-TOL <= x <= float(row["right"])+TOL


def test_fixed_numerator_and_opposite_corners():
    original = [v for v in rows("comparisons", BASE/"unscreened") if v["quantity"] == "plus"]
    fine = [v for v in rows("grids") if int(v["cells"]) == 16384]
    for row, old, new in zip(rows("comparisons"), original, fine, strict=True):
        assert old["sign"] == row["earlier_sign"] == "unresolved"
        assert row["thickness_cm"] == old["thickness_cm"] == new["thickness_cm"]
        assert (row["p_low"], row["p_high"]) == (old["p_low"], old["p_high"])
        lo = float(old["p_low"])-(float(new["plus_right"])+TOL)
        hi = float(old["p_high"])-(float(new["plus_left"])-TOL)
        assert (float(row["difference_low"]), float(row["difference_high"])) == (lo, hi)
        assert float(old["difference_low"])-TOL <= lo <= hi <= float(old["difference_high"])+TOL
        assert row["sign"] == ("negative" if hi < 0. else "positive" if lo > 0. else "unresolved")
