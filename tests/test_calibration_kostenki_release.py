"""An independent scalar reading of the saved historical Kostenki comparisons."""

import csv
from hashlib import sha256
import json
from math import erfc, exp, fsum, isclose, log, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"
PATH = ROOT/"kostenki"


def rows(table):
    with (PATH/(table+".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y):
    return isclose(float(x), float(y), abs_tol=1.e-12, rel_tol=0.)


def test_all_components_are_preserved_and_the_forecast_replay_is_identical():
    receipt = json.loads((PATH/"receipt.json").read_text())
    for name, sha in receipt["files"].items():
        assert sha256((PATH/name).read_bytes()).hexdigest() == sha
    fit = json.loads((PATH/"fit.json").read_text())
    previous = json.loads((ROOT/"borshchevo"/"fit.json").read_text())
    assert previous["posterior"] == fit["posterior"]
    assert fit["status"] == "complete" and not fit["warnings"]
    assert fit["held"][fit["section_index"]]["row_id"] == 121
    assert fit["held"] == previous["held"]
    assert fit["checks"]["count"] == 8192
    assert receipt["maximum_control_violation"] <= 1.e-9
    assert not receipt["warnings"]


def test_scalar_direct_covariance_solution_matches_single_iid_limit_and_markov():
    # Use the extra joint solves, not the primary posterior means or variances.
    with np.load(PATH/"sections.npz", allow_pickle=False) as packet:
        w = packet["weights"]
        n = np.square(packet["noise"])*(1.-packet["fraction"])
        v = packet["direct_common"]
        m = packet["direct_mean"]
    assert len(w) == len(n) == len(v) == len(m) == 8192
    assert (v > 0.).all() and (n > 0.).all() and (w > 0.).all()
    entries = list(zip(w/fsum(w), m, v, n, strict=True))
    values = rows("survival")
    assert [float(r["thickness_cm"]) for r in values] == [1.35, 1.4, 1.45]
    for row in values:
        t = float(row["thickness_cm"])
        single = fsum(.5*p*erfc((log(t)-u)/sqrt(2.*(b+d))) for p, u, b, d in entries)
        limit = fsum(.5*p*erfc((log(t)-u-.5*d)/sqrt(2.*b)) for p, u, b, d in entries)
        ratios = [(p, exp(u+.5*(b+d))/t) for p, u, b, d in entries]
        assert close(single, row["single"]) and close(limit, row["iid_limit"])
        assert close(min(1., fsum(p*x for p, x in ratios)), row["markov_global"])
        assert close(fsum(p*min(1., x) for p, x in ratios), row["markov_label"])
        assert float(row["minimum_survival"]) <= min(single, limit)
        assert float(row["maximum_survival"]) >= max(single, limit)
        grids = [g for g in rows("grids") if float(g["thickness_cm"]) == t]
        assert [int(g["cells"]) for g in grids] in ([2048, 8192], [2048, 8192, 32768])
        for g in grids:
            for key, area in (("minus", limit), ("plus", 1.-limit)):
                width = float(g[key+"_right"])-float(g[key+"_left"])
                assert close(width, area/int(g["cells"]))
                if g is grids[-1]:
                    assert g[key+"_left"] == row[key+"_left"]
                    assert g[key+"_right"] == row[key+"_right"]


def test_adaptive_index_selection_uses_packet_order():
    with np.load(PATH/"sections.npz", allow_pickle=False) as packet:
        groups = list(zip(packet["noise"], packet["fraction"], strict=True))
        weights = packet["weights"]
    selected = {max((i for i, x in enumerate(groups) if x == key), key=lambda j: (weights[j], -j))
                for key in set(groups)}
    data = rows("controls")
    expected = {(i, t, k) for i in selected for t in (1.35, 1.4, 1.45) for k in ("minus", "plus")}
    assert len(data) == len(expected)
    assert {(int(r["packet_index"]), float(r["thickness_cm"]), r["sign"]) for r in data} == expected
    for r in data:
        assert float(r["left"])-1.e-9 <= float(r["normal_integral"]) <= float(r["right"])+1.e-9
