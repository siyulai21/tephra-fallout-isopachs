"""Check the reported label limits after transfer to one stored geometry, using only CSV inputs."""

import csv
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

SCREEN = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"screen"


def read(folder, name):
    path = SCREEN/folder/name
    recorded = json.loads((path.parent/"receipt.json").read_text())["files" if folder == "geometry" else "hashes"]
    assert sha256(path.read_bytes()).hexdigest() == recorded[name]
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_same_geometry_limits_against_support_and_two_thresholds():
    geo = {r["survey"]: r for r in read("geometry", "bounds.csv")}
    checks = {r["survey"]: r for r in read("variation", "checks.csv")}
    assert len(geo) == len(checks) == 29 and set(geo) == set(checks)
    for name in geo:
        for field in ("input_sha256", "posterior_sha256", "effective"):
            assert geo[name][field] == checks[name][field]
    records = read("variation", "limits.csv")
    table = {(r["survey"], r["level"]): r for r in records}
    assert len(records) == len(table) == 58
    above = {k: set() for k in ("support", "transport", "transport-power")}
    direct, improved = set(), set()
    small, tail = D(20)/1_000_000, D(".025")
    for name, case in geo.items():
        change = D(case["state_tv"])
        bounds = int(case["bounded"])
        lower = None
        for level in ("transport", "transport-power"):
            row = table[name, level]
            assert row["bounded"] == str(bool(bounds))
            value = D(row["lower"])
            assert abs(value-D(row["direct"])) < D("6e-16")
            if lower is None:
                lower = D(row["support_lower"])
                if lower-change > tail:
                    above["support"].add(name)
            assert value >= lower-D("1e-14")
            lower = value
            if value-D(row["all_strata"]) > D("1e-12"):
                improved.add((name, level, int(row["mask"])))
            if bounds:
                assert value-change > small
                if value-change > tail:
                    above[level].add(name)
            else:
                assert abs(value-D(row["exact_point_tv"])) < D("8e-15")
                assert value+change < tail
                if value-change > small:
                    direct.add((name, level))
                else:
                    assert value+change < small
    assert above["support"] == set()
    assert above["transport"] == {
        "hudson-1991", "sakurajima-bunmei", "mocho-pirehueico", "mocho-huilo", "sakurajima-anei",
        "mocho-neltume", "sakurajima-satsuma", "taupo-232", "kikai-akahoya"
    }
    assert above["transport-power"] == above["transport"] | {"toya", "ilopango-tbj"}
    assert improved == {("mazama", "transport", 784), ("laacher-see", "transport", 528)}
    assert direct == {("mocho-enco", "transport"), ("mocho-enco", "transport-power")}
