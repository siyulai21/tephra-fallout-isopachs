"""Geographic and source controls for the prefit near-source study."""
from collections import Counter
import json

import pytest

from benchmarks import pacific_inner_geometry as g
from benchmarks.european_airfall import read_csv


def test_replay_pinned_survey_inventory():
    payloads = g.build()
    for p, b in payloads.items():
        assert b == p.read_bytes()
    receipt = json.loads(payloads[g.OUT/"geometry.json"])
    assert receipt["overview"] == dict(inventory=31, pseudo=8, positions=754, links=1439,
                                       **{"shared-coordinates":74, "placement-tests":23},
                                       designs=310, units=102)
    inventory = read_csv(g.OUT/"inventory.csv")
    assert sum(int(s["total"]) for s in inventory) == 4231
    assert sum(int(s["within_3000m"]) for s in inventory) == 183
    assert sum(int(s["within_3000m"]) == 0 for s in inventory) == 20
    assert sum(int(s["measured_3km"]) for s in inventory) == 157


def test_no_training_leakage_in_all_panels():
    archive = g.Archive()
    units = {r["unit"]:r for r in read_csv(g.OUT/"units.csv")}
    seen = set()
    for slug in archive.surveys:
        _, sites, _ = g.read_geometry(archive, slug)
        linked = archive.linked if slug == "b-tm" else ()
        g.components(sites, linked)
        seen_keys = set()
        for r in read_csv(g.OUT/"designs.csv"):
            if r["slug"] != slug:
                continue
            radius, policy = int(r["radius_m"]), r["policy"]
            assert (radius, policy) not in seen_keys
            seen_keys.add((radius, policy))
            tests = set(r["test"].split())
            assert tests == {k for k, v in sites.items() if v["distance_m"] <= radius}
            if not r["unit"]:
                assert not tests and r["status"] == "no-stations"
                continue
            u = units[r["unit"]]
            train = set(u["training"].split())
            groups = {sites[k]["group"] for k in tests}
            assert tests <= set(u["targets"].split())
            assert not train & set(u["targets"].split())
            assert not groups & {sites[k]["group"] for k in train}
            assert len(train) == int(r["n_train"]) and int(r["n_distinct_measured"]) >= 6
            assert min(sites[k]["distance_m"] for k in train) > radius+350
            if policy == "measured":
                assert all(sites[k]["kind"] == "measurement" for k in train)
            assert f"{radius}-{policy}" in u["uses"].split()
            seen.add(r["unit"])
        assert len(seen_keys) == 2*len(g.RADII)
    assert seen == set(units)
    assert len({(r["slug"], r["training"]) for r in units.values()}) == len(units)


def test_connected_group_overrides_distance():
    # B and C lie outside the test. C is beyond the radial guard.
    sites = {name:dict(slug="test", id=name, longitude=x, latitude=0., distance_m=d, kind="measurement")
             for name, x, d in [("A", .026, 2894.), ("B", .029, 3228.), ("C", .032, 3562.),
                                ("D", .045, 5009.), ("E", .068, 7570.)]}
    n, links = g.components(sites, [("C", "D")])
    assert n == 2 and len(links) == 3
    assert g.design(sites, 3000, "standard") == ({"E"}, {"A"}, {"C", "D"}, {"B"})


def test_placements_and_shared_localities():
    contrasts = {(r["slug"], r["variant"]):r for r in read_csv(g.OUT/"placement-tests.csv")}
    assert contrasts["el-chichon-1982", "GVP"]["lost"] == "ECB-043"
    new = contrasts["tajogaite-2021", "first-opening"]
    assert len(new["lost"].split()) == len(new["gained"].split()) == 7
    assert int(new["observed"]) == 126
    assert "S318" in new["lost"].split()
    station = next(r for r in read_csv(g.OUT/"positions.csv")
                   if r["slug"] == "tajogaite-2021" and r["id"] == "S318")
    assert float(station["distance_m"]) == pytest.approx(2999.976, abs=.001)
    assert station["within_350m_of_edge"] == "True"
    shared = [r for r in read_csv(g.OUT/"shared-coordinates.csv")
              if max(float(r[k]) for k in ("distance_m", "other_distance_m")) <= 3000]
    assert [(r["id"], r["other_id"]) for r in shared] == [("P3-L60", "P2-L21")]
    labels = Counter(r["basis"] for r in read_csv(g.OUT/"links.csv"))
    assert labels["coincident"] == 2 and labels["registered-2"] == 6


def test_reports_cannot_move_geometry_or_eligibility():
    archive = g.Archive()
    slug = "kikai-akahoya"
    before = g.read_geometry(archive, slug)
    for key in ("reported", "fitting"):
        path = archive.surveys[slug][key]
        rows = g.records(archive.data[path])
        for r in rows:
            for col in ("Thickness", "Limit_cm", "Upper_cm", "Lower_cm"):
                if r.get(col):
                    r[col] = "9999"
        archive.data[path] = g.csv_bytes(list(rows[0]), rows)
    assert before == g.read_geometry(archive, slug)
