import numpy as np
import pandas as pd
import pytest

from benchmarks import andes_calbuco_direction as direction
from benchmarks import andes_calbuco_sensitivity as sensitivity

SHEET = direction.AUDIT / "wrapped-sensitivity.csv"


def test_frozen_alternatives():
    sensitivity.run(SHEET, None, verify=True)
    rows = pd.read_csv(SHEET).set_index("scenario")
    assert len(rows) == rows.input_sha256.nunique() == 14
    assert rows.regional_numerics_passed.all() and rows.integration_passed.all()
    assert set(rows.protocol) == {"wrapped-angular-dilution-v3"}
    assert set(rows.continuation) == {"crosswind-polar"}
    assert rows.at["principal", "input_sha256"] == direction.DATA
    assert rows.at["principal", "observations"] == 205
    assert rows.at["nominal-traces", "observations"] == 214
    assert rows.at["include-flagged-ones", "observations"] == 207
    assert rows.at["without-vla-estimates", "observations"] == 202
    assert rows.median_map_km3.idxmax() == "include-flagged-ones"
    assert rows.median_map_km3.idxmin() == "nominal-traces"
    assert rows.at["nominal-traces", "junin_0.1cm_last_km"] == 350
    assert rows.at["principal", "junin_0.1cm_last_km"] == 480


def test_root_checks_refuse_antipode_and_reversal(monkeypatch):
    r = direction.DOMAIN.rho_max
    meta, _ = direction.boundary(.999999*r, 72, .5, 102., 342.)
    assert meta["n_edges"] == 2 and meta["sampled_antipode_km"] < 20.
    assert not meta["valid"]
    assert meta["enter_left"] == meta["leave_left"] == -1

    def overturned(rho, theta):
        return np.degrees(theta) % 360, np.full_like(theta, r)

    monkeypatch.setattr(direction, "directions", overturned)
    meta, _ = direction.boundary(100., 72, .5, 102., 342.)
    assert meta["winding"] == pytest.approx(1) and not meta["valid"]


def test_constant_circle_branch_cut_and_unassigned_mass(monkeypatch):
    def azimuth(rho, theta):
        bearing = (90-np.degrees(theta)) % 360
        return bearing if np.ndim(theta) == 0 else (bearing, np.full_like(theta, 1000.))

    monkeypatch.setattr(direction, "directions", azimuth)
    meta, mask = direction.boundary(100., 72, .5, 336.2, 23.4)
    assert meta["winding"] == pytest.approx(-1)
    assert meta["valid"] and meta["n_edges"] == 2
    rows = []
    for i in range(2):
        row = dict(rule=0, annulus=i, **meta)
        if i:
            row.update(valid=False, enter_fraction=-1., leave_fraction=-1.)
        for k in direction.LABELS:
            row[k+"_centre"] = 0 if i else mask.sum()
            row[k+"_total"] = len(mask)
            for cut in ("enter", "leave"):
                for side in ("a", "b"):
                    row[f"{k}_{cut}_{side}"] = 0. if i else 1.
        rows.append(row)
    parts = list(direction.partition(pd.DataFrame(rows)))
    for item in (x for x in parts if x["band"] == "all"):
        assert item["gap_km3"] == pytest.approx(47.2/5)
        assert item["other_km3"] == pytest.approx(72-47.2/5)
        assert item["unresolved_km3"] == 72
        assert item["gap_upper_fraction_all"] == pytest.approx(item["gap_fraction_all"]+.5)


def test_ring_partition_closes_signed_volume():
    meta = direction.verify(direction.OUT)
    assert (meta["rings"], meta["nodes"], meta["invalid"]) == (160, 18720, 0)
    assert meta["angle_deg"] == pytest.approx(238.9758532762)
    assert {r["id"]:r["reading"] for r in meta["archive_in_gap"]} == {
        "V-Chile_n.a.10": "unclear_thickness",
        "V-Chile_n.a.11": "unclear_thickness",
        "R-C18": "occurrence_only",
    }
    rings = pd.read_csv(direction.OUT / "rings.csv")
    assert rings.valid.all() and (rings.n_edges == 2).all()
    assert rings.sampled_antipode_km.min() > 1880
    assert rings.max_bearing_step_deg.max() < .16
    assert np.allclose(rings.winding, -1.)
    frame = pd.read_csv(direction.OUT / "partition.csv")
    assert np.allclose(frame.total_km3, frame.gap_km3+frame.other_km3+frame.unresolved_km3)
    central = frame[(frame.rule == 1) & (frame.band == "all")]
    signed = pd.read_csv(SHEET).iloc[0]
    assert list(central.target) == list(direction.LABELS)
    assert np.allclose(central.total_km3, [signed[k+"_map_km3"] for k in direction.LABELS], rtol=1.e-9)
    med = frame[(frame.rule == 1) & (frame.target == "median")].set_index("band")
    assert med.at["all", "gap_fraction_all"] == pytest.approx(0.04744931)
    assert med.at["ring-4", "fraction_all"] == pytest.approx(0.4083082)
    assert med.at["ring-4", "gap_km3"] < 0.001
    assert med.at["ring-0", "gap_km3"] > med.at["ring-0", "total_km3"]/2
    coarse = frame[(frame.rule == 0) & (frame.target == "median")].set_index("band")
    assert abs(med.at["all", "gap_km3"]-coarse.at["all", "gap_km3"]) < 6.e-5


def test_partition_radius_only_local_roundoff_is_allowed():
    import json
    import math

    raw = (direction.OUT / "direction.json").read_bytes()
    packet = json.loads(raw)

    def compare(delta, *, archived=True):
        local = json.loads(raw)
        local["annulus_edges_km"][4] += delta
        return direction.check_header(raw, local, archived=archived)

    ulp = math.ulp(packet["annulus_edges_km"][4])
    assert compare(8 * ulp) == compare(-8 * ulp) == packet
    for delta in (-9 * ulp, 9 * ulp, float("nan")):
        with pytest.raises(ValueError, match="outer survey radius"):
            compare(delta)
    with pytest.raises(ValueError, match="Changed geometry"):
        compare(ulp, archived=False)
    with pytest.raises(ValueError, match="archived directional receipt"):
        direction.check_header(raw + b" ", packet, archived=True)
    local = json.loads(raw)
    local["annulus_edges_km"][5] = math.nextafter(local["annulus_edges_km"][5], 0.)
    with pytest.raises(ValueError, match="Changed geometry"):
        direction.check_header(raw, local, archived=True)


def test_recalculated_bearings_cannot_change_gap_membership_or_metadata():
    import json

    raw = (direction.OUT / "direction.json").read_bytes()
    local = json.loads(raw)
    local["angle_deg"] += 3.e-12
    local["start_deg"] -= 3.e-12
    local["archive_in_gap"][1]["distance_km"] += 2.e-12
    with pytest.warns(RuntimeWarning, match="gap.angle_deg.*distance_km"):
        assert direction.check_header(raw, local, archived=True) == json.loads(raw)
    with pytest.raises(ValueError, match="Changed geometry"):
        direction.check_header(raw, local, archived=False)
    for key, value in (("end_deg", float("nan")), ("angle_deg", local["angle_deg"] + 1.1e-10),
                       ("start_id", "other"), ("archive_sha256", "other")):
        altered = json.loads(raw)
        altered[key] = value
        with pytest.raises(ValueError, match="Changed geometry"):
            direction.check_header(raw, altered, archived=True)
    for key, value in (("bearing_deg", 0.), ("distance_km", 1.), ("reading", "changed"), ("id", "other")):
        altered = json.loads(raw)
        altered["archive_in_gap"][0][key] = value
        with pytest.raises(ValueError, match="Changed geometry"):
            direction.check_header(raw, altered, archived=True)
    altered = json.loads(raw)
    altered["archive_in_gap"].reverse()
    with pytest.raises(ValueError, match="station order"):
        direction.check_header(raw, altered, archived=True)


def test_independent_grid_cannot_move_nodes_or_change_sector_masses():
    data = pd.read_csv(direction.OUT / "rings.csv")
    grid = data.iloc[:, :16].copy()
    direction.check_grid(data, grid)
    i = data.rho_km.idxmin()
    outer = data.rho_km.idxmax()
    for row, key, diff in [
        (i, "enter_left", 1), (i, "gap_nodes", 1), (i, "leave_fraction", .0025),
        (outer, "enter_fraction", .00001), (i, "max_bearing_step_deg", .00002),
    ]:
        bad = grid.copy()
        bad.loc[row, key] += diff
        with pytest.raises(ValueError):
            direction.check_grid(data, bad)
    # A small displacement within the geometric checks can still change a mass.
    changed = grid.copy()
    changed.loc[i, "enter_fraction"] += .0001
    heavy = data.copy()
    heavy.loc[i, "median_enter_b"] += 0.1
    heavy.loc[i, "median_centre"] += 0.1
    heavy.loc[i, "median_total"] += 0.1
    with pytest.raises(AssertionError):
        direction.check_grid(heavy, changed)
