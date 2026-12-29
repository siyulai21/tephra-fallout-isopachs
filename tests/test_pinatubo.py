"""Protect published field readings, station joins and visual verification for Pinatubo."""
import csv
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import pytest

from benchmarks.pinatubo import AUDIT, INPUT, SOURCE, products
from benchmarks.source_fixtures import plate_link


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_offshore_edition_and_archive_are_checked_without_writing(monkeypatch, tmp_path):
    from benchmarks.pinatubo import run
    from benchmarks.pinatubo_archive_review import inventory
    from benchmarks.pinatubo_offshore import INPUT as reviewed, REV, build
    from benchmarks.verify_sources import datasets, plan

    commands = [s.command for s in plan(datasets(), ["pinatubo-1991-layer-c"])]
    assert [s for s in commands if s.startswith("pinatubo")] == [
        "pinatubo", "pinatubo_offshore", "pinatubo_archive_review",
    ]
    outputs = {reviewed, *(REV / f for f in (
        "hess-decisions.csv", "localities.csv", "principal-decisions.csv", "provenance.json",
        "archive-probes.json", "marine-site-decisions.csv",
    ))}
    stale = tmp_path / "changed.csv"
    stale.write_bytes(b"old")
    monkeypatch.setattr(sys, "argv", ["check"])
    original_open = Path.open

    def read_only(path, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            pytest.fail(f"unexpected write to {path}")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only)
    actual = {**build(), **inventory()}
    assert actual.keys() == outputs
    assert len(rows(reviewed)) == 235
    run(lambda: actual, "revised evidence")
    with pytest.raises(ValueError, match="Replay differs"):
        run(lambda: {stale: b"new"}, "damaged copy")


def test_surface_form_is_a_station_record_and_dashes_are_not_calibrated():
    from benchmarks.pinatubo_offshore import INPUT as reviewed, REV, giant_box_events

    surface = rows(REV / "so95-surface.csv")
    assert len(surface) == len({r["station"] for r in surface}) == 45
    assert sum(r["ash"] == "dash" for r in surface) == 38
    assert next(r["fluff"] for r in surface if r["station"] == "17965") == "yes"
    assert {r["station"] for r in surface if r["profile_top_y"]} == {"17949", "17951", "17952", "17962"}
    events = giant_box_events()
    assert set(events) - {r["station"] for r in surface} == {"17923"}
    assert len(events) == 46 and sum(map(len, events.values())) == 47
    assert {r[0] for r in events["17953"]} == {"GIK17953-2", "GIK17953-3"}

    historical = REV / "archive-probes.json"
    assert sha256(historical.read_bytes()).hexdigest() == (
        "e2fe3de36df60df0f4390c8c711372688a0e70111157d262daaed1f225ea4890"
    )
    assert sha256(reviewed.read_bytes()).hexdigest() == (
        "2f895e0a143a0097a651cd25458059eff7c1b4e939ac70193b2b64a53ef4e8e8"
    )
    decisions = rows(REV / "marine-site-decisions.csv")
    by_id = {r["id"]: r for r in decisions}
    assert len(decisions) == len(by_id) == 151
    assert by_id.keys() == {r["id"] for r in json.loads(historical.read_bytes())["sites"]}
    assert Counter(r["reading"] for r in decisions if r["id"].startswith("SO95-")) == {
        "ash_column_dash": 37,
        "occurrence_only": 7,
        "unresolved_surface_link": 2,
    }
    assert by_id["SO95-17943"]["lon"] == "117.55333"
    assert "113.55333" in by_id["SO95-17943"]["decision"]
    for suffix in ("2", "3"):
        assert by_id["SO95-17953-" + suffix]["reading"] == "unresolved_surface_link"
    assert by_id["SO95-17954"]["reading"] == "occurrence_only"
    ledger = {r["EvidenceID"]: r for r in rows(REV / "localities.csv")}
    assert ledger["WW-17923-1"]["Thickness"] == "2.1"
    assert "zero recovery" in ledger["WW-17923-1"]["field_decision"]
    assert ledger["WW-17954-1"]["Limit_cm"] == "0.1"
    assert ledger["WW-17953-2"]["Lat"] != ledger["WW-17953-3"]["Lat"]
    for key in ("AIR-RPLL", "AIR-RPLS"):
        assert "shared" in ledger[key]["field_decision"]
    trap = ledger["WW-SCS-C"]
    assert trap["Thickness"] == "0.8" and (trap["Lon"], trap["Lat"]) == ("115.106667", "14.601667")
    assert "conditional bulk equivalent" in trap["field_decision"]
    assert "recovery loss" in trap["field_decision"]
    assert "local comparability" in ledger["W04-SO-140-25"]["field_decision"]


def test_hess_station_names_and_distances_are_separate_checks():
    from benchmarks.pinatubo_offshore import REV, _hess_positions

    groups = {r["site"]: r for r in rows(REV / "hess-decisions.csv")}
    checked = [r for r in groups.values() if r["event_separation_m"]]
    assert len(checked) == 19
    assert sum(len(r["event_separation_m"].split("|")) for r in checked) == 39
    assert {r["site"] for r in checked if r["within_printed_rounding"] == "none"} == {
        "3", "5", "7", "13", "20", "22", "26", "29",
    }
    assert groups["5"]["event_separation_m"] == "GIK18452-1=132|GIK18452-2=184"
    assert "outside" in groups["5"]["qualification"]
    assert groups["26"]["event_separation_m"] == "SO132_12A-1=123"
    assert groups["28"]["within_printed_rounding"].split("|") == [
        "SO132_15-1", "SO132_15-2", "GIK18431-1", "GIK18432-1",
    ]
    assert groups["29"]["event_separation_m"] == "SO132_16-1=167|SO132_16-2=1660"
    # Straddle the latitude tolerance of 0.0503′ by one last place.
    h = dict(groups["20"], lat_deg_min_n="14°00.4", lon_deg_min_e="114°00.0")
    events = {"SO132_5": [
        dict(event="A", longitude="114.00000", latitude="14.00583"),
        dict(event="B", longitude="114.00000", latitude="14.00582"),
    ]}
    # 0.4 - 60 * 0.00583 = 0.0502 arcmin.
    assert _hess_positions(h, events)[1] == "A"


def test_early_open_marks_and_remaining_registered_boxes_cannot_be_equated():
    from benchmarks.pinatubo_archive_review import survey_check

    result = survey_check()
    east, west = result["register"], result["western"]
    for scenario in (east, west):
        assert (scenario["southern_marks"], scenario["southern_boxes"]) == (9, 8)
        assert scenario["shortest_crossing_km"] == pytest.approx(scenario["required_37_km"])
    assert east["within_15"] == west["within_15"] == 27
    assert (east["within_41"], west["within_41"]) == (36, 35)
    assert east["required_36_km"] == pytest.approx(31.789, abs=0.001)
    assert west["required_36_km"] == pytest.approx(148.271, abs=0.001)
    assert east["required_37_km"] == west["required_37_km"] == pytest.approx(610.926, abs=0.001)
    assert (east["nearest_16"], west["nearest_16"]) == ("GIK17943-1", "GIK17936-1")
    assert east["nearest_16_km"] < 18 and west["nearest_16_km"] > 55
    assert west["lower_bound_36_km"] == pytest.approx(65.698, abs=0.001)
    assert west["possible_pairs_at_50"] < 36 <= east["possible_pairs_at_50"]


def test_necessary_distance_condition_allows_rotation_permutation_and_one_outlier_per_list():
    import numpy as np
    from benchmarks.pinatubo_archive_review import _capacity, _one_omission, _required

    a = np.array([[179, 5], [-179, 4], [0, -10], [170, 39], [176, -45]])
    b = np.array([[-160, 39], [-151, 5], [1, 75], [-154, -45], [-149, 4]])
    cost = _one_omission(a, b)
    assert np.max(cost[[0, 1, 3, 4], [1, 4, 0, 3]]) < 1e-8
    assert _capacity(cost, 1e-8) == 4
    # Three rows have a near neighbour, but two compete for the same box.
    cost = np.array([[0, 3, 3], [0, 2, 3], [3, 0, 0]])
    assert _capacity(cost, 1) == 2
    assert _required(cost, 3) == 2
    with pytest.raises(ValueError, match="matching"):
        _required(cost, 4)


def test_schematic_scaling_is_an_assumption_for_inventory_ceilings():
    import math
    from benchmarks.pinatubo_offshore import profile_check

    checked = profile_check()
    assert {s: v["band_y"] for s, v in checked.items()} == {
        "17949": (909, 918),
        "17951": (914, 922),
        "17952": (930, 942),
        "17962": (329, 342),
    }
    assert all(v["band_cm"][0] <= v["redox_cm"] <= v["band_cm"][1] for v in checked.values())
    assert {s for s, v in checked.items() if v["redox_cm"] > v["redox_pick_max_cm"]} == {"17949", "17952"}
    assert {s: math.ceil(v["anchored_cm"]) for s, v in checked.items()} == {
        "17949": 28,
        "17951": 44,
        "17952": 39,
        "17962": 20,
    }


def test_input_replays_from_original_readings_and_units():
    for path, content in products().items():
        assert content == path.read_bytes()
    accepted = rows(INPUT)
    assert Counter(r["Kind"] for r in accepted) == {"measurement": 150, "lower_limit": 28, "upper_limit": 30}
    records = {r["EvidenceID"]: r for r in accepted}
    assert len(records) == len({(r["Lon"], r["Lat"]) for r in accepted}) == 208
    core = records["S99-SO-114-23"]
    assert (core["Lon"], core["Lat"], core["Thickness"]) == ("117.74", "14.07", "1.0")
    assert "S99-SO-114-6" not in records
    assert records["K-03"]["Limit_cm"] == "2.0"
    for key, thickness in {"K-07": "8.5", "K-34": "20.0", "K-52": "4.0"}.items():
        assert (records[key]["Kind"], records[key]["Thickness"]) == ("measurement", thickness)
    assert (records["K-23"]["Kind"], records["K-23"]["Limit_cm"]) == ("lower_limit", "5.8")
    assert records["H01-14"]["Kind"] == "upper_limit"
    assert float(records["H01-14"]["Limit_cm"]) == 2
    assert records["W04-SO-140-03"]["Thickness"] == "0.7"
    assert {"H01-03", "WW-SCS-C", "P7-028", "P7-056", "P7-064", "P7-080", "P7-156", "P7-170"}.isdisjoint(records)
    assert (records["P7-066"]["Kind"], records["P7-066"]["Limit_cm"]) == ("upper_limit", "25.0")
    assert (records["P7-048"]["Kind"], records["P7-048"]["Limit_cm"]) == ("lower_limit", "14.0")
    assert (records["P7-172"]["Kind"], records["P7-172"]["Limit_cm"]) == ("upper_limit", "9.5")
    assert records["P7-101"]["Thickness"] == "15.0" and records["P7-148"]["Thickness"] == "5.1"
    ledger = rows(AUDIT / "full-evidence.csv")
    assert len(ledger) == len({r["evidence_id"] for r in ledger}) == 464
    fitted = {r["evidence_id"]: int(r["accepted_csv_row"]) for r in ledger if r["accepted_csv_row"]}
    assert fitted == {r["EvidenceID"]: i for i, r in enumerate(accepted, 2)}
    from PIL import Image

    with Image.open(AUDIT / "coverage.png") as figure:
        coverage = json.loads(figure.info["Description"])
    assert coverage == {"input_sha256":sha256(INPUT.read_bytes()).hexdigest(), "observations":208,
                        "group_counts":{"Terrestrial surveys":172, "Marine cores":34, "Airfield limits":2}}
    sheets = rows(AUDIT / "reading-index.csv")
    assert {r["evidence_id"] for r in sheets} >= {key for key in records if key.startswith(("P2-", "K-", "P7-"))}
    assert all((AUDIT / r["sheet"]).is_file() for r in sheets)
    for site in sheets:
        if site["evidence_id"] in records:
            accepted_row = records[site["evidence_id"]]
            assert float(site["longitude_e"]) == float(accepted_row["Lon"])
            assert float(site["latitude_n"]) == float(accepted_row["Lat"])
    assert (AUDIT / "visual/coordinate-check.png").is_file()


def test_visual_review_replays_the_field_labels_and_empty_sites():
    history = AUDIT / "history"
    before = {r["EvidenceID"]: r for r in rows(history / "before-figure-7-review.csv")}
    after = {r["EvidenceID"]: r for r in rows(INPUT)}
    review = rows(AUDIT / "paladio-figure-7-review.csv")
    original = {r["id"]: r for r in rows(history / "original-figure-7-transcription.csv")}
    current = {r["id"]: r for r in rows(SOURCE / "paladio-figure-7.csv")}
    assert len(review) == len({r["evidence_id"] for r in review}) == 32
    assert before.keys() <= after.keys()
    assert {k for k in before if before[k] != after[k]} == {"P7-072", "P7-074"}
    additions = {r["evidence_id"] for r in review if r["model_kind"] and r["evidence_id"] not in before}
    assert len(additions) == 14 and additions == after.keys() - before.keys()
    for r in review:
        key = r["evidence_id"]
        assert r["curator_reading"]
        assert (r["previous_reading_cm"], r["previous_mark"]) == (original[key]["reading_cm"], original[key]["mark"])
        assert (r["reviewed_reading_cm"], r["reviewed_mark"]) == (current[key]["reading_cm"], current[key]["mark"])
        assert (r["source_x"], r["source_y"]) == (current[key]["x"], current[key]["y"])
        if r["model_kind"]:
            assert (r["model_kind"], r["model_value_cm"]) == (after[key]["Kind"], after[key]["Thickness"] or after[key]["Limit_cm"])
        else:
            assert key not in after


def test_numbered_full_maps_locate_every_reading_card_on_the_original_pixels():
    import numpy as np
    from PIL import Image

    guide = (AUDIT / "VISUAL-CHECK.md").read_text()
    cards = rows(AUDIT / "reading-index.csv")
    teal = (0, 85, 103)
    figures = [
        ("koyaguchi-figure-3", "K3", [f"K-{i:02d}" for i in range(1, 53)], ["C1", "C2"]),
        ("paladio-figure-7", "P7", [f"P7-{i:03d}" for i in range(1, 173)], ["Figure 7"]),
    ]
    for stem, tag, ids, names in figures:
        image_path = f"visual/{stem}-numbered.png"
        assert f"]({plate_link(AUDIT, image_path)})" in guide
        index = {r["evidence_id"]: r for r in cards if r["source"] == tag}
        assert set(index) == set(ids)
        with Image.open(AUDIT / image_path) as image, Image.open(SOURCE / (stem + ".gif")) as source:
            meta = json.loads(image.info["Description"])
            assert meta["source"] == stem + ".gif"
            assert meta["source_sha256"] == sha256((SOURCE / meta["source"]).read_bytes()).hexdigest()
            assert meta["source_size"] == list(source.size)
            assert [p["name"] for p in meta["panels"]] == names
            original = np.asarray(source.convert("RGB"))
            scale = meta["scale"]
            previous_stop = 0
            for number, panel in enumerate(meta["panels"], 1):
                start, stop = panel["source_y"]
                assert start == previous_stop
                previous_stop = stop
                left, top, right, bottom = panel["frame"]
                ox, oy = panel["paste_origin"]
                assert 0 <= ox and ox + source.width * scale <= image.width
                assert 0 <= oy and oy + (stop - start) * scale <= image.height
                assert [e["id"] for e in panel["entries"]] == ids
                for entry in panel["entries"]:
                    key = entry["id"]
                    card = index[key]
                    x, y = entry["pixel"]
                    assert (x, y) == (int(card[f"x{number}"]), int(card[f"y{number}"]))
                    assert left <= x < right and top <= y < bottom and start <= y < stop
                    col = (x - left) * meta["columns"] // (right - left)
                    row = (y - top) * meta["rows"] // (bottom - top) + 1
                    assert entry["square"] == chr(65 + col) + str(row)
                    line, = [line for line in guide.splitlines() if line.startswith("| [")
                             and f'({card["sheet"]})' in line and f"{key} **" in line]
                    assert entry["square"] in line.split(f"{key} **", 1)[1].split("**", 1)[0]
                    cx, cy = ox + x*scale + scale//2, oy + (y-start)*scale + scale//2
                    assert image.getpixel((cx, cy)) == tuple(original[y, x])
                    for sign in (-1, 1):
                        assert any(image.getpixel((cx + sign*dx, cy + dy)) == teal
                                   for dx in range(1, 4*scale+1) for dy in (-1, 0, 1)), key
                    x0, y0, x1, y1 = entry["badge"]
                    assert (original[y0:y1+1, x0:x1+1].max(axis=2) >= 185).all(), key
            assert previous_stop == source.height


def test_preserved_sources_and_marine_station_matches():
    manifest = json.loads((SOURCE / "sources.json").read_text())
    for entry in manifest["sources"]:
        if entry.get("stored") and entry["source_sha256"]:
            path = SOURCE / entry["stored"]
            raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
            assert len(raw) == entry["source_bytes"]
            assert sha256(raw).hexdigest() == entry["source_sha256"]
    for name, identity in manifest["transcripts"].items():
        assert sha256((SOURCE / name).read_bytes()).hexdigest() == identity
    events = {r["event"]: r for r in rows(SOURCE / "pangaea-coring-events.csv")}
    beds = rows(SOURCE / "wiesner-2004-table-1.csv")
    assert len(beds) == 11
    for bed in beds:
        event = events[bed["coordinate_event"]]
        for field in ("longitude", "latitude"):
            assert float(bed[field]) == float(event[field])
        if bed["unit_i_mm"]:
            assert int(bed["unit_i_mm"]) + int(bed["unit_ii_mm"]) == int(bed["bulk_mm"])

    probes = json.loads((AUDIT / "archive-probes.json").read_text())
    assert len(probes["sites"]) == len({site["id"] for site in probes["sites"]}) == 102
    assert not probes["scenarios"]
    assert all(site["reported_fallout_limit_cm"] is None for site in probes["sites"])
    inventory = {row["evidence_id"] for row in rows(AUDIT / "full-evidence.csv")}
    assert {site["id"] for site in probes["sites"]} <= inventory

def test_other_fall_layers_and_cruise_chart_are_separately_traceable():
    from benchmarks.pinatubo_evidence import cruise_registration
    from benchmarks.pinatubo_phases import inventory

    supplemental = inventory()
    index = rows(AUDIT / "other-phases/readings.csv")
    assert len(index) == len(supplemental) == 366
    assert len({r["evidence_id"] for r in index}) == len(index)
    assert {r["evidence_id"] for r in supplemental}.isdisjoint(r["EvidenceID"] for r in rows(INPUT))
    assert all((AUDIT / "other-phases" / r["sheet"]).is_file() for r in index)
    assert all(float(r["single_positive_cm"]) > 0 for r in index if r["single_positive_cm"])
    assert all(r["review"] == "positive point reading" for r in index if r["single_positive_cm"])
    assert len(cruise_registration()) == 15
    assert {r["evidence_id"]: r["reported_or_candidate"] for r in index}["P6-068"] == "23"


def test_paired_plot_coordinates_preserve_the_51_sublayer_readings():
    original = {r["EvidenceID"]: r for r in rows(INPUT)}
    alternate = {r["EvidenceID"]: r for r in rows(AUDIT / "visual/c2-positions.csv")}
    pairs = {r["evidence_id"]: r for r in rows(AUDIT / "visual/paired-coordinates.csv")}
    assert original.keys() == alternate.keys()
    changed = set()
    for key, before in original.items():
        after = alternate[key]
        if (before["Lon"], before["Lat"]) != (after["Lon"], after["Lat"]):
            changed.add(key)
        assert all(before[field] == after[field] for field in before if field not in ("Lon", "Lat"))
    assert len(pairs) == 51 and changed == set(pairs)
    for key, pair in pairs.items():
        assert (float(alternate[key]["Lon"]), float(alternate[key]["Lat"])) == (
            float(pair["c2_lon"]), float(pair["c2_lat"])
        )
    assert (pairs["K-03"]["c2_x"], pairs["K-03"]["c2_y"]) == ("302", "458")
    assert (pairs["K-03"]["c2_lon"], pairs["K-03"]["c2_lat"]) == ("120.580682", "15.339644")


def test_marine_masks_preserve_qualifiers_and_the_common_continuation_control():
    import math

    import numpy as np
    from benchmarks.wrapped_angular import pinatubo_marine as m

    site = m.survey()
    full = m.training(site, "F")
    assert m.survey_hash(full) == m.survey_hash(site.data)
    assert len(m.CASES) == len(set(m.CASES)) == 29
    assert (len(m.training(site, "L").xy), len(m.training(site, "K").xy)) == (192, 233)
    for mask, key in enumerate(m.SETS):
        q = m.training(site, key)
        omitted = {site.identifiers[label] for i, label in enumerate(m.POINTS) if not mask & (1 << i)}
        assert set(full.row_ids) - set(q.row_ids) == omitted
        assert len(q.xy) == 231 + mask.bit_count()
    control = m.training(site, "N")
    assert m.survey_hash(control) == m.survey_hash(m.training(site, "P"))
    assert set(full.row_ids) - set(control.row_ids) == {233, 234, 235, 236}
    j = site.mask(m.CAPS)
    for k in ("B", "Z"):
        q = m.training(site, k)
        assert q.censored[j].all() and not q.lower_censored[j].any()
        assert m.survey_hash(q.subset(~j)) == m.survey_hash(control)
        for label, (_, cm) in m.CAPS.items():
            assert q.log_value[site.mask([label])].item() == pytest.approx(80 if k == "Z" else math.log(cm))

    k47 = site.mask(["W09-47"])
    base = m.training(site, "s11")
    for k in m.RESPONSE:
        new = m.training(site, k)
        assert m.survey_hash(new.subset(~k47)) == m.survey_hash(base)
        assert new.censored[k47].item() == (k in "UJ")
        assert not new.lower_censored[k47].item()
        assert math.exp(new.log_value[k47].item()) == pytest.approx(2 if k in "TJ" else 1.5)
        assert np.exp(new.log_sd[k47]).item() == pytest.approx(dict(V=1.5, W=2).get(k, 1))
    assert m.survey_hash(m.training(site, "F")) == m.survey_hash(full)
    with pytest.raises(ValueError, match="Unknown comparison"):
        m.training(site, "s15")


def test_marine_allocation_agrees_with_each_entry_order():
    from itertools import permutations
    from math import fsum, log

    from benchmarks.wrapped_angular import pinatubo_marine as m

    # With interaction terms, comparing each row to a full survey need not be additive.
    volumes = {k: 1.0 + (i % 7) ** 2 for i, k in enumerate(m.SETS)}
    result = m.allocation(volumes)
    for key in m.POINTS:
        pairs = []
        for order in permutations(m.POINTS):
            i = order.index(key)
            a, b = [sum(1 << m.POINTS.index(p) for p in order[:j]) for j in (i, i + 1)]
            pairs.append((volumes[m.SETS[a]], volumes[m.SETS[b]]))
        assert result[key]["mean_km3"] == pytest.approx(fsum(y - x for x, y in pairs) / 24)
        assert result[key]["mean_log_ratio"] == pytest.approx(fsum(log(y / x) for x, y in pairs) / 24)
    volumes["D"] = 0
    with pytest.raises(ValueError, match="positive"):
        m.allocation(volumes)


def test_marine_grid_metrics_distinguish_mass_scale_from_spatial_change():
    import numpy as np
    from benchmarks.wrapped_angular import pinatubo_marine as m

    grid = np.arange(1.0, 31.0).reshape(3, 5, 2)
    a = m.contrast(grid * 2, grid)
    np.testing.assert_allclose(a["tv"], 0)
    np.testing.assert_allclose(a["overlap"], 0.5)
    assert a["median_absolute_km3"] == sum(a["median_change_km3"])
    b = m.contrast(grid, grid[:, ::-1])
    np.testing.assert_allclose(b["ratio"], 1)
    assert b["median_absolute_km3"] > 0 and min(b["tv"]) > 0
    assert sum(b["median_change_km3"]) == 0
    with pytest.raises(ValueError):
        m.contrast(grid, grid[:2])


def test_marine_archive_separates_bed_exceedance_map_median_and_volume_tail():
    import copy
    from benchmarks.wrapped_angular import pinatubo_marine as m

    site = m.survey()
    summary = json.loads(m.REFERENCE_FILE.read_bytes())
    evidence = m.validate(summary, site)
    assert summary["targets"] == 174 and m.ranks(16384)[1] == (16056, 16713)
    assert m.ranks(65536)[0] == (3074, 3485)
    tails = evidence["upper_bounds"]["N"]
    assert 0 < tails["primary"] < 1e-21 < 1e-13 < tails["bed"] < 1.4e-13
    assert evidence["increments"]["W09-47"]["mean_km3"] == pytest.approx(0.41087, abs=1e-5)
    assert evidence["increments"]["W09-33"]["positive"] == 8
    full, land = [summary["cases"][k] for k in "FL"]
    assert land["quartile_maps_km3"][1] < full["quartile_maps_km3"][1]
    assert sum(land["mean_bands_km3"]) > sum(full["mean_bands_km3"])
    lo, mid, hi = evidence["joint_ratio_to_F"]["L"]
    assert lo[1] < mid[0] and mid[1] < 0.4 and hi[0] > 1.2
    assert max(summary["comparisons"]["F/Z"]["tv"]) < 1e-11
    broken = copy.deepcopy(summary)
    broken["cases"]["J"]["mask_digest"] = full["mask_digest"]
    with pytest.raises(ValueError, match="Observation mask"):
        m.validate(broken, site)
    broken = copy.deepcopy(summary)
    broken["cases"]["D"]["joint"]["rank_bounds_km3"][1][1] = 0.0
    with pytest.raises(ValueError, match="Rank envelope"):
        m.validate(broken, site)
