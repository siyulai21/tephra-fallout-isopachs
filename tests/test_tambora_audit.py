"""Protect distinct evidence classes and replay the registered Tambora contrasts offline."""

from decimal import Decimal
from fractions import Fraction
import io
import json
import math
import shutil

import pytest

from benchmarks import tambora_archive as archive
from benchmarks.wrapped_angular import tambora_effects as study, tambora_numeric as numeric
from benchmarks.verify_sources import plan, datasets


def rows(name):
    return archive.rows(archive.SOURCE / name)


def test_exact_sources_and_station_crosswalk():
    archive.verify_inputs()
    derived = archive.build()
    assert len(derived["supplied-crosswalk.csv"]) == 40
    assert len(derived["snellius.csv"]) == 23
    for name, table in derived.items():
        assert archive.encode(table) == (archive.AUDIT / name).read_bytes()
    records = study.read(archive.AUDIT / "supplied-crosswalk.csv")
    mapped = {int(r["supplied_line"]): r for r in records if r["supplied_line"]}
    assert sorted(mapped) == list(range(2, 30))
    assert [(k, r["location"], r["difference"]) for k, r in mapped.items() if r["difference"]] == [
        (22, "T84-27", "Lon"),
        (24, "167", "Lat"),
        (27, "Ternate", "Thickness"),
    ]
    assert [mapped[k]["support"] for k in (22, 24, 27, 28, 29)] == [
        "later_marine_compilation",
        "marine_equivalent",
        "non_detection_unquantified",
        "excluded_pseudo",
        "excluded_pseudo",
    ]
    assert mapped[27]["compiled_cm"] == "0" and mapped[27]["supplied_cm"] == "0.01"
    assert 68.56 < float(mapped[24]["offset_km"]) < 68.58
    assert 110.98 < float(mapped[22]["offset_km"]) < 111
    original = rows("KS2014-T1.csv")
    original[1]["compiled_cm"] = "121"
    with pytest.raises(ValueError, match="differences"):
        archive.crosswalk(original, archive.rows(archive.INPUT))


def test_optional_external_sources_never_required_and_checked_if_present(tmp_path):
    archive.verify_inputs(external=tmp_path)
    (tmp_path / "E1816b").write_bytes(b"not the original volume")
    with pytest.raises(ValueError, match="E1816b"):
        archive.verify_inputs(external=tmp_path)


def test_interpolation_and_midnight_from_the_printed_log():
    log = {r["station"]: r for r in rows("snellius-positions.csv")}
    assert archive.elapsed("21:12", "24:00") == 168
    assert archive.elapsed("20:50", "04:15") == 445
    with pytest.raises(ValueError, match="time"):
        archive.elapsed("20:50", "24:05")
    assert archive.position(log["317a"])[1:] == (None, None, None, None)
    wire = archive.position(log["167"])[2]
    lon = 118 + (Fraction(543, 10) + Fraction(32, 360) * Fraction(21, 10)) / 60
    assert wire == pytest.approx((float(lon), -7.825), abs=2e-13)
    with pytest.raises(ValueError, match="outside"):
        archive.position(dict(log["173"], wire_time="00:01"))
    with pytest.raises(ValueError, match="degrees"):
        archive.position(dict(log["180"], begin_min_E="60.0"))


def test_ash_percentages_are_not_all_bed_measurements():
    data = study.read(archive.AUDIT / "snellius.csv")
    k = {r["station"]: r for r in data}
    assert {r["station"] for r in data if r["evidence"] == "bed"} == {"174"}
    assert {r["station"] for r in data if r["evidence"] == "equivalent"} == {
        "167",
        "172",
        "173",
        "175",
        "179",
        "180",
    }
    assert [k[i]["reported_ash_cm"] for i in ("174", "175", "179")] == ["3"] * 3
    assert k["167"]["calculated_equivalent_cm"] == "23.20"
    assert k["172"]["recovery"] == k["173"]["recovery"] == "incomplete"
    assert not any(k[i]["reported_ash_cm"] for i in ("170", "171", "182l", "197"))
    reg = rows("snellius-sediments.csv")
    next(r for r in reg if r["station"] == "180")["ash_fraction"] = "0.30"
    with pytest.raises(ValueError):
        archive.station_table(rows("KS2014-T1.csv"), rows("snellius-positions.csv"), reg)


def test_binary_evidence_and_independent_projection():
    text = (study.OUT / "numeric.csv").read_text()
    points = numeric.table(io.StringIO(text))
    assert len(points) == 40
    assert len(numeric.check(study.OUT, text)) == 25
    with pytest.raises(ValueError, match="projected"):
        numeric.table(io.StringIO(text.replace("15.42373", "15.42374", 1)))
    with pytest.raises(ValueError, match="changed depth"):
        numeric.check(study.OUT, text.replace("4.78749", "4.78750", 1))
    with pytest.raises(ValueError, match="identity mismatch"):
        numeric.check(study.OUT, text.replace("15.4237328439813", "15.4237328439814", 1))


def test_archived_experiment():
    fits = study.fits(study.OUT)
    assert len(fits) == 25
    assert min(v["n"] for v in fits.values()) == 16
    assert max(v["refinement"] for v in fits.values()) < 2.5e-7
    for filename, raw in study.results(fits).items():
        assert (study.OUT / filename).read_bytes() == raw
    assert fits["reduced-T84-27"]["volume_km3"] > fits["factorial-14"]["volume_km3"]
    assert fits["original-T84-27"]["volume_km3"] < fits["factorial-00"]["volume_km3"]
    assert fits["snellius-wire_no180"]["volume_km3"] / fits["snellius-wire"]["volume_km3"] == pytest.approx(
        0.875001, abs=1e-7
    )
    commands = {c.command for c in plan(datasets(), ["tambora"])}
    assert {"minimum_fit_inputs", "tambora_archive --verify", "tambora_readings",
            "tambora_marine", "tambora_land", "tambora_trenches"} <= commands
    assert not any(command.startswith("wrapped_angular.") for command in commands)


@pytest.mark.parametrize("defect", ["inclusion", "coordinate", "fit", "omission", "code"])
def test_bad_design_and_checkpoint_stop_replay(tmp_path, defect):
    root = tmp_path / "legacy"
    shutil.copytree(study.OUT, root)
    if defect in {"inclusion", "coordinate"}:
        path = root / "conditions.csv"
        record = study.read(path)
        record[3]["included" if defect == "inclusion" else "lon"] = (
            "False" if defect == "inclusion" else "120"
        )
        path.write_bytes(archive.encode(record))
    if defect == "fit":
        path = next((root / "checkpoints").glob("*.json"))
        packet = json.loads(path.read_bytes())
        packet["data"]["volume_km3"] *= 1.02
        path.write_text(json.dumps(packet))
    if defect == "omission":
        path = root / "surveys.csv"
        path.write_bytes(archive.encode(study.read(path)[1:]))
    if defect == "code":
        path = root / "experiment.json"
        packet = json.loads(path.read_bytes())
        packet["code"]["tampered.py"] = "0" * 64
        path.write_text(json.dumps(packet))
    with pytest.raises(ValueError):
        study.fits(root)


def test_two_factor_interaction_split_exactly_and_dummy_switch_has_no_effect():
    v = [
        math.exp(0.1 * (i & 1) - 0.6 * bool(i & 2) + 0.8 * ((i & 3) == 3) + 0.3 * bool(i & 8))
        for i in range(16)
    ]
    steps, effects = study.decompose(v)
    assert len(steps) == 96
    assert [r["mean_ln"] for r in effects] == pytest.approx([0.5, -0.2, 0, 0.3], abs=1e-14)
    assert effects[1]["orders_positive"] == effects[1]["orders_negative"] == 12
    assert effects[2]["orders_positive"] == effects[2]["orders_negative"] == 0
    with pytest.raises(ValueError):
        study.decompose([0] + v[1:])


def test_distinction_between_textual_witnesses_and_geographic_sites():
    from benchmarks import tambora_readings as history

    rows_out = history.checks()
    assert archive.encode(rows_out) == (archive.AUDIT / "conversions.csv").read_bytes()
    sources = {r["id"]: r for r in rows_out}
    assert {r["id"] for r in rows_out if r["candidate"]} == {
        "H07",
        "H11",
        "H12",
        "H13",
        "H14",
        "H17",
        "H20",
        "H24",
    }
    assert sources["H07"]["nominal_first_cm"] == "20.32"
    assert sources["H07"]["nominal_second_cm"] == "25.40"
    assert sources["H17"]["form"] == "relative_upper"
    assert sources["H20"]["nominal_first_cm"] == "9.5250"
    assert sources["H25"]["partial_kg_m2"] == "0.436062823"
    assert not any(
        r["nominal_first_cm"]
        for r in rows_out
        if r["form"] in {"occurrence", "sound", "non_detection", "symbol", "partial_mass"}
    )
    assert sources["H26"]["location"] == "Moressa" and not sources["H26"]["candidate"]
    decisions = archive.rows(archive.AUDIT / "decisions.csv")
    next(d for d in decisions if d["location"] == "Bima")["primary_reading"] = "H22"
    with pytest.raises(ValueError, match="candidate"):
        history.screen(rows("historical.csv"), decisions)


def test_strict_separation_of_radius_and_net_change():
    data = study.fits(study.OUT)
    rows0 = study.partitions(data)
    assert rows0[0]["outside_over_net"] == pytest.approx(0.68657116, abs=1e-8)
    assert rows0[2]["change_km3"] < 0 < rows0[2]["outside_change_km3"]
    for r in rows0:
        assert r["inside_change_km3"] + r["outside_change_km3"] == pytest.approx(r["change_km3"])
    data["snellius-wire"]["last_km"] += 1.0
    with pytest.raises(ValueError, match="outer radii"):
        study.partitions(data)
    assert all(
        r["ternate_omission_if_dust_in_pct"] < 2 and 10 < r["ternate_omission_if_dust_out_pct"]
        for r in study.interactions(data)
    )


SEQUENCE = archive.AUDIT / "sequence"


def test_sequence_stations_units_and_qualifiers():
    from benchmarks.verify_sources import check_source_files

    record, = [r for r in datasets() if r["slug"] == "tambora"]
    audit = json.loads((SEQUENCE / "provenance.json").read_bytes())
    assert len(audit["files"]) == 10 and record["phases_file"] in audit["files"] and "fitting_sha256" in audit
    check_source_files(record)
    ledger = archive.rows(SEQUENCE / "localities.csv")
    other = json.loads((SEQUENCE / "archive-sites.json").read_bytes())["sites"]
    residuals = archive.rows(SEQUENCE / "residuals.csv")
    symbols = archive.rows(archive.SOURCE / "phase-symbols.csv")
    labels = archive.rows(archive.SOURCE / "phase-labels.csv")
    register = archive.rows(SEQUENCE / "phase-register.csv")
    assert len(symbols) == len(register) == len({r["id"] for r in register}) == 62
    assert [r["station"] for r in symbols] == [r["id"] for r in register]
    assert len(labels) == 122 and len(ledger) == 75 and len(other) == 59
    terms = {r["station"]: {} for r in symbols}
    for unit, fig, scale, n in [("F1", "3", "mm", 22), ("F2", "6", "cm", 28),
                               ("F3", "8", "mm", 35), ("F4", "9", "cm", 37)]:
        readings = [r for r in labels if r["unit"] == unit]
        assert len(readings) == len({r["station"] for r in readings}) == n
        for r in readings:
            assert (r["figure"], r["scale"]) == (fig, scale)
            terms[r["station"]][unit+"_"+scale] = r["raw"]
    assert terms["SC03"]["F1_mm"] == "0" and terms["SC10"]["F1_mm"] == "<1"
    assert not terms["SC34"] and sum(r["first_pick"] != r["station"] for r in labels) == 4
    sites = {r["id"]: r for r in ledger}
    assert len(sites) == 75 and sum(bool(v) for v in terms.values()) == 50
    for row in register:
        key = row["id"]
        assert terms[key] == {k: v for k, v in row.items() if k.startswith("F") and v}
        if not terms[key]:
            assert key not in sites and row["map_min_cm"] == row["adopted_min_cm"] == ""
            continue
        minimum = sum(Decimal(v) / (10 if k.endswith("_mm") else 1)
                      for k, v in terms[key].items() if v != "<1")
        assert Decimal(row["map_min_cm"]) == minimum
        adopted = {"SC01": minimum + 3 + 17, "SC24": round(60*(1041-400)/(1043-207))}.get(key, minimum)
        assert Decimal(row["adopted_min_cm"]) == Decimal(sites[key]["cm"]) == adopted
    report = archive.rows(archive.ROOT / "data" / record["reported_file"])
    for r, obs in zip(ledger, report, strict=True):
        depth = {"measurement": "Thickness", "lower_limit": "Limit_cm", "interval": "Lower_cm"}[r["kind"]]
        assert [r[k] for k in ("id", "site", "longitude", "latitude", "kind", "cm", "upper_cm", "reference")] == [
            obs[k] for k in ("EvidenceID", "Site", "Lon", "Lat", "Kind", depth, "Upper_cm", "Reference")]
    assert {r["id"] for r in other}.isdisjoint(sites)
    assert {k: float(sites[k]["cm"]) for k in ("SC01", "SC24", "GULLY", "SU-1B", "GeoB10065-7")} == {
        "SC01": 26.8, "SC24": 46, "GULLY": 44, "SU-1B": 60, "GeoB10065-7": 3}
    assert sites["T84-27"]["longitude"] == "117.800000"
    assert sites["H07"]["kind"] == "interval" and sites["H07"]["upper_cm"] == "25.40"
    assert sites["GR"]["kind"] == "lower_limit"
    assert "Ternate" in {r["name"] for r in other} and "SN-174" not in sites
    assert len([r for r in residuals if r["use"] == "check"]) == 15
    assert max(float(r["metres"]) for r in residuals if r["use"] == "check") < 900


def test_tambora_companion_preserves_map_limits_and_disjoint_sections():
    from benchmarks.tambora_readings import COMPANION, phase_observations

    assert phase_observations() == COMPANION.read_bytes()
    observations = archive.rows(COMPANION)
    beds = {r["EvidenceID"]: r for r in observations}
    assert len(beds) == len(observations) == 161
    assert len({(r["Lon"], r["Lat"]) for r in observations}) == 80
    assert not any(r["SequenceScope"] == "cumulative_all" for r in observations)
    for label in rows("phase-labels.csv"):
        station, unit, raw = label["station"], label["unit"], label["raw"]
        key = f"{station}-{unit}"
        if raw == "0":
            assert key == "SC03-F1" and key not in beds
            continue
        r = beds[key]
        assert r["SectionID"] == station
        if raw.startswith("<"):
            assert (key, r["Kind"], r["Limit_cm"], r["Thickness"]) == ("SC10-F1", "upper_limit", "0.1", "")
        else:
            assert Decimal(r["Thickness"]) == Decimal(raw) / (10 if unit in ("F1", "F3") else 1)
    for sid, depths in (("SC01", "0.8 2.5 3.5 20"), ("SC24", "5 11 4 26"),
                        ("GULLY", "5 16 3 20"), ("T7S1", "2 16 6")):
        assert [Decimal(r["Thickness"]) for r in observations if r["SectionID"] == sid] == [
            Decimal(d) for d in depths.split()]
    assert beds["SU-1B"]["Phases"].endswith("+SU_F5")
    assert beds["SANG-F6"]["Thickness"] == "1"
    assert beds["TB141/142"]["Thickness"] == "20.5"
    assert beds["TB141/142"]["PhaseAttribution"] == "ambiguous"
    for sid in ("TB-080", "TB-093", "TB-108", "H07", "GR", "T84-27", "GeoB10065-7"):
        assert beds[sid]["SequenceScope"] == "undifferentiated_distal"
    assert (beds["H07"]["Lower_cm"], beds["H07"]["Upper_cm"]) == ("20.32", "25.40")
    assert beds["GR"]["ThicknessCompleteness"] == "minimum"


def test_station_overlays_close_against_both_primary_tables():
    from collections import defaultdict
    from benchmarks.tambora_readings import COMPANION, plate_offsets

    groups = defaultdict(list)
    for row in archive.rows(COMPANION):
        groups[row["SectionID"]].append(row)
    assert len(groups) == 81
    root = archive.ROOT / "data/inputs"
    reported, fitted = [{r["EvidenceID"]: r for r in archive.rows(root / f"tambora-1815-{name}.csv")}
                        for name in ("reported", "fitting")]
    assert len(reported) == len(fitted) == 75
    assert groups.keys() - reported.keys() == {"TB-080", "TB-093", "TB-108", "TB141/142", "SANG-F6", "T7S1"}
    mapped = [sid for sid in reported if sid.startswith("SC")]
    assert len(mapped) == 50 and sum(len(groups[s]) > 1 for s in mapped) == 39
    for sid in mapped:
        beds = groups[sid]
        assert len({b["Phases"] for b in beds}) == len(beds)
        assert {b["SectionCompleteness"] for b in beds} == {"partial"}
        assert {(b["Lon"], b["Lat"]) for b in beds} == {(reported[sid]["Lon"], reported[sid]["Lat"])}
        # SC10's F1 ceiling supplies neither a positive increment nor an event maximum.
        total = sum(Decimal(b["Thickness"]) for b in beds if b["Kind"] == "measurement")
        assert reported[sid]["Kind"] == "lower_limit"
        assert total == Decimal(reported[sid]["Limit_cm"]) == Decimal(fitted[sid]["Thickness"])
        assert Decimal(fitted[sid]["Reported_lower_limit_cm"]) == total
    assert groups["GULLY"][0]["Site"] != groups["T7S1"][0]["Site"]
    symbols = rows("phase-symbols.csv")
    labels = {(r["station"], r["unit"]): r for r in rows("phase-labels.csv")}
    symbols[1]["F4_x"] = symbols[2]["F4_x"]
    with pytest.raises(ValueError, match="cross-plate station"):
        plate_offsets(symbols, labels)


def test_alas_transect_and_western_paleosol():
    from pyproj import Transformer
    from benchmarks.tambora_readings import COMPANION

    phases = {r["EvidenceID"]: r for r in archive.rows(COMPANION)}
    survey = {r["id"]: r for r in archive.rows(SEQUENCE / "localities.csv")}
    def check_location(sid, lon, lat):
        for row, x, y in ((phases[sid], "Lon", "Lat"), (survey[sid], "longitude", "latitude")):
            assert (row[x], row[y]) == (f"{lon:.6f}", f"{lat:.6f}")

    # Mutaqin Fig. 2b. Infer UTM 50S from the printed grid and mapped islands.
    to_geo = Transformer.from_crs(32750, 4326, always_xy=True).transform

    def grid(x, y):
        return 475000 + (x - 773) * 2500 / 138.25, 9055000 - (y - 186.5) * 2500 / 139

    check_location("BEL-T6", *to_geo(*grid(751, 185)))
    east, north = grid(855, 482)
    direction = math.radians(6)
    # Fig. 6 prints one shared T4/T5 section. T1–3 and P1 have separate columns.
    keys = ["KIA-" + k for k in ("T45", "T3", "T2", "T1", "P1")]
    assert {k for k in survey if k.startswith("KIA-")} == set(keys)
    for k, metres in zip(keys, (41, 142, 156, 176, 211), strict=True):
        check_location(k, *to_geo(east + (metres - 41) * math.cos(direction),
                                  north + (metres - 41) * math.sin(direction)))
        row = phases[k]
        assert row["Thickness"] == survey[k]["cm"] == "20"
        assert row["SectionCompleteness"] == "complete"
        assert row["SequenceScope"] == "undifferentiated_distal"
        distance = archive.km(*[(float(phases[key]["Lon"]), float(phases[key]["Lat"]))
                                for key in (keys[0], k)])
        assert 1000 * distance == pytest.approx(metres - 41, abs=0.5)
    assert phases["BEL-T6"]["Thickness"] == survey["BEL-T6"]["cm"] == "15"
    # Anda Fig. 1. The top and left ticks advance in steps of ten minutes.
    check_location("SWS2", 117 + 40 / 60 + (346.5 - 193.5) / (6 * 385.3),
                   -8 - 10 / 60 - (1785.5 - 1651.5) / (6 * 385))
    pit = phases["SWS2"]
    assert (pit["Lower_cm"], pit["Upper_cm"]) == (str(57 - 27), str(57 - 22))
    assert (pit["PhaseAttribution"], pit["SectionCompleteness"]) == ("ambiguous", "partial")
    assert (survey["SWS2"]["kind"], survey["SWS2"]["cm"]) == ("lower_limit", "30")


def test_reading_cards_cover_each_symbol_without_embedding_source_images():
    import re

    html = (SEQUENCE / "reading-cards.html").read_text()
    links = re.findall(r'href="#([^"]+)"', html)
    ids = re.findall(r' id="([^"]+)"', html)
    assert len(ids) == len(set(ids)) == 266 and set(links) == set(ids)
    assert not re.search(r"https?://|file:|data:|<script", html, re.I)
    assert set(re.findall(r"(\w+\.png)", html)) == {"F1.png", "F2.png", "F3.png", "F4.png", "map.png", "logs.png"}
    for label in rows("phase-labels.csv"):
        key = f"{label['station']}-{label['unit']}"
        card = html.split(f'<article id="{key}">')[1].split('</article>')[0]
        assert f">{label['raw'].replace('<', '&lt;')} {label['scale']}." in card


def test_tambora_challenge_edits_recover_the_recorded_numeric_inputs():
    from hashlib import sha256

    edits = archive.rows(SEQUENCE / "edits.csv")
    results = archive.rows(SEQUENCE / "sensitivity.csv")
    columns = list(edits[0])[2:]
    fitting = archive.rows(archive.ROOT / "data/replay/tambora-1815-fitting.csv")
    baseline = {r["EvidenceID"]: {c: r[c] for c in columns} for r in fitting}
    assert {r["trial"] for r in results} == {"base", *(r["trial"] for r in edits)}
    assert len(results) == 33
    for result in results:
        sample = baseline.copy()
        for r in edits:
            if r["trial"] != result["trial"]:
                continue
            key = r["EvidenceID"]
            assert (key in sample) == (r["action"] in {"omit", "replace"})
            if r["action"] == "omit":
                del sample[key]
            else:
                assert r["action"] in {"add", "replace"}
                sample[key] = {c: r[c] for c in columns}
        assert len(sample) == int(result["sites"])
        assert sha256(archive.encode(list(sample.values()))).hexdigest() == result["numeric_rows_sha256"]
        ratio = float(result["median_km3"]) / float(results[0]["median_km3"])
        assert float(result["change_pct"]) == pytest.approx(100 * (ratio - 1), abs=.0051)
