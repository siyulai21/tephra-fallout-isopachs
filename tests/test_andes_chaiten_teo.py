"""Protect the lake extension and all retained contrary evidence."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import andes_chaiten_teo as teo
from benchmarks import andes_chaiten_teo_assays as assays
from benchmarks import andes_chaiten_teo_basin as basin
from benchmarks import andes_chaiten_teo_groups as groups
from benchmarks import andes_chaiten_teo_vectors as vectors
from benchmarks.european_airfall import read_csv


def test_extension_changes_only_lake():
    files = teo.run()
    expected = {
        teo.FITTING: "57e58470b2a8134a6576bfa9af31a7f23b58a560cae454035ecddc686d5d570b",
        teo.REPORTED: "9b115bd221e511432a8c134be38050d080d87547ca1d82ff818b96a1bdbba34d",
        teo.OUT/"provenance.json": "87801129443624cf59904633006565909f8ec9c3b0ab44e7f255a9fd4d47abd1",
        teo.OUT/"archive-sites.json": "dd7b4566afcc8a4f63c58610456718a9a5ede7ac9eb60146570e877fe61f1de6",
    }
    for p, checksum in expected.items():
        assert sha256(files[p]).hexdigest() == checksum
    for new, old in ((teo.FITTING, teo.coastal.FITTING), (teo.REPORTED, teo.coastal.REPORTED)):
        rows = read_csv(new)
        assert rows[:-1] == read_csv(old)
        last = rows[-1]
        assert (last["EvidenceID"], last["Kind"], last["Thickness"]) == ("LT-LTT-1", "measurement", "3")
        assert (last["Lon"], last["Lat"]) == ("-72.706222222", "-42.902250000")
    receipt = json.loads(files[teo.OUT/"provenance.json"])
    assert receipt["rows_reviewed"] == receipt["previous_rows_reviewed"]+37
    assert receipt["reported_events"] == dict(measurement=277, lower_limit=36, upper_limit=10, interval=7)
    assert receipt["archive_records"] == 89


def test_probes_reconcile_series_without_promoting_compositions():
    added = {r["id"]: r for r in read_csv(teo.OUT/"additions.csv")}
    assert set(k for k, r in added.items() if r["kind"]) == {teo.KEY}
    probes = {k: r["reading"] for k, r in added.items() if r["reading"]}
    assert Counter(probes.values()) == {"occurrence_only": 11, "unclear_thickness": 2}
    assert {k for k, v in probes.items() if v == "unclear_thickness"} == {"LT-P2", "LT-S11"}
    assert set(probes) == ({"LT-Pinto", "LT-P2", "LT-S11", "RB-CHA-G", "RB-CHA-E", "RB-CHA-1F"}
                           | {f"CA-{i}" for i in range(1, 8)})
    assert float(added["RB-CHA-2R"]["distance_from_vent_km"]) < 14
    assert float(added["CA-7"]["distance_from_vent_km"]) > 210
    assert all(90 < float(added[f"CA-{i}"]["bearing_from_vent_deg"]) < 135 for i in range(1, 8))
    q = [r for k, r in added.items() if k.startswith("QD-")]
    assert len(q) == 17 and sum(bool(r["linked_record"]) for r in q) == 9
    assert [r["id"] for r in q if not r["longitude"]] == [
        "QD-Q02", "QD-Q08", "QD-Q09", "QD-Q14", "QD-Q15", "QD-Q16", "QD-Q17"]
    assert added["QD-Q03"]["linked_record"] == "D-CH0805_16 D-CH0805_25"
    assert added["QD-Q06"]["linked_record"] == added["QD-Q07"]["linked_record"]
    assert {added[f"QD-Q{i}"]["linked_record"] for i in range(11, 14)} == {"D-CH0805_13"}
    assert float(added["QD-Q01"]["latitude"]) < -43
    assert added["QD-Q01"]["linked_record"] == "D-CH0805_14"
    assert "scenario only" in added["QD-Q04"]["position_source"]


def test_age_corrections_and_section_disagreement():
    ages = read_csv(teo.OUT/"age-check.csv")
    assert len({s["lab"] for s in ages}) == len(ages) == 23
    assert ages[0]["lab"] == "UCIAMS-126075" and ages[0]["n_other_ash_layers"] == "0"
    assert all(int(r["all_ash_shift_cm"])-int(r["other_ash_total_cm"]) == int(r["implied_first_cm"]) == 3
               for r in ages)
    bands = read_csv(teo.SOURCE/"profile.csv")
    assert [float(r["span_cm"]) for r in bands] == [1.8747, 3.12486]
    assert int(bands[1]["first_12_points_in_band"]) == 3
    assert float(bands[1]["minimum_x_inside_pt"]) > float(bands[1]["maximum_x_outside_pt"])
    sections = read_csv(teo.SOURCE/"graphics.csv")
    assert len(sections) == 7
    for row in sections:
        if row["section"] == "Section 11":
            assert row["scale_status"] == "broken" and not row["local_span_cm"]
        elif row["section"] == "Pumalín-2":
            assert 8.95 < float(row["local_median_cm"]) < 8.97 < 9.93 < float(row["local_span_cm"]) < 9.95
        else:
            assert row["section"] == "LTT-1" and 1.879 < float(row["local_span_cm"]) < 1.881
    with pytest.raises(ValueError, match="contact paths"):
        vectors.profile({"items": [("c",)]})


def test_basin_and_dms_precision():
    basin.run()
    location = json.loads((teo.OUT/"lake-geometry.json").read_bytes())
    assert location["pixel_col"] == [27525] and location["pixel_rows"] == [10826, 10827]
    for v in location["masks"].values():
        assert 1.9 < v["area_ha"] < 2.2 and 180 < v["corner_diameter_m"] < 184
        assert v["pixels"] == v["eight_connected_pixels"]
    with np.load(basin.MASKS, allow_pickle=False) as a:
        altered = {k: a[k].copy() for k in a.files}
    altered["2020"][79, 80] = 10
    with pytest.raises(ValueError, match="DMS rounding"):
        basin.terrain(altered)
    positions = read_csv(teo.OUT/"map-check.csv")
    assert all(float(p["error_m"]) > 2_000 for p in positions[:2])


def test_glass_summary_published_counts_and_duplicate_analysis():
    assays.run()
    summaries = read_csv(teo.OUT/"glass-closure.csv")
    assert Counter(r["rounding"] for r in summaries) == {"within": 20, "edge": 1}
    edge, = [r for r in summaries if r["rounding"] == "edge"]
    assert edge["component"] == "MnO" and float(edge["mean"]) == .025
    assert next(r["n"] for r in summaries if r["component"] == "Cl") == "29"
    groups = read_csv(teo.OUT/"assay-counts.csv")
    assert tuple(sum(int(r[k]) for r in groups) for k in ["n", "n_printed"]) == (251, 256)
    assert [r["group"] for r in groups if r["n"] != r["n_printed"]] == ["Q08"]
    traces = json.loads((teo.OUT/"trace-overlap.json").read_bytes())
    assert traces["ids"]*traces["components"] == 1222
    assert traces["nonblank_matches"]+len(traces["table_2_zero_table_4_blank"]) == 1222


def test_probe_run_effects_and_trace_aliases():
    groups.run()
    rows = {r["subset"]: r for r in groups.moments()}
    assert rows["slash"]["Cl_observed"] == 0 and rows["dash"]["Cl_observed"] == 29
    assert float(rows["dash"]["Na2O_mean"])-float(rows["slash"]["Na2O_mean"]) > .79
    for run in ("slash", "dash"):
        assert abs(float(rows["7-8-"+run]["Na2O_mean"])-float(rows["8-9-"+run]["Na2O_mean"])) < .013
    p2 = [r for r in groups.separate() if r["id"] == "LT-P2"]
    assert [(r["si_table"], r["series_prefix"], r["n"]) for r in p2] == [
        (1, "13-04-19-", 17), (2, "13-04-19-", 22), (4, "13-04-1-", 22)]
    refs = list(groups.references())
    assert sum(int(r["n_trace"] or 0) for r in refs) == 170
    assert refs[4]["label"] == "S-9" and refs[4]["trace_label"] == "SPl-9"
