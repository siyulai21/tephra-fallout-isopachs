"""Controls for links between individual beds and published inputs."""

from collections import Counter

import pytest

from benchmarks import phase_sources as inv
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.phases import design, read_phases


@pytest.mark.parametrize("slug,n,extra,minima,ranges,ceilings", [
    ("b-tm", 160, {"MORI-3", "MORI-4"}, 20, 33, 14),
    ("mazama", 520, {"169S-1033B", "169S-1034B", "V2023-T1"} |
     {f"Y1990-A{i:03d}" for i in (79, 84, 86, 102, 135, 136, 146, 147, 149)}, 48, 34, 104),
])
def test_registered_sections_and_source_qualifiers(slug, n, extra, minima, ranges, ceilings):
    record = inv.index(datasets(), "slug")[slug]
    path = inv.DATA / record["phases_file"]
    table = read_phases(path)
    raw = inv.index(inv.rows(inv.DATA / record["reported_file"]), "EvidenceID")
    assert len(table.readings) == n
    assert {r.section for r in table.readings} == raw.keys() | extra
    for r in inv.rows(path):
        if r["SectionID"] in raw and r["SectionID"] != "miy-V":
            assert all(float(r[k]) == float(raw[r["SectionID"]][k]) for k in ("Lon", "Lat"))
    d = table.data
    assert d.reported_minimum.sum() == minima and not (d.reported_minimum & d.censored).any()
    assert d.interval.sum() == ranges and d.censored.sum() == ranges + ceilings


def test_millennium_partitions_and_station_102():
    path = inv.DATA / "inputs/b-tm-phases.csv"
    table = read_phases(path)
    fields = design(table, ("P1", "P2"))
    assert [fields.direct(i).sum() for i in range(2)] == [15, 28]
    assert not fields.unresolved
    assert len(fields.assumed_totals) == 101
    assert len(design(table, fields.names, undifferentiated_as_total=False).operators) == 59
    r = inv.index(inv.rows(path), "EvidenceID")
    assert (r["miy-V"]["Lat"], r["miy-V"]["Lon"]) == ("42.019028", "128.683306")
    assert r["miy-V"]["Phases"] == "ALL" and r["miy-W"]["Phases"] == "P1|P1+P2"
    assert r["costa-P79"]["Thickness"] == "72" and "costa-P79-P1" not in r
    assert r["sun-YC-P1"]["Limit_cm"] == "35" and r["sun-YC-P2"]["Thickness"] == "60"
    assert "sun-SMFD" not in r and r["sun-SMFD-P1"]["Thickness"] == "60"
    assert [r["sun-SMFD-P2"][k] for k in ("Lower_cm", "Upper_cm")] == ["125", "145"]
    assert r["machida-11"]["Thickness"] == "130" and r["machida-12-P2"]["Thickness"] == "45"
    assert [r["MORI-3"][k] for k in ("Lower_cm", "Upper_cm")] == ["1", "3"]
    assert r["MORI-4"]["Limit_cm"] == "8" and r["MORI-4"]["Kind"] == "upper_limit"


def test_millennium_northeast_assignment(tmp_path):
    table = read_phases(inv.DATA / "inputs/b-tm-phases.csv")
    sites = {"old-008", "yueliangwan"}
    assert sorted((r.section, r.phases, r.reported_cm) for r in table.readings if r.section in sites) == [
        ("old-008", "P2", (26,)), ("yueliangwan", "P2", (20, 40))]
    raw = inv.rows(inv.DATA / "inputs/b-tm-two-phase-reported.csv")
    ledger = inv.index(inv.rows(inv.BTM / "sites.csv"), "id")
    alt = tmp_path / "upper-only.csv"
    alt.write_bytes(inv.phase_bytes(list(inv.btm_phases(raw, ledger, northeast_p2=False))))
    other = read_phases(alt)
    assert set(design(other, ("P1", "P2")).unresolved) == {"old-008-P1", "yueliangwan"}
    assert sorted((r.phases, r.reported_cm) for r in other.readings if r.section == "old-008") == [
        ("P1", (10,)), ("P2", (16,))]
    assert [r for r in other.readings if r.section not in sites] == [
        r for r in table.readings if r.section not in sites]


def test_expanded_field_editions():
    inv.verify_companions()
    grouped = inv.index(datasets(), "slug")
    for slug, additions, n in (("b-tm", {"MORI-3", "MORI-4"}, 152),
                               ("mazama", {"169S-1033B", "169S-1034B", "V2023-T1"}, 307)):
        record = grouped[slug]
        edition = record["expanded_survey"]
        base = inv.index(inv.rows(inv.DATA / record["reported_file"]), "EvidenceID")
        current = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
        assert len(current) == n and current.keys() == base.keys() | additions
        changed = {k for k, v in base.items() if current[k] != v}
        assert changed == ({"miy-V"} if slug == "b-tm" else set())
        if slug == "b-tm":
            assert current["miy-V"] == dict(base["miy-V"], Lat="42.019028", Lon="128.683306")
        else:
            assert current["169S-1033B"]["Thickness"] == current["169S-1034B"]["Thickness"] == "2"
        phases = inv.rows(inv.DATA / record["phases_file"])
        with pytest.raises(ValueError, match="Repeat or composite"):
            inv.expanded_survey(list(current.values()), phases, sorted(additions))


def test_mazama_joint_pumices_and_drill_sites():
    path = inv.DATA / "inputs/mazama-phases.csv"
    table = read_phases(path)
    fields = design(table, ("BAB", "LPU", "DAB", "UPU", "CIA"))
    assert [fields.direct(i).sum() for i in range(5)] == [56, 98, 49, 109, 1]
    assert len(fields.assumed_totals) == 171 and len(fields.unresolved) == 30
    assert set(fields.assumed_totals) == {
        r.evidence for r in table.readings if r.scope == "undifferentiated_distal"}
    assert {"B2020-026", "B2020-033", "B2020-038", "S2023-CONNLEY2"} <= set(fields.unresolved)
    assert {"B2020-046-CIA", "V2023-T1", "W2015-RM-V3", "Y1990-C-NEW-fall",
            "Y1990-C-NEW-sand"} <= set(fields.unresolved)
    assert len(design(table, fields.names, undifferentiated_as_total=False).operators) == 319
    assert sum(r.phases == "LPU+UPU" for r in table.readings) == 6
    assert [r.reported_cm for r in table.readings if r.section == "Y1990-A086"] == [(1200,)]
    r = inv.index(inv.rows(path), "EvidenceID")
    assert r["Y1990-A086-LPU-UPU"]["Kind"] == "lower_limit"
    assert r["Y1990-A003-BAB"]["Kind"] == "upper_limit"
    assert r["Y1990-A001-UPU"]["Thickness"] == "136"
    assert r["B2024-UKR-UPU"]["Upper_cm"] == "40"
    assert r["169S-1033B"]["Lat"] == "48.590650" and r["169S-1034B"]["Lat"] == "48.633333"
    for hole in ("169S-1033B", "169S-1034B"):
        assert r[hole]["Thickness"] == "2" and hole in fields.assumed_totals


def test_hoei_columns_and_distinct_lake_cores():
    path = inv.DATA / "inputs/fuji-1707-phases.csv"
    table = read_phases(path)
    fields = design(table, tuple("ABCDEFGHIJKLMNOPQ"))
    rows = inv.index(inv.rows(path), "EvidenceID")
    assert len({r.section for r in table.readings}) == 112
    assert len(fields.operators) == 381
    assert set(fields.assumed_totals) == {"YA-1-YA-T29", "YAM14-05-D"}
    for name in fields.assumed_totals:
        assert fields.operators[fields.evidence.index((name,))] == (tuple(range(17)),)
    assert len(design(table, fields.names, undifferentiated_as_total=False).operators) == 379
    assert fields.direct(9).sum() == 12  # J is missing in the KMZ
    assert fields.direct(16).sum() == 4  # insufficient for a standalone Q field
    assert rows["HO-A-040"]["Phases"] == rows["HO-A-060"]["Phases"] == "A|B"
    assert "HO-B-040" in fields.unresolved
    assert "HO-D-028" not in rows and rows["HO-G-028"]["Thickness"] == "0.2"
    for section, cm in [("HO-006", 502), ("HO-028", 118), ("YM", 15), ("MF20-01", 55)]:
        assert sum(float(r["Thickness"]) for r in rows.values() if r["SectionID"] == section) == cm
    assert rows["HO-030-III"]["Phases"] == "G+H+I+J+K+L+M"
    assert not any(f"HO-{unit}-030" in rows for unit in "GHIJKLM")
    assert rows["YA-1-YA-T29"]["Thickness"] == "2"
    assert rows["YAM14-05-D"]["Limit_cm"] == "6.4"
    assert [r.section for r, flag in zip(table.readings, table.data.reported_minimum) if flag] == ["YAM14-05"]
    assert {r.section for r in table.readings if r.phases == "ALL"} == {"NK86"}


def test_vincent_components_and_partial_day_bounds():
    path = inv.DATA / "inputs/soufriere-st-vincent-2021-phases.csv"
    table = read_phases(path)
    fields = design(table, ("U1", "U2", "U3", "U4_7"))
    rows = inv.index(inv.rows(path), "EvidenceID")
    assert len({r.section for r in table.readings}) == 75
    assert [fields.direct(i).sum() for i in range(4)] == [59, 71, 16, 12]
    assert fields.assumed_totals == ("SVG-XA",)
    assert fields.operators[fields.evidence.index(("SVG-XA",))] == ((0, 1, 2, 3),)
    assert set(fields.unresolved) == {"SRC-0410-Rabacca", "SRC-0410-Colonaire"}
    assert rows["SVG-U1-28"]["Thickness"] == "0.4"
    assert rows["C10c-S28"]["Thickness"] == "0.3"
    assert "C10d-S28" not in rows and "C10d-S08" not in rows
    assert rows["C10d-S02"]["Thickness"] == "1.4"
    assert rows["SRC-0410-Colonaire"]["Limit_cm"] == "0.1"
    assert [rows["SRC-0410-Rabacca"][k] for k in ("Lower_cm", "Upper_cm")] == ["1.0", "1.5"]
    assert table.data.interval.sum() == 1 and table.data.censored.sum() == 2
    assert not table.data.reported_minimum.any()


@pytest.fixture(scope="module")
def tables():
    return inv.build()


def test_reported_roles(tables):
    for row in tables["catalogue.csv"]:
        assert sum(row[k] for k in ("points", "minima", "intervals", "upper",
                                    "unqualified")) == row["sites"]
    cases = inv.index(tables["catalogue.csv"], "slug")
    assert cases["mazama"]["minima"] == 132
    assert [cases["tambora"][k] for k in ("points", "minima", "intervals", "unqualified")] == [12, 55, 1, 0]


def test_sections_keep_units_apart(tables):
    sites = inv.index(tables["young.csv"], "section")
    assert len(sites) == 138
    fitted = [r for r in sites.values() if r["direct"] == "lower_limit"]
    assert Counter(r["upper_pumice"] for r in fitted) == {"positive": 85, "minimum": 21}
    keys = ("basal_ash", "lower_pumice", "divider_ash", "upper_pumice")
    assert all(sites["Y1990-A001"][k] == "positive" for k in keys)
    assert sum(all(r[k] == "positive" for k in keys) for r in sites.values()) == 17
    separate = [r for r in sites.values()
                if all(r[k] in {"minimum", "positive"} for k in keys[1::2])]
    assert len(separate) == 100
    assert sum(r["direct"] == "lower_limit" for r in separate) == 97
    assert sites["Y1990-A103"]["related"] == sites["Y1990-A128"]["related"] == "B2020-046"
    joined = sites["Y1990-A086"]
    assert joined["upper_pumice"] == joined["lower_pumice"] == "joined_min"
    assert joined["direct"] == "omitted"


def test_survey_and_qualifiers(tables):
    sites = inv.index(tables["koyaguchi.csv"], "marker")
    assert {k for k, r in sites.items() if r["same_survey_positive"]} == {
        "K-28", "K-31", "K-38", "K-42"}
    assert {k: r["earlier_percent_of_C"] for k, r in sites.items()
            if r["earlier_percent_of_C"]} == {
        "K-28": "22.6", "K-31": "9.8", "K-38": "17.4", "K-42": "16.3"}
    assert {k for k, r in sites.items() if r["C_survey"] == "mixed"} == {"K-26", "K-41"}
    assert {k for k, r in sites.items() if not r["C_in_fit"]} == {"K-11"}
    assert sites["K-39"]["C_reading"] == "lower_limit"
    assert inv.climactic(dict(c1_mm="41", c2_mm=">55")) == ("lower_limit", 9.6)
    assert inv.climactic(dict(c1_mm="20", c2_mm="50?")) == ("lower_limit", 2)
    assert inv.climactic(dict(c1_mm="160", c2_mm="150")) == ("measurement", 31)
    assert inv.climactic(dict(c1_mm="<3", c2_mm="<3")) == ("upper_limit", 0.6)


def test_japanese_correlations_and_nested_beds(tables):
    sites = inv.index(tables["aira.csv"], "station")
    assert sum(bool(r["opening_kind"]) for r in sites.values()) == 13
    assert sum(r["AT3"] == "numeric" and r["AT4"] in ("numeric", "range")
               for r in sites.values()) == 17
    assert sites["KM99-07"]["accepted_id"] == "G012"
    assert sites["KM99-11"]["AT4"] == "range"
    assert sites["KM99-10"]["AT2"] == "not_recognized"
    assert sites["KM99-01"]["AT2"] == "blank"
    groups = tables["kikai.csv"]
    assert sum(r["fitted_outcrops"] for r in groups) == 186
    assert sum(r["fitted_outcrops"] for r in groups if r["nested_tk8"]) == 38
    assert sum(r["fitted_outcrops"] for r in groups if r["component_sheets"] == "none") == 9
    assert sum(r["fitted_outcrops"] for r in groups
               if r["component_sheets"] == "A4b(tk10-12)") == 110


@pytest.mark.parametrize("filename, field, value, message", [
    ("precursor-thickness.csv", "matched_field_site", "K-02", "Figure 3 join"),
    ("precursor-thickness.csv", "longitude", "0", "marker position"),
    ("precursor-thickness.csv", "units", "cm", "Figure 3 join"),
    ("kawai-miyake-table1.csv", "AT3_cm", "?", "AT3"),
])
def test_broken_links(monkeypatch, filename, field, value, message):
    original = inv.rows

    def damaged(path):
        data = original(path)
        if path.name == filename:
            data[0][field] = value
        return data

    monkeypatch.setattr(inv, "rows", damaged)
    with pytest.raises(ValueError, match=message):
        inv.build()
