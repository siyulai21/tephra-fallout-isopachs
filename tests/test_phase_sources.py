"""Controls for links between individual beds and published inputs."""

from collections import Counter

import pytest

from benchmarks import phase_sources as inv
from src.empirical_isopach.core.phases import design, read_phases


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
