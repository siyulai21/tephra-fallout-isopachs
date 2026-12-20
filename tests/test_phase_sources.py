"""Controls for links between individual beds and published inputs."""

from collections import Counter

import pytest

from benchmarks import phase_sources as inv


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
