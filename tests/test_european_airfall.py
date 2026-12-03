"""Check the field evidence behind the two European principal inputs."""

from benchmarks.european_airfall import build, CASES, CI, LST, read_csv, ROOT
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset


def test_raw_sources_reproduce_every_registered_row():
    for slug in CASES:
        for path, expected in (build(slug) | build(slug, revised=True)).items():
            assert (ROOT / path).read_bytes() == expected
        observations, _ = audited_data(resolve_dataset(slug))
        assert len(observations.xy) == {LST: 149, CI: 194}[slug]


def test_core_contacts_components_and_table_overlap():
    rows = {r["EvidenceID"]: r for r in read_csv(resolve_dataset(LST))}
    assert rows["LST-476"]["Thickness"] == "0.05"
    assert rows["LST-481"]["Thickness"] == "25" and "LST-482" not in rows
    assert rows["LST-503"]["Reported_lower_limit_cm"] == rows["LST-503"]["Thickness"] == "60"
    campanian = {r["EvidenceID"]: r for r in read_csv(resolve_dataset(CI))}
    assert campanian["T1-LGdM"]["Thickness"] == "29.5" and "S2-Italia41" not in campanian
    assert campanian["S16-TRF"]["Reported_lower_limit_cm"] == "885"
    assert (campanian["S2-Russia17"]["Lower_cm"], campanian["S2-Russia17"]["Upper_cm"]) == ("1", "2")
    assert len({(r["Lat"], r["Lon"]) for r in campanian.values()}) == 192

    assert campanian["BSC_721"]["Thickness"] == "0.1" and "M72-24-GC3" not in campanian
    assert rows["LST-254"]["Thickness"] == rows["LST-254"]["Reported_lower_limit_cm"] == "35"
    assert rows["PLAN18-L1B"]["Kind"] == "upper_limit"
    assert (rows["LST-616"]["Lower_cm"], rows["LST-616"]["Upper_cm"]) == ("0.6","0.8")
    assert (campanian["ENG-FRA"]["Lower_cm"], campanian["ENG-FRA"]["Upper_cm"]) == ("5","9")
    assert "S2-Grecia09" not in campanian


def test_field_registers_and_marker_positions():
    from benchmarks.european_sections import registration, FOLDER
    for slug in CASES:
        directory = ROOT/"data/audits"/CASES[slug][0]/"second-review"
        ledger = {r["id"]:r for r in read_csv(directory/"localities.csv")}
        aliases = read_csv(directory/"reset.csv")
        assert len(aliases) == (599 if slug == LST else 11)
        for alias in aliases:
            assert set(alias.get("ledger_id", alias.get("ledger_ids")).split(" | ")) <= ledger.keys()
        if slug == CI:
            ci = ledger
    assert len(read_csv(FOLDER.parent/"black-sea.csv")) == 16
    for r in read_csv(FOLDER.parent/"engwell.csv"):
        name = r["core"].replace(" ", "-")
        key = ("T1-" if "T1-"+name in ci else "ENG-")+name
        assert ci[key]["value_cm"] == ("13" if name == "LC21" else r["cm"])
    rows = (ROOT/"data/sources/minoan/pangaea_937486.tsv").read_text().splitlines()
    marine = [line.split("\t") for line in rows if "\tCampanianIG\t" in line]
    assert len(marine) == 14
    for core in marine:
        recorded = ci[core[1]]
        assert (recorded["latitude"],recorded["longitude"],recorded["value_cm"]) == (core[2],core[3],core[9])
        assert recorded["kind"] == ("lower_limit" if "(CC)" in core[4] else "measurement")
    calculated = registration()
    assert len(calculated) == 57
    for actual, saved in zip(calculated, read_csv(FOLDER/"registration.csv"), strict=True):
        assert {k:str(v) for k,v in actual.items()} == saved
    for p, loc in zip(read_csv(FOLDER/"profiles.csv"), calculated):
        key = p["match"] or "SP16-"+p["profile"].zfill(2)
        r = ci[key]
        if not p["match"]:
            assert (float(r["latitude"]),float(r["longitude"])) == (loc["latitude"],loc["longitude"])
        if p["profile"].isdigit():
            assert r["kind"] == "lower_limit" and r["value_cm"] == p["printed_cm"].lstrip(">")


def test_previous_maps_resolve_to_original_inputs():
    from benchmarks.publication import reported_edition, result_home
    from benchmarks.wrapped_angular.source_continuation import study_record
    from src.empirical_isopach.core.catalog import dataset_record
    for slug, count in ((CI, 128), (LST, 136)):
        current = dataset_record(resolve_dataset(slug))
        earlier = study_record(current)
        source = reported_edition(earlier)
        assert current["published_methods"] == ["stacked", "spline", "wrapped-angular-covariance"]
        assert earlier["published_methods"] == ["wrapped-angular-covariance"]
        assert result_home(current) != result_home(earlier)
        assert not earlier["previous_inputs"] and source["file"] == earlier["reported_file"]
        assert len(audited_data(earlier["path"])[0].xy) == count
        assert len(audited_data(source["path"])[0].xy) == count
