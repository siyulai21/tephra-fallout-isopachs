"""Check the field evidence behind the two European principal inputs."""

from benchmarks.european_airfall import build, CASES, CI, LST, read_csv, ROOT
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset


def test_raw_sources_reproduce_every_registered_row():
    for slug in CASES:
        for path, expected in build(slug).items():
            assert (ROOT / path).read_bytes() == expected
        observations, _ = audited_data(resolve_dataset(slug))
        assert len(observations.xy) == {LST: 136, CI: 128}[slug]


def test_core_contacts_components_and_table_overlap():
    rows = {r["EvidenceID"]: r for r in read_csv(resolve_dataset(LST))}
    assert rows["LST-476"]["Thickness"] == "0.05"
    assert rows["LST-481"]["Thickness"] == "25" and "LST-482" not in rows
    assert rows["LST-503"]["Reported_lower_limit_cm"] == rows["LST-503"]["Thickness"] == "60"
    campanian = {r["EvidenceID"]: r for r in read_csv(resolve_dataset(CI))}
    assert campanian["T1-LGdM"]["Thickness"] == "29.5" and "S2-Italia41" not in campanian
    assert campanian["S16-TRF"]["Reported_lower_limit_cm"] == "885"
    assert (campanian["S2-Russia17"]["Lower_cm"], campanian["S2-Russia17"]["Upper_cm"]) == ("1", "2")
    assert len({(r["Lat"], r["Lon"]) for r in campanian.values()}) == 125
