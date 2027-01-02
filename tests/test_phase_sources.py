"""Controls for links between individual beds and published inputs."""

from collections import Counter
import json

import pytest

from benchmarks import phase_sources as inv
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.phases import design, read_phases


# Station ties reviewed against the original registers and maps.
BTM_POSITIONS = {
    "miy-V": ("42.019028", "128.683306"),
    "old-029": ("41.970000", "140.140000"),
    "old-052": ("42.655000", "141.698056"),
    "old-063": ("40.745000", "136.938333"),
    "old-082": ("35.585556", "135.882500"),
    "oga-ni": ("39.952953", "139.728045"),
}


CORE_LOGS = {r["EvidenceID"] for r in inv.rows(inv.DATA / "sources/mazama/core-logs.csv")}
MARKERS = {r["EvidenceID"] for r in inv.rows(inv.DATA / "sources/mazama/marker-cores.csv")}
PAIRED = {"BKNOB97-M", "BTY07-M"}
PEAT = {"T2001-ML01-4", "L2011-LPB-09-02", "M1980-WEDGE"}
OREGON = {"NRCS-STEIGER", "NRCS-SHUKASH", "NRCS-DEEPDISH",
          "NRCS-FREMKLE", "NRCS-WANOGA", "NRCS-SISTERS",
          "NRCS-BROWLO", "NRCS-DEADWILMA", "NRCS-KAWAK", "NRCS-KLAWHOP", "NRCS-PITSUA",
          "NRCS-TOOTHCOMB", "NRCS-KOTZMAN", "NRCS-IPSOOT", "NRCS-CROSSWHITE",
          "NRCS-HARL", "NRCS-REBARROW", "NRCS-SHARPRIDGE", "NRCS-SLAUGHTERHOUSE", "NRCS-STALTER",
          "NRCS-TERTOO", "NRCS-TURPENTINE", "NRCS-HOPHMAN", "NRCS-HUDSPINE", "NRCS-PISGASHA",
          "NRCS-PISGASPRING", "NRCS-BULLROAR", "NRCS-DEARDORF", "NRCS-RAGGEDROCK", "NRCS-THREECENT",
          "NRCS-TWOBIT", "NRCS-NIBOLOB", "NRCS-NEBOPEAK", "NRCS-PINUSCREEK", "NRCS-POGUEPOINT", "NRCS-KWEO",
          "NRCS-KIDNAPSPRING"}
FOIT_CORES = {"B2020-066", "B2020-102", "B2020-113"}
OREGON_MANTLES = {"NRCS-LEMONEX", "NRCS-RUDDLEY", "NRCS-ROCKCREEKBUTTE"}
THESIS_CORES = {"M2019-UHL", "B2022-DUF20", "D1978-CR77"}
WESTERN_LAKES = {"BRI2008-SAN", "BRI2008-CAM", "BRI2008-TAY", "BRI2008-CED", "L1967-HUNT"}
GLACIER_PEAK = {"BE82-O02", "BE82-O03", "BE82-O04", "BE82-O12"}
NORTHERN_SECTIONS = {"F1978-T11", "H2018-DL11B", "L1971-GSC1209", "J1977-S3157557", "J1977-K166744"}
WASHINGTON_SECTIONS = {"L22-SD-O", "SF2024"}
KACHESS_KLAMATH = {"KB1992", "B2020-020"}
BANFF = {"K1980-FAN", "K1980-DUMP", "K1980-CASCADE", "K1980-RIDGE"}
LAKE_TRANSECT = {"W2008-BG04A", "HER2014-STAR", "G1994-RGL2", "P1994-BEAUVAIS", "K2021-SHADOW-WA"}
SYCAN_AND_SICAMOUS = {"L2009-BE02", "L2009-BE09", "L2009-BE12", "HB2024-SCL"}
CAMP_CREEK = inv.index(inv.rows(inv.DATA / "sources/mazama/camp-creek.csv"), "EvidenceID")
RIVER_BEDS = {"B2020-089", "B1991-KD", "S1987-PALMER"}
RAINIER = {"M1974-A", "M1974-B", "M1974-C", "NRCS-MOUNTWOW", "NRCS-UNICORNPEAK",
           "VS2022-BUCK", "VS2022-MEADOW", "VS2022-RICKSECKER"}


@pytest.mark.parametrize("slug,n,extra,minima,ranges,ceilings", [
    ("b-tm", 180, {"MORI-3", "MORI-4", "jma-V01", "WASH-2012", "SAKA-1", *inv.JAPAN_SECTIONS}, 20, 40, 16),
    ("mazama", 692, {"B2020-247"} | FOIT_CORES | OREGON_MANTLES | {"M1991-WIG-EX4", "NRCS-HENKLE", "NRCS-FRYREAR", "NRCS-VESTER"} |
     CAMP_CREEK.keys() | set(inv.MAZAMA_ADDITIONS) | RAINIER | OREGON | PEAT | RIVER_BEDS |
     SYCAN_AND_SICAMOUS | LAKE_TRANSECT | BANFF | GLACIER_PEAK | WESTERN_LAKES |
     CORE_LOGS | MARKERS | PAIRED | THESIS_CORES | NORTHERN_SECTIONS | WASHINGTON_SECTIONS | KACHESS_KLAMATH |
     {f"Y1990-A{i:03d}" for i in (79, 84, 86, 102, 135, 136, 146, 147, 149)}, 47, 41, 213),
])
def test_registered_sections_and_source_qualifiers(slug, n, extra, minima, ranges, ceilings):
    record = inv.index(datasets(), "slug")[slug]
    path = inv.DATA / record["phases_file"]
    table = read_phases(path)
    raw = inv.index(inv.rows(inv.DATA / inv.baseline(record)["reported_file"]), "EvidenceID")
    assert len(table.readings) == n
    omitted = {"old-031"} if slug == "b-tm" else {"W2015-RM-30M", "S2023-CONNLEY2"}
    assert {r.section for r in table.readings} == (raw.keys() - omitted) | extra
    lake_fixes = inv.index(inv.rows(inv.DATA / "sources/mazama/dismal.csv"), "EvidenceID")
    for r in inv.rows(path):
        if slug == "mazama" and r["SectionID"] in lake_fixes:
            core = lake_fixes[r["SectionID"]]
            assert (r["Lon"], r["Lat"]) == (core["Lon"], core["Lat"])
        elif slug == "b-tm" and r["SectionID"] in BTM_POSITIONS:
            assert (r["Lat"], r["Lon"]) == BTM_POSITIONS[r["SectionID"]]
        elif slug == "mazama" and r["SectionID"] in CAMP_CREEK:
            bed = CAMP_CREEK[r["SectionID"]]
            assert (r["Lon"], r["Lat"], r["Thickness"]) == (bed["Lon"], bed["Lat"], bed["Limit_cm"])
            assert (r["Phases"], r["Kind"]) == ("basal_ash", "measurement")
            assert (r["ThicknessCompleteness"], r["SectionCompleteness"]) == ("complete", "partial")
        elif slug == "mazama" and r["SectionID"] == "B2020-104":
            assert (r["Lon"], r["Lat"]) == ("-121.6469", "46.9210")
        elif r["SectionID"] in raw:
            assert all(float(r[k]) == float(raw[r["SectionID"]][k]) for k in ("Lon", "Lat"))
    d = table.data
    assert d.reported_minimum.sum() == minima and not (d.reported_minimum & d.censored).any()
    assert d.interval.sum() == ranges and d.censored.sum() == ranges + ceilings


def test_millennium_partitions_and_station_102():
    path = inv.DATA / "inputs/b-tm-phases.csv"
    table = read_phases(path)
    fields = design(table, ("P1", "P2"))
    assert [fields.direct(i).sum() for i in range(2)] == [15, 28]
    assert fields.unresolved == ("MORI-4",)
    assert len(fields.assumed_totals) == 119
    assert {"BT-CHU8", "BT-GH93-816", "BT-ORI-A", "BT-NOB05"} <= set(fields.assumed_totals)
    assert len(design(table, fields.names, undifferentiated_as_total=False).operators) == 60
    r = inv.index(inv.rows(path), "EvidenceID")
    assert r["BT-NOB05"]["Thickness"] == "1"
    assert (r["miy-V"]["Lat"], r["miy-V"]["Lon"]) == ("42.019028", "128.683306")
    assert (r["SAKA-1"]["Lower_cm"], r["SAKA-1"]["Upper_cm"]) == ("1", "3")
    assert r["SAKA-1"]["SectionCompleteness"] == "complete"
    assert "SAKA-1" in fields.assumed_totals
    assert r["miy-V"]["Phases"] == "ALL" and r["miy-W"]["Phases"] == "P1|P1+P2"
    assert r["costa-P79"]["Thickness"] == "72" and "costa-P79-P1" not in r
    assert r["sun-YC-P1"]["Limit_cm"] == "35" and r["sun-YC-P2"]["Thickness"] == "60"
    assert "sun-SMFD" not in r and r["sun-SMFD-P1"]["Thickness"] == "60"
    assert [r["sun-SMFD-P2"][k] for k in ("Lower_cm", "Upper_cm")] == ["125", "145"]
    assert r["machida-11"]["Thickness"] == "130" and r["machida-12-P2"]["Thickness"] == "45"
    assert [r["MORI-3"][k] for k in ("Lower_cm", "Upper_cm")] == ["1", "3"]
    assert {"BT-SKN-GS7", "BT-SKN-GS8"}.isdisjoint(r)
    assert r["BT-SKN-GS3"]["Limit_cm"] == "10" and r["BT-SKN-W"]["Limit_cm"] == "2"
    assert (r["BT-SKN-GS6"]["Lower_cm"], r["BT-SKN-GS6"]["Upper_cm"]) == ("2", "3")
    assert [r["BT-SKN-" + k]["Thickness"] for k in ("GS9", "GS1", "GS2")] == ["3", "4", "5"]
    assert all(r[k]["PhaseAttribution"] == "unknown" for k in r if k.startswith("BT-SKN-"))
    assert r["BT-SHZ"]["Thickness"] == "1" and "BT-SHZ" in fields.assumed_totals
    coast = r["WASH-2012"]
    assert (coast["Thickness"], coast["SectionCompleteness"], coast["SequenceScope"]) == (
        "2", "complete", "undifferentiated_distal")
    assert r["MORI-4"]["Limit_cm"] == "8" and r["MORI-4"]["Kind"] == "upper_limit"


def test_millennium_northeast_assignment(tmp_path):
    table = read_phases(inv.DATA / "inputs/b-tm-phases.csv")
    sites = {"old-008", "yueliangwan"}
    assert sorted((r.section, r.phases, r.reported_cm) for r in table.readings if r.section in sites) == [
        ("old-008", "P2", (26,)), ("yueliangwan", "P2", (20, 40))]
    raw = inv.rows(inv.DATA / "eruptions/B-Tm_two_phase.csv")
    ledger = inv.index(inv.rows(inv.BTM / "sites.csv"), "id")
    alt = tmp_path / "upper-only.csv"
    phases = list(inv.btm_phases(raw, ledger, northeast_p2=False))
    # Vary attribution while retaining the same independent section audit.
    survey = inv.btm_survey(raw, phases)
    alt.write_bytes(inv.expanded_phase_bytes("b-tm", phases, survey))
    other = read_phases(alt)
    assert {r.section: r.section_completeness for r in other.readings} == {
        r.section: r.section_completeness for r in table.readings}
    assert set(design(other, ("P1", "P2")).unresolved) == {"old-008-P1", "yueliangwan", "MORI-4"}
    assert sorted((r.phases, r.reported_cm) for r in other.readings if r.section == "old-008") == [
        ("P1", (10,)), ("P2", (16,))]
    assert [r for r in other.readings if r.section not in sites] == [
        r for r in table.readings if r.section not in sites]


def test_mazama_layer_o_units_and_shared_exposures():
    mazama = {
        row["SectionID"]: row for row in inv.rows(inv.DATA / "inputs/mazama-phases.csv")
        if row["SectionID"] in GLACIER_PEAK}
    assert [mazama[k]["Thickness"] for k in ("BE82-O02", "BE82-O03")] == ["10", "3"]
    assert (mazama["BE82-O04"]["Lower_cm"], mazama["BE82-O04"]["Upper_cm"]) == ("4", "8")
    assert (mazama["BE82-O12"]["Kind"], mazama["BE82-O12"]["Limit_cm"]) == ("upper_limit", "10")
    b = inv.index(inv.rows(inv.DATA / "inputs/glacier-peak-b-phases.csv"), "SectionID")
    for n in ("02", "04"):
        assert all(mazama["BE82-O" + n][k] == b["BE82-B" + n][k] for k in ("Lon", "Lat"))


def test_expanded_field_editions():
    inv.verify_companions()
    grouped = inv.index(datasets(), "slug")
    for slug, additions, n in (("b-tm", {"MORI-3", "MORI-4", "jma-V01", "WASH-2012", "SAKA-1", *inv.JAPAN_SECTIONS}, 172),
                               ("mazama", FOIT_CORES | OREGON_MANTLES | set(inv.MAZAMA_ADDITIONS) | RAINIER | OREGON | PEAT | RIVER_BEDS |
                                SYCAN_AND_SICAMOUS | LAKE_TRANSECT | BANFF | GLACIER_PEAK | WESTERN_LAKES |
                                CORE_LOGS | MARKERS | PAIRED | THESIS_CORES | NORTHERN_SECTIONS | WASHINGTON_SECTIONS | KACHESS_KLAMATH |
                                {"W1993-CC-1B", "W1993-CC-5", "W1993-CC-6B", "M1991-WIG-EX4",
                                 "NRCS-HENKLE", "NRCS-FRYREAR", "NRCS-VESTER", "B2020-247"}, 479)):
        record = grouped[slug]
        edition = record
        base = inv.index(inv.rows(inv.DATA / inv.baseline(record)["reported_file"]), "EvidenceID")
        current = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
        assert len(current) == n and current.keys() - base.keys() == additions
        assert base.keys() - current.keys() == ({"old-031"} if slug == "b-tm" else {"W2015-RM-30M", "S2023-CONNLEY2"})
        changed = {k for k in base.keys() & current.keys() if current[k] != base[k]}
        if slug == "b-tm":
            assert changed == BTM_POSITIONS.keys() | {"kase-nakanogawa", "old-052"}
            port = current["old-052"]
            assert (port["Kind"], port["Thickness"], port["Lower_cm"], port["Upper_cm"]) == ("interval", "", "2", "3")
            chubetsu = current["BT-CHU8"]
            assert (chubetsu["Lat"], chubetsu["Lon"], chubetsu["Thickness"]) == ("43.5783", "142.8942", "1")
            assert current["BT-HK33"]["Thickness"] == "4"
            assert current["BT-TH01"]["Lat"] == "40.950145"
            assert current["BT-HK10"]["Upper_cm"] == "1"
            assert current["BT-HK24"]["Lower_cm"] == "0.2"
            for key, (lat, lon) in BTM_POSITIONS.items():
                expected = dict(base[key], Lat=lat, Lon=lon, Site=current[key]["Site"])
                if key == "old-052":
                    expected.update(Kind="interval", Thickness="", Lower_cm="2", Upper_cm="3")
                assert current[key] == expected
            assert current["tashiro-core"]["Thickness"] == base["old-031"]["Thickness"] == "4"
            assert len({(r["Lat"], r["Lon"]) for r in current.values()}) == n
            assert current["kase-nakanogawa"] == dict(base["kase-nakanogawa"], Site="Nakanogawa hand core")
        else:
            beierle = {"B2020-217", "B2020-245", "B2020-250", "B1997-COPL1", "B1997-LL1",
                       "B1997-LBSL2", "B1997-SUML1", "B1997-SIBL1"}
            for key in beierle:
                assert "hdl:1880/26787" in base[key]["Reference"]
                assert "MSc thesis, doi:10.11575/PRISM/13885" in current[key]["Reference"]
                assert current[key] == dict(base[key], Reference=current[key]["Reference"])
            assert changed == beierle | {
                "B2020-177",
                "Y1990-A104", "B2020-104", "B2020-106", "D2008-EFFINGHAM", "HER2014-DIS",
                "BRILES2005-BOLAN", "N2004-CASTOR", "W1993-CC-1A", "W1993-CC-9", "W1993-CC-11"}
            assert current["B2020-066"]["Thickness"] == "0.2"
            for key, cap in (("B2020-102", "9"), ("B2020-106", "39"), ("B2020-113", "36")):
                assert (current[key]["Kind"], current[key]["Limit_cm"]) == ("upper_limit", cap)
            assert len(CAMP_CREEK) == 6
            for key, log in CAMP_CREEK.items():
                assert current[key] == log
                assert (log["Kind"], log["Limit_cm"]) == ("lower_limit", "2.0")
            assert current["HER2014-DIS"]["Limit_cm"] == str((640 - 593) + (734 - 660))
            assert current["BRILES2005-BOLAN"]["Thickness"] == base["BRILES2005-BOLAN"]["Thickness"] == "0.5"
            assert all(current[k]["Kind"] == "upper_limit" for k in WESTERN_LAKES)
            assert len(CORE_LOGS) == 32
            # Reject the archived longitudes east of the Maligne Range. Keep
            # the two explicitly logged beds at distinct drainage proxies.
            for key, lon, lat, width in (("NEO-8105", "-117.887", "52.811", 70 - 66),
                                         ("NEO-8739", "-117.833", "52.788", 39 - 37)):
                row = current[key]
                assert (row["Lon"], row["Lat"], row["Thickness"]) == (lon, lat, str(width))
            assert current["NEO-42559"]["Thickness"] == "2"
            for key, span in (("BKNOB97-M", 73), ("BTY07-M", 80 - 76)):
                assert (current[key]["Kind"], current[key]["Limit_cm"]) == ("upper_limit", str(span))
            controls = inv.rows(inv.DATA / "audits/Mazama/marker-cores.csv")
            assert {r["EvidenceID"] for r in controls} == MARKERS
            for marker in controls:
                if marker["EvidenceID"] in {"NEO-8105", "NEO-8739", "NEO-42559"}:
                    continue
                row = current[marker["EvidenceID"]]
                assert (row["Kind"], row["Limit_cm"]) == ("upper_limit", marker["Width_cm"])
            assert current["N2004-CASTOR"]["Limit_cm"] == "30"
            assert current["S2019-SCANLON"]["Thickness"] == str(489 - 480)
            assert current["NEO-14883"]["Thickness"] == str(223 - 221)
            eff = current["D2008-EFFINGHAM"]
            assert eff["Thickness"] == base["D2008-EFFINGHAM"]["Thickness"] == "0.5"
            assert "1646 cm" in eff["Reference"]
            assert current["HER2014-STAR"]["Thickness"] == str(90 - 73)
            washington = current["W2008-BG04A"]
            assert (washington["Lower_cm"], washington["Upper_cm"]) == (str(519 - 514), "6")
            for key, ceiling in (("G1994-RGL2", 29), ("P1994-BEAUVAIS", 415 - 330)):
                assert (current[key]["Kind"], current[key]["Limit_cm"]) == ("upper_limit", str(ceiling))
            cores = list(inv.rows(inv.DATA / "sources/mazama/peat-cores.csv"))
            assert {r["EvidenceID"] for r in cores} == PEAT
            for r in cores:
                row = current[r["EvidenceID"]]
                assert row["Kind"] == "upper_limit" and not row["Thickness"]
                assert int(row["Limit_cm"]) == int(r["base"]) - int(r["top"])
            kweo = current["NRCS-KWEO"]
            assert kweo["Kind"] == "upper_limit" and float(kweo["Limit_cm"]) == (26 - 1) * 2.54
            original, revised = base["B2020-104"], current["B2020-104"]
            assert float(original["Thickness"]) == 6
            assert (revised["Kind"], revised["Lower_cm"], revised["Upper_cm"]) == ("interval", "5", "6")
            assert (revised["Lon"], revised["Lat"]) == ("-121.6469", "46.9210")
            before, after = base["Y1990-A104"], current["Y1990-A104"]
            assert (before["Limit_cm"], after["Limit_cm"]) == ("43.0", "30.0")
            assert after == dict(before, Limit_cm="30.0", Evidence=after["Evidence"],
                                 Qualification=after["Qualification"])
            assert current["169S-1033B"]["Thickness"] == current["169S-1034B"]["Thickness"] == "2"
        phases = inv.rows(inv.DATA / record["phases_file"])
        with pytest.raises(ValueError, match="Repeat or composite"):
            inv.expanded_survey(list(current.values()), phases, sorted(additions))


def test_serialization_requires_a_binary_section_decision():
    bed = inv.rows(inv.DATA / "inputs/b-tm-phases.csv")[0]
    for status in ("unknown", "", None):
        with pytest.raises(ValueError, match="coverage"):
            inv.phase_bytes([dict(bed, SectionCompleteness=status)])


@pytest.mark.parametrize("slug,names,counts,sections,unknown,survey_size", [
    # Kawai adds 10/22/23 direct beds after the KS-13 match. Tatsumi
    # leaves the undivided pool and 12 complete markers enter it.
    ("aira-osumi", ("AT1", "AT3", "AT4"), (213, 40, 41), 385, 136, 362),
    ("aniakchak-1931-t1", ("T1", "T2", "T3"), (37, 46, 2), 65, 6, 65),
])
def test_opening_surveys_and_extended_sections(slug, names, counts, sections, unknown, survey_size):
    record = inv.index(datasets(), "slug")[slug]
    path = inv.DATA / record["phases_file"]
    table = read_phases(path)
    strict = design(table, names, undifferentiated_as_total=False)
    assert tuple(strict.direct(i).sum() for i in range(3)) == counts
    assert not strict.assumed_totals
    totals = {r.section for r in table.readings if r.phases == "ALL"}
    assert totals == ({"PP1810B-28"} if slug == "aniakchak-1931-t1" else set())
    assert len(design(table, names).assumed_totals) == unknown
    assert len({r.section for r in table.readings}) == sections
    registered = inv.index(inv.rows(path), "EvidenceID")
    if slug == "aniakchak-1931-t1":
        for n in ("23", "24", "25", "27"):
            row = registered[f"N03-{n}-T2"]
            assert (row["PhaseAttribution"], row["SectionCompleteness"]) == ("certain", "partial")
        for locality in ("UGASHIK", "MESHIK"):
            remnant = registered[f"N03-{locality}"]
            assert (remnant["Limit_cm"], remnant["PhaseAttribution"],
                    remnant["SectionCompleteness"]) == ("0.5", "unknown", "partial")
        dillingham = registered["AN31-COOP-502457"]
        assert (dillingham["Lower_cm"], dillingham["Upper_cm"]) == ("0.3175", "0.47625")
        assert dillingham["SectionCompleteness"] == "partial"
        chignik = registered["AN31-COOP-501716"]
        assert (chignik["Limit_cm"], chignik["PhaseAttribution"], chignik["SectionCompleteness"]) == (
            "0.635", "unknown", "partial")
        cobweb, pit = registered["PP1810B-18"], registered["PP1810B-28"]
        assert (cobweb["Limit_cm"], cobweb["PhaseAttribution"], cobweb["SectionCompleteness"]) == (
            "47", "unknown", "partial")
        assert (pit["Thickness"], pit["SectionCompleteness"]) == ("200", "complete")
    else:
        hagi = registered["AT-HAGI"]
        assert (hagi["Phases"], hagi["Limit_cm"], hagi["SectionCompleteness"]) == ("AT1", "30", "partial")
    opening = inv.rows(inv.DATA / inv.baseline(record)["reported_file"])
    if slug == "aira-osumi":
        assert {k: registered[k]["Thickness"] for k in ("AT-HIKAMI", "AT-NEXCO20")} == {
            "AT-HIKAMI": "20", "AT-NEXCO20": "30"}
        # The early survey used Minamidake. Only the event origin is superseded.
        assert {(r["Vent Lon"], r["Vent Lat"]) for r in opening} == {("130.658888889", "31.577222222")}
        opening = inv.with_model_origin(slug, opening)
    for r in opening:
        if slug == "aira-osumi" and r["EvidenceID"] == "K83-02":
            site = registered["K83-02"]
            assert (r["Lon"], r["Lat"], r["Thickness"]) == ("130.8483", "31.9337", "25")
            assert (site["Lon"], site["Lat"], site["Thickness"]) == ("130.8499727", "31.9219915", "25")
            assert (site["Phases"], site["SectionCompleteness"]) == ("AT1", "partial")
            continue
        assert all(registered[r["EvidenceID"]][k] == r[k] for k in r if k != "Reference")
    survey = inv.rows(inv.DATA / record["reported_file"])
    assert len(inv.index(survey, "EvidenceID")) == len({(r["Lon"], r["Lat"]) for r in survey}) == survey_size


def test_audited_vent_locations_match_active_tables_and_atlas():
    """One explicit model origin per audit, independent of station count or data revision."""
    records = inv.index(datasets(), "slug")
    decisions = inv.index(inv.rows(inv.DATA / "audits/vent-locations.csv"), "slug")
    for slug, decision in decisions.items():
        record = records[slug]
        expected = (float(decision["longitude_E"]), float(decision["latitude_N"]))
        for key in ("phases_file", "reported_file", "file"):
            # Some surveys supply the pair only once for the entire table.
            found = {(float(r["Vent Lon"]), float(r["Vent Lat"]))
                     for r in inv.rows(inv.DATA / record[key]) if r["Vent Lon"] or r["Vent Lat"]}
            assert found == {expected}, (slug, key)
        atlas = json.loads((inv.ROOT / "docs/events" / f"{slug}.json").read_bytes())
        point, = [f["geometry"] for f in atlas["features"] if f["geometry"]["type"] == "Point"]
        assert point["coordinates"] == pytest.approx(expected, abs=1e-7), slug


def test_aniakchak_bomb_screen_and_log_positions():
    rows = inv.index(inv.rows(inv.DATA / "inputs/aniakchak-1931-t1-phases.csv"), "EvidenceID")
    assert not {"N03-36-T3", "N03-52-T2"} & rows.keys()
    basal = rows["N03-15-T2"]
    assert (basal["Phases"], basal["SequenceScope"], basal["PhaseAttribution"]) == (
        "T2|T1+T2", "phase_subset", "ambiguous")
    assert sum(r["SectionID"] == "N03-15" for r in rows.values()) == 1
    wall = rows["N03-38-T2"]
    assert wall["Phases"] == "T2" and wall["SectionCompleteness"] == "partial"
    assert int(wall["Limit_cm"]) == 3 + 5 + 6  # F, K and BB only
    for n, low in {"1": 12, "2": 23, "15": 33, "38": 14, "30": 27.5, "31": 61.5, "44": 25.2,
                   "47": 1, "53": 6.8, "59": 9.7, "66": 27.5, "AC-01": 166.7}.items():
        r = rows[f"N03-{n}-T2"]
        assert r["Kind"] == "lower_limit" and float(r["Limit_cm"]) == low
    assert rows["N03-53-T2"]["Lon"] == rows["N03-53"]["Lon"] != rows["N03-52"]["Lon"]
    assert rows["N03-37-T3"]["Limit_cm"] == "13.5"
    assert rows["PR126A-127"]["Thickness"] == "1.8"
    assert rows["PR126A-127"]["SectionCompleteness"] == "complete"
    assert rows["PR126A-56"]["SectionCompleteness"] == "partial"
    assert rows["PR126A-56"]["Kind"] == "upper_limit"
    assert rows["N03-NA02-10C-fall"]["SequenceScope"] == "phase_subset"
    assert rows["N03-NA02-10C-fall"]["Phases"] == "T2|T3"
    assert rows["N03-NA02-10C-fall"]["PhaseAttribution"] == "ambiguous"
    assert rows["N03-10-T2"]["Limit_cm"] == "12.0"


def test_kita_yamato_ash_contacts():
    bed = inv.index(inv.rows(inv.DATA / "inputs/aira-osumi-phases.csv"), "EvidenceID")["AT-20EEZ-1"]
    assert (float(bed["Lat"]), float(bed["Lon"])) == (39, 133 + 35.7 / 60)
    assert float(bed["Thickness"]) == 134 - 128
    assert (bed["SectionCompleteness"], bed["PhaseAttribution"]) == ("complete", "unknown")


def test_aira_ulleung_ash_contacts():
    table = {
        row["Site"]: row for row in inv.rows(inv.DATA / "inputs/aira-osumi-phases.csv")
        if "GHP-" in row["Site"] or row["Site"] == "13PT-P4"
    }
    expected = {"01GHP-01": "1.5", "01GHP-02": "2.5", "01GHP-04": "0.4",
                "01GHP-05": "1", "01GHP-06": "1", "01GHP-07": "1", "03GHP-02": "9", "03GHP-03": "8",
                "03GHP-05": "7.5", "13PT-P4": "3"}
    assert {core: r["Thickness"] for core, r in table.items()} == expected
    assert float(table["01GHP-02"]["Lon"]) == pytest.approx(129 + 52.76 / 60, abs=1e-9)
    assert float(table["13PT-P4"]["Lat"]) == pytest.approx(37 + 52 / 3600, abs=1e-9)
    for core, r in table.items():
        assert r["SectionID"] == r["EvidenceID"] == "AT-" + core
        assert r["Phases"] == "undifferentiated" and r["SequenceScope"] == "undifferentiated_distal"
        assert r["ThicknessCompleteness"] == r["SectionCompleteness"] == "complete"
        assert r["Kind"] == "measurement" and r["PhaseAttribution"] == "unknown"


def test_aira_holes_and_disjoint_fall():
    p = inv.rows(inv.DATA / "inputs/aira-osumi-phases.csv")
    assert not any("AT2" in r["Phases"] for r in p)
    r = inv.index(p, "EvidenceID")
    assert [r["IODP-U" + h]["Thickness"] for h in ("1426A", "1426D", "1427A", "1428A", "1429C")] == [
        "12", "11.5", "10", "8", "48"]
    assert r["IODP-U1426A"]["Lon"] != r["IODP-U1426D"]["Lon"]
    assert r["KM99-10-AT3"]["Lon"] == "131.503341"
    assert "WB6-T4" in r["WAK-WB6"]["Reference"] and r["WAK-WB6"]["Limit_cm"] == "3"
    s = inv.index(list(inv.section_survey(p)), "EvidenceID")
    assert {"IODP-U1426D", "AT-ODP798C"}.isdisjoint(s) and s["IODP-U1426A"]["Thickness"] == "12"
    oki = r["AT-ODP798C"]
    assert (oki["Lon"], oki["Lat"], oki["Thickness"]) == ("134.7997", "37.0385", "5")
    assert "73–78 cm" in oki["Reference"] and oki["SequenceScope"] == "undifferentiated_distal"
    assert "AT-KH79-3-L3" not in s and s["AT-KH79-3-C3"]["Thickness"] == "1.5"
    assert r["AT-KH79-3-L3"]["Limit_cm"] == "20" and r["AT-KH79-3-L3"]["SectionCompleteness"] == "partial"
    assert {key for key in r if key.startswith("SY94-")} == {f"SY94-{i:02}" for i in range(1, 21)}
    for key in ("SY94-15", "SY94-19"):
        assert r[key]["Phases"] == "AT1" and r[key]["Kind"] == "upper_limit" and key not in s
    hakoi = s["AT-HAKOI"]
    assert (hakoi["Kind"], hakoi["Lower_cm"], hakoi["Upper_cm"]) == ("interval", "0.7", "1")
    assert [s[k]["Thickness"] for k in ("AT-OD1", "AT-OD4")] == ["15", "10"]
    assert s["AT-OD1"]["Lat"] != s["AT-OD4"]["Lat"]
    for key in ("AT-HAKOI", "AT-OD1", "AT-OD4"):
        assert r[key]["SectionCompleteness"] == "complete" and r[key]["PhaseAttribution"] == "unknown"
    assert s["AT-P124"]["Thickness"] == "7.5" and s["AT-CSH1"]["Thickness"] == "12"
    for name, bounds in (("P104", ("12", "17")), ("KH77-3-M2", ("3", "4")), ("KH77-3-M4", ("8", "18"))):
        bed = s["AT-" + name]
        assert (bed["Lower_cm"], bed["Upper_cm"]) == bounds
    assert s["KM99-09"]["Thickness"] == "55" and s["UWA-UT"]["Thickness"] == "38"
    for key, bounds in (("KM99-08", (50, 55)), ("KM99-11", (19, 22)), ("SER-HOSB", (12, 14)),
                        ("WAK-WB3", (11.5, 12))):
        assert (float(s[key]["Lower_cm"]), float(s[key]["Upper_cm"])) == bounds
    with pytest.raises(ValueError, match="Repeated layer"):
        list(inv.section_survey([r["WAK-WB3-later"], dict(r["WAK-WB3"], Phases="AT4")]))
    with pytest.raises(ValueError, match="inconsistent site"):
        list(inv.section_survey([r["UWA-UT"], dict(r["UWA-UT-later"], Lon="132.48")]))


def test_pinatubo_field_markers_and_partial_packages():
    record = inv.index(datasets(), "slug")["pinatubo-1991-layer-c"]
    path = inv.DATA / record["phases_file"]
    t = read_phases(path)
    names = ("A", "B", "C1", "C2", "D")
    strict = design(t, names, undifferentiated_as_total=False)
    assert tuple(strict.direct(i).sum() for i in range(5)) == (29, 101, 51, 50, 35)
    assert len(strict.unresolved) == 62 and not strict.assumed_totals
    assert len(design(t, names).assumed_totals) == 45
    p = inv.index(inv.rows(path), "EvidenceID")
    assert len(p) == 474 and len({r["SectionID"] for r in p.values()}) == 298
    for key, cm in (("A2", "20"), ("A11", "15")):
        recollection = p["Q20-" + key]
        assert (recollection["Phases"], recollection["Kind"], recollection["Limit_cm"]) == (
            "C1+C2", "upper_limit", cm)
    for key, cm in (("A3", "25"), ("A8", "32")):
        pit = p["Q20-" + key + "-pit"]
        assert (pit["PhaseAttribution"], pit["Kind"], pit["Limit_cm"]) == ("unknown", "lower_limit", cm)
    assert p["Q20-A3"]["SectionID"] != p["Q20-A3-pit"]["SectionID"]
    for field in ("Lon", "Lat"):
        assert p["Q20-A3"][field] == p["Q20-A3-pit"][field]
    support = inv.index(inv.rows(inv.PIN / "sample-support.csv"), "EvidenceID")
    samples = inv.rows(inv.SOURCE / "context/paladio-table-2-subsamples.csv")
    cores = inv.rows(inv.SOURCE / "wiesner-wang-table-1.csv")
    stations = inv.rows(inv.SOURCE / "wiesner-2004-table-1.csv")
    expected = {r["unique_section_id"] for r in samples}
    expected.update("WW-" + r["station"] for r in cores if r["core"])
    expected.update("W04-" + r["station"] for r in stations)
    assert set(support) == expected
    for key, row in support.items():
        assert row["Qualification"] and row["Qualification"] in p[key]["Reference"]
    for sample in samples:
        key = sample["unique_section_id"]
        assert sample["published_sample"] in support[key]["SampleOrLocator"].split(" | ")
        assert float(p[key]["Thickness"]) == float(sample["published_total_cm"])
    for core in cores:
        if core["core"]:
            assert support["WW-" + core["station"]]["SampleOrLocator"] == "Core " + core["core"]
    casts = inv.index(inv.rows(inv.SOURCE / "pangaea-coring-events.csv"), "event")
    for source in stations:
        key = "W04-" + source["station"]
        assert support[key]["SampleOrLocator"] == source["coordinate_event"]
        cast = casts[source["coordinate_event"]]
        assert float(p[key]["Lat"]) == float(cast["latitude"])
        assert float(p[key]["Lon"]) == float(cast["longitude"])
        if p[key]["Kind"] == "interval":
            assert float(p[key]["Lower_cm"]) <= float(source["bulk_mm"]) / 10 <= float(p[key]["Upper_cm"])
    assert "whole C composite CAB 1C" in p["P2-CAB-1"]["Reference"]
    assert "KLN 12C1 through KLN 12C4" in p["P2-KLN-12"]["Reference"]
    assert p["P2-KLN-12"]["Thickness"] == "25.0"
    assert "burial depth only" in p["WW-17921-1"]["Reference"]
    assert "zero recovery" in p["WW-17923-1"]["Reference"]
    for key, lo, hi in [("AIR-RPLB", "15", "20"), ("AIR-RPLL", "0.5", "1"), ("AIR-RPLS", "0.5", "1")]:
        window = p[key]
        assert key in strict.unresolved
        assert (window["Kind"], window["Lower_cm"], window["Upper_cm"]) == ("interval", lo, hi)
        assert (window["PhaseAttribution"], window["SectionCompleteness"]) == ("ambiguous", "partial")
    assert "GIK18431-2" in p["W04-SO-140-03"]["Reference"]
    assert "empty cast supplies location only" in p["W04-SO-140-03"]["Reference"]
    assert "GIK18432-1 (MUC) was empty" in p["W04-SO-140-04"]["Reference"]
    assert len({(r["Lon"], r["Lat"]) for r in p.values()}) == 295
    assert all(r["Reference"] and r["Phases"] != "ALL" for r in p.values())
    for station, lower, upper in (("140-25", 72, 16), ("132-41", 47, 14), ("132-37", 14, 27),
                                  ("132-29", 36, 16), ("132-28", 33, 14)):
        r = p["W04-SO-" + station]
        assert (r["SequenceScope"], r["PhaseAttribution"]) == ("undifferentiated_distal", "ambiguous")
        assert f"units I and II {lower} and {upper} mm" in r["Reference"]
        assert int(round(10 * float(r["Thickness"] or r["Upper_cm"]))) == lower + upper
    for key in ("W04-SO-132-13", "WW-17921-1", "WW-17920-1"):
        assert p[key]["PhaseAttribution"] == "ambiguous" and p[key]["Phases"] == "undifferentiated"
    assert p["W04-SO-132-13"]["Thickness"] == "3.1"
    assert p["P4B-D-July12"]["PhaseAttribution"] == "unknown"
    assert p["P4B-D-July12"]["Phases"] == "D-July12"
    assert p["KB-31"]["Thickness"] == "1.5" and "P6-087" not in p
    assert p["K-39-C2"]["Limit_cm"] == "5.5" and "K-03-C2" not in p
    assert p["K-26-C1"]["SectionID"] != p["K-26-C2"]["SectionID"]
    assert p["P7-016"]["PhaseAttribution"] == "ambiguous" and p["P7-016"]["Thickness"] == "2.5"
    assert p["P3-026"]["Kind"] == "upper_limit"
    assert p["P13-059"]["Limit_cm"] == "0.5"
    assert (p["P13-063"]["Lower_cm"], p["P13-063"]["Upper_cm"]) == ("0.1", "1")
    assert p["P4B-D-July12"]["SectionID"] == "P7-096" and "P4B-D-July12" in strict.unresolved
    links = inv.rows(inv.PIN / "paladio-overlay.csv")
    assert len(links) == 71 and len({r["SectionID"] for r in links}) == 54
    for link in links:
        anchor = p[link["SectionID"]]
        bed = p[link["EvidenceID"]]
        for key in ("SectionID", "Site", "Lon", "Lat"):
            assert bed[key] == anchor[key]
        assert anchor["PhaseAttribution"] == "certain"  # no undivided circles
    assert p["P6-068"]["SectionID"] == "P7-099" == p["P13-051"]["SectionID"]
    assert p["P3-015"]["SectionID"] == p["P6-066"]["SectionID"] == "P7-094"
    assert p["P3-013"]["SectionID"] != p["P13-046"]["SectionID"]
    assert p["P3-022"]["SectionID"] != p["P7-091"]["SectionID"]
    with pytest.raises(ValueError, match="survey date at K-28"):
        inv.pinatubo_survey([p["K-28-C1"], dict(p["KB-28"], Reference="Koyaguchi Fig. 3, K-28 B 50 mm, June")])
    assert p["Q20-P2"]["Limit_cm"] == "6" and p["Q20-P2-c"]["Limit_cm"] == "3"
    assert p["Q20-P3"]["Limit_cm"] == "9" and p["Q20-P3-b"]["Limit_cm"] == "8"
    assert p["Q20-P2-c"]["Lon"] == "120.539083"
    pit, ash = p["Q20-P1-b"], p["Q20-P1-b-overlying"]
    assert pit["SectionID"] == ash["SectionID"] != p["Q20-P1"]["SectionID"]
    assert (pit["Lat"], pit["Lon"]) == ("15.245556", "120.446250")
    assert (pit["Limit_cm"], ash["Thickness"]) == ("12", "9")
    assert pit["SectionCompleteness"] == ash["SectionCompleteness"] == "partial"
    assert pit["SectionID"] not in inv.index(inv.rows(inv.DATA / record["reported_file"]), "EvidenceID")
    assert p["H01-05"]["Lat"] != p["W04-SO-140-25"]["Lat"]
    assert p["H01-05"]["Lower_cm"] == "8.5" and p["W04-SO-140-25"]["Thickness"] == "8.8"
    assert p["WW-17921-1"]["Thickness"] == "6.2" and p["WW-17920-1"]["Lower_cm"] == "6.0"
    assert "WW-SCS-C" not in p


def test_pinatubo_panel_registration():
    """Replay both registrations from native symbol centres and the published corrections."""
    from math import dist
    from benchmarks.pinatubo_sections import marks

    groups = marks()
    groups["P7"].extend(groups.pop("P2"))  # Table 2 triangles also compete on Fig. 7
    matrices = {}
    for line in (inv.PIN / "OVERLAYS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| Fig. "):
            frame, mode, _, *coef = (s.strip() for s in line.strip("|").replace("−", "-").split("|"))
            matrices["P" + frame.split()[-1], mode] = tuple(map(float, coef))
    for mode, field in (("dark", "black"), ("water", "water")):
        coords = {}
        for frame in ("P3", "P6", "P7", "P13"):
            a, b, c, d, e, f = (0,) * 6 if frame == "P7" else matrices[frame, mode]
            for mark in groups[frame]:
                lon, lat = mark.xy
                x, y = 40 + (lon - 120) * 874 / 0.75, 23 + (15.5 - lat) * 600.5 / 0.5
                coords[mark.key] = (x + a*x + b*y + c, y + d*x + e*y + f)
        for link in inv.rows(inv.PIN / "paladio-overlay.csv"):
            left, right = link["EvidenceID"], link["SectionID"]
            gap = dist(coords[left], coords[right])
            rival = min(dist(coords[k], coords[m.key]) for k, other in ((left, right), (right, left))
                        for m in groups[other.split("-")[0]] if m.key != other)
            assert gap < rival
            # Published affine coefficients rounded to five decimals.
            assert gap == pytest.approx(float(link[field + "_gap_px"]), abs=0.015)
            assert rival == pytest.approx(float(link[field + "_competitor_px"]), abs=0.015)


def test_pinatubo_precursor_links_and_contributions():
    import numpy as np

    ledger = inv.rows(inv.PIN / "koyaguchi-overlay.csv")
    c = inv.rows(inv.SOURCE / "koyaguchi-figure-3.csv")
    inputs = inv.rows(inv.SOURCE / "context/precursor-thickness.csv")
    markers = [r["id"] for r in c]
    target = np.array([(int(r["c1_x"]), int(r["c1_y"])) for r in c])
    for panel in ("A", "B", "C2"):
        rows = [r for r in ledger if r["panel"] == panel]
        assert [r["marker"] for r in rows] == markers
        xy = [(int(r["x"]), int(r["y"])) for r in rows]
        if panel == "C2":
            assert xy == [(int(r["c2_x"]), int(r["c2_y"])) for r in c]
        else:
            source = {r["matched_field_site"]: r for r in inputs if r["phase"] == panel}
            assert xy == [(int(source[k]["source_x"]), int(source[k]["source_y"])) for k in markers]
        x = np.column_stack((xy, np.ones(len(rows))))
        for i, r in enumerate(rows):
            keep = np.arange(len(x)) != i
            prediction = x[i] @ np.linalg.lstsq(x[keep], target[keep], rcond=None)[0]
            gaps = np.linalg.norm(target - prediction, axis=1)
            assert gaps[i] == pytest.approx(float(r["held_gap_px"]), abs=0.00051)
            assert gaps[keep].min() == pytest.approx(float(r["next_C1_px"]), abs=0.00051)
            assert gaps[i] < gaps[keep].min()
    restored = [r for r in ledger if r["contribution_cm"]]
    assert Counter(r["panel"] for r in restored) == {"A": 6, "B": 33}
    assert len({r["marker"] for r in restored}) == 34
    before = inv.index(inv.rows(inv.DATA / "replay/pinatubo-pre-overlay-reported.csv"), "EvidenceID")
    after = inv.index(inv.rows(inv.DATA / "inputs/pinatubo-1991-layer-c-expanded-reported.csv"), "EvidenceID")
    omitted = {"K-01", "K-25", "K-29", "K-44", "K-26", "K-41"}  # ceilings only or separate visits
    assert set(markers) - before.keys() == set(markers) - after.keys() == omitted
    for k in set(markers) - omitted:
        increment = sum(float(r["contribution_cm"]) for r in restored if r["marker"] == k)
        assert float(after[k]["Limit_cm"]) == pytest.approx(float(before[k]["Limit_cm"]) + increment)


def test_pinatubo_one_preserved_minimum_per_position():
    record = inv.index(datasets(), "slug")["pinatubo-1991-layer-c"]
    edition = record
    survey = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
    fit = inv.index(inv.rows(inv.DATA / edition["file"]), "EvidenceID")
    assert len(survey) == len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 273
    assert not {"Q20-A2", "Q20-A3", "Q20-A11"} & survey.keys()
    assert survey["Q20-A3-pit"]["Limit_cm"] == "25"
    assert survey["Q20-A8-pit"]["Limit_cm"] == "32"
    assert Counter(r["Kind"] for r in survey.values()) == {
        "lower_limit": 234, "measurement": 18, "interval": 15, "upper_limit": 6}
    assert not {"K-26", "K-41", "P13-059", "P6-066", "H01-03", "Q20-P2-c"} & survey.keys()
    assert not {"P6-068", "P13-063", "P3-015", "P13-051", "P3-027", "P6-097"} & survey.keys()
    for key, low in {"P7-096": 45.5, "K-28": 38, "K-26-June": 8, "K-41-June": 8, "K-39": 12.4,
                     "K-31": 17.8, "P7-066": 1, "P7-074": 18.1, "P7-082": 25.5, "P7-094": 43,
                     "Q20-P2": 14, "Q20-P3": 13, "P6-114": 1.3, "P7-099": 56}.items():
        assert float(survey[key]["Limit_cm"]) == low
        assert fit[key]["Thickness"] == fit[key]["Reported_lower_limit_cm"] == survey[key]["Limit_cm"]
    assert fit["WW-17920-1"]["Upper_cm"] == "6.5" and fit["WW-17954-1"]["Kind"] == "upper_limit"


def test_taupo_unit_y_sections_and_boundaries():
    record = inv.index(datasets(), "slug")["taupo-232"]
    path = inv.DATA / record["phases_file"]
    p = inv.index(inv.rows(path), "EvidenceID")
    pullar = inv.index(inv.rows(inv.TAUPO / "pullar.csv"), "SectionID")
    assert {k for k in p if k.startswith("P80-")} == pullar.keys()
    assert len(pullar) == 31
    for key, site in pullar.items():
        bed = p[key]
        assert bed["Kind"] == bed["ThicknessCompleteness"] == "upper_limit"
        assert bed["Limit_cm"] == site["Upper_cm"] and not bed["Thickness"]
        assert bed["SectionCompleteness"] == "complete" and bed["PhaseAttribution"] == "unknown"
        assert bed["Phases"] == "undifferentiated" and site["Grid"] in bed["Reference"]
        assert int(site["Zero_px"]) < int(site["Top_px"]) < int(site["Base_px"])
        assert int(site["Two_m_px"]) - int(site["Zero_px"]) in range(256, 264)
    assert p["P80-06"]["Limit_cm"] == "20" and p["P80-78"]["Limit_cm"] == "130"
    for r in inv.rows(inv.TAUPO / "wairoa.csv") + inv.rows(inv.TAUPO / "deep-pits.csv"):
        assert p[r["EvidenceID"]] == r
    for key, lon, lat, kind, depth in (
        ("TP-MD06-3008", "179.5340000", "-38.5353333", "upper_limit", "4.5"),
        ("TP-MD06-3009", "179.3615000", "-38.1170000", "measurement", "5"),
    ):
        core = p[key]
        assert (core["Lon"], core["Lat"], core["Kind"], core["Limit_cm"] or core["Thickness"]) == (lon, lat, kind, depth)
        assert core["Phases"] == "undifferentiated" and core["SectionCompleteness"] == "complete"
    offshore = inv.index(inv.rows(inv.TAUPO / "iodp.csv"), "EvidenceID")
    assert {k: p[k] for k in offshore} == offshore
    assert {k: (r["Kind"], r["Thickness"] or r["Limit_cm"]) for k, r in offshore.items()} == {
        "TP-U1519D": ("measurement", "2"), "TP-U1519E": ("upper_limit", "3"), "TP-U1520D": ("measurement", "2")}
    tapapa, = inv.rows(inv.TAUPO / "tapapa.csv")
    assert p["TP-TAPAPA"] == tapapa
    assert (tapapa["Kind"], tapapa["Limit_cm"], tapapa["SectionCompleteness"]) == ("lower_limit", "20", "partial")
    assert len(p) == 1404 and len({r["SectionID"] for r in p.values()}) == 340
    assert len({(r["Lon"], r["Lat"]) for r in p.values()}) == 338
    assert Counter(r["Kind"] for r in p.values()) == {
        "measurement": 1086, "interval": 95, "upper_limit": 79, "lower_limit": 144}
    assert all(r["Reference"] and r["SequenceScope"] != "cumulative_all" for r in p.values())
    names = tuple("+".join(("Y1", "Y2", inv.HATEPE, inv.ROTONGAIO, inv.PLINIAN, "umbrella")).split("+"))
    table = read_phases(path)
    strict = design(table, names, undifferentiated_as_total=False)
    assert len(strict.unresolved) == 33 + len(pullar) and not strict.assumed_totals
    assert design(table, names).unresolved == ("TP-E4", "TP-LT24-Y6star")
    assert len(design(table, names).assumed_totals) == 31 + len(pullar)
    pupuke, = inv.rows(inv.DATA / "audits/taupo-232/pacific.csv")
    assert p["TP-PUP606"] == pupuke and pupuke["Thickness"] == "0.1"
    assert pupuke["PhaseAttribution"] == "unknown"
    assert tuple(strict.direct(i).sum() for i in range(len(names))) == (
        31, 14, 111, 106, 88, 92, 121, 115, 147, 125, 121, 93, 18, 16, 12, 25, 8, 4)
    for original in inv.rows(inv.DATA / inv.baseline(record)["reported_file"]):
        r = p[original["EvidenceID"]]
        assert r["Phases"] == "RnC" and all(r[k] == v for k, v in original.items())
    assert p["RNC-165"]["Upper_cm"] == "2" and p["RNC-011-RnF"]["Limit_cm"] == "23"
    assert not {"RNC-029-HaA", "RNC-029-HaB", "RNC-061-HaC", "RNC-135"} & p.keys()
    for key, low, high in [("RNC-033-RnA", "0.8", "1.5"), ("RNC-071-RnE", "26", "27"),
                           ("T23-415-Y5", "38", "46")]:
        assert (p[key]["Lower_cm"], p[key]["Upper_cm"]) == (low, high)
    assert p["RNC-135-Rn_bulk"]["Limit_cm"] == "4.5"
    assert p["WW-30-Y1"]["Thickness"] == "65" and p["WW-63-Y1"]["Thickness"] == "1.0"
    assert p["WW-30-Y1"]["SectionID"] != p["RNC-004"]["SectionID"]
    assert p["T23-A-Y5base"]["Limit_cm"] == "4" and p["T23-J17-Y5base"]["Limit_cm"] == "0.1"
    assert p["T23-E-RnG3"]["Thickness"] == "0.7"
    assert p["TUT-4-1c"]["PhaseAttribution"] == "ambiguous" and p["TUT-4-1c"]["Thickness"] == "2.5"


def test_taupo_offshore_and_lake_contacts():
    record = inv.index(datasets(), "slug")["taupo-232"]
    phase = inv.index(inv.rows(inv.DATA / record["phases_file"]), "EvidenceID")
    survey = inv.index(inv.rows(inv.DATA / record["reported_file"]), "EvidenceID")
    additional = {r["SectionID"] for r in inv.rows(inv.TAUPO / "wairoa.csv")} | {"DP-P0501"}
    assert [r for key, r in survey.items() if key != "V60-GAL" and key not in additional
            and not key.startswith(("TP-", "R87-", "C87-", "TK73-", "P80-"))] == inv.rows(
        inv.DATA / record["previous_inputs"][0]["reported_file"])
    for station, start, stop, west in (("S936", 2, 6, 178 + 57/60), ("R646", 0, 5, 177.5),
                                       ("S932", 5, 20, 176 + 11.9/60)):
        key = "TP-" + station
        bed = phase[key]
        assert bed["SequenceScope"] == "undifferentiated_distal"
        assert float(bed["Lon"]) == pytest.approx(-west, abs=1e-7)
        assert bed["SectionCompleteness"] == ("complete" if start else "partial")
        assert survey[key]["Thickness" if start else "Limit_cm"] == str(stop - start)
    assert phase["TP-E4"]["PhaseAttribution"] == "ambiguous"
    assert phase["TP-LT24"]["Phases"] == "+".join(("Y2", inv.HATEPE, inv.ROTONGAIO, inv.PLINIAN))
    late = phase["TP-LT24-Y6star"]
    assert late["Phases"] == "umbrella" and late["PhaseAttribution"] == "ambiguous"
    assert late["SectionID"] == "TP-LT24" and late["Thickness"] == "1"
    assert phase["TP-LT24"]["Thickness"] == "6" and "TP-LT24-Y6star" not in survey
    assert phase["TP-WAI"]["Phases"] == "+".join(("Y2", inv.HATEPE, inv.PLINIAN, "umbrella"))
    for key, value in (("TP-E4", "0.6"), ("TP-LT24", "7"), ("TP-WAI", "20")):
        assert phase[key]["SectionCompleteness"] == "complete"
        assert survey[key]["Kind"] == "measurement" and survey[key]["Thickness"] == value


def test_taupo_soil_profiles_stop_in_ash():
    record = inv.index(datasets(), "slug")["taupo-232"]
    phase = inv.index(inv.rows(inv.DATA / record["phases_file"]), "EvidenceID")
    survey = inv.index(inv.rows(inv.DATA / record["reported_file"]), "EvidenceID")
    for key, top, contact, bottom in (("06", 64, 95, 102), ("07", 73, 113, 119),
                                      ("08", 83, 148, 155), ("11", 79, 105, 107)):
        section = "R87-" + key
        lapilli, ash = phase[section + "-Y5"], phase[section + "-Rn"]
        assert lapilli["SectionCompleteness"] == ash["SectionCompleteness"] == "partial"
        assert lapilli["Thickness" if key in ("06", "07") else "Limit_cm"] == str(contact - top)
        assert ash["Limit_cm"] == str(bottom - contact)
        assert survey[section]["Limit_cm"] == str(bottom - top)
    assert survey["R87-04"]["Limit_cm"] == "15"


def test_taupo_partial_sections_and_shared_coordinates():
    edition = inv.index(datasets(), "slug")["taupo-232"]
    survey = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
    fit = inv.index(inv.rows(inv.DATA / edition["file"]), "EvidenceID")
    assert len(survey) == len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 331
    assert survey["DP-P0501"]["Limit_cm"] == str(4 + 2 + 50)
    assert Counter(r["Kind"] for r in survey.values()) == {
        "lower_limit": 270, "measurement": 21, "interval": 6, "upper_limit": 34}
    cores = inv.index(inv.rows(inv.TAUPO / "tan0810.csv"), "EvidenceID")
    assert len(cores) == 8
    for key, log in cores.items():
        site = survey[key]
        assert site["Kind"] == log["Kind"]
        assert float(site["Lon"]) == pytest.approx(float(log["LonDegE"]) + float(log["LonMinE"]) / 60, abs=1e-7)
        assert float(site["Lat"]) == pytest.approx(-float(log["LatDegS"]) - float(log["LatMinS"]) / 60, abs=1e-7)
        assert float(log["Lower_cm"]) <= float(log["Width_cm"]) <= float(log["Upper_cm"])
        if site["Kind"] == "lower_limit":
            assert site["Limit_cm"] == log["Lower_cm"] and not site["Upper_cm"]
        elif key == "TP-TAN0810-11":
            assert site["Kind"] == "upper_limit" and site["Limit_cm"] == log["Upper_cm"] == "3.25"
        elif key == "TP-TAN0810-12":
            assert (site["Kind"], site["Thickness"]) == ("measurement", "3")
        else:
            assert (site["Lower_cm"], site["Upper_cm"]) == (log["Lower_cm"], log["Upper_cm"])
    # The thick overlying turbidite is separate from the primary ash.
    assert survey["TP-TAN0810-6"]["Upper_cm"] == "1.5"
    for number in (4221, 4274, 4263, 4224):
        bed = survey[f"TP-Y6-{number}"]
        if number in {4221, 4274}:
            assert (bed["Kind"], bed["Lower_cm"], bed["Upper_cm"]) == ("interval", "2", "3")
        else:
            assert (bed["Kind"], bed["Limit_cm"]) == ("lower_limit", "2")
    for key, inches in (("KR", 6), ("WT", 4), ("RR", 4), ("AE", 8)):
        item = survey["PA65-" + key]
        assert item["Kind"] == "measurement"
        assert float(item["Thickness"]) == pytest.approx(inches * 2.54)
    assert survey["BY23-P04"]["Limit_cm"] == "10"
    for row in inv.rows(inv.TAUPO / "pullar.csv"):
        key = row["SectionID"]
        assert survey[key]["Limit_cm"] == fit[key]["Limit_cm"] == row["Upper_cm"]
        assert survey[key]["Kind"] == fit[key]["Kind"] == "upper_limit"
    for key, cm in {"TK73-KR": 4, "C87-01": 300, "C87-02": 180, "C87-04a": 100,
                    "C87-16": 200, "C87-16a": 150}.items():
        assert survey[key]["Kind"] == "lower_limit" and float(survey[key]["Limit_cm"]) == cm
    bed, = inv.rows(inv.DATA / "audits/taupo-232/vucetich.csv")
    assert bed["Phases"] == inv.PLINIAN and bed["ThicknessCompleteness"] == "complete"
    assert bed["SectionCompleteness"] == "partial"
    assert survey["V60-GAL"]["Kind"] == "lower_limit"
    assert survey["V60-GAL"]["Limit_cm"] == bed["Thickness"] == "30.48"
    assert not {"T23-E", "W20-7", "T23-J17", "T23-J10"} & survey.keys()
    for key, low in {"T23-A": 15.5, "T23-G": 181.5, "T23-F": 13.1, "W20-2": 146, "W20-4": 98,
                     "RNC-174": 400, "TUT-4": 5, "T23-415": 41, "WW-30": 65}.items():
        assert float(survey[key]["Limit_cm"]) == low
        assert fit[key]["Thickness"] == fit[key]["Reported_lower_limit_cm"] == survey[key]["Limit_cm"]
    assert fit["LP-7E"]["Lat"] == "-37.9533333" and fit["LP-7E"]["Kind"] == "interval"
    assert (fit["LP-7E"]["Lower_cm"], fit["LP-7E"]["Upper_cm"]) == ("0.5", "1")
    assert (fit["MR2"]["Lower_cm"], fit["MR2"]["Upper_cm"]) == ("1", "2")
    assert fit["MB3"]["Thickness"] == fit["MB2"]["Thickness"] == "2"
    assert float(fit["MB3"]["Lat"]) > float(fit["MB2"]["Lat"])


def test_askja_station_ties_use_both_panels_and_allow_for_alternatives():
    import numpy as np
    from scipy.spatial.distance import cdist

    audit = inv.DATA / "audits/askja-1875"
    src = inv.DATA / "sources/askja-1875"
    ties = inv.index(inv.rows(audit / "coincidences.csv"), "C_id")
    assert set(ties) == {f"ASK-C-{n:03d}" for n in range(20, 88)}
    phases = inv.index(inv.rows(inv.DATA / "inputs/askja-1875-phases.csv"), "EvidenceID")

    def xy(rows):
        return np.array([(float(r["x_px"]), float(r["y_px"])) for r in rows])

    def controls(path, lake):
        return np.vstack([lake, xy(r for r in inv.rows(path) if r["role"] == "fit")])

    b = controls(audit / "layer-c/controls.csv", (276, 1280))
    a = controls(src / "controls.csv", (257, 631))
    transform = np.linalg.lstsq(np.c_[b, np.ones(len(b))], a, rcond=None)[0]
    for panel in ("medial", "regional"):
        c = [r for r in inv.rows(audit / "layer-c/sparks-figure-10b.csv") if r["panel"] == panel]
        d = [r for r in inv.rows(src / "sparks-figure-10a.csv") if r["panel"] == panel]
        x, y = xy(c), xy(d)
        mapped = x - [18, 653] if panel == "medial" else np.c_[x, np.ones(len(x))] @ transform
        distance = cdist(mapped, y)
        nearest = distance.argmin(axis=1)

        def gaps(matrix, i, j):
            return matrix[i, j], min(np.delete(matrix[i], j)), min(np.delete(matrix[:, j], i))

        def clear(gap, other_d, other_c):
            return gap <= 5 and min(other_d, other_c) >= max(6, gap + 3)

        held = {"tip_order", "facies", "label"}
        anchors = [i for i, j in enumerate(nearest) if ties[c[i]["id"]]["decision"] not in held
                   and distance[i, j] <= 4 and min(gaps(distance, i, j)[1:]) >= 8]
        for i, j in enumerate(nearest):
            key = c[i]["id"]
            tie = ties[key]
            assert tie["D_id"] == d[j]["id"]
            candidates = [k for k in anchors if k != i and nearest[k] != j]
            other = sorted(candidates, key=lambda k: np.linalg.norm(x[k] - x[i]))[:5]
            shift = np.median(x[other] - y[nearest[other]], axis=0)
            global_gaps = gaps(distance, i, j)
            local_gaps = gaps(cdist(x - shift, y), i, j)
            checks = ("dx_px", "dy_px", "dist_px", "next_D_px", "next_C_px", "local_shift_x",
                      "local_shift_y", "local_px", "local_next_D_px", "local_next_C_px")
            np.testing.assert_allclose([float(tie[k]) for k in checks],
                                       [*(mapped[i] - y[j]), *global_gaps, *shift, *local_gaps], atol=.0051)
            if key in phases:
                match = clear(*global_gaps) and clear(*local_gaps) and tie["decision"] not in held
                assert (tie["decision"] == "pair") == match
                assert phases[key]["SectionID"] == (d[j]["id"] if match else key)


def test_askja_fall_packages_and_distal_pits():
    record = inv.index(datasets(), "slug")["askja-1875"]
    path = inv.DATA / record["phases_file"]
    p = inv.index(inv.rows(path), "EvidenceID")
    assert len(p) == 211 and all(r["Reference"] and r["SequenceScope"] != "cumulative_all" for r in p.values())
    for original in inv.rows(inv.DATA / inv.baseline(record)["reported_file"]):
        r = p[original["EvidenceID"]]
        assert r["Phases"] == "D" and all(r[k] == v for k, v in original.items())
    assert Counter(r["Phases"] for r in p.values()) == {
        "D": 136, "C1|C1+C2ash": 66, "B": 1, "C1": 1, "IA": 1, "undifferentiated": 6}
    assert not {"ASK-C-019", "ASK-C-051", "ASK-C-071", "ASK-D-009", "ASK-D-010"} & p.keys()
    table = read_phases(path)
    names = ("IA", "B", "C1", "C2ash", "D")
    strict = design(table, names, undifferentiated_as_total=False)
    assert len(strict.unresolved) == 6 and not strict.assumed_totals
    assert design(table, names).assumed_totals == ("ASK-SG25",)
    assert tuple(strict.direct(i).sum() for i in range(5)) == (1, 1, 1, 0, 136)
    assert strict.operators.count(((2,), (2, 3))) == 66
    assert p["ASK-X1-IA"]["Kind"] == "upper_limit" and p["ASK-X1-IA"]["Limit_cm"] == "11"
    assert p["ASK-X1-B"]["Upper_cm"] == "38" and p["ASK-X1-C1"]["Upper_cm"] == "254"
    edition = record
    survey = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
    fit = inv.index(inv.rows(inv.DATA / edition["file"]), "EvidenceID")
    layer_c = [r for r in p.values() if r["EvidenceID"].startswith("ASK-C-")]
    paired = [r for r in layer_c if r["SectionID"] != r["EvidenceID"]]
    assert Counter(r["Site"].split()[2] for r in paired) == {"medial": 27, "regional": 21}
    assert len({r["SectionID"] for r in paired}) == len(paired)
    assert len(survey) == len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 208 - len(paired)
    assert Counter(r["Kind"] for r in survey.values()) == {
        "lower_limit": 202 - len(paired), "upper_limit": 5, "measurement": 1}
    for c in paired:
        key = c["SectionID"]
        d = p[key]
        assert key.startswith("ASK-D-") and c["EvidenceID"] not in survey
        assert all(c[k] == d[k] == survey[key][k] for k in ("Site", "Lon", "Lat"))
        assert c["SectionCompleteness"] == d["SectionCompleteness"] == "partial"
        assert float(survey[key]["Limit_cm"]) == pytest.approx(float(c["Thickness"]) + float(d["Thickness"]))
    for key in ("ASK-C-020", "ASK-C-049", "ASK-C-052", "ASK-C-067", "ASK-C-072"):
        assert p[key]["SectionID"] == key and key in survey
    assert survey["ASK-X1"]["Limit_cm"] == "419"  # D 179 + C1 214 + B 26, no IA ceiling or C2 current
    assert "ASK-0761-C1" not in p  # Meara assigns C1 at this section to a density current.
    assert survey["ASK-0761"]["Limit_cm"] == p["ASK-0761"]["Thickness"] == "290"
    assert survey["ASK-SG25"]["Thickness"] == "2"
    assert {k: r["Limit_cm"] for k, r in fit.items() if r["Kind"] == "upper_limit"} == {
        "ASK-SG21": "77", "ASK-SG24": "68", "ASK-SG28": "20", "ASK-SG34": "24", "ASK-SG35": "19"}
    for key, r in survey.items():
        if r["Kind"] == "lower_limit":
            assert fit[key]["Thickness"] == fit[key]["Reported_lower_limit_cm"] == r["Limit_cm"]


def test_chichon_logged_falls_and_marsh_core():
    record = inv.index(datasets(), "slug")["el-chichon-1982"]
    path = inv.DATA / record["phases_file"]
    original = inv.rows(inv.DATA / inv.baseline(record)["reported_file"])
    phases = list(inv.chichon_phases(original))
    survey = list(inv.section_survey(phases))
    assert inv.expanded_phase_bytes(record["slug"], phases, survey) == path.read_bytes()
    p = inv.index(inv.rows(path), "EvidenceID")
    assert len(p) == 131 and len({r["SectionID"] for r in p.values()}) == 123
    assert all(r["Reference"] and r["SequenceScope"] != "cumulative_all" for r in p.values())
    eroded = {"ECB-025", "ECB-038"} | {f"ECB-{i:03d}" for i in range(40, 59)}
    assert eroded <= p.keys()
    for row in original:
        bed = p[row["EvidenceID"]]
        if row["EvidenceID"] in eroded:
            assert (bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == ("minimum", "partial")
            assert bed["Reference"].startswith(row["Reference"]) and "p. 130" in bed["Reference"]
            row = dict(row, Thickness="", Kind="lower_limit", Limit_cm=row["Thickness"], Reference=bed["Reference"])
        assert bed["Phases"] == "B" and all(bed[k] == v for k, v in row.items())
    table = read_phases(path)
    strict = design(table, ("A1", "A2", "B", "C"), undifferentiated_as_total=False)
    assert tuple(strict.direct(i).sum() for i in range(4)) == (4, 1, 77, 10)
    assert set(strict.unresolved) == {"EC-POZ", "EC-OST", "EC-NIC", "EC-TEC"}
    assert strict.operators.count(((0, 1),)) == 28
    assert strict.operators.count(((0,), (0, 1))) == 7
    assert not {"EC-SM-3-C", "EC-SM-75-C", "EC-SM-84-C"} & p.keys()
    assert p["EC-SM-52-A"]["Limit_cm"] == "13"
    assert p["EC-SM-104-B"]["Limit_cm"] == "0.5"
    assert p["EC-TEC"]["Kind"] == "upper_limit" and p["EC-TEC"]["Limit_cm"] == "15"
    assert p["EC-APR3"]["Phases"] == "A2"
    assert p["EC-POZ"]["Thickness"] == "0.1"  # 1 mm bed at 1 cm depth
    assert float(p["EC-POZ"]["Lat"]) == pytest.approx(18.496825, abs=1e-6)
    assert float(p["EC-POZ"]["Lon"]) == pytest.approx(-92.523818, abs=1e-6)

    edition = record
    survey = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
    fit = inv.index(inv.rows(inv.DATA / edition["file"]), "EvidenceID")
    assert len(survey) == len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 118
    assert Counter(r["Kind"] for r in survey.values()) == {"lower_limit": 116, "interval": 1, "measurement": 1}
    assert not {"EC-APR3", "EC-NIC", "EC-TEC", "EC-EG-134", "EC-EG-134b"} & survey.keys()
    assert survey["EC-SM-3b-3.68"]["Limit_cm"] == "5"
    assert survey["EC-SM-3b-3.7"]["Limit_cm"] == "9"
    assert survey["EC-EG-133"]["Limit_cm"] == "19"
    assert survey["EC-SM-107"]["Limit_cm"] == "7"
    assert survey["EC-SM-104"]["Limit_cm"] == "5.5"
    assert (fit["EC-OST"]["Lower_cm"], fit["EC-OST"]["Upper_cm"]) == ("15", "20")
    for key, r in survey.items():
        if r["Kind"] == "lower_limit":
            assert fit[key]["Kind"] == "measurement"
            assert fit[key]["Thickness"] == fit[key]["Reported_lower_limit_cm"] == r["Limit_cm"]


def test_hudson_logged_heights_exclude_wind_drift():
    layers = inv.rows(inv.DATA / "audits/hudson-1991/scasso-layers.csv")
    totals = {}
    for site, count in (("Los Antiguos", 9), ("Estancia El Volcán", 13), ("Chile Chico", 8)):
        stack = [r for r in layers if r["Column"] == site]
        assert len(stack) == count
        base = float(stack[0]["Base_y"])
        last, before = base, 0
        for row in stack:
            assert float(row["Base_y"]) == last
            last = float(row["Top_y"])
            # Fig. 2. The 0–4 cm ticks are 141.5 pixels apart.
            height = round(40 * (base - last) / 141.5)
            assert height - before == 10 * float(row["Thickness_cm"]) > 0
            if row["Layer"] != "10":
                totals[site] = height
            else:
                assert site == "Chile Chico" and row["Material"] == "drift"
            before = height
    assert totals == {"Los Antiguos": 80, "Estancia El Volcán": 110, "Chile Chico": 105}


def test_hudson_two_falls_and_partial_columns():
    record = inv.index(datasets(), "slug")["hudson-1991"]
    path = inv.DATA / record["phases_file"]
    original = inv.rows(inv.DATA / inv.baseline(record)["reported_file"])
    phases = list(inv.hudson_phases(original))
    survey = list(inv.hudson_survey(phases))
    assert inv.expanded_phase_bytes(record["slug"], phases, survey) == path.read_bytes()
    p = inv.index(inv.rows(path), "EvidenceID")
    assert len(p) == 186 and len({r["SectionID"] for r in p.values()}) == 166
    assert all(r["Reference"] and r["SequenceScope"] != "cumulative_all" for r in p.values())
    table = read_phases(path)
    phases = ("I", "II-A", "II-B", "II-C", "II-late")
    strict = design(table, phases, undifferentiated_as_total=False)
    assert tuple(strict.direct(i).sum() for i in range(5)) == (8, 7, 6, 4, 4)
    assert strict.operators.count(((1, 2, 3, 4),)) == 40
    assert strict.operators.count(((3, 4),)) == 2
    assert strict.operators.count(((2, 3, 4),)) == 1
    interim = {f"H91-I0{i}" for i in range(1, 6)}
    assert all(p[k]["PhaseAttribution"] == "ambiguous" for k in interim)
    local = {f"H91-T-CCL1_S0{i}-{unit}" for i in (1, 2, 3) for unit in ("basal", "upper")}
    assert set(design(table, phases).unresolved) == interim | local
    unresolved = {k for k, row in p.items() if row["PhaseAttribution"] == "unknown"}
    assert set(strict.unresolved) == unresolved | interim
    for key in ("H91-T-LS_G02", "H91-T-LS_G03"):
        assert p[key]["Phases"] == p["H91-T-LS_G01"]["Phases"]
        assert key not in strict.unresolved
    assert strict.operators.count(((0,), (0, 1, 2, 3, 4))) == 1
    linked = inv.rows(inv.DATA / "audits/hudson-1991/horizon-links.csv")
    assert strict.operators.count(((1, 2, 3, 4), (0, 1, 2, 3, 4))) == 17 + len(linked)
    assert (p["H91-PC0607B"]["Thickness"], p["H91-PC0607B"]["SectionCompleteness"]) == ("1", "complete")
    assert p["H91-I05"]["Kind"] == "upper_limit" and p["H91-I05"]["Limit_cm"] == "1"
    assert (p["H91-PC"]["Lower_cm"], p["H91-PC"]["Upper_cm"]) == ("0.5", "0.7")

    edition = record
    survey = inv.index(inv.rows(inv.DATA / edition["reported_file"]), "EvidenceID")
    fit = inv.index(inv.rows(inv.DATA / edition["file"]), "EvidenceID")
    assert len(survey) == len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 161
    assert Counter(r["Kind"] for r in survey.values()) == {
        "lower_limit": 54, "interval": 4, "measurement": 101, "upper_limit": 2}
    for core, limit in (("LM01a", "11"), ("LM02", "9")):
        key = "H91-C-" + core
        for row in (p[key], survey[key], fit[key]):
            assert (row["Kind"], row["Limit_cm"], row["Thickness"]) == ("upper_limit", limit, "")
    assert (p["H91-BR4A"]["Thickness"], survey["H91-BR4A"]["Limit_cm"]) == ("0.8", "0.8")
    assert p["H91-BR4A"]["Lon"] != p["H91-PC"]["Lon"]
    fields = inv.rows(inv.DATA / "audits/hudson-1991/aysen-fields.csv")
    assert Counter(r["Phases"] for r in fields) == {"I": 5, "+".join(phases[1:]): 17}
    for field in fields:
        key = field["EvidenceID"]
        assert p[key]["SectionCompleteness"] == "partial" and p[key]["PhaseAttribution"] == "certain"
        assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("lower_limit", field["Lower_cm"])
        assert p[key]["Upper_cm"] == field["Upper_cm"]
    assert (p["H91-EA17"]["Lower_cm"], p["H91-EA17"]["Upper_cm"]) == ("32", "59")
    ja = p["H91-JA12"]
    assert ja["Phases"] == "+".join(phases[1:])
    assert (ja["ThicknessCompleteness"], ja["SectionCompleteness"]) == ("complete", "complete")
    assert survey["H91-JA12"]["Thickness"] == ja["Thickness"] == "4"
    assert survey["H91-K17"]["Limit_cm"] == "54.0" and "H91-RI4" not in survey
    for key, cm in (("H91-LA91", "8"), ("H91-PM", "5"), ("H91-EV94", "11")):
        bed = p[key]
        assert (bed["Phases"], bed["Thickness"]) == ("+".join(phases[1:]), cm)
        assert (bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == ("complete", "partial")
        assert survey[key]["Limit_cm"] == cm
    shore = p["H91-RJ91"]
    assert (shore["Lower_cm"], shore["Upper_cm"], survey["H91-RJ91"]["Limit_cm"]) == ("5.5", "8.5", "5.5")
    bed = p["H91-NE93"]
    assert (bed["Phases"], bed["Thickness"], bed["SectionCompleteness"]) == ("I", "10", "partial")
    assert survey["H91-NE93"]["Limit_cm"] == "10" and not survey["H91-NE93"]["Thickness"]
    bed = p["H91-DB93"]
    assert (bed["Lower_cm"], bed["Upper_cm"], bed["SectionCompleteness"]) == ("110", "130", "partial")
    assert survey["H91-DB93"]["Limit_cm"] == fit["H91-DB93"]["Reported_lower_limit_cm"] == "110"
    ay = p["H91-AY20"]
    assert (ay["SequenceScope"], ay["SectionCompleteness"]) == ("phase_subset", "complete")
    assert ay["Phases"] == "I|I+II-A+II-B+II-C+II-late"
    assert p["H91-LJe14B-E1"]["Phases"] == "II-A+II-B+II-C+II-late|I+II-A+II-B+II-C+II-late"
    glass = inv.rows(inv.DATA / "audits/hudson-1991/glass.csv")
    assert len(glass) == 21 and sum(r["EarthChem"] == "yes" for r in glass) == 19
    hits = {r["IGSN"][-1]: r["FieldID"] for r in glass if r["FieldID"] in p
            and p[r["FieldID"]]["PhaseAttribution"] == "ambiguous"}
    assert set(hits) == set("13456789ADEGIJKL")
    primary = [r for r in glass if r["EarthChem"] == "yes" and r["SESAR_year"] == "1991"]
    assert len(primary) == 18
    assert [sum(int(r[k]) for r in primary) for k in ("Analyses", "Accepted", "II_window")] == [364, 363, 350]
    for suffix, key in hits.items():
        assert p[key]["Phases"] == p["H91-LJe14B-E1"]["Phases"]
        assert "10.58052/IERTS000" + suffix in p[key]["Reference"]
    assert p["H91-T-LS_W03"]["PhaseAttribution"] == "unknown"  # 1971 sampled
    for row in (ay, survey["H91-AY20"], fit["H91-AY20"]):
        assert (row["Lon"], row["Lat"]) == ("-72.949", "-45.435")
        assert (row["Kind"], row["Lower_cm"], row["Upper_cm"]) == ("interval", "1.5", "2.5")
    assert not interim & survey.keys()
    assert {r["EvidenceID"] for r in original} - survey.keys() == {"H91-T-LS_G04"}
    for r in original:
        key = r["EvidenceID"]
        if key.startswith("H91-K"):
            beds = [t for t in p.values() if t["SectionID"] == key]
            assert [u for t in beds for u in t["Phases"].split("+")] == list(phases[1:])
            assert sum(float(t["Thickness"]) for t in beds) == float(survey[key]["Limit_cm"]) == float(r["Thickness"])
    for key, row in survey.items():
        if row["Kind"] == "lower_limit":
            assert fit[key]["Kind"] == "measurement"
            assert fit[key]["Thickness"] == fit[key]["Reported_lower_limit_cm"] == row["Limit_cm"]
    assert survey["H91-PC"]["Limit_cm"] == survey["H91-PA"]["Limit_cm"] == "0.5"
    ls = p["H91-C-LS01"]
    assert (ls["Lon"], ls["Lat"], ls["Thickness"]) == ("-72.092686", "-46.2436", "5.5")
    assert "IERTS0001" in ls["Reference"] and fit["H91-C-LS01"]["Thickness"] == "5.5"
    archive = json.loads((inv.DATA / record["archive_evidence"]).read_text())
    assert "H91-C-LS01" not in {r["id"] for r in archive["sites"]}
    assert fit["H91-SD3"]["Thickness"] == "3"
    assert (fit["H91-SD2"]["Lower_cm"], fit["H91-SD2"]["Upper_cm"]) == ("19", "27")
    assert (fit["H91-SD4"]["Lower_cm"], fit["H91-SD4"]["Upper_cm"]) == ("4", "11")
    land = inv.index(inv.rows(inv.DATA / "sources/hudson-1991/terrestrial_measurements.csv"), "Sample_ID")
    assert "re-working" in land["LS_G04"]["Notes"]
    northern = inv.hudson_northern_support(inv.DATA / "sources/hudson-1991")
    assert northern.keys() == {key for key in p if key.startswith(("H91-C-L", "H91-T-L")) and key != "H91-C-LS01"}
    assert all(note in p[key]["Reference"] for key, note in northern.items())
    assert "42–180 mm" in northern["H91-C-LLP04"] and survey["H91-C-LLP04"]["Thickness"] == "12.7"
    assert "169 mm" in northern["H91-C-LM04"] and survey["H91-C-LM04"]["Thickness"] == "16.9"
    assert p["H91-T-LM_W03"]["SectionCompleteness"] == "partial"
    for code, cm in (("LM_G05", "3.8"), ("LM_G06", "4.8")):
        key, pit = f"H91-T-{code}", land[code]
        assert key not in {r["id"] for r in archive["sites"]}
        assert (p[key]["Lon"], p[key]["Lat"]) == (pit["E"], pit["N"])
        assert p[key]["Thickness"] == survey[key]["Thickness"] == fit[key]["Thickness"] == cm
        assert (p[key]["PhaseAttribution"], p[key]["SectionCompleteness"]) == ("unknown", "complete")
        assert abs(sum(int(pit[f"Thickness measurement {i} (mm)"]) for i in range(1, 5))
                   - 4 * int(pit["Mean_T (mm)"])) <= 2
    total = sum(int(land["LLP_W02"][f"Thickness measurement {i} (mm)"]) for i in range(1, 5))
    bracket = fit["H91-T-LLP_W02"]
    assert bracket["Kind"] == "interval"
    assert (float(bracket["Lower_cm"]), float(bracket["Upper_cm"])) == ((total - 2 * 10) / 40, total / 40)


def test_mazama_joint_pumices_and_drill_sites():
    path = inv.DATA / "inputs/mazama-phases.csv"
    table = read_phases(path)
    fields = design(table, ("BAB", "LPU", "DAB", "UPU", "CIA"))
    assert [fields.direct(i).sum() for i in range(5)] == [56, 98, 49, 118, 1]
    assert (OREGON | LAKE_TRANSECT | BANFF | GLACIER_PEAK | WESTERN_LAKES).issubset(fields.assumed_totals)
    assert len(fields.assumed_totals) == 320 + len({"B2020-247"} | FOIT_CORES | OREGON_MANTLES | PAIRED | THESIS_CORES | NORTHERN_SECTIONS | WASHINGTON_SECTIONS | KACHESS_KLAMATH)
    assert len(fields.unresolved) == 23
    assert CAMP_CREEK.keys() <= set(fields.unresolved)
    assert "C2014-SEC5" not in fields.unresolved
    assert set(fields.assumed_totals) == {
        r.evidence for r in table.readings if r.scope == "undifferentiated_distal"} - {"S2009-FOY-C"}
    assert "S2023-CONNLEY2" not in {r.evidence for r in table.readings}
    assert {"B2020-026", "B2020-033", "B2020-038"} <= set(fields.unresolved)
    assert {"B2020-046-CIA", "V2023-T1", "Y1990-C-NEW-fall",
            "Y1990-C-NEW-sand"} <= set(fields.unresolved)
    assert len(design(table, fields.names, undifferentiated_as_total=False).operators) == 328
    assert sum(r.phases == "LPU+UPU" for r in table.readings) == 6
    assert [r.reported_cm for r in table.readings if r.section == "Y1990-A086"] == [(1200,)]
    r = inv.index(inv.rows(path), "EvidenceID")
    meadow = {key.removeprefix("W2015-RM-"): v for key, v in r.items() if key.startswith("W2015-RM-")}
    assert {k: float(v["Limit_cm"]) for k, v in meadow.items()} == {
        "V1": 30, "V2": 80, "V3": 200, "SOUTH": 73, "PAD": 16, "60M": 168, "90M": 73, "CHEET": 135}
    for v in meadow.values():
        assert (v["Phases"], v["PhaseAttribution"], v["SequenceScope"]) == ("UPU", "certain", "single_phase")
        assert (v["Kind"], v["SectionCompleteness"]) == ("lower_limit", "partial")
    core = r["D1978-CR77"]
    assert (core["Kind"], core["Limit_cm"], core["PhaseAttribution"]) == ("upper_limit", "6.5", "unknown")
    assert core["SectionID"] in fields.assumed_totals
    assert r["Y1990-C-NEW-sand"]["PhaseAttribution"] == "ambiguous"
    assert r["Y1990-A086-LPU-UPU"]["Kind"] == "lower_limit"
    assert r["Y1990-A003-BAB"]["Kind"] == "upper_limit"
    assert r["Y1990-A001-UPU"]["Thickness"] == "136"
    assert r["B2024-UKR-UPU"]["Upper_cm"] == "40"
    assert r["169S-1033B"]["Lat"] == "48.590650" and r["169S-1034B"]["Lat"] == "48.633333"
    for hole in ("169S-1033B", "169S-1034B"):
        assert r[hole]["Thickness"] == "2" and hole in fields.assumed_totals


def test_mazama_montana_package_ceilings_are_survey_limits():
    expected = {
        "L1975-RWL-4": ("-111.540764", "47.587475", "6"),
        "L1975-RWL-5": ("-111.017699", "47.649928", "9"),
        "L1975-RWL-8": ("-111.701455", "47.663361", "15"),
        "L1975-RWL-9": ("-111.588630", "47.547609", "12"),
        "L1975-HS-808": ("-112.517132", "47.360832", "6"),
    }
    record = inv.index(datasets(), "slug")["mazama"]
    for role in ("phases_file", "reported_file", "file"):
        rows = inv.rows(inv.DATA / record[role])
        sites = inv.index([r for r in rows if r["EvidenceID"].startswith("L1975-")], "EvidenceID")
        assert sites.keys() == expected.keys()
        for key, row in sites.items():
            assert (row["Lon"], row["Lat"], row["Limit_cm"]) == expected[key]
            assert row["Kind"] == "upper_limit" and not row["Thickness"]
            if role == "phases_file":
                assert row["SectionID"] == key and row["SectionCompleteness"] == "complete"
                assert row["SequenceScope"] == "undifferentiated_distal"
                assert row["PhaseAttribution"] == "unknown"


def test_mazama_idaho_retained_packages():
    # Appendix I records the three samples from EF-11 in one bed. BBC-3b
    # is a lens above BBC-3. Keep neither extra samples nor separate lenses.
    expected = {"BBC-1": "21.3", "BBC-3": "9.1", "BBC-5": "9.1", "EF-1": "9.1",
                "EF-8": "94.5", "EF-11": "106.7", "EF-13": "9.1", "SC-4": "6.1",
                "SC-5": "6.1", "SC-8": "9.144", "SpC-1": "9.144", "SpC-2": "12.2",
                "SpC-3": "24.4"}
    record = inv.index(datasets(), "slug")["mazama"]
    for role in ("phases_file", "reported_file", "file"):
        rows = inv.rows(inv.DATA / record[role])
        subset = [r for r in rows if r["EvidenceID"].startswith("BL1983-")]
        assert len(subset) == len(expected) == len({(r["Lon"], r["Lat"]) for r in subset})
        assert {r["EvidenceID"][7:]: r["Limit_cm"] for r in subset} == expected
        assert all(r["Kind"] == "upper_limit" and not r["Thickness"] for r in subset)
        assert all(-114.64 < float(r["Lon"]) < -114.27 and
                   44.11 < float(r["Lat"]) < 44.24 for r in subset)
        if role == "phases_file":
            for r in subset:
                assert r["SectionID"] == r["EvidenceID"] and r["SectionCompleteness"] == "complete"
                assert r["SequenceScope"] == "undifferentiated_distal"
                assert r["ThicknessCompleteness"] == "upper_limit" and r["PhaseAttribution"] == "unknown"


def test_hoei_columns_and_distinct_lake_cores():
    path = inv.DATA / "inputs/fuji-1707-phases.csv"
    table = read_phases(path)
    fields = design(table, tuple("ABCDEFGHIJKLMNOPQ"))
    rows = inv.index(inv.rows(path), "EvidenceID")
    survey = inv.index(inv.rows(inv.DATA / "inputs/fuji-1707-tsuya-reported.csv"), "EvidenceID")
    assert {r.section for r in table.readings} == set(survey)
    assert "TAT15-II" in fields.unresolved
    assert fields.operators[fields.evidence.index(("HO-A-072",))] == ((0,), (0, 1))
    totals = {key for key, r in rows.items() if key.startswith("CD06-") and r["Phases"] == "ALL"}
    assert len(totals) == 30
    for key in totals:
        assert fields.operators[fields.evidence.index((key,))] == (tuple(range(17)),)
    assert "CD06-KOB" in fields.unresolved
    assert len(fields.operators) == 400 + len(totals)
    assert set(fields.assumed_totals) == {"YA-1-YA-T29", "YAM14-05-D"}
    for name in fields.assumed_totals:
        assert fields.operators[fields.evidence.index((name,))] == (tuple(range(17)),)
    assert len(design(table, fields.names, undifferentiated_as_total=False).operators) == 398 + len(totals)
    assert sum(name.startswith("GS732-") and rows[name]["Phases"] == "Ho"
               for name in fields.unresolved) == 16
    for name in ("GS732-020418-3", "GS732-020804-2", "GS732-020804-5"):
        assert fields.operators[fields.evidence.index((name,))] == ((0,), (1,), (0, 1))
    assert "HO-072-later" in fields.unresolved
    local_beds = {key for key, r in rows.items()
                  if key.startswith("GS732-") and (r["Phases"].startswith("Ho_row") or key.endswith("-pumice"))}
    for site in (17, 12, 11, 77, 58):
        key = f"FJK98-{site}"
        assert fields.operators[fields.evidence.index((key + "-pumice",))] == ((0,), (1,), (0, 1))
        assert key + "-scoria" in fields.unresolved
    assert len(local_beds) == 18 and local_beds <= set(fields.unresolved)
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
    assert {r.section for r, flag in zip(table.readings, table.data.reported_minimum) if flag} == {
        "YAM14-05", "TAT15-II", "FJK98-17", "FJK98-58"}
    assert {r.section for r in table.readings if r.phases == "ALL"} == {"NK86"} | totals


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
    assert cases["mazama"]["minima"] == 136
    assert [cases["tambora"][k] for k in ("points", "minima", "intervals", "unqualified")] == [18, 56, 1, 0]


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
