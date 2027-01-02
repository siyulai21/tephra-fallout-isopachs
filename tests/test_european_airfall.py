"""Check the field evidence behind the European principal inputs."""

from benchmarks.european_airfall import build, CASES, CI, LST, read_csv, ROOT
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset


def test_raw_sources_reproduce_every_registered_row():
    for slug in CASES:
        editions = build(slug) | build(slug, revised=True)
        if slug == CI:
            editions.update(build(slug, revised=True, northern=True))
            editions.update(build(slug, revised=True, northern=True, refined=True))
            editions.update(build(slug, revised=True, northern=True, refined=True, black_sea=True))
            editions.update(build(slug, revised=True, northern=True, refined=True, black_sea=True, occurrences=True))
        for path, expected in editions.items():
            assert (ROOT / path).read_bytes() == expected
        observations, _ = audited_data(resolve_dataset(slug))
        from src.empirical_isopach.core.catalog import dataset_record

        case = dataset_record(resolve_dataset(slug))
        survey = read_csv(ROOT / "data" / case["reported_file"])
        assert len(observations.xy) == len({r["EvidenceID"] for r in survey}) == len(survey)


def test_buchholz_and_meerfelder_sections_extend_the_previous_survey():
    from src.empirical_isopach.core.catalog import dataset_record

    current = dataset_record(resolve_dataset(LST))
    sites = read_csv(ROOT / "data/audits/Laacher-See/second-review/buchholz.csv")
    assert [r["EvidenceID"] for r in sites] == ["LST-510", "MFM84", "MFM09"]
    for key in ("reported_file", "file"):
        prior = read_csv(ROOT / "data" / current["previous_inputs"][0][key])
        expected = [{k: site.get(k, "") for k in prior[0]} for site in sites]
        if key == "file":
            for row in expected:
                if row["Kind"] == "lower_limit":
                    limit = row["Limit_cm"]
                    row.update(Kind="measurement", Thickness=limit, Reported_lower_limit_cm=limit, Limit_cm="")
        survey = {r["EvidenceID"]: r for r in prior + expected}
        for core in read_csv(ROOT / "data/audits/Laacher-See/second-review/lotter.csv"):
            if core["Survey"] == "no":
                assert core["EvidenceID"] not in survey
                continue
            item = core["EvidenceID"]
            if core["Prior_cm"]:
                assert survey[item]["Thickness"] == core["Prior_cm"]
                assert (survey[item]["Lon"], survey[item]["Lat"]) == (core["Prior_lon"], core["Prior_lat"])
            else:
                assert item == "LST-213" and item not in survey
            survey[item] = {k: core.get(k, "") for k in prior[0]}
        for core in read_csv(ROOT / "data/audits/Laacher-See/second-review/pollen-contacts.csv"):
            item = core["EvidenceID"]
            if core["Prior_cm"]:
                assert survey[item]["Thickness"] == core["Prior_cm"]
            else:
                assert item not in survey
            if core["Survey"] == "yes":
                survey[item] = {k: core.get(k, "") for k in prior[0]}
        profile = survey["LST-327"]
        assert profile["Thickness"] == "5" and profile["Lon"].startswith("9.80638")
        profile.update(Lon="9.9847", Lat="50.4685",
                       Reference="Riede (2024), LSTbase row 327, Beug (1957). Profile II primary 5 cm only. "
                                 "Rotes Moor proxy from Profile I, https://doi.org/10.1594/PANGAEA.717623, "
                                 "allow 2 km. Exclude the mixed Profile I bed and secondary 7 cm.")
        for core in read_csv(ROOT / "data/audits/Laacher-See/second-review/greifswald.csv"):
            item = core["EvidenceID"]
            if core["Survey"] == "no":
                assert item == "BK4E" and item not in survey
                continue
            if core["Prior_lon"]:
                assert (survey[item]["Lon"], survey[item]["Lat"]) == (core["Prior_lon"], core["Prior_lat"])
                assert survey[item]["Thickness"] == core["Prior_cm"]
            else:
                assert item == "LST-460" and item not in survey
            survey[item] = {k: core.get(k, "") for k in prior[0]}
        positions = read_csv(ROOT / "data/audits/Laacher-See/second-review/positions.csv")
        assert {r["EvidenceID"] for r in positions} == {"LST-155", "LST-208", "LST-220", "LST-231"}
        for core in positions:
            station = survey[core["EvidenceID"]]
            assert (station["Lon"], station["Lat"]) == (core["Prior_lon"], core["Prior_lat"])
            station.update({k: core[k] for k in ("Lon", "Lat", "Reference")})
        assert read_csv(ROOT / "data" / current[key]) == list(survey.values())


def test_core_contacts_components_and_table_overlap():
    rows = {r["EvidenceID"]: r for r in read_csv(resolve_dataset(LST))}
    assert rows["LST-476"]["Thickness"] == "0.05"
    assert rows["LST-481"]["Thickness"] == "24.5" and "LST-482" not in rows
    assert rows["LST-503"]["Reported_lower_limit_cm"] == rows["LST-503"]["Thickness"] == "60"
    campanian = {r["EvidenceID"]: r for r in read_csv(resolve_dataset(CI))}
    assert campanian["T1-LGdM"]["Thickness"] == "29.5" and "S2-Italia41" not in campanian
    assert campanian["S16-TRF"]["Reported_lower_limit_cm"] == "885"
    assert (campanian["S2-Russia17"]["Lower_cm"], campanian["S2-Russia17"]["Upper_cm"]) == ("1", "2")
    prior = read_csv(ROOT / "data/replay/campanian-ignimbrite-pre-aegean398-fitting.csv")
    assert len({(r["Lat"], r["Lon"]) for r in prior}) == 219
    field = read_csv(ROOT / "data/audits/Campanian-Ignimbrite/occurrence-review/field-20261229/stations.csv")
    assert {r["EvidenceID"] for r in field} == {
        "S2-Romania1", "ENG-KET-8022", "ENG-DED-8708", "RO-VLA", "RO-SAG"}
    for site in field:
        current = campanian[site["EvidenceID"]]
        assert (current["Lon"], current["Lat"]) == (site["lon"], site["lat"])
    assert campanian["RO-VLA"]["Reported_lower_limit_cm"] == "5"
    assert campanian["RO-SAG"]["Thickness"] == "54"
    assert (campanian["S2-Romania1"]["Lower_cm"], campanian["S2-Romania1"]["Upper_cm"]) == ("10", "30")
    cores = read_csv(ROOT / "data/audits/Campanian-Ignimbrite/occurrence-review/aegean398.csv")
    assert [r["EvidenceID"] for r in cores] == ["U1598A", "U1599A"]
    earlier = prior + [{k: core.get(k, "") for k in prior[0]} for core in cores]
    vema = campanian["SH80-V10-64"]
    assert (vema["Site"], vema["Lon"], vema["Lat"]) == ("V10-64", "24.1025", "34.38833333")
    assert (vema["Kind"], vema["Thickness"]) == ("measurement", "4")
    assert "Sparks & Huang (1980)" in vema["Reference"] and "Fig" in vema["Reference"]
    headers = read_csv(ROOT / "data/audits/Campanian-Ignimbrite/occurrence-review/vema.csv")
    touched = {s["EvidenceID"] for s in field} | {r["EvidenceID"] for r in headers}
    # The ten anonymous Italia58–67 totals trace to the Rosi sections.
    logs = read_csv(ROOT / "data/audits/Campanian-Ignimbrite/occurrence-review/rosi.csv")
    originals = {"S2-" + r["Marti_S2"] for r in logs if r["Marti_S2"]}
    assert originals == {f"S2-Italia{i}" for i in range(58, 68)}
    retired = {"S2-" + r["Marti_S2"] for r in logs if r["Decision"] == "retire"}
    assert retired == {"S2-Italia60", "S2-Italia61", "S2-Italia63"}
    assert retired.isdisjoint(campanian) and "S2-Italia64" not in campanian
    touched |= retired
    for row in logs:
        if row["Decision"] in {"revise", "replace", "add"}:
            key = row["SectionID"]
            touched.add(key)
            r = campanian[key]
            assert (r["Lon"], r["Lat"]) == (row["Source_lon"], row["Source_lat"])
            assert r["Thickness"] == r["Reported_lower_limit_cm"] == row["Plinian_cm"]
    for r in headers:
        fix = campanian[r["EvidenceID"]]
        assert fix == {k: r[k] for k in fix}
        for axis, suffix in (("Lon", "E"), ("Lat", "N")):
            deg = float(r[f"Log_{axis.lower()}_{suffix}"])
            minutes = float(r[f"Log_minutes_{suffix}"])
            assert 0 <= minutes < 60 and abs(deg + minutes / 60 - float(fix[axis])) < 5.1e-9
    assert [r for k, r in campanian.items() if k not in touched] == [
        r for r in earlier if r["EvidenceID"] not in touched]
    assert campanian.keys() == ({r["EvidenceID"] for r in earlier} | touched) - retired
    assert "OH-NE" not in campanian
    assert [campanian[k]["Thickness"] for k in ("OH-Co1200", "OH-Co1201")] == ["35", "16"]
    core = campanian["PRAD-1653"]
    profile = read_csv(ROOT / "data/audits/Campanian-Ignimbrite/northern-flank/prad-profile.csv")
    width = sum(int(bin_["bin_width_cm"]) for bin_ in profile if bin_["role"] != "background")
    assert core["Kind"] == "upper_limit" and core["Thickness"] == ""
    assert width == 20 and float(core["Limit_cm"]) == 10
    assert (campanian["SA03-03-413"]["Lower_cm"], campanian["SA03-03-413"]["Upper_cm"]) == ("7", "32")
    assert (campanian["ENG-11"]["Lower_cm"], campanian["ENG-11"]["Upper_cm"]) == ("20", "60")
    for key, bound in {"BAK1-Y5": "4", "VER-LUN": "10", "ENG-10": "75"}.items():
        assert (campanian[key]["Kind"], campanian[key]["Limit_cm"]) == ("upper_limit", bound)
    assert "VER-DAN" not in campanian
    assert not {"FUC-S6-T9B", "FUC-TF5a", "DSDDP-5017-1A", "RF93-77-372"} & campanian.keys()

    assert campanian["BSC_721"]["Thickness"] == "0.1"
    assert (campanian["M72-24-GC3"]["Kind"], campanian["M72-24-GC3"]["Limit_cm"]) == ("upper_limit", "44")
    assert not {"MSM33-53-1", "M72-22-GC4"} & campanian.keys()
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


def test_previous_fitting_and_source_editions_remain_available():
    from hashlib import sha256

    from src.empirical_isopach.core.catalog import dataset_record

    for case, counts in ((CI, (221, 220, 220, 128, 194, 195, 200, 201)), (LST, (168, 166, 162, 149, 136))):
        current = dataset_record(resolve_dataset(case))
        editions = [entry for entry in current["previous_inputs"] if entry.get("reported_file")]
        for earlier, count in zip(editions, counts, strict=True):
            for path in (earlier["file"], earlier["reported_file"]):
                edition = resolve_dataset(ROOT / "data" / path)
                assert dataset_record(edition)["audit"] == earlier["audit"]
                assert len(audited_data(edition)[0].xy) == count
            fitting = ROOT / "data" / earlier["file"]
            assert sha256(fitting.read_bytes()).hexdigest() == earlier["sha256"]


def test_campanian_preservation_sensitivity_uses_matched_geographic_holdouts():
    from benchmarks.wrapped_angular.northern_evidence import verify

    verify()


def test_campanian_northern_counts_bounds_and_matched_geography():
    from benchmarks.wrapped_angular.northern_bounds import PUBLISHED, STUDY, verify

    verify(STUDY, PUBLISHED)


def test_black_sea_independent_holes_and_subsample_limits():
    import json
    from hashlib import sha256

    from benchmarks.campanian_black_sea_profiles import AUDIT, calculate
    from benchmarks.wrapped_angular.black_sea import CASE, verify

    calculated = calculate()
    assert json.loads((AUDIT / "profiles/bounds.json").read_text()) == calculated
    assert calculated["flanks_index_upper_shard_cm_g"] == 900
    assert [r["outward_cm"] for r in calculated["alternatives"] if r["relative_yield"] == .5] == [.11, 1.03]
    stations = read_csv(AUDIT / "field-stations.csv")
    assert len({r["event"] for r in stations}) == 17
    raw = ROOT / "data/sources/campanian-ignimbrite/black-sea"
    for r in stations:
        file = raw / (r["doi"].rsplit(".", 1)[1] + ".tsv")
        assert sha256(file.read_bytes()).hexdigest() == r["tsv_sha256"]
    shells = (raw / "853656.tsv").read_text().split("*/", 1)[1].splitlines()
    for shell in read_csv(AUDIT / "field-shells.csv"):
        found = next(line.split("\t") for line in shells if line.startswith(shell["lab_id"]))
        assert float(found[1]) * 100 == float(shell["depth_cm"])
    verify(CASE / "wrapped-black-sea-201")


def test_world_occurrence_review_keeps_bed_contacts_and_secondary_facies_distinct():
    from benchmarks.campanian_aegean import AUDIT, envelope, limits
    from benchmarks.wrapped_angular.campanian_occurrences import verify

    raw = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    assert len(raw) == 280
    assert [raw[k]["value_cm"] for k in ("MD01-2430", "MRS-CS18", "MRS-CS27")] == ["14", "8", "4.5"]
    assert [raw[k]["value_cm"] for k in ("OH-JO2004", "ION-M25-4-12", "P06-B5")] == ["11", "2.5", "12"]
    assert raw["ENG-DED-8708"]["value_cm"] == "35"
    for k in ("KET80-04", "DED87-07", "RESET-KET-80-03", "RESET-KET-80-11", "RESET-KET-82-18",
              "TYR-CET2", "GR-SYRNA", "BG-MAGURA", "MK-TRESKA", "RU-K6"):
        assert raw[k]["reading"] and not raw[k]["kind"]
    assert raw["GR-SYRNA"]["latitude"] == raw["GR-SYRNA"]["longitude"] == ""
    assert raw["S2-Romania1"]["kind"] == "upper_limit"
    assert (raw["ITA-CAVALLO"]["value_cm"], raw["ITA-CAVALLO"]["upper_cm"]) == ("5", "20")
    for band in limits():
        if band["action"] == "control":
            assert band["lower_cm"] <= float(raw[band["id"]]["value_cm"]) <= band["upper_cm"]
        else:
            assert raw[band["id"]]["kind"] == band["action"]
            lo, hi = envelope(band["top_y"], band["base_y"], 1)
            r = raw[band["id"]]
            assert hi == int(r["upper_cm"] if lo else r["value_cm"])
            assert not lo or lo == int(r["value_cm"])
    verify()


def test_pollena_companion_keeps_distal_sections_and_workbook_components_separate():
    from benchmarks import mediterranean_airfall as survey

    files = survey.build()
    path = ROOT / "data/inputs/vesuvius-pollena-472-phases.csv"
    assert files[path] == path.read_bytes()
    phases = read_csv(path)
    beds = {r["EvidenceID"]: r for r in phases}
    assert len(beds) == len(phases) == 184
    assert len({r["SectionID"] for r in phases}) == 128
    raw, _ = survey.field_database()
    expected = set()
    for _, cells in raw:
        n = int(cells["A"])
        for col, unit in (("E", "472_PRIM"), ("F", "472_ASH")):
            value = float(cells.get(col, 0)) * 100
            if not value or n == 288 or (n == 146 and col == "F"):
                continue
            sid = f"DV472-{n:03d}"
            key = f"{sid}-{col}"
            expected.add(key)
            r = beds[key]
            assert (r["SectionID"], r["Phases"]) == (sid, unit)
            buried = col == "E" and float(cells.get("F", 0)) > 0 and float(cells.get("G", 0)) > 0
            minimum = cells["M"] == "Y" and not buried
            if buried and cells["M"] == "Y":
                ash = beds[f"{sid}-F"]
                assert (r["SectionCompleteness"], ash["SectionCompleteness"]) == ("partial", "partial")
                assert (r["Kind"], ash["Kind"]) == ("measurement", "lower_limit")
                assert (r["Lat"], r["Lon"]) == (ash["Lat"], ash["Lon"])
            assert r["ThicknessCompleteness"] == ("minimum" if minimum else "complete")
            assert abs(float(r["Limit_cm" if minimum else "Thickness"]) - value) < 1e-9
    assert beds.keys() - expected == {
        "AEC-B10-fine", "AEC-T5b-coarse", "AEC-T5b-fine", "LGM-TM-2b", "ABE-IIa-IV", "ABE-IIa-III"}
    assert beds["DV472-146-E"]["Thickness"] == "18"
    bath, theatre = beds["AEC-B10-fine"], beds["AEC-T5b-coarse"]
    assert (bath["Lon"], bath["Lat"]) == ("15.009453", "41.055262")
    assert (theatre["Lon"], theatre["Lat"]) == ("15.011272", "41.054909")
    assert bath["SectionID"] != theatre["SectionID"] == beds["AEC-T5b-fine"]["SectionID"]
    assert (bath["Lower_cm"], bath["Upper_cm"]) == ("10", "12")
    assert (theatre["Lower_cm"], theatre["Upper_cm"], beds["AEC-T5b-fine"]["Thickness"]) == ("8", "11", "18")
    layers = [beds["ABE-IIa-IV"], beds["ABE-IIa-III"]]
    assert {b["SectionID"] for b in layers} == {"ABE-IIa"}
    assert {b["PhaseAttribution"] for b in layers} == {"ambiguous"}
    assert [(b["Lower_cm"], b["Upper_cm"]) for b in layers] == [("28", "35"), ("19", "26")]
    sites = read_csv(path.with_name("vesuvius-pollena-472-irpinia-reported.csv"))
    assert len({(r["Lon"], r["Lat"]) for r in sites}) == len(sites) == 127
    local = {r["EvidenceID"]: r for r in sites if not r["EvidenceID"].startswith("DV472-")}
    necropolis = local.pop("ABE-IIa")
    assert (necropolis["Kind"], necropolis["Lower_cm"], necropolis["Upper_cm"]) == ("interval", "47", "61")
    assert {key: r["Limit_cm"] for key, r in local.items()} == {"AEC-B10": "10", "AEC-T5b": "26", "LGM-BDEJ": "3.5"}
    lake = beds["LGM-TM-2b"]
    assert (lake["Thickness"], lake["SequenceScope"]) == ("3.5", "undifferentiated_distal")


def test_vesuvius_preserves_components_without_counting_secondary_deposits():
    from benchmarks.mediterranean_airfall import build_1631, field_database, locality_1631

    for path, content in build_1631().items():
        assert path.read_bytes() == content
    sites, rows = field_database()
    assert len(sites) == 573 and len(rows) == 592
    ledger = {int(c["A"]): locality_1631(n, c) for n, c in sites}
    assert sum(bool(r["kind"]) for r in ledger.values()) == 71
    assert sum(r["kind"] == "measurement" for r in ledger.values()) == 20
    assert [i for i, r in ledger.items() if r["source_class"] == "Late ash only"] == [115, 383, 384, 387]
    assert ledger[20]["value_cm"] == "14"  # 8 + 6, excluding 45 cm of lahar
    assert ledger[318]["value_cm"] == "8"  # equal readings are separate deposits
    assert ledger[115]["kind"] == ledger[494]["kind"] == "lower_limit"
    assert ledger[115]["value_cm"] == "15" and ledger[494]["value_cm"] == "62"
    assert not ledger[2]["kind"] and not ledger[2]["value_cm"]
    accepted = read_csv(resolve_dataset("vesuvius-1631"))
    assert len(accepted) == len({(r["Lon"], r["Lat"]) for r in accepted}) == 73
    assert sum(bool(r["Reported_lower_limit_cm"]) for r in accepted) == 51
    assert [(r["EvidenceID"], r["Thickness"]) for r in accepted[-2:]] == [("SV-G3C", "40"), ("TM23-1", "1")]


def test_monticchio_is_water_only_in_the_local_override():
    import numpy as np

    from benchmarks.hunga_geography import apply

    lon, lat = np.array([15.605699, 14.424110]), np.array([40.929600, 40.875767])
    land, height = np.ones(2, dtype=bool), np.full(2, -1.)
    apply(lon, lat, land, height, case="vesuvius-1631")
    assert land.tolist() == [False, True]
    assert 640 < height[0] < 665 and height[1] == -1.
