"""Check section metadata against source records without invoking a model."""
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CASES = json.loads((DATA / "datasets.json").read_text(encoding="utf-8"))["datasets"]
TABLES = {c["slug"]: c for c in CASES if "phases_file" in c}
HEADER = (ROOT / "templates/phases.csv").read_text(encoding="utf-8").strip().split(",")
QUALIFIERS = {"measurement": "complete", "interval": "range",
              "upper_limit": "upper_limit", "lower_limit": "minimum"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


# Only the unchanged phase files at 74aaf369 (principal-volumes.csv,
# section_sha256) may retain the old header. Retire this snapshot after backfill.
LEGACY = {row["slug"]: row["sha256"]
          for row in read(ROOT / "tests/legacy_phase_registers.csv")}


def sections(slug):
    groups = defaultdict(list)
    path = DATA / TABLES[slug]["phases_file"]
    rows = read(path)
    assert rows
    if "DepositType" not in rows[0]:
        assert list(rows[0]) == [key for key in HEADER if key != "DepositType"]
        assert LEGACY.get(slug) == sha256(path.read_bytes()).hexdigest(), (
            f"{slug}: new and revised phase registers require DepositType")
    else:
        assert list(rows[0]) == HEADER
    for row in rows:
        groups[row["SectionID"]].append(row)
    return groups


def test_phase_template_and_registration():
    assert HEADER.count("DepositType") == 1
    assert HEADER[-3:] == ["SectionCompleteness", "DepositType", "Reference"]
    assert HEADER.count("SectionCompleteness") == 1
    assert HEADER[HEADER.index("ThicknessCompleteness") + 1] == "SectionCompleteness"
    paths = [DATA / c["phases_file"] for c in TABLES.values()]
    assert len(set(paths)) == len(paths)
    assert set(paths) == set((DATA / "inputs").glob("*-phases.csv"))


@pytest.mark.parametrize("slug", sorted(TABLES))
def test_registered_sections(slug):
    groups = sections(slug)
    seen = set()
    for key, beds in groups.items():
        assert key.strip()
        assert len({(Decimal(r["Lon"]), Decimal(r["Lat"])) for r in beds}) == 1, key
        coverage = beds[0]["SectionCompleteness"]
        assert coverage in {"complete", "partial"}, key
        units = set()
        for row in beds:
            assert row["SectionCompleteness"] == coverage, key
            evidence = row["EvidenceID"]
            if "DepositType" in row:
                assert row["DepositType"] in {"main_fall", "associated_fall", "combined", "unknown"}, evidence
            assert evidence.strip() and evidence not in seen, evidence
            seen.add(evidence)
            assert row["ThicknessCompleteness"] == QUALIFIERS[row["Kind"]], evidence
            if row["Kind"] == "lower_limit" or row["ThicknessCompleteness"] == "minimum":
                assert coverage == "partial", evidence
            if row["Kind"] == "measurement":
                assert Decimal(row["Thickness"]) > 0, evidence
            if row["SequenceScope"] == "cumulative_all" or row["Phases"] == "ALL":
                assert len(beds) == 1, key
            # Uncorrelated beds can share the label "undifferentiated".
            if coverage == "complete" and row["Phases"] != "undifferentiated":
                named = set(row["Phases"].replace("|", "+").split("+"))
                assert units.isdisjoint(named), key
                units.update(named)


def endpoints(row):
    if row["Kind"] == "interval":
        return Decimal(row["Lower_cm"]), Decimal(row["Upper_cm"])
    if row["Kind"] == "upper_limit":
        return Decimal(0), Decimal(row["Limit_cm"])
    assert row["Kind"] == "measurement", row["EvidenceID"]
    value = Decimal(row["Thickness"])
    return value, value


@pytest.mark.parametrize("slug", ["b-tm", "aira-osumi", "soufriere-st-vincent-2021",
                                   "kelud-2014", "oldoinyo-lengai-2007", "hudson-1991", "calbuco-2015",
                                   "campanian-ignimbrite", "ilopango-tbj",
                                   "sakurajima-satsuma", "sakurajima-bunmei",
                                   "sakurajima-anei", "hunga-2022", "vesuvius-1631"])
def test_complete_stacks_agree_with_same_section_in_survey(slug):
    """Use separately tabulated totals only to audit co-logged beds."""
    case = TABLES[slug]
    survey = DATA / case["reported_file"]
    totals = {r["EvidenceID"]: r for r in read(survey)}
    checked = 0
    for key, beds in sections(slug).items():
        if beds[0]["SectionCompleteness"] != "complete":
            continue
        if slug == "ilopango-tbj" and key not in totals:
            # Separate excavations share regional coordinates, never a thickness sum.
            parent, lo, hi = {
                "I18-T25": ("SM1-P67", 20, 22),
                "SH18-T06": ("SM1-P67", 20, 20),
                "SH18-T07": ("SM1-P67", 20, 20),
                "S02-CBM1": ("SH-CASA4N", 20, 20),
                "S21-CB2": ("SH-CASA4N", 12, 12),
            }[key]
            bed, = beds
            assert endpoints(bed) == (lo, hi)
            assert all(bed[c] == totals[parent][c] for c in ("Lon", "Lat"))
            continue
        if slug == "sakurajima-satsuma" and key in {"P14-KIRI-T1", "P14-KIRI-T9"}:
            assert key not in totals and totals["GSJ-1A-06"]["Thickness"] == "28"
            assert all(beds[0][coord] == totals["GSJ-1A-06"][coord] for coord in ("Lon", "Lat"))
            assert sum(Decimal(b["Thickness"]) for b in beds) == 14
            continue
        if slug == "sakurajima-bunmei" and key in {"P3-KIRI-R13", "P3-KIRI-T15"}:
            assert key not in totals and totals["GSJ-1A-06"]["Thickness"] == "25"
            assert all(beds[0][coord] == totals["GSJ-1A-06"][coord] for coord in ("Lon", "Lat"))
            assert sum(Decimal(b["Thickness"]) for b in beds) == (28 if key == "P3-KIRI-R13" else 21)
            continue
        if slug == "aira-osumi" and key in {"AT-HS-B3", "AT-HS-C1", "AT-HS-M82"}:
            assert key not in totals and totals["AT-HS-B1"]["Thickness"] == "10"
            assert all(beds[0][coord] == totals["AT-HS-B1"][coord] for coord in ("Lon", "Lat"))
            continue
        if slug == "aira-osumi" and key in {"IODP-U1426D", "AT-ODP798C"}:
            # Separate Oki Ridge holes. The survey uses U1426A once.
            assert key not in totals and "IODP-U1426A" in totals
            thickness = Decimal("11.5" if key == "IODP-U1426D" else "5")
            assert len(beds) == 1 and endpoints(beds[0]) == (thickness,) * 2
            continue
        total = totals[key]
        for coord in ("Lon", "Lat"):
            assert all(Decimal(r[coord]) == Decimal(total[coord]) for r in beds), key
        span = tuple(map(sum, zip(*(endpoints(r) for r in beds))))
        if slug == "aira-osumi" and key == "SER-HOSB":
            # Inada's direct a–d range and the rounded component endpoints.
            assert span == (Decimal("11.3"), Decimal("13.5"))
            assert endpoints(total) == (12, 14)
        else:
            assert span == endpoints(total), key
        checked += 1
    assert checked


def test_intact_local_pair_keeps_two_beds_and_no_extra_observations():
    beds = sections("soufriere-st-vincent-2021")["SVG-55"]
    assert {r["SectionCompleteness"] for r in beds} == {"complete"}
    assert sorted((r["Phases"], Decimal(r["Thickness"])) for r in beds) == [
        ("U1", Decimal("10")), ("U2", Decimal("1.5"))]


@pytest.mark.parametrize("slug", ["campanian-ignimbrite", "ilopango-tbj"])
def test_phase_constraints_trace_to_their_own_logs(slug):
    case = TABLES[slug]
    groups = sections(slug)
    audit = (DATA / case["audit"]).with_name("README.md").read_text(encoding="utf-8")
    assert sha256((DATA / case["phases_file"]).read_bytes()).hexdigest() in audit

    def value(r):
        return Decimal(r["Thickness"] or r["Lower_cm"] or r["Limit_cm"])

    for r in read(DATA / case["reported_file"]):
        key = r["EvidenceID"]
        assert key in groups
        for b in groups[key]:
            assert (r["Lon"], r["Lat"]) == (b["Lon"], b["Lat"])
        # The two principal minima use a stronger road log at a nearby position.
        source = {"SM1-P45": "HS83-16", "SM1-P89": "HS83-48"}.get(key, key)
        # Fig. 4 prints the PPF in whole cm but includes half-cm layers.
        offset = {"S2-Italia31": "0.5", "SP16-36": "-0.5"}.get(key, "0")
        assert sum(map(value, groups[source])) == value(r) + Decimal(offset), key
        if len(groups[key]) == 1 and r["Kind"] in {"interval", "upper_limit"}:
            assert endpoints(groups[key][0]) == endpoints(r)


@pytest.mark.parametrize("slug,site,kind,cm", [
    ("aguilera-a1", "LCHG", "upper_limit", 28 - 26),
    ("campanian-ignimbrite", "U1598A", "upper_limit", 19 + 5),
    ("campanian-ignimbrite", "U1599A", "measurement", 12),
    ("mazama", "B2020-089", "lower_limit", 116 - 110),
    ("mazama", "B1991-KD", "lower_limit", 2.1),
    ("mazama", "B2020-177", "upper_limit", 20),
    ("mazama", "B2020-247", "measurement", 111 - 94),
    ("aira-osumi", "AT-OTSUBOBATA", "measurement", 8),
    ("aira-osumi", "AT-KOZONO", "measurement", 4),
])
def test_distal_beds_keep_original_bounds(slug, site, kind, cm):
    bed, = sections(slug)[site]
    survey = read(DATA / TABLES[slug]["reported_file"])
    reported, = (r for r in survey if r["EvidenceID"] == site)
    assert sum((r["Lat"], r["Lon"]) == (bed["Lat"], bed["Lon"]) for r in survey) == 1
    for row in (bed, reported):
        assert row["Kind"] == kind
        assert float(row["Thickness"] if kind == "measurement" else row["Limit_cm"]) == cm
    assert bed["SequenceScope"] == "undifferentiated_distal"
    assert bed["SectionCompleteness"] == ("partial" if kind == "lower_limit" else "complete")


def test_moses_lake_core_horizon_and_ash_lens():
    slug = "mount-st-helens-1980"
    groups = sections(slug)
    reported = expanded_rows(slug)
    archive = json.loads((DATA / TABLES[slug]["archive_evidence"]).read_text())["sites"]
    prefix = "MSH-ML08-"
    # Magirl et al. (2010), Table 3 gives depths to the marker, not bed widths.
    markers = [site for site in archive if site["id"].startswith(prefix)]
    assert sorted(s["id"][len(prefix):] for s in markers) == list("ABDEJKLNPQR")
    assert all(s["reading"] == "occurrence_only" for s in markers)
    assert len({(s["longitude"], s["latitude"]) for s in markers}) == 11
    key = prefix + "M"
    for rows in (groups, reported):
        assert {k for k in rows if k.startswith(prefix)} == {key}
    bed, = groups[key]
    assert (bed["Lon"], bed["Lat"]) == ("-119.310833", "47.113889")
    assert (bed["Kind"], bed["SectionCompleteness"]) == ("interval", "partial")
    assert Decimal(bed["Lower_cm"]) == Decimal("0.1") * Decimal("2.54")
    assert Decimal(bed["Upper_cm"]) == Decimal("0.3") * Decimal("2.54")
    assert (reported[key]["Kind"], reported[key]["Limit_cm"]) == ("lower_limit", bed["Lower_cm"])


def test_helens_deposit_origins():
    rows = read(DATA / TABLES["mount-st-helens-1980"]["phases_file"])
    types = {r["EvidenceID"]: r["DepositType"] for r in rows}
    assert types["MSH-UA3166"] == "combined"
    assert types["MSH-UA3180"] == "associated_fall"
    # Fig. 359 distinguishes vent fallout from ash lofted off north-side flows.
    assert types["MSH-USGS-359-A3-B"] == types["MSH-USGS-359-A3-D"] == "main_fall"
    assert types["MSH-USGS-359-A3-C"] == "associated_fall"
    assert types["MSH-USGS-359-B5-D"] == "unknown"


def test_sehmel_station_deposits():
    slug = "mount-st-helens-1980"
    groups = sections(slug)
    survey = expanded_rows(slug)
    readings = read(DATA / "audits" / slug / "hanford.csv")
    assert {r["SectionID"] for r in readings} == {"MSH-SEH-HMS", "MSH-SEH-HRD"}
    for row in readings:
        key = row["SectionID"]
        bed, = groups[key]
        assert bed == dict(row, DepositType="unknown")
        low, high = {"MSH-SEH-HMS": (3, 4), "MSH-SEH-HRD": (1, 2)}[key]
        for observation in (bed, survey[key]):
            assert observation["Kind"] == "interval" and not observation["Thickness"]
            assert Decimal(observation["Lower_cm"]) * 10 == low
            assert Decimal(observation["Upper_cm"]) * 10 == high


def test_freezer_slab_intervals():
    slug = "mount-st-helens-1980"
    groups = sections(slug)
    reported = expanded_rows(slug)
    for site in ("MSH-B91-KF", "MSH-B91-BF"):
        bed, = groups[site]
        for row in (bed, reported[site]):
            assert row["Kind"] == "interval" and row["Thickness"] == ""
            assert (row["Lower_cm"], row["Upper_cm"]) == ("0.2", "0.3")
        assert bed["SectionCompleteness"] == "complete"


def test_campanian_medial_layers():
    groups = sections("campanian-ignimbrite")
    base = DATA / "audits/Campanian-Ignimbrite"
    profiles = read(base / "second-review/figures/profiles.csv")
    layers = read(base / "occurrence-review/plinian-layers.csv")
    assert len(layers) == 45
    for station, row in zip(profiles[:45], layers, strict=True):
        n = int(station["profile"])
        key = station["match"] or f"SP16-{n:02d}"
        assert (row["profile"], row["SectionID"], row["PPF_cm"]) == (
            station["profile"], key, station["printed_cm"])
        beds = groups[key]
        assert {b["SectionCompleteness"] for b in beds} == {"partial"}
        if n == 16:
            # Voscone. The intact type log supersedes the open E in this profile.
            assert key == "S2-Italia36" and row["E_cm"] == ">16"
            assert [(b["Phases"], b["Thickness"]) for b in beds] == [("B", "84"), ("C+D+E", "46")]
            continue
        if row["decision"] == "group":
            whole, = beds
            assert whole["Phases"] == "+".join(row["fig3"])
            assert whole["SequenceScope"] == "phase_subset"
            minimum = row["PPF_cm"].startswith(">") or bool(row["eroded"]) or row["E_cm"].startswith(">")
            assert (whole["Kind"] == "lower_limit") == minimum
            continue
        assert [b["Phases"] for b in beds] == list(row["fig3"])
        for b in beds:
            label = row[b["Phases"] + "_cm"]
            minimum = label.startswith(">") or b["Phases"] == row["eroded"]
            assert b["Kind"] == ("lower_limit" if minimum else "measurement")
            assert (b["Limit_cm"] or b["Thickness"]) == label.lstrip(">")


def test_campanian_italian_sections_match_both_station_panels():
    import numpy as np

    stations = read(DATA / "audits/Campanian-Ignimbrite/occurrence-review/rosi.csv")
    s2 = {r["Location"]: r for r in read(DATA / "sources/campanian-ignimbrite/Marti-S2.csv")}
    assert [int(r["R99"]) for r in stations] == list(range(1, 16))
    controls = [s2[r["Marti_S2"]] for r in stations if r["Marti_S2"]]
    xy = np.array([[*map(float, r["Location_xy"].split()), 1] for r in stations])
    fix = np.array([[float(r["lon(E)"]), float(r["lat(N)"])] for r in controls])
    matrix = np.linalg.lstsq(xy[:len(controls)], fix, rcond=None)[0]
    groups = sections("campanian-ignimbrite")
    for r, pos in zip(stations, xy @ matrix, strict=True):
        assert (r["Map_lon"], r["Map_lat"]) == tuple(f"{x:.4f}" for x in pos)
        lower, upper = [np.fromstring(r[k], sep=" ") for k in ("LFU_xy", "UFU_xy")]
        assert np.linalg.norm(upper - lower - [33, 3700]) < 6
        values = [r[k] for k in ("LFU_cm", "UFU_cm") if r[k]]
        assert str(sum(map(int, values))) == r["Plinian_cm"]
        if r["Marti_S2"]:
            assert s2[r["Marti_S2"]]["Thickness(cm)"] == r["Plinian_cm"]
        if r["Decision"] in {"hold", "retire"}:
            continue
        beds = groups[r["SectionID"]]
        assert [b["Thickness"] for b in beds] == values
        assert all(b["SectionCompleteness"] == "partial" and b["Kind"] == "measurement" for b in beds)
        if r["Decision"] == "add":
            assert (beds[0]["Lon"], beds[0]["Lat"]) == (r["Map_lon"], r["Map_lat"])


# Martí Table 1 resolves two source populations with a different sum
# from the logged bed at these four cores.
CI_MODE_CONFLICTS = {"TR172-42", "TR171-21", "RC9-189", "RC9-190"}
# Sparks & Huang Fig. 4 supplies a physical break independent of modal estimates.
CI_CONTACTS = {"RC9-189": ["1.5", "7.5"], "RC9-191": ["1.5", "2.5"]}


def test_campanian_only_partitions_matching_beds():
    groups = sections("campanian-ignimbrite")
    for r in read(DATA / "sources/campanian-ignimbrite/Marti-Table1.csv"):
        beds = groups["T1-" + r["Sample"]]
        pair = [r["Thickness Plinian (cm)"], r["Thickness Co-ignimbrite (cm)"]]
        if r["Sample"] in CI_CONTACTS:
            assert [b["Thickness"] for b in beds] == CI_CONTACTS[r["Sample"]]
            assert [b["Phases"] for b in beds] == ["A+B+C+D+E", "Coignimbrite"]
            assert all(b["PhaseAttribution"] == "ambiguous" and "Fig. 4" in b["Reference"] for b in beds)
            assert (sum(map(Decimal, pair)) != sum(map(Decimal, CI_CONTACTS[r["Sample"]]))) == (
                r["Sample"] in CI_MODE_CONFLICTS)
        elif r["Sample"] in CI_MODE_CONFLICTS:
            single, = beds
            assert single["Phases"] == "undifferentiated"
            assert (single["SequenceScope"], single["PhaseAttribution"]) == (
                "undifferentiated_distal", "ambiguous")
            assert sum(map(Decimal, pair)) != Decimal(single["Thickness"])
        else:
            assert [b["Phases"] for b in beds] == ["A+B+C+D+E", "Coignimbrite"]
            assert [b["Thickness"] for b in beds] == pair
            expected = "certain" if r["Sample"] == "LGdM" else "ambiguous"
            assert {b["PhaseAttribution"] for b in beds} == {expected}
    assert endpoints(groups["R03-SM"][0]) == (2000, 2500)
    assert groups["SP16-01"][0]["Limit_cm"] == "35"
    assert groups["POS513-32"][0]["SectionCompleteness"] == "partial"
    assert groups["POS513-53"][0]["Thickness"] == "8.0"


def test_ilopango_gravity_corer_positions():
    # PANGAEA SO173/3 and M66/3b event registers, including the cast suffix at SO173-13.
    groups = sections("ilopango-tbj")
    survey = expanded_rows("ilopango-tbj")
    original = {r["EvidenceID"]: r for r in read(DATA / "eruptions/Ilopango_TBJ_petapilla.csv")}
    casts = {106: ("SO173/3_13-1", "11.43950", "-88.46667"), 107: ("SO173/3_15", "10.71933", "-88.90150"),
             108: ("SO173/3_17", "11.26317", "-88.21000"), 110: ("M66/3b_222", "11.62250", "-89.12283"),
             111: ("M66/3b_223", "11.91300", "-89.77683"), 112: ("M66/3b_226", "12.37333", "-91.09850"),
             113: ("M66/3b_228", "12.56600", "-92.03350"), 114: ("M66/3b_229", "12.25100", "-91.51083")}
    stops = read(DATA / "audits/Ilopango-TBJ/petapilla/hart-grid.csv")
    moved = {s["id"] for s in stops if s["decision"] == "grid" and s["id"] in original}
    assert {k for k in original if survey[k] != original[k]} == moved | {f"SM1-P{i}" for i in casts}
    for s in stops:
        key = s["id"]
        if key in moved:
            expected = dict(original[key], Lon=s["longitude"], Lat=s["latitude"])
            if key == "HS83-25":
                expected["Limit_cm"] = "42"
            assert survey[key] == expected
    for i, (label, lat, lon) in casts.items():
        key = f"SM1-P{i}"
        assert survey[key] == dict(original[key], Lat=lat, Lon=lon)
        assert label in groups[key][0]["Reference"]
        for col in ("Lat", "Lon"):
            angle = abs(Decimal(survey[key][col]))
            m = round((angle % 1) * 60, 2)
            historical = int(angle) + Decimal(int(m)) / 60 + m % 1 / 100
            assert round(historical, 4) == abs(Decimal(original[key][col]))


def test_ilopango_field_stops_and_excavations():
    groups = sections("ilopango-tbj")
    base = DATA / "audits/Ilopango-TBJ"
    from pyproj import Transformer

    old = {r["id"]: r for r in read(base / "field-logs/hart-steen-mcintyre-stops.csv") if r["sum_cm"]}
    stops = read(base / "petapilla/hart-grid.csv")
    assert {s["id"] for s in stops} == old.keys()
    grid = Transformer.from_crs(5460, 4326, always_xy=True)
    for s in stops:
        prior = old[s["id"]]
        if s["decision"] == "grid":
            x, y = (int(n) * 100 for n in s["grid_as_printed"].split(" x "))
            lon, lat = grid.transform(x, y)
            assert (s["longitude"], s["latitude"]) == (f"{lon:.5f}", f"{lat:.5f}")
        else:
            assert (s["longitude"], s["latitude"]) == (prior["longitude"], prior["latitude"])
        if s["stop"] != "25":
            assert s["sum_cm"] == prior["sum_cm"]
        beds = groups[s["id"]]
        assert {(b["Lon"], b["Lat"]) for b in beds} == {(s["longitude"], s["latitude"])}
        # At Laguna Seca the 1983 log uses the higher of two published T1 values.
        endpoint = "Upper_cm" if s["stop"] == "44" else "Lower_cm"
        total = sum(Decimal(b["Thickness"] or b["Limit_cm"] or b[endpoint]) for b in beds)
        assert total == Decimal(s["sum_cm"])
    assert [(b["Phases"], b["Thickness"], b["SectionCompleteness"]) for b in groups["HS83-25"]] == [
        ("BasalCoarse", "2", "partial"), ("T2", "40", "partial")]
    assert [b["Thickness"] for b in groups["SM1-P45"]] == ["5", "5", "110"]
    assert groups["SM1-P89"][0]["Thickness"] == "65"
    ledger = {r["id"]: r for r in read(base / "reaudit/workbook-sections.csv")}
    logged, = groups["SM1-P67"]
    station = ledger["SM1-P67"]
    assert (station["section"], station["pre_TBJ"], station["post_TBJ"]) == ("289", "50", "400")
    assert station["total_TBJ"] == "25" and logged["Thickness"] == station["G"] == "20"
    assert logged["Phases"] == "G" and logged["SectionCompleteness"] == "complete"
    for i in (35, 36, 37, 78, 79, 85, 86, 87, 88, 89, 90, 92, 94, 95, 97, 98):
        key = f"SM1-P{i}"
        bed, = groups[key]
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == ("G", "single_phase", "certain")
        assert ledger[key]["total_TBJ"] == ledger[key]["G"] == (bed["Thickness"] or ">" + bed["Limit_cm"])
    for i in (15, 63, 72, *range(105, 115), *range(116, 125)):
        bed, = groups[f"SM1-P{i}"]
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "undifferentiated", "undifferentiated_distal", "ambiguous")
    assert endpoints(groups["HS83-07"][0]) == (1, 50)
    assert endpoints(groups["HS83-44"][1]) == (20, 25)
    assert groups["HS83-48"][-1]["Limit_cm"] == "67"
    for t in read(base / "reaudit/san-andres-trenches.csv"):
        name, number = t["excavation"].split()
        key = "I21-SAN" if t["excavation"] == "Trench 3" else f"I21-SAN-{name[0]}{number}"
        raw = t["primary_TBJ_m_as_printed"]
        if raw in {"–", "0.5–0.12"}:
            assert key not in groups
        else:
            bed, = groups[key]
            assert endpoints(bed) == (0, Decimal(raw.split("–")[-1]) * 100)
            assert bed["SectionCompleteness"] == "partial"


def test_hudson_glass_correlations_preserve_section_contacts():
    groups = sections("hudson-1991")
    linked = {"H91-AY20", "H91-LJe14B-E1"}
    linked.update(r["FieldID"] for r in read(DATA / "audits/hudson-1991/glass.csv")
                  if r["EarthChem"] == "yes" and r["SESAR_year"] == "1991" and r["Fitted"] == "yes")
    assert len(linked) == 18
    indirect = read(DATA / "audits/hudson-1991/horizon-links.csv")
    assert len(indirect) == 22 and {r["SampleFieldID"] for r in indirect} <= linked
    linked.update(r["FieldID"] for r in indirect)
    assert len(linked) == 40
    for key in linked:
        bed, = groups[key]
        assert bed["PhaseAttribution"] == "ambiguous"
        assert bed["SectionCompleteness"] == ("partial" if key == "H91-T-CCL3_G04" else "complete")
    for key in ("H91-C-LM06a",
                *(f"H91-T-CCL{lake}_S{i:02d}" for lake in (1, 2, 3)
                  for i in range(1, 7) if (lake, i) != (2, 6)),
                "H91-C-LM05", "H91-C-CCL1_01", "H91-C-CCL2_06", "H91-T-LM_W04", "H91-LJe14B-E1",
                *(f"H91-T-CCL{lake}_G{i:02d}" for lake in (1, 2) for i in range(1, 7)),
                *(f"H91-T-LS_W{i:02d}" for i in range(1, 7)), "H91-T-LS_G05", "H91-T-LS_G06"):
        assert all(r["SectionCompleteness"] == "complete" for r in groups[key])
        assert all(r["PhaseAttribution"] == ("ambiguous" if key in linked else "unknown")
                   for r in groups[key])
    for i, depths in enumerate((("4.4", "5.7"), ("1.8", "1.7"), ("3.8", "4.1")), 1):
        code = f"CCL1_S0{i}"
        beds = groups[f"H91-T-{code}"]
        assert [r["Phases"] for r in beds] == [code + "-basal", code + "-upper"]
        assert tuple(r["Thickness"] for r in beds) == depths
    assert groups["H91-T-CCL2_S06"][0]["SectionCompleteness"] == "partial"
    assert groups["H91-T-LM_W03"][0]["SectionCompleteness"] == "partial"
    assert "H91-T-LS_G04" not in groups
    assert "H91-T-CCL3_G02" not in groups
    for i in (1, 3, 4, 5, 6, 7):
        bed, = groups[f"H91-T-CCL3_G{i:02d}"]
        assert bed["SectionCompleteness"] == ("partial" if i in (3, 4) else "complete")
        assert bed["PhaseAttribution"] == ("ambiguous" if i == 4 else "unknown")
        assert "4 readings" in bed["Reference"]
    assert "23–30 mm" in groups["H91-T-CCL3_G01"][0]["Reference"]
    assert "one extruded reading of 70 mm" in groups["H91-C-CCL1_01"][0]["Reference"]
    assert "both readings 35 mm" in groups["H91-T-CCL1_S02"][0]["Reference"]


def expanded_rows(slug):
    edition = TABLES[slug]
    result = read(DATA / edition["reported_file"])
    rows = {r["EvidenceID"]: r for r in result}
    assert len(rows) == len(result) and all(rows)
    audit = json.loads((DATA / edition["audit"]).read_text())
    positions = {(Decimal(r["Lon"]), Decimal(r["Lat"])) for r in result}
    assert len(positions) == audit.get("distinct_fitted_coordinates", len(result))
    if "reported_events" in audit:
        assert Counter(r["Kind"] for r in result) == audit["reported_events"]
    return rows


def check_section_counts(slug, groups):
    audit = json.loads((DATA / TABLES[slug]["audit"]).read_text())
    counts = audit["section_completeness"]
    for beds in groups.values():
        assert len({r["SectionCompleteness"] for r in beds}) == 1
    assert Counter(b[0]["SectionCompleteness"] for b in groups.values()) == counts["sections"]
    assert Counter(r["SectionCompleteness"] for b in groups.values() for r in b) == counts["phase_rows"]


def test_tecopa_reheis_sections_keep_separate_range_evidence():
    beds = sections("bishop-tuff")
    survey = expanded_rows("bishop-tuff")
    for key, bounds in (("RT-B7", (80, 125)), ("RT-B15", (20, 30))):
        bed, = beds[key]
        assert bed["SectionCompleteness"] == "complete"
        assert bed["Phases"] == "undifferentiated"
        assert endpoints(bed) == endpoints(survey[key]) == bounds
    assert beds["RT-B7"][0]["Lat"] != beds["RT-B15"][0]["Lat"]


def test_kyushu_excavations_share_grid_ties_across_eruptions():
    kika = sections("kikai-akahoya")
    aira = sections("aira-osumi")
    sueyoshi = sections("sakurajima-p11")
    satsuma = sections("sakurajima-satsuma")
    for prefix, beds, key, count in (
        ("KA-TJ", sueyoshi, "P11-", 9), ("KA-FR", satsuma, "P14-", 3),
    ):
        shared = {k[3:] for k in kika if k.startswith(prefix) and key + k[3:] in beds}
        assert len(shared) == count
        for cell in shared:
            ash, = kika["KA-" + cell]
            pumice, = beds[key + cell]
            assert (ash["Lon"], ash["Lat"]) == (pumice["Lon"], pumice["Lat"])
    for key, span in (("OTSUBOBATA", (3, 12)), ("KOZONO", (5, 14))):
        ash, = kika["KA-" + key]
        at, = aira["AT-" + key]
        assert (ash["Lon"], ash["Lat"]) == (at["Lon"], at["Lat"])
        assert endpoints(ash) == span
        assert ash["SectionCompleteness"] == "partial"
    for key, minimum in (("WASHIGASAKO", 15), ("KITAHARANAKA", 30)):
        exposure, = aira["AT-" + key]
        assert (exposure["Phases"], exposure["Kind"]) == ("AT1", "lower_limit")
        assert float(exposure["Limit_cm"]) == minimum
    top, = kika["KA-FRHAYA"]
    base, = aira["AT-HAYA"]
    assert (base["Phases"], base["Kind"], base["Limit_cm"], base["SectionCompleteness"]) == (
        "AT1", "lower_limit", "42", "partial")
    assert (base["Lon"], base["Lat"]) == (top["Lon"], top["Lat"])
    assert endpoints(kika["KA-TJE6"][0]) == (11, 25)
    assert endpoints(sueyoshi["P11-TJE6"][0]) == (17, 31)
    assert expanded_rows("sakurajima-p11")["P11-TJE6"]["Limit_cm"] == "17"


def test_sekiyama_wall_contacts_and_positions():
    floors = {"P14-SNG4": "2", "P14-SNG5": "1", "P3-SNG8": "34", "P11-SNE3": "17"}
    positions = {}
    for slug, ledger in (("sakurajima-bunmei", "sources/sakurajima-bunmei/sekiyama.csv"),
                         ("sakurajima-satsuma", "sources/sakurajima-satsuma/osumi.csv"),
                         ("sakurajima-p11", "sources/sakurajima-p11/osumi.csv"),
                         ("kikai-akahoya", "audits/kikai-akahoya/futagozuka.csv"),
                         ("kikai-akahoya", "audits/kikai-akahoya/karimata.csv")):
        groups = sections(slug)
        for row in read(DATA / ledger):
            key, site = row["SectionID"].split("-", 1)
            if not site.startswith(("SKY", "SN")):
                continue
            assert groups[row["SectionID"]] == [row]
            xy = (row["Lon"], row["Lat"])
            assert xy == positions.setdefault(site, xy)
            assert row["SequenceScope"] == "undifferentiated_distal"
            if row["SectionID"] in floors:
                assert (row["Kind"], row["Limit_cm"], row["SectionCompleteness"]) == (
                    "lower_limit", floors[row["SectionID"]], "partial")
            elif site == "SKYF30":
                assert (row["Kind"], row["Limit_cm"], row["SectionCompleteness"]) == (
                    "lower_limit", "15", "partial")
            else:
                assert row["Kind"] == "interval"
    assert len(positions) == len(set(positions.values())) == 27


def test_kokotsuka_wall_contacts_and_preservation():
    positions = {}
    for slug, prefix, count, example, span in (
        ("sakurajima-bunmei", "P3", 1, "E7", (7, 17)),
        ("kikai-akahoya", "KA", 10, "C7", (19, 30)),
        ("sakurajima-p11", "P11", 16, "C16", (13, 24)),
        ("sakurajima-satsuma", "P14", 2, "C16", (23, 33)),
    ):
        groups = sections(slug)
        survey = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
        cuts = {k for k in groups if k.startswith(prefix + "-KKT")}
        assert len(cuts) == count and endpoints(groups[prefix + "-KKT" + example][0]) == span
        for key in cuts:
            bed, = groups[key]
            xy = bed["Lon"], bed["Lat"]
            assert positions.setdefault(key.split("-", 1)[1], xy) == xy
            assert bed["Kind"] == "interval" and bed["ThicknessCompleteness"] == "range"
            assert bed["SectionCompleteness"] == ("complete" if prefix == "P14" else "partial")
            if prefix == "KA":
                assert key not in survey
            elif prefix in {"P11", "P3"}:
                assert survey[key]["Kind"] == "lower_limit" and survey[key]["Limit_cm"] == bed["Lower_cm"]
            else:
                assert endpoints(survey[key]) == endpoints(bed)
    assert len(positions) == len(set(positions.values())) == 17


def test_nishiharadan_and_nokakura_shared_cuts():
    positions = {}
    for slug, prefix, count, span in (
        ("sakurajima-bunmei", "P3", 5, (24, 32)),
        ("kikai-akahoya", "KA", 9, (20, 28)),
        ("sakurajima-p11", "P11", 7, (28, 36)),
        ("sakurajima-satsuma", "P14", 8, (25, 33)),
    ):
        groups = sections(slug)
        survey = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
        cuts = {k for k in groups if k.startswith((prefix + "-NHD", prefix + "-NOK"))}
        assert len(cuts) == count and endpoints(groups[prefix + "-NHDC2"][0]) == span
        for key in cuts:
            bed, = groups[key]
            xy = bed["Lon"], bed["Lat"]
            assert positions.setdefault(key.split("-", 1)[1], xy) == xy
            assert bed["Kind"] == "interval" and bed["ThicknessCompleteness"] == "range"
            assert bed["SectionCompleteness"] == ("partial" if prefix in {"KA", "P11"} else "complete")
            if prefix == "KA":
                assert key not in survey
            elif prefix == "P11":
                assert survey[key]["Kind"] == "lower_limit" and survey[key]["Limit_cm"] == bed["Lower_cm"]
            else:
                assert endpoints(survey[key]) == endpoints(bed)
    assert len(positions) == len(set(positions.values())) == 15


def test_shibushi_walls_preserve_separate_eruption_intervals():
    satsuma = sections("sakurajima-satsuma")
    akahoya = sections("kikai-akahoya")
    for wall in ("04", "05", "06", "07", "08", "09", "N"):
        s, = satsuma["P14-SHM" + wall]
        a, = akahoya["KA-SHM" + wall]
        assert (s["Lon"], s["Lat"]) == (a["Lon"], a["Lat"])
        assert s["ThicknessCompleteness"] == a["ThicknessCompleteness"] == "range"
        assert (s["SectionCompleteness"], a["SectionCompleteness"]) == ("complete", "partial")
    assert endpoints(satsuma["P14-SHM05"][0]) == (31, 41)
    assert endpoints(akahoya["KA-SHM05"][0]) == (11, 21)
    assert endpoints(akahoya["KA-SHMW"][0]) == (5, 14)
    assert endpoints(satsuma["P14-MIY88"][0]) == (15, 15)
    assert endpoints(satsuma["GSJ-1A-18"][0]) == (12, 12)


def test_kajikibori_shared_walls_and_separate_falls():
    positions = {}
    for slug, prefix, count in (
        ("sakurajima-tenpyo-hoji", "P4", 2), ("sakurajima-p7", "P7", 7),
        ("kikai-akahoya", "KA", 17), ("sakurajima-p13", "P13", 14),
        ("sakurajima-satsuma", "P14", 7),
    ):
        groups = sections(slug)
        survey = expanded_rows(slug)
        cuts = {key for key in groups if key.startswith(prefix + "-KJ")}
        assert len(cuts) == count
        if prefix == "P7":
            existing, = groups["P7-KAJI"]
            assert positions["T07S"] == (existing["Lon"], existing["Lat"])
        if prefix == "KA":
            assert "KA-KAJI" not in groups
        for key in cuts:
            bed, = groups[key]
            xy = bed["Lon"], bed["Lat"]
            assert positions.setdefault(key.split("-KJ")[1], xy) == xy
            if prefix in {"KA", "P14"}:
                assert bed["Kind"] == "interval" and bed["SectionCompleteness"] == "partial"
                if prefix == "KA":
                    assert key not in survey
                else:
                    assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("lower_limit", bed["Lower_cm"])
            else:
                assert bed["Kind"] == "upper_limit" and bed["SectionCompleteness"] == "complete"
                assert endpoints(bed) == endpoints(survey[key])
    assert len(positions) == len(set(positions.values())) == 23


def test_satsuma_fall_only_and_profile_bounds():
    groups = sections("sakurajima-satsuma")
    survey = expanded_rows("sakurajima-satsuma")
    osumi = read(DATA / "sources/sakurajima-satsuma/osumi.csv")
    assert "P14-KAJI" not in groups and "P14-KAJI" not in survey
    for key, floor in (("P14-KJT14", "23"), ("GSJ-1A-01", "11")):
        assert groups[key][0]["SectionCompleteness"] == "partial"
        assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("lower_limit", floor)
    for key, limits in (("P14-NISC3", (15, 25)), ("P14-MNUC5", (34, 43)), ("P14-NHBG8", (0, 63))):
        assert endpoints(groups[key][0]) == endpoints(survey[key]) == limits
    assert "P14-MAKIY" not in groups and "P14-MAKIY" not in survey
    for t, span in enumerate(((23, 41), (19, 37), (17, 35), (13, 31), (26, 44)), start=1):
        key = f"P14-MAKIY-T{t}"
        assert [r["Phases"] for r in groups[key]] == ["P14_Makiy_VIIIb", "P14_Makiy_VIIIa"]
        assert endpoints(survey[key]) == span
    assert endpoints(survey["P14-INZ-C6"]) == (0, 30)
    assert endpoints(survey["P14-INZ-B48"]) == (0, 36)
    bunmei = expanded_rows("sakurajima-bunmei")
    assert endpoints(sections("sakurajima-bunmei")["P3-MW8T"][0]) == (10, 17)
    assert (bunmei["P3-MW8T"]["Kind"], bunmei["P3-MW8T"]["Limit_cm"]) == ("lower_limit", "10")
    assert endpoints(bunmei["P3-TAKADA"]) == (10, 10)
    for key, cm in (("GSJ-1A-23", 30), ("GSJ-1B-28", 15)):
        assert endpoints(survey[key]) == (0, cm)
    for site, widths in (("KIMO", [15, 20]), ("MIKA", [10, 30])):
        beds = groups["P14-" + site]
        assert [int(r["Thickness"]) for r in beds] == widths
        assert survey["P14-" + site]["Thickness"] == str(sum(widths))
    for site, cm in (("FUTAB", 15), ("SHIMJ", 20), ("TONO", 30)):
        row = survey["P14-" + site]
        assert (row["Kind"], row["Limit_cm"]) == ("lower_limit", str(cm))
    assert endpoints(survey["P14-ANRB"]) == (15, 20)
    assert endpoints(survey["P14-HRJ13"]) == (38, 48)
    for key, span in (("P14-KMGB3", (8, 17)), ("P14-KMGE2", (36, 46))):
        bed, = groups[key]
        assert (bed["PhaseAttribution"], bed["SectionCompleteness"]) == ("unknown", "complete")
        assert endpoints(bed) == endpoints(survey[key]) == span
    assert endpoints(survey["P14-NTCD12"]) == (28, 38)
    assert endpoints(survey["P14-NHAT1"]) == (39, 49)
    for key, cm in (("P14-NTD9", "13"), ("P14-NHAD8", "27")):
        bed, = groups[key]
        assert (bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == ("minimum", "partial")
        assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("lower_limit", cm)
    assert endpoints(survey["P14-TYBG35"]) == (0, 36)
    for suffix, cm in (("HRD6", "13"), ("HRJ31", "5"), ("FUN2", "14")):
        key = "P14-" + suffix
        assert groups[key][0]["SectionCompleteness"] == "partial"
        assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("lower_limit", cm)
    assert endpoints(survey["P14-MINB"]) == (24, 34)
    assert endpoints(groups["P14-NKB19"][0]) == (19, 29)
    assert groups["P14-NKB19"][0]["SectionCompleteness"] == "partial"
    assert (survey["P14-NKB19"]["Kind"], survey["P14-NKB19"]["Limit_cm"]) == ("lower_limit", "19")
    for key, cap in (("AZE5", 30), ("AZE7", 31), ("AZG16", 28)):
        assert endpoints(survey["P14-" + key]) == (0, cap)
    assert groups["P14-MIKA"][0]["Lon"] != groups["GSJ-1A-23"][0]["Lon"]
    assert survey["P14-KAWA-A"]["Limit_cm"] == "20"
    assert endpoints(groups["P14-KAWA-A"][0]) == (20, 40)
    assert len(survey) == 76 + len({r["SectionID"] for r in osumi})
    assert groups.keys() == survey.keys() | {"P14-KIRI-T1", "P14-KIRI-T9"}
    for key, widths in {"GSJ-1A-04": [8, 10], "GSJ-1A-06": [7, 21],
                        "P14-KIRI-T1": [4, 10], "P14-KIRI-T9": [5, 9]}.items():
        assert [int(r["Thickness"]) for r in groups[key]] == widths
    assert [int(r["Thickness"]) for r in groups["P14-MAEI15"]] == [27, 12, 18, 1, 5, 6]
    assert survey["P14-MAEI15"]["Thickness"] == "69"
    assert [r["Phases"] for r in groups["P14-NTA3"]] == [f"P14_Nitao_VI{i}" for i in "dcba"]
    assert endpoints(survey["P14-NTA3"]) == (50, 85)
    assert endpoints(survey["P14-NTAH10"]) == (59, 74)
    assert survey["P14-OKRY"]["Limit_cm"] == "70"
    assert survey["P14-UOMC4"]["Kind"] == "lower_limit"
    assert survey["P14-UOMC4"]["Limit_cm"] == "32"
    assert "GSJ-1A-30" not in survey  # Nakao VIII is the host soil.
    assert survey["GSJ-1A-20"]["Thickness"] == "25"
    assert survey["GSJ-1B-04"]["Thickness"] == "35"
    for section, bounds in {"S2-T8": ("19.2", "32.7"), "S2-T19": ("110.9", "127.6")}.items():
        beds = groups[section]
        assert [r["Phases"] for r in beds] == ["P14_lower", "P14_upper"]
        assert tuple(map(sum, zip(*(endpoints(r) for r in beds)))) == endpoints(survey[section])
        assert endpoints(survey[section]) == tuple(map(Decimal, bounds))
    assert all(b["Phases"] != "P14B" for beds in groups.values() for b in beds)
    for key in ("KG22069", "KG22096"):
        assert all(b["Phases"] != "P14C" for b in groups[key])
        assert survey[key]["Kind"] == "lower_limit"
    for key, lo, hi in [("1A-17", 10, 20), ("1C-07", 15, 20), ("1C-08", 10, 20),
                        ("1A-08", 40, 50), ("1B-22", 15, 18), ("1B-23", 0, 30)]:
        assert endpoints(survey["GSJ-" + key]) == (lo, hi)
    assert groups["GSJ-1B-10"][0]["Thickness"] == survey["GSJ-1B-10"]["Limit_cm"] == "10"


def test_kurokami_excavation_uses_separate_horizons():
    bunmei = sections("sakurajima-bunmei")
    for key, cm in (("A24-YUN", "210"), ("A24-NAG", "10")):
        bed, = bunmei[key]
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == ("ALL", "cumulative_all", "certain")
        assert bed["Thickness"] == cm and bed["SectionCompleteness"] == "complete"
    roadcut, = bunmei["I16-2701"]
    assert (roadcut["Lon"], roadcut["Lat"]) == ("130.836778", "31.617778")
    assert endpoints(roadcut) == (20, 40)
    assert (roadcut["SectionCompleteness"], roadcut["PhaseAttribution"]) == ("complete", "unknown")
    assert "P3-L39" not in bunmei and "P3-L39" not in expanded_rows("sakurajima-bunmei")
    oiwata, = bunmei["P3-L06"]
    assert oiwata["Thickness"] == expanded_rows("sakurajima-bunmei")["P3-L06"]["Thickness"] == str(63 - 51)
    assert "Table" in oiwata["Reference"] and oiwata["Phases"] == "undifferentiated"
    sh, = bunmei["IK-MI-SH"]
    assert (sh["Lon"], sh["Lat"], sh["SequenceScope"]) == ("131.477778", "31.788556", "undifferentiated_distal")
    assert sh["Kind"] == "upper_limit" and sh["Limit_cm"] == "10" and not sh["Thickness"]
    assert expanded_rows("sakurajima-bunmei")["IK-MI-SH"]["Limit_cm"] == "10"
    p3 = bunmei["KURP"]
    p2 = sections("sakurajima-anei")["KURP"]
    assert len(p3) == 5 and {b["SectionCompleteness"] for b in p3} == {"partial"}
    assert tuple(map(sum, zip(*(endpoints(r) for r in p3)))) == (118, 145)
    assert expanded_rows("sakurajima-bunmei")["KURP"]["Limit_cm"] == "118"
    assert [r["Thickness"] for r in p2] == ["40", "30", "30"]


def test_sakurajima_pit_depths_and_bounded_packages():
    slug = "sakurajima-anei"
    survey = expanded_rows(slug)
    groups = sections(slug)
    soil_pits, akechi, *_ = TABLES[slug]["previous_inputs"]
    assert list(survey.values())[:101] == read(DATA / soil_pits["reported_file"])
    before = read(DATA / akechi["reported_file"])
    assert list(survey.values())[:97] == before
    pits = read(DATA / "sources/sakurajima-anei/soil-pits.csv")
    assert list(survey.values())[97:101] == pits
    for number, top, base in [(1, 20, 230), (17, 45, 60), (18, 30, 50), (165, 40, 46)]:
        key = f"KS64-{number:03d}"
        bed, = groups[key]
        assert Decimal(survey[key]["Thickness"]) == Decimal(bed["Thickness"]) == base - top
        assert (bed["Lon"], bed["Lat"]) == (survey[key]["Lon"], survey[key]["Lat"])
        assert bed["SectionCompleteness"] == ("complete" if number == 1 else "partial")
    bunmei = sections("sakurajima-bunmei")
    for k, bounds in (("H57", (3, 13)), ("H58", (7, 17)), ("H59", (2, 12))):
        bed, = groups["P2-KMT" + k]
        below, = bunmei["P3-KMT" + k]
        assert endpoints(bed) == bounds and endpoints(survey[bed["SectionID"]]) == bounds
        assert (bed["Lon"], bed["Lat"]) == (below["Lon"], below["Lat"])
    for bed, in (groups["I16-2701"], sections("sakurajima-bunmei")["S2-I11"]):
        assert (bed["SequenceScope"], bed["SectionCompleteness"], bed["PhaseAttribution"]) == (
            "cumulative_all", "complete", "certain")


def test_hunga_preserved_stages_and_marine_caps():
    groups = sections("hunga-2022")
    survey = expanded_rows("hunga-2022")
    assert groups.keys() - survey.keys() == {"BC01", "BC07"}
    assert len(survey) == 63
    for key in ("HT23", "HT42", "HT54", "HT55", "HT59"):
        bulk, = groups[key]
        assert (bulk["Phases"], bulk["PhaseAttribution"]) == ("undifferentiated", "ambiguous")
    assert groups["HT4"][0]["PhaseAttribution"] == "unknown"
    late, = groups["HT118"]
    assert late["Phases"] == "S9" and endpoints(late) == (Decimal("0.1"), 1)
    assert (late["Lon"], late["Lat"]) == ("-174.805374", "-20.280582")
    assert survey["HT118"]["Kind"] == "lower_limit"
    for key in ("BC01", "BC07"):
        cap, = groups[key]
        assert cap["SectionCompleteness"] == "partial" and endpoints(cap) == (0, 3)
    assert [b["Phases"] for b in groups["HT117_tot"]] == ["S6", "S7", "S8"]
    for key, floor in (("HT117_tot", "1.5"), ("HT87A", "0.5"), ("HT32", "0.5"),
                       ("HT35", "1"), ("HT118", "0.1")):
        beds = groups[key]
        assert {r["SectionCompleteness"] for r in beds} == {"partial"}
        assert sum(endpoints(b)[0] for b in beds) == Decimal(survey[key]["Limit_cm"]) == Decimal(floor)
    assert groups["HT116a"][0]["Phases"] == "ALL"
    assert groups["HT128"][0]["PhaseAttribution"] == "ambiguous"


def test_vesuvius_1631_two_fall_columns_only():
    groups = sections("vesuvius-1631")
    for r in read(DATA / "audits/vesuvius-1631/localities.csv"):
        if not r["id"].startswith("DV1631-"):
            continue
        cm = {p: (Decimal(r[k]) * 100).quantize(Decimal(1))
              for p, k in (("main", "main_m"), ("late_ash", "ash_m")) if r[k]}
        beds = groups.get(r["id"], [])
        assert {b["Phases"]: Decimal(b["Thickness"]) for b in beds} == cm
        if len(cm) == 1:
            assert beds[0]["SectionCompleteness"] == "partial"
    villa, = groups["SV-G3C"]
    assert (villa["Phases"], villa["SequenceScope"], villa["Thickness"]) == ("ALL", "cumulative_all", "40")


def test_mocho_type_logs_and_cores():
    n = sections("mocho-neltume")
    assert [r["Phases"] for r in n["SD6-088"]] == ["MC4A", "MC4B"]
    assert [r["Thickness"] for r in n["SD6-009"]] == ["300"]
    e = sections("mocho-pirehueico")["SD6-109"]
    assert [r["Phases"] for r in e] == ["MC5A", "MC5C", "MC5D", "MC5F"]
    assert sum(Decimal(r["Thickness"]) for r in e) == 220
    h = sections("mocho-huilo")
    assert [r["Thickness"] for r in h["SD6-143"]] == ["166", "10"]
    assert endpoints(h["MC9-HT03"][0]) == (0, 20)
    assert endpoints(h["MC9-CT17"][0]) == (Decimal("2.8"), Decimal("3.1"))
    k = sections("mocho-enco")
    assert [r["Thickness"] for r in k["SD6-184"]] == ["21", "9", "12"]
    assert k["MC15-CT53"][0]["Thickness"] == "19.5"


def test_kumano_cruise_keeps_bed_widths_separate_from_burial_depths():
    groups = sections("kikai-akahoya")
    survey = expanded_rows("kikai-akahoya")
    stations = read(DATA / "sources/kikai-akahoya/gh82-2.csv")
    assert len(stations) == len({r["Station"] for r in stations}) == 29
    assert {r["EvidenceID"] for r in stations} == {k for k in groups if k.startswith("KA-GH82-2-")}
    for r in stations:
        key = r["EvidenceID"]
        bed, = groups[key]
        assert key not in survey and bed["Thickness"] == r["Thickness_cm"]
        assert bed["SectionCompleteness"] == "complete" and bed["PhaseAttribution"] == "unknown"
        minutes = Decimal(r["N_min"])
        if r["Station"] == "70":
            assert minutes == Decimal("49.9") and r["Sample"] == "N023"
            minutes = Decimal("40.9")  # Figs. 1 and 4
        assert abs(Decimal(bed["Lat"]) - Decimal(r["N_deg"]) - minutes / 60) < Decimal("5e-8")
        assert abs(Decimal(bed["Lon"]) - Decimal(r["E_deg"]) - Decimal(r["E_min"]) / 60) < Decimal("5e-8")


def test_soo_excavations_distinguish_bunmei_and_akahoya():
    survey = expanded_rows("sakurajima-bunmei")
    p3 = survey["P3-YANA"]
    host = expanded_rows("kikai-akahoya")["KA-YANA"]
    assert (host["Lon"], host["Lat"]) == (p3["Lon"], p3["Lat"]) == ("131.0066667", "31.6986111")
    assert p3["Thickness"] == "5"
    assert {"P3-KARI", "P3-SEKI"}.isdisjoint(survey)
    assert endpoints(survey["P3-KMTH56"]) == (11, 20)
    assert endpoints(survey["P3-SNG4"]) == (32, 40)
    assert survey["P3-KMTL24"]["Limit_cm"] == "9"
    satsuma = expanded_rows("sakurajima-satsuma")
    assert "P14-SEKI" not in satsuma
    assert endpoints(satsuma["P14-KROD5"]) == (35, 43)
    assert endpoints(satsuma["P14-KMTL20"]) == (26, 37)
    assert endpoints(sections("sakurajima-satsuma")["P14-SNG6"][0]) == (10, 17)
    assert (satsuma["P14-SNG6"]["Kind"], satsuma["P14-SNG6"]["Limit_cm"]) == ("lower_limit", "10")
    assert (survey["P3-ODOR"]["Kind"], survey["P3-ODOR"]["Limit_cm"]) == ("lower_limit", "2")


def beds_with_current_origin(slug, source):
    """Keep every source field except the two superseded model coordinates."""
    from benchmarks.phase_sources import with_model_origin
    return with_model_origin(slug, read(DATA / source))


def test_kawai_section_crosswalk_and_undivided_markers():
    slug = "aira-osumi"
    beds = sections(slug)
    ledger = read(DATA / "audits/aira-osumi/kawai-2001-sites.csv")
    added = {r["SectionID"] for r in ledger if r["decision"] in {"add", "replace"}}
    parts = beds_with_current_origin(slug, "audits/aira-osumi/kawai-2001.csv")
    assert added == {r["SectionID"] for r in parts}
    for key in added:
        assert beds[key] == [r for r in parts if r["SectionID"] == key]
    survey = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    assert [r["Phases"] for r in beds["AT-GSJ-TAT"]] == ["AT3", "AT4"]
    assert survey["AT-GSJ-TAT"]["Limit_cm"] == "30"
    assert [r["Thickness"] for r in beds["AT-J96-KS-13"]] == ["10", "60", "20"]
    assert survey["AT-J96-KS-13"]["Thickness"] == "90"
    for bed in beds_with_current_origin(slug, "audits/aira-osumi/nara.csv"):
        assert beds[bed["SectionID"]] == [bed]
        assert bed["Phases"] == "undifferentiated"


def test_ishikawa_and_okinawa_core_contacts():
    at = sections("aira-osumi")
    ka = sections("kikai-akahoya")
    for i, cm in enumerate((10, 15, 14, 11, 11, 5, 11, 12), start=1):
        bed, = at[f"AT-HON-{i}"]
        assert int(bed["Thickness"]) == cm  # 5 and 7 use vertical thickness
        assert bed["SectionCompleteness"] == "complete"
    beds = beds_with_current_origin("aira-osumi", "audits/aira-osumi/ishikawa.csv")
    assert len(beds) == len({(r["Lon"], r["Lat"]) for r in beds}) == 13
    assert all(at[r["SectionID"]] == [r] for r in beds)
    kr_at, = at["AT-KR07-12-PC01"]
    kr_ka, = ka["KA-KR07-12-PC01"]
    ky, = ka["KA-KY07-04-01"]
    assert (kr_at["Lon"], kr_at["Lat"]) == (kr_ka["Lon"], kr_ka["Lat"])
    for bed, top, base in [(kr_at, "947.5", "990.3"), (kr_ka, "98", "118"), (ky, "408.5", "488.5")]:
        assert Decimal(bed["Thickness"]) == Decimal(base) - Decimal(top)
        assert bed["PhaseAttribution"] == "unknown"
    for bed, nearby in [(kr_ka, "KA-U1428A"), (ky, "KA-MD98-2195")]:
        other, = ka[nearby]
        assert (bed["Lon"], bed["Lat"]) != (other["Lon"], other["Lat"])


def test_kikai_okinawa_publications():
    """Distal cores constrain the section models independently of the Unit A survey."""
    slug = "kikai-akahoya"
    case = TABLES[slug]
    survey = DATA / case["file"]
    receipt = ROOT / "eruptions" / slug / "results/steered-phase-shapes/artifacts.json"
    identity = json.loads(receipt.read_bytes())["identity"]
    assert identity["input_sha256"] == sha256(survey.read_bytes()).hexdigest()
    survey_ids = {row["EvidenceID"] for row in read(survey)}
    register = sha256((DATA / case["phases_file"]).read_bytes()).hexdigest()
    whole = json.loads((ROOT / f"docs/sections/{slug}.json").read_bytes())
    joint = json.loads((ROOT / f"docs/phases/{slug}.json").read_bytes())
    assert whole["sha256"] == joint["sha256"] == register
    totals = {row["site_id"]: row for row in whole["rows"]}
    for bed in read(DATA / "audits/kikai-akahoya/okinawa.csv"):
        key = bed["SectionID"]
        assert bed["EvidenceID"] not in survey_ids
        assert key in joint["fitted"]
        assert totals[key]["thickness_cm"] == pytest.approx(float(bed["Thickness"]))


def test_hosoike_distinct_cores_at_one_moor():
    at, ka = sections("aira-osumi"), sections("kikai-akahoya")
    records = [at["AT-HS-" + core][0] for core in ("B1", "B3", "C1")]
    records.extend(ka["KA-HS-" + core][0] for core in ("B3", "C1"))
    assert len({(r["Lon"], r["Lat"]) for r in records}) == 1
    assert [int(r["Thickness"]) for r in records] == [10, 25, 254 - 252, 3, 71 - 64]
    assert all(r["PhaseAttribution"] == "unknown" and r["SectionCompleteness"] == "complete"
               for r in records)
    assert at["AT-KR39E"][0]["Thickness"] == "7" and "KA-KR21" not in ka


def test_kikai_components_and_distal_markers():
    groups = sections("kikai-akahoya")
    reported = read(DATA / TABLES["kikai-akahoya"]["reported_file"])
    original = {r["EvidenceID"] for r in reported}
    assert original <= groups.keys()
    atoe, = read(DATA / "audits/kikai-akahoya/atoe.csv")
    assert atoe["SectionID"] == "KA-MIK2" and groups["KA-MIK2"] == [atoe]
    assert endpoints(atoe) == (0, 53 + 46) and atoe["SectionCompleteness"] == "partial"
    stations = {key for key in groups if key.startswith("KA-M78-")}
    assert len(stations) == 28 and not stations & original
    fuse = {r["SectionID"]: r for r in read(DATA / "audits/kikai-akahoya/fuse.csv")}
    assert not (original | stations) & fuse.keys()
    for key, field in fuse.items():
        assert groups[key] == [field]
    assert endpoints(fuse["KA-U06-T2"]) == (1, 1)
    assert endpoints(fuse["KA-T82-12A"]) == (15, 18)
    assert fuse["KA-T82-06"]["SectionCompleteness"] == "partial"
    pollen = read(DATA / "audits/kikai-akahoya/pollen.csv")
    for bed in pollen:
        assert groups[bed["SectionID"]] == [bed]
    excavations = read(DATA / "audits/kikai-akahoya/excavations.csv")
    sites = {bed["SectionID"] for bed in excavations}
    assert len(sites) == 9 and not sites & (original | stations | fuse.keys())
    for key in sites:
        assert groups[key] == [bed for bed in excavations if bed["SectionID"] == key]
    for face, total in (("E", 28), ("T9", 16), ("T10", 17)):
        beds = groups["KA-KIRI-" + face]
        assert sum(int(r["Thickness"]) for r in beds) == total
        assert all(r["SectionCompleteness"] == "complete" for r in beds)
    assert [endpoints(bed) for bed in groups["KA-TACHI"]] == [(30, 30), (35, 35)]
    assert [endpoints(bed) for bed in groups["KA-KAWA-A"]] == [(5, 5), (20, 50)]
    assert {r["SectionCompleteness"] for r in groups["KA-KAWA-A"]} == {"partial"}
    osumi = read(DATA / "audits/kikai-akahoya/osumi.csv")
    assert "KA-KAJI" not in groups
    osumi = [r for r in osumi if r["SectionID"] != "KA-KAJI"]
    osumi.extend(read(DATA / "audits/kikai-akahoya/kajikibori.csv"))
    haramura = read(DATA / "audits/kikai-akahoya/haramura.csv")
    assert len(haramura) == len({(r["Lon"], r["Lat"]) for r in haramura}) == 25
    assert all(r["Phases"] == "A0+A1+A2+A3+A4a+A4b" and r["SectionCompleteness"] == "partial"
               and r["Kind"] == "interval" for r in haramura)
    assert endpoints(groups["KA-HRJ23"][0]) == (18, 28)
    osumi.extend(haramura)
    utoue = read(DATA / "audits/kikai-akahoya/utoue.csv")
    assert len(utoue) == 21 and len({r["SectionID"] for r in utoue}) == 11
    assert [endpoints(b) for b in groups["KA-UTUGH18"]] == [(9, 19), (23, 33)]
    assert groups["KA-UTUGH12"][0]["Limit_cm"] == "12"
    p14 = sections("sakurajima-satsuma")
    for cell in ("GH13", "GH17", "GH18"):
        ash, = p14["P14-UTU" + cell]
        assert {(b["Lon"], b["Lat"]) for b in groups["KA-UTU" + cell]} == {(ash["Lon"], ash["Lat"])}
    assert p14["P14-UTUF6"][0]["Limit_cm"] == "13"
    osumi.extend(utoue)
    excavations = read(DATA / "audits/kikai-akahoya/nakatsuno.csv")
    assert len(excavations) == len({r["SectionID"] for r in excavations}) == 40
    assert all(r["SectionCompleteness"] == "partial" and r["Kind"] == "interval"
               for r in excavations)
    osumi.extend(excavations)
    ichiki = read(DATA / "audits/kikai-akahoya/ichiki.csv")
    assert len(ichiki) == 25 and len({r["SectionID"] for r in ichiki}) == 14
    assert endpoints(groups["KA-ICHIKI-B"][0]) == (20, 40)
    assert [endpoints(b) for b in groups["KA-NT2-28"]] == [(8, 18), (24, 34)]
    for cell in range(31, 39):
        ash, = p14[f"P14-NT2-{cell}"]
        pair = groups[f"KA-NT2-{cell}"]
        assert [r["Phases"] for r in pair] == ["A0+A1+A2+A3+A4a+A4b", "D"]
        assert {(r["Lon"], r["Lat"]) for r in pair} == {(ash["Lon"], ash["Lat"])}
        assert all((r["SectionCompleteness"] == "partial") == (cell in {32, 33, 34})
                   for r in pair)
    assert expanded_rows("sakurajima-satsuma")["P14-NT2-32"]["Limit_cm"] == "7"
    osumi.extend(ichiki)
    new = read(DATA / "audits/kikai-akahoya/inarizako.csv")
    assert "KA-MAKIY" not in groups
    osumi.extend(new)
    assert len(new) == 20 and len({r["SectionID"] for r in new}) == 19
    assert [endpoints(b) for b in groups["KA-AZ1"]] == [(10, 10), (20, 40)]
    assert groups["KA-YJYB4"][0]["Limit_cm"] == "10"
    for bed in new:
        if bed["SectionID"].startswith("KA-MAKIY-"):
            assert bed["SectionCompleteness"] == "partial"
            other = p14[bed["SectionID"].replace("KA-", "P14-")]
            assert {(r["Lon"], r["Lat"]) for r in other} == {(bed["Lon"], bed["Lat"])}
    revised = {r["SectionID"] for r in osumi}
    for key in revised:
        assert groups[key] == [bed for bed in osumi if bed["SectionID"] == key]
    assert [endpoints(bed) for bed in groups["KA-NAGA1"]] == [(5, 15), (20, 20)]
    assert [endpoints(bed) for bed in groups["KA-NAGA2"]] == [(8, 8), (40, 40)]
    assert groups["KA-NAGA1"][0]["Lat"] != groups["KA-NAGA2"][0]["Lat"]
    assert groups["KA-TERA"][0]["Kind"] == "upper_limit"
    assert groups["KA-TERA"][0]["SectionCompleteness"] == "partial"
    logs = read(DATA / "audits/kikai-akahoya/futagozuka.csv")
    added = {r["SectionID"] for r in logs}
    walls = {k for k in added if k.startswith(("KA-SKY", "KA-SN"))}
    shibushi = {f"KA-SHM{i:02}" for i in range(4, 11)} | {"KA-SHMN", "KA-SHMS", "KA-SHMW", "KA-YMD38"}
    soo = {k for k in added if k.startswith(("KA-NHD", "KA-NOK", "KA-KKT"))}
    komaki = {"KA-KOMN14", "KA-KOMN15", "KA-KOMS78", "KA-KOMS9", "KA-KOMS16"}
    later = komaki | {"KA-MIKAW", "KA-ANRB"}
    assert (shibushi | later) <= added and len(added - walls - shibushi - soo - later) == 11
    assert len({(groups[k][0]["Lon"], groups[k][0]["Lat"]) for k in komaki}) == 1
    assert [r["Thickness"] for r in groups["KA-MIKAW"]] == ["10", "10"]
    assert groups["KA-MIKAW"][1]["Phases"] == "D"
    assert groups["KA-ANRB"][0]["Thickness"] == "15"
    assert not added & (revised | sites | original)
    assert all(groups[k][0]["SectionCompleteness"] == "partial" for k in shibushi)
    assert walls == {"KA-SKY05", "KA-SKY14", "KA-SNG4", "KA-SNG10", "KA-SNE14"}
    assert all(groups[k][0]["SectionCompleteness"] == "partial" for k in walls)
    # The site summary is superseded by individually located wall pairs.
    assert "KA-MINB" in added and "KA-MINB" not in groups
    added.remove("KA-MINB")
    added.remove("KA-MAKIY")
    fuseno = read(DATA / "audits/kikai-akahoya/fuseno.csv")
    assert {r["SectionID"] for r in fuseno} == {"KA-NAK99", "KA-ICH5"}
    assert "KA-NAK99" in added
    for key in {"KA-NAK99", "KA-ICH5"}:
        assert groups[key] == [r for r in fuseno if r["SectionID"] == key]
    for key in added - {"KA-NAK99"}:
        assert groups[key] == [r for r in logs if r["SectionID"] == key]
    pairs = read(DATA / "audits/kikai-akahoya/minamimizugasako.csv")
    minb = {r["SectionID"] for r in pairs}
    assert len(minb) == len({(r["Lon"], r["Lat"]) for r in pairs}) == 11
    for key in minb:
        assert groups[key] == [r for r in pairs if r["SectionID"] == key]
        assert [r["Phases"] for r in groups[key]] == ["A0+A1+A2+A3+A4a+A4b", "D"]
        assert all(r["Kind"] == "interval" and r["SectionCompleteness"] == "partial" for r in groups[key])
    assert list(map(endpoints, groups["KA-MINB-I5"])) == [(5, 15), (21, 31)]
    assert list(map(endpoints, groups["KA-MINB-I2W"])) == [(9, 19), (30, 40)]
    for key in ("KA-FUTAB", "KA-MAKIB"):
        assert [r["SectionCompleteness"] for r in groups[key]] == ["complete", "complete"]
        assert sum(int(r["Thickness"]) for r in groups[key]) == 40
    assert endpoints(groups["KA-KISC"][0]) == (0, 20)
    assert groups["KA-KISC"][0]["SectionCompleteness"] == "partial"
    cuts = read(DATA / "audits/kikai-akahoya/ishibachidani.csv")
    walls = {r["SectionID"] for r in cuts}
    assert len(cuts) == len(walls) == 17
    for bed in cuts:
        key = bed["SectionID"]
        assert groups[key] == [bed]
        assert bed["Kind"] == "interval" and bed["SectionCompleteness"] == "partial"
        if key.startswith("KA-TYB"):
            assert bed["Phases"] == "A0+A1+A2+A3+A4a+A4b"
            assert bed["PhaseAttribution"] == "certain"
        else:
            assert bed["Phases"] == "undifferentiated" and bed["PhaseAttribution"] == "unknown"
    profiles = read(DATA / "audits/kikai-akahoya/tenjindan.csv")
    tenjindan = {r["SectionID"] for r in profiles}
    assert len(profiles) == 49 and len(tenjindan) == 25
    wall = read(DATA / "audits/kikai-akahoya/tenjindan-2.csv")
    profiles.extend(wall)
    tenjindan.update(r["SectionID"] for r in wall)
    assert list(map(endpoints, groups["KA-NT2-20"])) == [(8, 18), (25, 35)]
    assert list(map(endpoints, groups["KA-NT2-26"])) == [(4, 14), (34, 44)]
    for key in tenjindan:
        beds = groups[key]
        assert beds == [r for r in profiles if r["SectionID"] == key]
        assert beds[0]["Phases"] == "A0+A1+A2+A3+A4a+A4b"
        if key == "KA-NTCD6":
            assert len(beds) == 1 and beds[0]["Limit_cm"] == "10"
        else:
            assert len(beds) == 2 and beds[1]["Phases"] == "D"
            assert all(r["Kind"] == "interval" for r in beds)
        complete = key.startswith("KA-NT") and key != "KA-NTCD6"
        assert all(r["SectionCompleteness"] == ("complete" if complete else "partial") for r in beds)
    assert list(map(endpoints, groups["KA-NTCD4"])) == [(10, 20), (29, 39)]
    assert list(map(endpoints, groups["KA-KBM-J8"])) == [(11, 21), (6, 24)]
    kinki = read(DATA / "audits/kikai-akahoya/kinki.csv")
    assert len(kinki) == 5
    for bed in kinki:
        assert groups[bed["SectionID"]] == [bed]
    assert groups["KA-Y86-K2b"][0]["Thickness"] == "3"
    assert groups["KA-Y86-K2ce"][0]["Thickness"] == "1.5"
    karimata = read(DATA / "audits/kikai-akahoya/karimata.csv")
    assert len(karimata) == 17
    sueyoshi = sections("sakurajima-p11")
    for bed in karimata:
        key = bed["SectionID"]
        assert groups[key] == [bed] and bed["SectionCompleteness"] == "partial"
        companion, = sueyoshi[key.replace("KA-", "P11-")]
        assert (bed["Lon"], bed["Lat"]) == (companion["Lon"], companion["Lat"])
    occurrences = read(DATA / "audits/kikai-akahoya/karimata-occurrences.csv")
    assert {r["id"] for r in occurrences} == {"KA-SND2", "KA-KMTI35", "KA-KMTI47", "KA-KMTL20", "KA-KMTL37"}
    assert groups.keys().isdisjoint(r["id"] for r in occurrences)
    before = (groups.keys() - sites - {r["SectionID"] for r in pollen + kinki + karimata}
              - (revised - {"KA-1A-20"}) - added - walls - tenjindan - minb)
    kanoya = read(DATA / "audits/kikai-akahoya/kanoya.csv")
    assert {r["SectionID"] for r in kanoya} == {"KA-ABM", "KA-ICH2", "KA-OTSUBOBATA", "KA-KOZONO"}
    for bed in kanoya:
        assert groups[bed["SectionID"]] == [bed]
        before.remove(bed["SectionID"])
    maeyama = read(DATA / "audits/kikai-akahoya/maeyama.csv")
    new_sites = {r["SectionID"] for r in maeyama}
    assert len(new_sites) == 7
    for key in new_sites:
        assert groups[key] == [r for r in maeyama if r["SectionID"] == key]
        before.remove(key)
    nakao = groups["KA-NAK99"]
    assert [r["Phases"] for r in nakao] == ["KA_Nakao_VIb", "KA_Nakao_VIa"]
    assert [endpoints(r) for r in nakao] == [(19, 29), (31, 40)]
    assert {r["SectionCompleteness"] for r in nakao} == {"complete"}
    assert endpoints(groups["KA-ICH5"][0]) == (8, 11)
    before.remove("KA-ICH5")
    excavation = read(DATA / "audits/kikai-akahoya/takarabe.csv")
    assert len(excavation) == 16
    assert Counter(row["Kind"] for row in excavation) == {
        "interval": 13, "lower_limit": 2, "upper_limit": 1,
    }
    for row in excavation:
        key = row["SectionID"]
        assert key not in original and groups[key] == [row]
        assert row["SequenceScope"] == "undifferentiated_distal"
        before.remove(key)
    assert "KA-MIK2" not in original and len(before - original - stations - fuse.keys()) == 125
    for bed in read(DATA / "audits/kikai-akahoya/okinawa.csv"):
        key = bed["SectionID"]
        assert key not in original and groups[key] == [bed]
        assert bed["SequenceScope"] == "undifferentiated_distal"
    for field in read(DATA / "audits/kikai-akahoya/inland.csv"):
        key = field["SectionID"]
        assert key not in original and groups[key] == [field]
        assert endpoints(field) == {"KA-KASH94": (10, 10), "KA-AYA33": (0, 50), "KA-NB3": (0, 1.5)}[key]
        assert field["SectionCompleteness"] == ("complete" if key == "KA-KASH94" else "partial")
    for station, cm in (("KA-KR01-09-PC3", "4"), ("KA-KR01-09-PC5", "15"),
                        ("KA-NJ88", "0.2"), ("KA-NKM-1", "0.1")):
        bed, = groups[station]
        assert station not in original
        assert (bed["Thickness"], bed["SequenceScope"]) == (cm, "undifferentiated_distal")
    patch, = [r for r in read(DATA / "audits/kikai-akahoya/offshore-occurrences.csv") if r["core"] == "PL05"]
    assert (patch["reading"], patch["patch_thickness_cm"]) == ("occurrence_only", "0.3")
    assert patch["id"] not in groups
    guide = read(DATA / "audits/kikai-akahoya/outcrops.csv")
    assert len(guide) == 6
    for r in guide:
        bed, = groups[r["EvidenceID"]]
        assert bed["SequenceScope"] == "undifferentiated_distal" and bed["SectionID"] not in original
        for field in ("Kind", "Thickness", "Lower_cm", "Upper_cm", "SectionCompleteness", "Lon", "Lat"):
            assert bed[field] == r[field]
    hokuriku = read(DATA / "sources/kikai-akahoya/hokuriku.csv")
    assert len(hokuriku) == len({r["EvidenceID"] for r in hokuriku}) == 10
    for core in hokuriku:
        key = core["EvidenceID"]
        assert key not in original
        bed, = groups[key]
        assert bed["Kind"] == core["Kind"]
        assert (bed["Thickness"] or bed["Limit_cm"]) == core["amount_cm"]
        assert (bed["Lon"], bed["Lat"]) == (core["Lon"], core["Lat"])
    assert groups["KA-H14-Tf4"][0]["Limit_cm"] == "3"
    assert groups["KA-KAHOKU-6"][0]["Thickness"] == "5"
    for key, cm in (("KA-1A-20", "10"), ("KA-1B-04", "20")):
        bed, = groups[key]
        assert key not in original and bed["Thickness"] == cm
        assert bed["SectionCompleteness"] == ("partial" if key == "KA-1A-20" else "complete")
    assert groups["KA-YOKOO"][0]["Limit_cm"] == "30"
    assert groups["KA-YOKOO"][0]["SectionCompleteness"] == "partial"
    assert groups["KA-MW97"][0]["Thickness"] == "20"
    mikata, = groups["KA-MK09-8"]
    assert mikata["Thickness"] == "7" and "KA-MK09-8" not in original
    assert (mikata["Lon"], mikata["Lat"]) == ("135.89942", "35.56078")
    assert groups["KA-KY"][0]["Thickness"] == "21"
    for key, low, high in (("BIW07-1", 2, 2), ("BIW07-2", 3, 3),
                           ("BIW07-4", 4.5, 4.5), ("HK19", 1, 2), ("B5-3U", Decimal("1.5"), Decimal("1.8"))):
        bed, = groups["KA-" + key]
        assert endpoints(bed) == (low, high)
        assert (bed["SectionCompleteness"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "complete", "undifferentiated_distal", "unknown")
    opening = "A0+A1+A2+A3+A4a+A4b"
    assert [(r["Phases"], r["Thickness"], r["SectionCompleteness"]) for r in groups["KA-MIY88"]] == [
        (opening, "10", "complete"), ("D", "30", "complete")]
    host, ash = groups["KA-YANA"]
    assert (host["Phases"], host["Kind"], host["Limit_cm"]) == (opening, "upper_limit", "6")
    assert (ash["Phases"], ash["Thickness"]) == ("D", "30")
    assert {bed["SectionCompleteness"] for bed in (host, ash)} == {"complete"}
    assert expanded_rows("kikai-akahoya")["KA-YANA"]["Limit_cm"] == "6"
    for key in original - {"KA-MIY88", "KA-YANA"}:
        beds = groups[key]
        assert all(r["SectionCompleteness"] == "partial" for r in beds)
        phases = [unit for r in beds for unit in r["Phases"].split("+")]
        assert len(phases) == len(set(phases)) and set(phases) <= set(opening.split("+"))
    assert [(r["Phases"], r["Thickness"]) for r in groups["KA-2022102301"]] == [("A4a", "165")]
    assert [(r["Phases"], r["Thickness"]) for r in groups["KA-2023020301"]] == [(opening, "119")]
    a2 = [r for beds in groups.values() for r in beds if r["Phases"] == "A2"]
    assert len(a2) == 10 and all(r["Kind"] == "upper_limit" and r["PhaseAttribution"] == "ambiguous" for r in a2)
    marine = {"KA-KH82-4-8": "5", "KA-KH76-2-7": "12", "KA-CSH1": "32"}
    covered = {"KA-KFD", "KA-AZ1"} | {
        "KA-INZ-" + c for c in ("C3", "C4", "C5", "C6", "A3", "B3", "E16", "B48")
    } | {"KA-NAGA1", "KA-NAGA2", "KA-ICHIKI-B"} | {
        f"KA-NT2-{cell}" for cell in (28, 29, 30, 31, 35, 36, 37, 38)
    } | {
        "KA-UTU" + code for code in ("FG5", "GH10", "GH15", "GH16", "GH17", "GH18", "GH19")
    }
    assert {k for k in revised if groups[k][0]["SectionCompleteness"] == "complete"} == covered
    complete = {"KA-FUTAB", "KA-MAKIB", "KA-NAK99", "KA-TONO", "KA-KOMN15", "KA-KOMS16"}
    assert {k for k in added if groups[k][0]["SectionCompleteness"] == "complete"} == complete
    for key in added - complete:
        assert all(r["SectionCompleteness"] == "partial" for r in groups[key])
    assert [endpoints(r) for r in groups["KA-TONO"]] == [(10, 15), (20, 30)]
    assert {r["SectionCompleteness"] for r in groups["KA-TONO"]} == {"complete"}
    assert [r["Thickness"] for r in groups["KA-MAEI15"]] == ["3", "3", "4"]
    assert {r["Phases"] for r in groups["KA-MAEI15"]} == {"KA_Mae_1", "KA_Mae_2", "KA_Mae_3"}
    assert "KA-MAEI15" not in expanded_rows("kikai-akahoya")
    for key in groups.keys() - original - stations - sites - revised - added - walls - tenjindan - minb - {"KA-MAEI15", "KA-NAK99"}:
        row, = groups[key]
        assert (row["SequenceScope"], row["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
        assert (row["SectionCompleteness"] == "partial") == (
            key in {"KA-T-1", "KA-MD98-2195", "KA-N22-1", "KA-N22-37", "KA-N22-49", "KA-YOKOO",
                    "KA-TAG-F6", "KA-TAG-H16", "KA-TAG-G16", "KA-TAG-E8",
                    "KA-H14-Tf13", "KA-H14-Tf14", "KA-H14-Tf18", "JMA-V23", "JMA-V48",
                    "KA-NKW4", "KA-NKW5", "KA-KOK-K2", "KA-KSM3", "KA-NIH5", "KA-AYA33", "KA-NB3", "KA-MIK2",
                    "KA-T82-06", "KA-Y86-N3", "KA-OTSUBOBATA", "KA-KOZONO", "KA-ICH2",
                    "KA-WRBK14", "KA-WRBH12", "KA-SANKP5", "KA-SANKB2",
                    "KA-KYOD7", "KA-KYOD8", "KA-ODOF6"}
            or key in {r["SectionID"] for r in karimata})
    assert {k: groups[k][0]["Thickness"] for k in marine} == marine
    assert groups["KA-N22-7-2"][0]["Lon"] != groups["KA-2023021204"][0]["Lon"]
    assert groups["KA-N22-37"][0]["Limit_cm"] == "15" and "KA-N22-53" not in groups
    assert groups["KA-U1428A"][0]["Thickness"] == "45" and "KA-U1429C" not in groups
    assert groups["KA-SG06-0967"][0]["Thickness"] == "2.8"
    assert endpoints(groups["KA-MD98-2195"][0]) == (0, 90)
    assert endpoints(groups["KA-T-1"][0]) == (0, 40)


def test_machida_fall_pairs_exclude_currents_and_keep_distal_limits():
    groups = sections("kikai-akahoya")
    sites = {k.removeprefix("KA-M78-"): v for k, v in groups.items() if k.startswith("KA-M78-")}
    assert sum(map(len, sites.values())) == 31
    assert not {"710-9", "64-3", "62-2", "52-11"} & sites.keys()
    for key, a, d in (("62-5", 45, 25), ("52-7", 23, 35), ("82-12", 5, 9)):
        pumice, ash = sites[key]
        assert (pumice["Phases"], ash["Phases"]) == ("A0+A1+A2+A3+A4a+A4b", "D")
        assert endpoints(pumice) == (a, a) and endpoints(ash) == (d, d)
        assert pumice["SectionCompleteness"] == ash["SectionCompleteness"] == "complete"
    assert {k for k, v in sites.items() if v[0]["SectionCompleteness"] == "partial"} == {
        "65-15", "62-26", "62-9", "Be4", "74-1"}
    for key, cm in (("Be4", "30"), ("74-1", "10")):
        assert sites[key][0]["Kind"] == "lower_limit" and sites[key][0]["Limit_cm"] == cm
    assert endpoints(sites["67-7"][0]) == (0, 95)
    assert endpoints(sites["67-20"][0]) == (20, 40)
    assert endpoints(sites["80203"][0]) == (Decimal("0.5"), Decimal("0.6"))
    assert sites["P-73"][0]["Thickness"] == "0.2"
    assert float(sites["59-28"][0]["Lat"]) == pytest.approx(33.406658, abs=1e-6)


def test_hokkaido_section_ledgers():
    for slug, ledger, count in (("toya", "hokkaido", 9), ("shikotsu-1", "boreholes", 8)):
        groups = sections(slug)
        additions = read(DATA / "audits" / slug / (ledger + ".csv"))
        assert len(additions) == count
        for bed in additions:
            assert groups[bed["SectionID"]] == [bed]
    groups = sections("shikotsu-1")
    for n in range(21, 28):
        bed, = groups[f"S{n:03}"]
        assert (bed["Phases"], bed["PhaseAttribution"]) == ("Spfa1_package", "certain")
        assert (bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == ("complete", "partial")
    assert groups["I20-MZ"][0]["Limit_cm"] == "100"
    picks = read(DATA / "audits/shikotsu-1/katsui-stations.csv")
    readings = read(DATA / "audits/shikotsu-1/katsui.csv")
    assert {p["Candidate"] for p in picks if p["decision"] == "add"} == {
        r["SectionID"] for r in readings}
    for r in readings:
        assert groups[r["SectionID"]] == [r]
    east, = groups["K59-12"]
    assert (east["Thickness"], east["SectionCompleteness"]) == ("420", "partial")
    assert groups["K59-21"][0]["Limit_cm"] == "80"
    assert groups["S046"][0]["PhaseAttribution"] == "ambiguous"
    for key, lo, hi in (("K80-05", 143, 160), ("K80-24", 183, 203)):
        bed, = groups[key]
        assert endpoints(bed) == (lo, hi) and bed["SectionCompleteness"] == "complete"
    for key, floor in (("K80-23", "168"), ("K80-32", "80")):
        bed, = groups[key]
        assert (bed["Kind"], bed["Limit_cm"], bed["SectionCompleteness"]) == (
            "lower_limit", floor, "partial")


def test_marine_markers_share_a_core_but_keep_their_own_intervals():
    kikai, aira, aso = map(sections, ("kikai-akahoya", "aira-osumi", "aso-4"))
    for n, depth in ((2, 11), (3, 11), (4, 12), (5, 15), (6, 33)):
        bed, = aira[f"AT-BIW07-{n}"]
        assert endpoints(bed) == (depth, depth)
        assert bed["SectionCompleteness"] == "complete" and bed["SequenceScope"] == "undifferentiated_distal"
        if n in (2, 4):
            shallow, = kikai[f"KA-BIW07-{n}"]
            for axis in ("Lon", "Lat"):
                assert abs(Decimal(shallow[axis]) - Decimal(bed[axis])) < Decimal("0.0000001")
    for core, thickness in (("KH82-4-8", ("5", "5")), ("KH76-2-7", ("12", "10")), ("CSH1", ("32", "12"))):
        shallow, = kikai["KA-" + core]
        deep, = aira["AT-" + core]
        assert (shallow["Thickness"], deep["Thickness"]) == thickness
        for axis in ("Lon", "Lat"):
            assert abs(Decimal(shallow[axis]) - Decimal(deep[axis])) < Decimal("1e-8")
        for bed in (shallow, deep):
            assert (bed["SectionCompleteness"], bed["SequenceScope"]) == ("complete", "undifferentiated_distal")
    assert "74–106" in kikai["KA-CSH1"][0]["Reference"]
    assert "782–794" in aira["AT-CSH1"][0]["Reference"]
    assert "1570–1602" in aso["OKINAWA-CSH1"][0]["Reference"]


def test_veidivotn_preserves_ranges_missing_tops_and_discontinuous_ash():
    groups = sections("veidivotn-1477")
    for obs in read(DATA / TABLES["veidivotn-1477"]["reported_file"]):
        key = obs["EvidenceID"]
        bed, = groups[key]
        for field in ("Kind", "Thickness", "Lower_cm", "Upper_cm", "Limit_cm", "Lon", "Lat"):
            assert bed[field] == obs[field]
        if obs["Kind"] == "lower_limit":
            assert (bed["SequenceScope"], bed["SectionCompleteness"]) == ("phase_subset", "partial")
        elif key in {"H16-C117", "H16-X101"}:
            assert (bed["SequenceScope"], bed["SectionCompleteness"]) == ("undifferentiated_distal", "partial")
        else:
            assert (bed["Phases"], bed["SectionCompleteness"]) == ("ALL", "complete")


def test_corbetti_logged_stacks_and_topsoil():
    groups = sections("corbetti-wkyp")
    for key in ("MER036", "MER278", "MER285", "CB06", "CB15", "CB43", "CB38", "R09", "WKSC14A"):
        assert groups[key][0]["SectionCompleteness"] == "complete"
    for key in ("MER283", "MER286", "MER291", "MER292", "MER294"):
        assert groups[key][0]["SectionCompleteness"] == "partial"
    for key in ("MER287", "MER279-2"):
        assert groups[key][0]["SectionCompleteness"] == "partial"
    for key in ("GGT-1", "BA-T3", "HKT-1", "WT-1"):
        bed, = groups[key]
        assert bed["SectionCompleteness"] == "complete"
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
    ggt, = groups["GGT-1"]
    assert (ggt["Kind"], Decimal(ggt["Limit_cm"])) == ("upper_limit", 1)
    for key in ("TT-2", "CHT-1"):
        assert groups[key][0]["SectionCompleteness"] == "complete"


def test_yellowstone_bed_recovery_is_independent_of_phase_identity():
    cores = {k[6:]: v for k, v in sections("mazama").items() if k.startswith("M2023-YL")}
    assert set(cores) == {"YL16-2C", "YL16-3A", "YL16-4C", "YL16-5A", "YL92-1A", "YL92-2A", "YL92-3A"}
    for key, (bed,) in cores.items():
        assert bed["SectionCompleteness"] == "complete"
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
        assert endpoints(bed) == (Decimal("0.4" if key == "YL16-2C" else "0.5"), Decimal("0.5"))


def test_mazama_glacier_bogs_keep_disjoint_holes_and_bulk_ceilings():
    groups = sections("mazama")
    survey = expanded_rows("mazama")
    logs = read(DATA / "audits/Mazama/glacier-bogs.csv")
    assert len(logs) == len({r["EvidenceID"] for r in logs}) == 11
    for log in logs:
        key = log["EvidenceID"]
        bed, = groups[key]
        assert (bed["SectionCompleteness"], bed["SequenceScope"]) == ("complete", "undifferentiated_distal")
        assert (bed["Lon"], bed["Lat"]) == (log["Lon"], log["Lat"])
        cm = Decimal(log["LoggedThickness_cm"])
        if key != "C1989-MCG":
            assert Decimal(log["Base_cm"]) - Decimal(log["Top_cm"]) == cm
        if key in {"C1989-MCG", "C1989-NUM"}:
            assert endpoints(bed) == endpoints(survey[key]) == (cm, cm)
        else:
            assert endpoints(bed) == endpoints(survey[key]) == (0, cm)
    assert Decimal(survey["C1989-CL4"]["Lon"]) < Decimal(survey["C1989-CL1"]["Lon"])


def test_mazama_bog_and_lake_represent_one_logged_bed_each():
    groups = sections("mazama")
    survey = expanded_rows("mazama")
    for key, cm in (("KB1992", 10), ("B2020-020", 3)):
        bed, = groups[key]
        assert endpoints(bed) == endpoints(survey[key]) == (cm, cm)
        assert (bed["SectionCompleteness"], bed["SequenceScope"]) == ("complete", "undifferentiated_distal")


def test_mazama_bounded_sections_exclude_reworked_caps():
    groups = sections("mazama")
    piezometer, = groups["C2014-SEC5"]
    assert (piezometer["Phases"], piezometer["PhaseAttribution"]) == ("UPU", "certain")
    assert piezometer["SectionCompleteness"] == "partial" and piezometer["Kind"] == "lower_limit"
    assert Decimal(piezometer["Limit_cm"]) == 150
    logged = {
        "169S-1033B": (2, 2), "169S-1034B": (2, 2), "M2018-OVERLAND": (8, 8),
        "M2018-SOLDIER": (4, 4), "S2022-GOOSE": (1, 1), "D2025-LOST": (2, 2),
        "J1985-FLODELLE": (20, 20), "M2014-CLELAND-F": (4, 5), "S2009-FOY-A": (0, 8),
        "R2006-CYP-T": (12, 12), "R2006-CYP-W": (8, 8), "B2020-182": (4, 12),
        "B2020-183": (7, 9), "B2020-184": (10, 30),
    }
    for key, bounds in logged.items():
        bed, = groups[key]
        assert bed["SectionCompleteness"] == "complete"
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
        assert endpoints(bed) == bounds
    assert groups["S2009-FOY-C"][0]["SectionCompleteness"] == "partial"
    survey = expanded_rows("mazama")
    for key, bounds in (("D2008-EFFINGHAM", (0.5, 0.5)), ("HB2024-SCL", (2.5, 2.5)),
                        ("L2009-BE02", (5, 5)), ("L2009-BE09", (1.5, 5)), ("L2009-BE12", (0, 12))):
        bed, = groups[key]
        assert (bed["SectionCompleteness"], bed["PhaseAttribution"]) == ("complete", "unknown")
        assert endpoints(bed) == endpoints(survey[key]) == bounds
    assert "L2009-BE16" not in groups


def test_hoei_preserved_totals_and_basal_pairs():
    groups = sections("fuji-1707")
    for mark, basal, rest in (("B015", "4", "85"), ("B018", "4", "68"), ("B032", "10", "209"),
                              ("B106", "17", "186"), ("B074", "1", "59")):
        beds = groups["MY84-" + mark]
        assert [(r["Phases"], r["Thickness"]) for r in beds] == [("A", basal), ("post_A", rest)]
        assert {r["SectionCompleteness"] for r in beds} == {"complete"}
    marks = {k: g for k, g in groups.items() if k.startswith("MY84-A")}
    assert {k: [r["Thickness"] for r in g] for k, g in marks.items()} == {
        "MY84-A014": ["37"], "MY84-A044": ["40"], "MY84-A049": ["10"], "MY84-A050": ["10"],
        "MY84-A051": ["10"], "MY84-A052": ["10"], "MY84-A103": ["20"]}


def test_hoei_logged_contacts_and_omitted_packages():
    groups = sections("fuji-1707")
    for key in ("HO-028", "YM", "YA-1", "MF20-01"):
        assert all(r["SectionCompleteness"] == "complete" for r in groups[key])
    for key in ("HO-020", "HO-023", "TR17"):
        assert all(r["SectionCompleteness"] == "partial" for r in groups[key])
    assert [(r["Phases"], r["Thickness"]) for r in groups["GS732-011203-1"]] == [
        ("A", "8"), ("N+O+P+Q", "74"), ("G+H+I+J+K+L+M", "25"), ("C+D+E+F", "32")]
    # OFR 732, workbook 3. Compare the separate B cells in basal-to-top order.
    for sheet, opening, banded, upper, total in (
        ("020804-1", 9, None, [20, 5, 26], (60, 60)),
        ("031029-2", 10, (15, 25), [50, 105], (180, 190)),
        ("031029-3", 8, (13, 13), [45, 63], (129, 129)),
        ("031030-4", 12, (17, 17), [140], (169, 169)),
        ("031101-1", 17, None, [20, 53, 82, 55, 12, 60, 110], (409, 409)),
    ):
        beds = groups["GS732-" + sheet]
        assert tuple(map(sum, zip(*map(endpoints, beds)))) == total
        assert {r["SectionCompleteness"] for r in beds} == {"complete"}
        first, *rest = beds
        assert (first["Phases"], Decimal(first["Thickness"])) == ("A", opening)
        if banded:
            candidate, *rest = rest
            assert (candidate["Phases"], candidate["PhaseAttribution"], endpoints(candidate)) == (
                "B", "ambiguous", banded)
        assert [Decimal(r["Thickness"]) for r in rest] == upper
        for i, bed in enumerate(reversed(rest), start=5):
            assert (bed["Phases"], bed["PhaseAttribution"]) == (f"Ho_row{i}", "unknown")
            assert f"sheet {sheet}, B{i} " in bed["Reference"]


@pytest.mark.parametrize("slug", ["minoan", "laacher-see"])
def test_phase_backfill_keeps_all_survey_positions(slug):
    groups = sections(slug)
    case = TABLES[slug]
    audit = (DATA / case["audit"]).with_name("README.md").read_text()
    assert sha256((DATA / case["phases_file"]).read_bytes()).hexdigest() in audit
    for r in read(DATA / case["reported_file"]):
        key = r["EvidenceID"]
        beds = groups[key]
        assert beds and all((b["Lon"], b["Lat"]) == (r["Lon"], r["Lat"]) for b in beds)
        if key == "EV-S36":
            assert r["Kind"] == "lower_limit"
            assert sum(endpoints(b)[0] for b in beds) == Decimal(r["Limit_cm"]) == Decimal("3.5")
        elif key == "NU01":
            assert r["Kind"] == "lower_limit"
            assert sum(endpoints(b)[0] for b in beds) == Decimal(r["Limit_cm"]) == 419
        elif len(beds) > 1 and r["Kind"] == "lower_limit":
            assert any(b["Kind"] == "lower_limit" for b in beds)
            assert all(b["SectionCompleteness"] == "partial" for b in beds)
            assert all(b["Kind"] in {"measurement", "lower_limit"} for b in beds)
            assert sum(Decimal(b["Thickness"] or b["Limit_cm"]) for b in beds) == Decimal(r["Limit_cm"])
        elif len(beds) > 1:
            assert sum(Decimal(b["Thickness"]) for b in beds) == Decimal(r["Thickness"])
        elif r["Kind"] == "lower_limit" and beds[0]["Kind"] == "measurement":
            assert key.startswith("BS76-") or key in {"LST-517", "LST-533", "T13-MEG", "W20-PHIRA",
                                                       "K23-041", "K23-057"}
            assert beds[0]["Thickness"] == r["Limit_cm"] and beds[0]["SectionCompleteness"] == "partial"
        else:
            assert all(beds[0][k] == r[k] for k in ("Kind", "Thickness", "Limit_cm", "Lower_cm", "Upper_cm"))


def test_laacher_hesse_pit_midpoint_and_two_transects():
    from pyproj import Transformer

    case = TABLES["laacher-see"]
    archive = json.loads((DATA / case["archive_evidence"]).read_text())
    probes = {s["id"]: s for s in archive["sites"]}
    groups = sections("laacher-see")
    assert len(probes) == 487 and probes.keys().isdisjoint(groups)
    assert {"LST-126", "LST-164", "LST-188", "LST-418", "KIENFII", "KIENFIII"} <= groups.keys()
    assert "LST-183" not in probes and "LST-183" not in groups
    assert "LST-213" in groups and "LST-224" in probes
    assert "ZWI-B" not in groups and probes["ZWI-B"]["reading"] == "occurrence_only"
    grid = Transformer.from_crs(4326, 31467, always_xy=True)
    for key, cm, east, north in (
            ("LST-240", "15", 3464600 - 244 * 60 / 198, 5556600 - 239 * 60 / 198),
            ("LST-361", "2", 3469850, 5507880)):
        bed, = groups[key]
        assert (bed["Thickness"], bed["SectionCompleteness"]) == (cm, "complete")
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
        assert grid.transform(float(bed["Lon"]), float(bed["Lat"])) == pytest.approx((east, north), abs=5)
    b = probes["ZWI-B"]
    assert grid.transform(b["longitude"], b["latitude"]) == pytest.approx((3470020, 5508030), abs=5)


def test_laacher_pit_and_distinct_core_qualifiers():
    groups = sections("laacher-see")
    ledger = read(DATA / "audits/Laacher-See/second-review/localities.csv")
    decisions = read(DATA / "audits/Laacher-See/second-review/decisions.csv")
    added = {r["section"] for r in decisions if not r["previous_cm"]}
    retired = {r["section"] for r in decisions if not r["current_cm"]}
    assert retired == {"LST-518", "LST-551"}
    roesch = read(DATA / "audits/Laacher-See/second-review/roesch.csv")
    cores = {r["section"] for r in roesch}
    assert len(added) == 15 and len(cores) == 4
    check_section_counts("laacher-see", groups)
    updates = {"LST-240", "LST-361", "LST-510", "MFM84", "MFM09"}
    reviewed = ({r["id"] for r in ledger if r["kind"]} - retired) | added | cores | updates
    assert reviewed <= groups.keys() and retired.isdisjoint(groups)
    assert groups.keys() == expanded_rows("laacher-see").keys() | {"AE3", "RL300", "RL305", "KIENFIII", "BK4E"}
    for col in ("Lon", "Lat", "Thickness"):
        assert groups["BK4E"][0][col] == groups["LST-229"][0][col]
    assert endpoints(groups["LST-460"][0]) == (2, 2)
    assert endpoints(groups["LST-527"][0]) == (Decimal("7.8"), 8)
    for row in ledger:
        if row["kind"] and row["id"] not in retired and (label := row["phase"]):
            bed, = groups[row["id"]]
            assert f"[LSTbase I: {label}]" in bed["Reference"]
            if label.endswith("?"):
                assert bed["PhaseAttribution"] == "ambiguous"
    # Urbanski Fig. 4.2 and Appendix A-2-1. No flow thickness in either reading.
    assert {b["Phases"]: endpoints(b) for b in groups["NU01"]} == {
        "LLST": (9+43+52+6+30+15, 157), "MLST_A": (0, 301-157),
        "MLST_B": (10+55+2+(957-884), 10+55+3+55+6+13+14+29),
        "MLST_C1+MLST_C2+MLST_C3": (18+9+9+10+9+55+14, (1014-957)+55+14)}
    assert {b["SectionCompleteness"] for b in groups["NU01"]} == {"partial"}
    assert groups["LST-533"][0]["Phases"] == "LLST+MLST_B"
    assert groups["LST-535"][0]["SectionCompleteness"] == "complete"
    assert groups["LST-535"][0]["SequenceScope"] == "undifferentiated_distal"


def test_minoan_logged_facies_and_component_qualifiers():
    groups = sections("minoan")
    audit = DATA / "audits/Minoan/occurrence-review"
    picks = read(audit / "pos513-contacts.csv")
    split = {r["SectionID"] for r in picks}
    assert split == {"K23-010", "K23-013", "K23-022"}
    for r in read(audit / "karstens-crosswalk.csv"):
        key = r["evidence_id"]
        if int(r["map_id"]) > 37 or r["disposition"] != "principal" or key == "K23-008":
            continue
        a, cia = r["original_plinian_cm"], r["original_coignimbrite_cm"]
        if key in split:
            basal, upper = groups[key]
            assert [(t["Phases"], t["Kind"], t["ThicknessCompleteness"]) for t in groups[key]] == [
                ("A", "lower_limit", "minimum"), ("CIA", "measurement", "complete")]
            assert (basal["Limit_cm"], upper["Thickness"]) == (a, cia)
            assert all(t["SectionCompleteness"] == "partial" for t in groups[key])
            assert groups[key] == [{k: row[k] for k in basal} for row in picks if row["SectionID"] == key]
            # Published gross minima include flow and may be looser than the recovered sum.
            assert int(a) + int(cia) == Decimal(r["former_cm"])
            assert int(a) + int(cia) + int(r["original_flow_cm"] or 0) >= int(r["original_total_cm"].lstrip("> "))
        elif r["original_total_cm"].startswith(">"):
            bed, = groups[key]
            assert bed["Phases"] == ("A+CIA" if cia else "A")
            assert int(bed["Limit_cm"]) == int(a) + int(cia or 0)
        else:
            assert [(b["Phases"], b["Thickness"]) for b in groups[key]] == [
                (phase, cm) for phase, cm in [("A", a), ("CIA", cia)] if cm]
    tr172, = groups["K23-041"]
    assert (tr172["Phases"], tr172["Thickness"], tr172["SectionCompleteness"]) == ("A", "4", "partial")
    assert tr172["Kind"] == "measurement" and tr172["ThicknessCompleteness"] == "complete"
    assert "Fig. 2a" in tr172["Reference"]
    for key, phase, cm in (("K23-056", "undifferentiated", "0.5"), ("K23-057", "A", "49")):
        bed, = groups[key]
        assert (bed["Phases"], bed["Kind"], bed["Limit_cm"]) == (phase, "lower_limit", cm)
        assert (bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == ("minimum", "partial")
    moved, = groups["K23-058"]
    assert (moved["Lon"], moved["Lat"], moved["Thickness"]) == ("27.82166667", "35.005", "3")
    assert groups["K23-059"][0]["Limit_cm"] == "59"
    inventory = json.loads((DATA / TABLES["minoan"]["archive_evidence"]).read_text())
    assert "K23-049" not in groups
    assert next(r for r in inventory["sites"] if r["id"] == "K23-049")["reading"] == "occurrence_only"
    mixed, = groups["K23-050"]
    assert (mixed["Phases"], mixed["PhaseAttribution"], mixed["Thickness"]) == ("A|A+CIA", "ambiguous", "12")
    replicate, = groups["K23-008"]
    assert endpoints(replicate) == (2, 4)
    assert (replicate["Phases"], replicate["PhaseAttribution"]) == ("A", "certain")
    for station, fix in (("K23-019", ("26.484305", "36.701868")), ("K23-032", ("27.267433", "36.615237"))):
        assert {(r["Lon"], r["Lat"]) for r in groups[station]} == {fix}

    assert groups["K23-088"][0]["SequenceScope"] == "undifferentiated_distal"
    for r in read(audit / "bond-1976/readings.csv"):
        if "slippage" in r["symbol"]:
            assert r["id"] not in groups
        else:
            bed, = groups[r["id"]]
            assert bed["Kind"] == ("measurement" if r["symbol"] == "ordinary" else "lower_limit")
            assert (bed["Phases"], bed["SectionCompleteness"]) == ("A", "partial")


def test_minoan_join_only_isolated_four_pulse_exposure():
    from pyproj import Geod

    groups = sections("minoan")
    src = DATA / "audits/Minoan/occurrence-review/precursor"
    marks = read(src / "pulse-markers.csv")
    eligible = {m["id"]: m for m in marks if m["facies"].startswith("Precursory fall")}
    assert [sum(m["pulse"] == p for m in eligible.values()) for p in "1234"] == [5, 6, 6, 8]
    joined = {"EV-P1-36", "EV-P2-37", "EV-P3-39", "EV-P4-56"}
    assert {b["EvidenceID"] for b in groups["EV-S36"]} == joined
    assert {k for k in groups if k.startswith("EV-P")} == eligible.keys() - joined
    survey = expanded_rows("minoan")
    assert {k for k in survey if k.startswith("EV-")} == {"EV-S36"}
    check_section_counts("minoan", groups)
    anchor = eligible["EV-P1-36"]
    geod = Geod(ellps="WGS84")
    overlay = read(src / "overlay.csv")
    assert len(overlay) == 23
    assert {r["marker"] for r in overlay} == eligible.keys() - {"EV-P4-22", "EV-P4-26"}
    for row in overlay:
        mark, base = eligible[row["marker"]], eligible[row["anchor"]]
        assert (mark["longitude"], mark["latitude"]) == (row["source_lon"], row["source_lat"])
        distance = geod.inv(float(base["longitude"]), float(base["latitude"]),
                            float(mark["longitude"]), float(mark["latitude"]))[2]
        assert row["offset_m"] == f"{distance:.1f}"
        if row["marker"] in joined:
            assert row["decision"] == "EV-S36" and base == anchor and distance < 33
        else:
            assert row["decision"] == "hold"
    for key, mark in eligible.items():
        if key in joined:
            bed, = (b for b in groups["EV-S36"] if b["EvidenceID"] == key)
            point = anchor
        else:
            bed, = groups[key]
            point = mark
        assert (bed["Lon"], bed["Lat"]) == (point["longitude"], point["latitude"])
        assert (bed["Phases"], bed["SectionCompleteness"]) == ("P" + mark["pulse"], "partial")
        assert endpoints(bed) == (Decimal(mark["lower_cm"]), Decimal(mark["upper_cm"]))


def test_urbanski_station_locations():
    from math import atan2, degrees, hypot
    import numpy as np
    from pyproj import Geod, Transformer

    # Fig. 4.1 pit dot relative to Nickenich and the 5 km bar.
    x, y, _ = Geod(ellps="WGS84").fwd(7.32728, 50.41421, degrees(atan2(5, -21)), 5000*hypot(5, 21)/102)
    pit = sections("laacher-see")["NU01"][0]
    assert (pit["Lon"], pit["Lat"]) == (f"{x:.3f}", f"{y:.3f}")
    # Fig. 3.1 reuses the GSHHG extrema from the Bond audit, projected to UTM 35N.
    controls = read(DATA / "audits/Minoan/occurrence-review/bond-1976/registration-controls.csv")
    project = Transformer.from_crs(4326, 32635, always_xy=True)
    ll = Transformer.from_crs(32635, 4326, always_xy=True)
    points = [(230, 40), (422, 607), (147, 519), (99, 133), (132, 323), (550, 314)]
    xy = np.array([project.transform(float(r["longitude"]), float(r["latitude"]))
                   for r in controls if r["role"] == "fit"])
    design = np.column_stack((points, np.ones(len(points))))
    transform = np.linalg.lstsq(design, xy, rcond=None)[0]
    assert np.max(np.linalg.norm(design @ transform - xy, axis=1)) < 300
    groups = sections("minoan")
    for key, x, y in (("U03-1", 384, 337), ("U03-2", 380, 411)):
        lon, lat = ll.transform(*((x, y, 1) @ transform))
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"]) == (f"{lon:.3f}", f"{lat:.3f}")
    assert groups["U03-1"][0]["Thickness"] == "500" and groups["U03-2"][0]["Limit_cm"] == "400"
    assert "U03-3" not in groups


def test_reclus_fall_and_section_evidence():
    slug = "reclus-r1"
    case = TABLES[slug]
    audit = json.loads((DATA / case["audit"]).read_text())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest

    groups = sections(slug)
    ledger = read(DATA / "audits" / slug / "ledger.csv")
    reported = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert len(ledger) == len(groups) == len(reported)
    for entry in read(DATA / "audits" / slug / "eberhard.csv"):
        assert {k: entry[k] for k in ledger[0]} in ledger
    assert reported["LE"]["Kind"] == "upper_limit" and reported["LE"]["Limit_cm"] == "4"
    assert int(reported["SE"]["Thickness"]) == 560 - 550 - 3
    assert reported["PD"]["Kind"] == "lower_limit" and reported["PD"]["Limit_cm"] == "7"
    inventory = json.loads((DATA / case["archive_evidence"]).read_text())
    lc, = (r for r in inventory["sites"] if r["id"] == "LC")
    assert (lc["longitude"], lc["latitude"]) == (-64.339083333, -54.76425)
    assert lc["reading"] == "attribution_uncertain" and "LC" not in reported
    assert (reported["SK1"]["Thickness"], reported["SK1"]["Lat"]) == ("0.2", "-52.617529753")
    assert set(groups) == set(reported) == {r["SectionID"] for r in ledger}
    assert len({(r["Lon"], r["Lat"]) for r in ledger}) == len(ledger)
    for item in ledger:
        key = item["SectionID"]
        beds, total = groups[key], reported[key]
        assert item["contact_basis"].strip()
        for bed in beds:
            assert bed["SectionCompleteness"] == item["SectionCompleteness"]
            for field in ("Lon", "Lat", "Site"):
                assert item[field] == bed[field] == total[field]
        if key == "LD":
            assert [(b["Phases"], b["Thickness"]) for b in beds] == [
                ("LD1", "20"), ("LD2", "7"), ("LD3", "10")]
            assert all(b["SequenceScope"] == "single_phase" for b in beds)
            assert item["record_cm"] == total["Beds_cm"] == "20+7+10"
            assert total["Thickness"] == "37"
        else:
            bed, = beds
            assert bed["Phases"] == "undifferentiated"
            assert bed["SequenceScope"] == "undifferentiated_distal"
            assert bed["PhaseAttribution"] == "unknown"
            assert all(bed[k] == v for k, v in total.items() if k != "Beds_cm")
    assert {r["SectionID"] for r in ledger if r["SectionCompleteness"] == "partial"} == {"VB", "LPA", "PD"}
    assert reported["VB"]["Kind"] == "lower_limit" and reported["VB"]["Limit_cm"] == "40"
    assert reported["CB"]["Thickness"] == "23"
    assert reported["LPA"]["Thickness"] == "5"
    assert reported["RG"]["Thickness"] == "1.5"
    assert {k: (r["Lower_cm"], r["Upper_cm"]) for k, r in reported.items()
            if r["Kind"] == "interval"} == {
                "CR": ("2", "3"), "PCH": ("2", "3"), "EO-2": ("1", "2"), "RTB-2": ("1", "3"),
                "PA": ("5", "8"), "BP": ("10", "14"), "ES": ("3", "4")}
    archive = json.loads((DATA / case["archive_evidence"]).read_text())
    assert not set(groups).intersection(r["id"] for r in archive["sites"])


def test_hoei_remaining_gsj_profiles_and_preserved_packages():
    groups = sections("fuji-1707")
    sites = read(DATA / "audits/fuji-hoei-revision/gsj-review/sites.csv")
    expected = {"GS732-" + s["site_id"]: s for s in sites if s["surviving_hoei_cm"]
                and s["site_id"] not in {"011130-1", "031031-4"}}
    assert {k for k in groups if k.startswith("GS732-")} == set(expected)
    for key, s in expected.items():
        beds = groups[key]
        assert all((r["Lon"], r["Lat"]) == (s["longitude"], s["latitude"]) for r in beds)
        assert sum(endpoints(r)[0] for r in beds) == Decimal(s["surviving_hoei_cm"])
    for suffix, values, status in (("1", [4, 34, 9, 15], "complete"), ("2", [2, 20, 7, 45], "complete")):
        beds = groups["GS732-011202-" + suffix]
        assert [r["Phases"] for r in beds] == ["A+B", "C+D+E+F", "G+H+I+J+K+L+M", "N+O+P+Q"]
        assert [Decimal(r["Thickness"]) for r in beds] == values
        assert {r["SectionCompleteness"] for r in beds} == {status}


def test_hoei_unsplit_logs_require_facies_order():
    groups = sections("fuji-1707")
    ordered = {"030226-3", "030227-1", "030227-2", "090913-4", "181112-1", "181113-1",
               "190329-1", "200329-1", "200329-2", "201005-1"}
    for site in ordered | {"190509-4", "190509-5", "191010-6", "191211-2", "191211-3", "031101-3"}:
        bulk, = groups["GS732-" + site]
        assert (bulk["Phases"], bulk["SequenceScope"]) == ("Ho", "phase_subset")
        assert bulk["PhaseAttribution"] == ("ambiguous" if site in ordered else "unknown")
    assert groups["GS732-200329-2"][0]["Thickness"] == "78"
    assert groups["GS732-201005-1"][0]["Thickness"] == "62"


def test_millennium_ash_in_japanese_core_logs():
    groups = sections("b-tm")
    # One bounded local deposit per log, with no assumed pulse partition.
    for key, cm in {
            "old-033": ("4", "4"),
            "old-066": ("0.5", "1"), "old-067": ("1", "1"), "old-068": ("1", "1"),
            "old-080": ("0.5", "0.5"), "jma-V01": ("5", "5"), "jma-V105": ("1", "1"),
            "kase-nakanogawa": ("1", "1"), "oga-ni": ("0.2", "0.2"), "oga-san": ("0.2", "0.2"),
            "ogawara12": ("1", "1"), "ogawara95": ("2", "2")}.items():
        r, = groups[key]
        assert endpoints(r) == tuple(map(Decimal, cm))
        assert r["SectionCompleteness"] == "complete"
        assert (r["SequenceScope"], r["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
    core, = groups["jma-V01"]
    assert (core["Lat"], core["Lon"]) == ("43.618444", "144.450167")
    mire, = groups["tashiro-core"]
    assert (mire["SectionCompleteness"], mire["Thickness"]) == ("complete", "4")
    assert (mire["Phases"], mire["PhaseAttribution"]) == ("P2|P1+P2", "ambiguous")
    assert "old-031" not in groups and "old-031" in mire["Reference"]
    port, = groups["old-052"]
    assert (port["SectionCompleteness"], port["Kind"]) == ("complete", "interval")
    assert endpoints(port) == (2, 3) and "WS-1-2" in port["Reference"]
    lake, = groups["old-082"]
    assert (lake["SectionCompleteness"], lake["Kind"], lake["Limit_cm"]) == ("complete", "upper_limit", "0.1")
    assert all(b["SequenceScope"] == "undifferentiated_distal" for b in (port, lake))
    assert groups["yueliangwan"][0]["SectionCompleteness"] == "complete"
    assert groups["Lv53-27"][0]["SectionCompleteness"] == "partial"
    cut, = groups["kase-morikoshi"]
    assert (cut["SectionCompleteness"], cut["Kind"], cut["Limit_cm"]) == ("partial", "lower_limit", "5")


def test_bounded_hokkaido_and_novarupta_profiles():
    groups = sections("b-tm")
    for num in ("046", "047", "043", "057", "074", "044", "059", "034", None):
        r, = groups["old-" + num if num else "naka-31"]
        assert (r["SectionCompleteness"], r["PhaseAttribution"]) == ("complete", "unknown")
        assert r["SequenceScope"] == "undifferentiated_distal"
    groups = sections("novarupta-1912")
    for key in ("S6", "S7", "S8"):
        assert {r["SectionCompleteness"] for r in groups[key]} == {"complete"}
        assert any("H" in r["Phases"] for r in groups[key])
    mageik = groups["S5"]
    assert len(mageik) == 9 and {r["SectionCompleteness"] for r in mageik} == {"partial"}
    eroded, = [r for r in mageik if r["Kind"] != "measurement"]
    assert (eroded["Phases"], eroded["Kind"], eroded["Limit_cm"]) == ("B2", "lower_limit", "21.651")


def test_novarupta_buried_sections_keep_their_distal_scope():
    groups = sections("novarupta-1912")
    soils = {key for key in groups if key.startswith("P-")} - {"P-SHUYAK", "P-YUKUK"}
    assert len(soils) == 14
    sampled = {"S57", "S58", "S63", "S65"}
    for key in ("S59", "S60"):
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("cumulative_all", "certain")
        assert (bed["Phases"], bed["SectionCompleteness"]) == ("ALL", "complete")
    islands = {"KN60", "KN62", "SH-DM", "SH-BT", "SH-SP", "SH-SC", "FKB-IST"}
    buried = {"KAL", "DR43", "DR47", "DR49", "525G1", "537G2", "539G3", "640G1", "662K1"}
    for key in soils | sampled | islands | buried:
        bed, = groups[key]
        assert bed["SectionCompleteness"] == "complete"
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
    for key, (top, base) in {"646K1": (65, 95), "647K2": (61, 102), "649K2": (54, 74)}.items():
        ash, = groups[key]
        assert ash["SectionCompleteness"] == "complete" and int(ash["Thickness"]) == base - top
        assert (ash["SequenceScope"], ash["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
    for key in ("P-SHUYAK", "P-YUKUK", "DR14", "657K1"):
        assert groups[key][0]["SectionCompleteness"] == "partial"
    assert groups["656K2"][0]["SectionCompleteness"] == "partial"


def test_kelud_unit_b_sample_registration():
    import numpy as np

    audit = DATA / "audits/kelud-2014"
    marks = {r["ID"]: r for r in read(audit / "marks.csv") if r["figure"] == "M2"}
    samples = read(audit / "unit-b.csv")
    assert len(samples) == len({r["Fig2"] for r in samples}) == 44
    control = np.array([r["purpose"] == "control" for r in samples])
    assert control.sum() == 9
    xy = np.array([(r["x12"], r["y12"], 1) for r in samples], float)
    target = np.array([(marks[r["Fig2"]]["x"], marks[r["Fig2"]]["y"]) for r in samples], float)
    transform, *_ = np.linalg.lstsq(xy[control], target[control], rcond=None)
    errors = np.linalg.norm(xy @ transform - target, axis=1)
    assert errors[~control].max() < 2.083
    np.testing.assert_allclose(errors, [float(r["residual_px2"]) for r in samples], atol=.00051)
    assert sum(bool(r["pumice_cm"]) for r in samples) == 18
    assert sum(bool(r["lithic_cm"]) for r in samples) == 5
    bed, = sections("kelud-2014")["N75"]
    assert bed["Thickness"] == "1.5" and "C06" in bed["Reference"]
    assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
        "ALL", "cumulative_all", "certain")


def test_kelud_largest_clasts_do_not_replace_blanket_thickness():
    groups = sections("kelud-2014")
    sizes = 0
    for station in read(DATA / "audits/kelud-2014/field.csv"):
        bed, = groups[station["SectionID"]]
        thickness = Decimal(station["thickness_mm"])
        assert bed["Kind"] == "measurement" and Decimal(bed["Thickness"]) * 10 == thickness
        clast = station["largestClast_mm"]
        if clast:
            sizes += 1
            ratio = float(Decimal(clast) / thickness)
            assert f"maximum clast {clast} mm ({ratio:.3g}× deposit thickness)" in bed["Reference"]
        else:
            assert "maximum clast" not in bed["Reference"]
    assert sizes == 32


def test_kelud_whole_local_falls_keep_their_observed_units():
    groups = sections("kelud-2014")
    for key in ("GS1", "GS2", "GS3", "GS4", "GF2", "GF5"):
        bed, = groups[key]
        assert (bed["Phases"], bed["SectionCompleteness"]) == ("B", "complete")
    assert {r["Phases"] for r in groups["GF3"]} == {"K115", "B"}
    assert {r["Phases"] for r in groups["GT1"]} == {"TFa", "TFb", "B"}
    plot, = groups["N97"]
    assert (plot["Thickness"], plot["SectionCompleteness"], plot["PhaseAttribution"]) == (
        "4.5", "complete", "certain")
    assert (plot["Phases"], plot["SequenceScope"]) == ("ALL", "cumulative_all")


@pytest.mark.parametrize("slug,extra", [
    ("calbuco-2015", {"D18-MR", "CAY17", "C20-HUECHU-E-C2-H-T8", "C20-HUACA1-HM-T14", "C20-CA1-C-T70",
                       "M-EN02", "TEPU-T5", "RO21-P5", "RO21-P14", "RO21-P16", "RO21-P6", "RO21-C30", "RO21-C34", "RO21-C35",
                       "RO21-E03", "RO21-E04", "RO-DF02", "RO-DF06", "RO-DF08", "RO-DF09-1", "RO-DF10",
                       "RO-DF01", "RO-DF04", "RO-DF13", "RO-DF05", "RO-DF09", "RO-KAL20",
                       "RO-CB47", "RO-J41", "RO-G14", "RO-CB26", "RO-CB15",
                       "GA-CALRO-2", "L24-PIE1-10422-T7", "D18-TOT90217-T5"} | {f"SA-KAL-{n:02d}" for n in range(1, 58)
                                       if n not in {6, 12, 18, 19, 20, 21, 22, 31, 35, 36, 47, 49, 54}}),
    ("mount-st-helens-1980", {"MSH-ML08-M", "MSH-BEC02-ML", "MSH-H80-NP", "MSH-ELKPRAIRIE", "MSH-OBS-20N", "MSH-OBS-22N", "MSH-OBS-50Ea", "MSH-SK83-GP", "MSH-SK83-BB",
                              "MSH-HMH-HARPER", "MSH-HMH-BANKS", "MSH-HMH-POTHOLES", "MSH-ZAF-DP", "MSH-ZAF-DR",
                              "MSH-SK83-HL", "MSH-SK83-GPW", "MSH-SK83-HLE", "MSH-AND84-W7", "MSH-MFB83-GM",
                              "MSH-SEH-HMS", "MSH-SEH-HRD", "MSH-HER14-DIS", "MSH-HER14-RRL",
                              "MSH-ST13A1", "MSH-ST14A2", "MSH-PF80", "MSH-B91-KF", "MSH-B91-BF",
                              "MSH-UA3166", "MSH-UA3167", "MSH-UA3168", "MSH-UA3180", "MSH-UA3186",
                              "MSH-G81-A", "MSH-G81-D", "MSH-G81-E", "MSH-SK83-CL", "MSH-BC87-S", "MSH-BC87-NE"} |
     {r["EvidenceID"] for r in read(DATA / "audits/mount-st-helens-1980/hourly.csv")
      if r["Decision"] == "include"} |
     {r["EvidenceID"] for r in read(DATA / "audits/mount-st-helens-1980/coop.csv")
      if r["Decision"] in {"include", "phase only"}} |
     {r["SectionID"] for r in read(DATA / "audits/mount-st-helens-1980/forest-pedons.csv")
      if r["Decision"] in {"conditional ceiling", "conditional minimum"}} |
     {r["accepted_id"] for r in read(DATA / "audits/mount-st-helens-1980/heard.csv")
      if r["decision"] == "conditional_minimum"} |
     {r["SectionID"] for r in read(DATA / "audits/mount-st-helens-1980/cutler-sites.csv")
      if r["Decision"] == "add"}),
    ("cordon-caulle-2011", {"PC-" + k for k in
                            ("A25-CS", "005", "053", "063", "064", "068", "069", "070", "CC12MV", "CC13MV", "GPS4",
                             "VE12-CCT15", "LL12-CCT16", "SR2011", "WM1", "WM2", "WM3", "DV14-2", "DV14-3", "DV14-4",
                             "S23-PT", "S23-PP", "S23-CNB", "S23-PSC", "S23-PSM",
                             "C14-PU", "C14-PC", "C14-CHA", "B16-MEL-W", "B16-MEL-P",
                             "M18-CS1", "M18-CS2", "R24-215", "C12-TC", "C12-CPEM", "L19-RG", "L19-SR",
                             "C12-LP", "C19-PI", "C19-PII", "C19-PA", "C19-PU")} | {"L24-PIE1-10422-T6", "D18-TOT90217-T4"}),
])
def test_phase_extensions_retain_positions_and_disjoint_beds(slug, extra):
    from benchmarks.phase_sources import baseline
    groups = sections(slug)
    case = baseline(TABLES[slug])
    if slug == "calbuco-2015":
        case, = (p for p in case["previous_inputs"] if p.get("wrapped_archive"))
    reported = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert set(groups) == reported.keys() | extra
    for key, beds in groups.items():
        used = set()
        for bed in beds:
            units = set(bed["Phases"].replace("|", "+").split("+"))
            assert used.isdisjoint(units), key
            used.update(units)
            if key in reported:
                for field in ("Lon", "Lat", "Vent Lon", "Vent Lat"):
                    assert Decimal(bed[field]) == Decimal(reported[key][field])
        if slug == "calbuco-2015" and key in {"M-KAL-49", "RO-DF07"}:
            expected = {"M-KAL-49": (["1", "2", "2", "1"], "6"),
                        "RO-DF07": (["3", "5", "8", "3"], "19")}
            assert ([r["Thickness"] for r in beds], reported[key]["Thickness"]) == expected[key]
        elif slug == "calbuco-2015" and key in {f"V-CAL0{i}" for i in range(73, 80)}:
            bed, = beds
            assert (reported[key]["Thickness"], bed["Kind"], bed["Limit_cm"]) == ("0.05", "upper_limit", "0.1")
        elif slug == "calbuco-2015" and key in reported:
            bed, = beds
            for field in ("Kind", "Thickness", "Limit_cm", "Lower_cm", "Upper_cm"):
                assert bed[field] == reported[key][field]
        elif slug == "cordon-caulle-2011":
            opening = [r for r in beds if r["Phases"][0] in "ABCDEF"]
            if key == "PC-R24-215":
                assert [b["Phases"] for b in beds] == ["A", "B", "C", "D", "E", "F", "H", "K2+K3+K4+K5", "L"]
                assert sum(Decimal(r["Thickness"]) for r in opening) == 41
            elif key == "PC-A25-CS":
                assert [b["Thickness"] for b in opening] == ["30"]
            elif key in extra:
                assert not opening
            else:
                total = reported[key]["Thickness"] or reported[key]["Limit_cm"]
                assert sum(Decimal(r["Thickness"]) for r in opening) == Decimal(total)


def test_sakurajima_interim_reports_and_kiriki_columns():
    groups = sections("sakurajima-anei")
    early = read(DATA / "sources/sakurajima-anei/katsume.csv")
    assert {r["EvidenceID"] for r in early} == {"KAT-SU", "KAT-SA", "KAT-NA", "KAT-OT", "MAT-01"}
    for r in early:
        bed, = groups[r["EvidenceID"]]
        assert bed["SectionCompleteness"] == r["SectionCompleteness"] == "partial"
        assert endpoints(bed)[0] == Decimal(r["SectionFloor_cm"])
    kiriki = sections("sakurajima-bunmei")
    road = kiriki["P3-KIRI-R13"]
    assert sorted(b["Thickness"] for b in road) == ["10", "18"]
    assert len({b["Phases"] for b in road}) == 2
    remnant, = kiriki["P3-KIRI-C11"]
    assert (remnant["Thickness"], remnant["SectionCompleteness"]) == ("2", "partial")
    assert all(remnant[c] == kiriki["GSJ-1A-06"][0][c] for c in ("Lon", "Lat"))


def test_forest_limits_use_buried_host_and_a_single_section():
    groups = sections("mount-st-helens-1980")
    ledger = read(DATA / "audits/mount-st-helens-1980/forest-pedons.csv")
    for site in ledger:
        if site["Decision"] == "conditional minimum":
            bed, = groups[site["SectionID"]]
            assert site["SectionID"] == "MSH-OSD-WASKU" and not site["Upper_cm"]
            assert (site["Horizon"], site["Host_cm"]) == ("Oi", "3")
            assert (bed["Kind"], bed["Limit_cm"], bed["SectionCompleteness"]) == ("lower_limit", "0.6", "partial")
            assert site["URL"] in bed["Reference"] and not bed["Thickness"]
            assert (bed["Lon"], bed["Lat"]) == (site["Lon"], site["Lat"])
            continue
        if site["Decision"] != "conditional ceiling":
            assert not site["SectionID"] and not site["Upper_cm"]
            continue
        bed, = groups[site["SectionID"]]
        assert site["Horizon"] == "Oe" and Decimal(site["Top"]) > 0
        scale = {"in": Decimal("2.54"), "cm": Decimal(1)}[site["Unit"]]
        width = (Decimal(site["Base"]) - Decimal(site["Top"])) * scale
        assert Decimal(site["Host_cm"]) == width
        assert Decimal(site["Upper_cm"]) == 2 * width == Decimal(bed["Limit_cm"])
        assert bed["Kind"] == "upper_limit" and not bed["Thickness"]
        assert bed["Phases"] == "undifferentiated" and bed["PhaseAttribution"] == "unknown"
        assert site["URL"] in bed["Reference"]
        assert (bed["Lon"], bed["Lat"]) == (site["Lon"], site["Lat"])


def test_caulle_station_columns_and_limits():
    groups = sections("cordon-caulle-2011")
    table = read(DATA / "audits/cordon-caulle-2011/layer-table.csv")
    stations = {"PC-" + r["station"].split(" (")[0].replace(" ", "").upper(): r for r in table}
    distal = {"PC-VE12-CCT15": "0.1", "PC-LL12-CCT16": "0.1", "PC-SR2011": "3.4",
              "PC-L19-RG": "4.2", "PC-L19-SR": "3.4",
              "PC-WM1": "3", "PC-WM2": "5", "PC-WM3": "5",
              "PC-C12-TC": "30", "PC-C12-CPEM": "30", "PC-C12-LP": "30"}
    assert len({(groups[k][0]["Lon"], groups[k][0]["Lat"])
                for k in ("PC-SR2011", "PC-L19-RG", "PC-L19-SR")}) == 3
    for k in ("PC-L19-RG", "PC-L19-SR"):
        assert "S1 Table" in groups[k][0]["Reference"] and groups[k][0]["PhaseAttribution"] == "unknown"
    # Table S1 merges 30 cm across B and A. C is the overlying 12 cm.
    lower, upper = groups.pop("PC-A25-CS")
    assert (lower["Phases"], lower["Thickness"]) == ("A+B+C+D+E+F", "30")
    assert (upper["Phases"], upper["Thickness"]) == ("K1+K2+K3+K4+K5", "12")
    assert expanded_rows("cordon-caulle-2011")["PC-A25-CS"]["Thickness"] == "42"
    t6, = groups.pop("L24-PIE1-10422-T6")
    assert (t6["Thickness"], t6["SectionCompleteness"]) == ("3.5", "complete")
    for key, cm in (("DV14-2", 43), ("DV14-3", 12), ("DV14-4", 10), ("S23-PT", 5)):
        bed, = groups.pop("PC-" + key)
        assert endpoints(bed) == (cm, cm)
        assert bed["SectionCompleteness"] == "complete"
    for code, lo, hi in (("PP", "0", "5"), ("CNB", "0", "4"), ("PSC", "3.5", "4"), ("PSM", "0.2", "0.4")):
        bed, = groups.pop("PC-S23-" + code)
        assert endpoints(bed) == (Decimal(lo), Decimal(hi))
        assert bed["Kind"] == ("upper_limit" if lo == "0" else "interval")
    for site, lo, hi in (("PU", "15", "30"), ("PC", "5", "10"), ("CHA", "0.2", "1")):
        bed, = groups.pop("PC-C14-" + site)
        assert bed["Kind"] == "interval" and endpoints(bed) == (Decimal(lo), Decimal(hi))
        assert (bed["SectionCompleteness"], bed["SequenceScope"]) == ("partial", "undifferentiated_distal")
    for site, depth in (("W", "4.76"), ("P", "2.04")):
        bed, = groups.pop("PC-B16-MEL-" + site)
        assert (bed["Kind"], bed["Limit_cm"], bed["SectionCompleteness"]) == ("lower_limit", depth, "partial")
        assert (bed["Lon"], bed["Lat"]) == ("-71.216666667", "-40.433333333")
    rincon, = groups.pop("D18-TOT90217-T4")
    assert rincon["Kind"] == "measurement" and rincon["Thickness"] == "1"
    for site, lon, lat in (("CS1", "-71.925066667", "-40.725933333"),
                           ("CS2", "-71.968633333", "-40.692850000")):
        bed, = groups.pop("PC-M18-" + site)
        assert (bed["Lon"], bed["Lat"], bed["Thickness"]) == (lon, lat, "50")
        assert (bed["SectionCompleteness"], bed["SequenceScope"]) == ("complete", "undifferentiated_distal")
    ruta = groups.pop("PC-R24-215")
    assert sum(Decimal(b["Thickness"]) for b in ruta) == 49
    assert {b["SectionCompleteness"] for b in ruta} == {"partial"}
    assert expanded_rows("cordon-caulle-2011")["PC-R24-215"]["Limit_cm"] == "49"
    for code, depth in (("PU", 40), ("PA", 24), ("PII", 12), ("PI", 20)):
        bed, = groups.pop("PC-C19-" + code)
        assert endpoints(bed) == (depth, depth)
        assert bed["SectionCompleteness"] == "complete"
    for key in ("PC-026", "PC-027"):
        unit = groups[key][:2]
        assert [b["Phases"] for b in unit] == ["A+B", "C+D+E+F"]
        assert sum(Decimal(b["Thickness"]) for b in unit) == Decimal(stations[key]["A-F"])
    assert groups.keys() - stations.keys() == distal.keys()
    for key, beds in groups.items():
        if key in distal:
            bed, = beds
            assert (bed["Kind"], bed["Limit_cm"]) == ("lower_limit", distal[key])
            assert (bed["SequenceScope"], bed["SectionCompleteness"]) == ("undifferentiated_distal", "partial")
            continue
        src = stations[key]
        for bed in beds:
            col = bed["EvidenceID"].removeprefix(key + "-").replace("Ktot", "K tot")
            if col == "E-F":
                assert Decimal(bed["Thickness"]) == Decimal(src["C-F"]) - Decimal(src["C-D"])
                continue
            if col == "K-other":
                from itertools import combinations
                assert key in {"PC-052R", "PC-080R", "PC-063", "PC-064", "PC-065", "PC-066", "PC-069"}
                unresolved = ("K1", "K3", "K4", "K5")
                assert all(src[k] == "-" for k in unresolved)
                assert set(bed["Phases"].split("|")) == {
                    "+".join(group) for n in range(1, 5) for group in combinations(unresolved, n)
                }
                assert bed["PhaseAttribution"] == "ambiguous"
                assert Decimal(bed["Thickness"]) == Decimal(src["K tot"]) - Decimal(src["K2"]) > 0
                continue
            if col == "K3-K5" or (key == "PC-070" and col == "K3"):
                first = Decimal(src["K1"]) if col == "K3-K5" else Decimal(0)
                assert Decimal(bed["Thickness"]) == Decimal(src["K tot"]) - Decimal(src["K2"]) - first
                continue
            value = src[col]
            if value.startswith("<"):
                assert bed["Kind"] == "upper_limit" and bed["Limit_cm"] == value[1:]
            elif "-" in value:
                assert bed["Kind"] == "interval" and endpoints(bed) == tuple(map(Decimal, value.split("-")))
            else:
                assert Decimal(bed["Thickness"]) == Decimal(value) > 0
    assert {b["Phases"] for b in groups["PC-005"]} == {"G|H", "K2", "K3", "K4", "K5"}
    assert [b["Kind"] for b in groups["PC-055R"]].count("upper_limit") == 4
    # Pistolesi et al. Fig. 4 and ESM1. A local column can close without Unit I.
    for station, total in {"001": 45, "066R": 2, "005": 8, "CC13MV": 2}.items():
        stack = groups["PC-" + station]
        assert {r["SectionCompleteness"] for r in stack} == {"complete"}
        assert sum(Decimal(r["Thickness"]) for r in stack) == total
    for station in ("055", "057", "004", "013", "055R", "067", "070", "038", "035", "GPS184"):
        assert {r["SectionCompleteness"] for r in groups["PC-" + station]} == {"partial"}
    k = stations["PC-GPS184"]
    assert Decimal(k["K1"]) + Decimal(k["K2"]) > Decimal(k["K tot"])
    assert [r["Thickness"] for r in groups["PC-GPS184"] if r["Phases"].startswith("K")] == [k["K tot"]]


def test_calbuco_segura_locations_and_disjoint_totals():
    from pyproj import Transformer

    survey = read(DATA / TABLES["calbuco-2015"]["reported_file"])
    reported = {r["EvidenceID"]: r for r in survey}
    assert len(reported) == len(survey)
    groups = sections("calbuco-2015")
    stations = read(DATA / "audits/calbuco-2015/Segura-KAL.csv")
    to_wgs84 = Transformer.from_crs(32718, 4326, always_xy=True)
    assert len(stations) == len({r["station"] for r in stations}) == 52
    assert {r["station"] for r in stations if r["decision"] == "hold"} == {
        "KAL-31", "KAL-35", "KAL-36", "KAL-47", "KAL-54"}
    assert {r["SectionID"] for r in stations if r["decision"] == "match"} == {
        "M-KAL-06", "M-KAL-12", "M-KAL-49"}
    for r in stations:
        key = r["SectionID"]
        new_id = f"SA-KAL-{int(r['station'].split('-')[1]):02d}"
        if r["decision"] != "add":
            assert new_id not in groups and new_id not in reported
        if r["decision"] == "hold":
            assert not key
            continue
        assert key == (new_id if r["decision"] == "add" else r["nearest_prior_id"])
        site = reported[key]
        pos = to_wgs84.transform(float(r["easting_m"]), float(r["northing_m"]))
        assert (float(site["Lon"]), float(site["Lat"])) == pytest.approx(pos, abs=0.00002)
        beds = groups[key]
        assert sum(Decimal(b["Thickness"]) for b in beds) == Decimal(site["Thickness"]) == Decimal(r["total_cm"])
        if int(r["station"].split("-")[1]) in {3, 4, 5, 6, 11, 34, 45, 51, 52, 53}:
            whole, = beds
            assert whole["Phases"] == "B+D|A+B+D|B+C+D|A+B+C+D"
            assert whole["PhaseAttribution"] == "ambiguous"
        if r["level1_cm"] and key != "SA-KAL-43":
            expected = [(unit, Decimal(r[f"level{i}_cm"])) for i, unit in enumerate("ABCD")
                        if r[f"level{i}_cm"]]
            assert [(b["Phases"], Decimal(b["Thickness"])) for b in beds] == expected
            for b in beds:
                assert b["PhaseAttribution"] == ("ambiguous" if b["Phases"] == "B" else "certain")
    assert sum(len(groups[r["SectionID"]]) > 1 for r in stations if r["decision"] != "hold") == 20
    assert [b["Phases"] for b in groups["GA-CALRO-2"]] == list("ABCD")
    assert [b["Thickness"] for b in groups["GA-CALRO-2"]] == ["7", "13", "12", "11"]
    assert reported["GA-CALRO-2"]["Thickness"] == "43"


def test_calbuco_cores_and_preservation():
    groups = sections("calbuco-2015")
    for site in ("LQ02", "LQ03", "LPT01", "LPT05", "LPT06", "TLS03"):
        bed, = groups["M-" + site]
        assert bed["SectionCompleteness"] == "complete"
        assert bed["Phases"] == ("A+B+C+D" if site.startswith("LQ") else "undifferentiated")
    assert {"M-LPT07", "M-LPT08"}.isdisjoint(groups)
    shore, = groups["M-EN02"]
    assert (shore["Phases"], shore["Thickness"]) == ("A+B+C+D", "13")
    assert (shore["Lon"], shore["Lat"]) == ("-72.53923", "-41.20554")
    assert groups["V-CAL112"][0]["SectionCompleteness"] == "partial"
    assert groups["V-CAL112bis"][0]["SectionCompleteness"] == "complete"
    bed, = groups["RO-DF06"]
    assert (bed["Phases"], bed["PhaseAttribution"], bed["Thickness"]) == ("B+C+D", "ambiguous", "6")


def test_calbuco_p6_measured_pile_and_disputed_b_timing():
    beds = sections("calbuco-2015")["RO21-P6"]
    assert [(b["Phases"], b["Thickness"]) for b in beds] == [
        ("A", "13.5"), ("B", "16"), ("C", "23.5"), ("D", "6")]
    assert [b["Phases"] for b in beds if b["PhaseAttribution"] == "ambiguous"] == ["B"]
    assert all(b["SectionCompleteness"] == "complete" for b in beds)
    total = expanded_rows("calbuco-2015")["RO21-P6"]
    assert total["Kind"] == "measurement" and Decimal(total["Thickness"]) == 59
    assert total["Thickness_basis"] == "logged fall beds"


def test_calbuco_chf12_uses_printed_station_depths_once():
    marks = read(DATA / "audits/calbuco-2015/romero-chf12.csv")
    groups = sections("calbuco-2015")
    used = {r["SectionID"]: r for r in marks if r["Decision"] == "add"}
    profiles = {"RO21-P5": (45, 75), "RO21-P14": (15, 45), "RO21-P16": (5, 40)}
    for key, bounds in profiles.items():
        bed, = groups[key]
        assert endpoints(bed) == bounds and bed["SectionCompleteness"] == "complete"
    assert set(used) | profiles.keys() | {"RO21-P6"} == {k for k in groups if k.startswith("RO21-")}
    for key, mark in used.items():
        bed, = groups[key]
        x, y = int(mark["PixelX"]), int(mark["PixelY"])
        if mark["Mark"].startswith("C"):
            lon, lat = -72 - 35/60 + (x - 1566.25)/2601, -41.136292167009 - 0.000383759184*y
        else:
            lon, lat = -74.171394110883 + 0.001280818513*x, -39.557939904898 - 0.001280862760*y
        assert (bed["Lon"], bed["Lat"]) == (mark["Lon"], mark["Lat"]) == (f"{lon:.5f}", f"{lat:.5f}")
        assert bed["Phases"] == "undifferentiated"
        assert Decimal(bed["Thickness"]) == Decimal(mark["Printed_cm"]) > 0


def test_calbuco_tepu_tree_and_preservation_basis():
    case = TABLES["calbuco-2015"]
    phases = sections(case["slug"])
    beds = phases["TEPU-T5"]
    assert [(r["EvidenceID"], r["Phases"], r["Thickness"]) for r in beds] == [
        ("TEPU-T5-A", "A", "16"), ("TEPU-T5-BCD", "B+C+D", "40")]
    assert [(r["SectionCompleteness"], r["PhaseAttribution"]) for r in beds] == [
        ("complete", "certain"), ("complete", "ambiguous")]
    control, = (p for p in case["previous_inputs"] if p.get("wrapped_archive"))
    rows = read(DATA / case["reported_file"])
    survey = {r["EvidenceID"]: r for r in rows}
    assert len(rows) == len(survey) == len(phases)
    assert survey["CAY17"]["Thickness"] == "5" and survey["CAY17"]["Measurement_date"] == "March 2017"
    assert (survey["CAY17"]["Lon"], survey["CAY17"]["Lat"]) == ("-72.289949441", "-41.266228083")
    assert endpoints(survey["D18-MR"]) == (3, 5)
    assert endpoints(phases["D18-MR"][0]) == (3, 5)
    assert survey.keys() == phases.keys()
    assert survey["TEPU-T5"]["Thickness"] == "56"
    assert survey["TEPU-T5"]["Lon"] == "-72.56950"
    assert survey["TEPU-T5"]["Lat"] == "-41.28122"
    assert sum(r["Thickness_basis"] == "logged fall beds" for r in rows) == 61
    assert sum(r["Thickness_basis"] == "preserved" for r in rows) == 84
    assert sum(r["Thickness_basis"] == "original" for r in rows) == 5
    assert sum(r["Thickness_basis"] == "original = preserved" for r in rows) == 19
    dated = {k for k, r in survey.items() if r["Measurement_date"]}
    assert dated == {k for k in survey if k.startswith(("V-", "SA-KAL-", "M-KAL-", "C20-"))} | {
        "GA-CALRO-2", "L24-PIE1-10422-T7", "D18-TOT90217-T5", "CAY17"}
    assert survey["C20-HUECHU-E-C2-H-T8"]["Thickness"] == "0.3"
    for key, cap in (("C20-HUACA1-HM-T14", "0.1"), ("C20-CA1-C-T70", "0.5")):
        assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("upper_limit", cap)
        assert "Villarrica" in survey[key]["Qualification"]
        bed, = phases[key]
        assert bed["SequenceScope"] == "undifferentiated_distal"
    assert survey["V-CAL073"]["Qualification"] == "< 1 mm?"
    for n in range(73, 80):
        r = survey[f"V-CAL0{n}"]
        assert (r["Kind"], r["Limit_cm"], r["Thickness"], r["Qualification"]) == ("upper_limit", "0.1", "", "< 1 mm?")
    assert survey["V-CAL112"]["Thickness_basis"] == "preserved"
    assert survey["V-CAL112bis"]["Thickness_basis"] == "original"
    assert endpoints(phases["V-CAL112"][0]) == (7, 8)
    assert survey["V-CAL112"]["Kind"] == "lower_limit"
    assert survey["V-CAL112"]["Limit_cm"] == "7"
    for old in read(DATA / control["reported_file"]):
        current = survey[old["EvidenceID"]]
        if old["EvidenceID"] in {f"V-CAL0{i}" for i in range(73, 80)}:
            assert old["Thickness"] == "0.05" and current["Kind"] == "upper_limit"
        elif old["EvidenceID"] != "V-CAL112":
            assert all(old[k] == current[k] for k in old if k != "Reference")
    fit = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    assert fit["V-CAL112"]["Reported_lower_limit_cm"] == fit["V-CAL112"]["Thickness"] == "7"


def test_calbuco_romero_pre_overlay_positions_and_fall_beds():
    logs = {r["site"]: r for r in read(DATA / "sources/calbuco-2015/Romero-sections.csv")}
    marks = read(DATA / "audits/calbuco-2015/romero-positions.csv")
    assert len({m["Site"] for m in marks}) == len(marks) == 21
    phases = defaultdict(list)
    for row in read(DATA / "replay/calbuco-2015-pre-romero-phases.csv"):
        phases[row["SectionID"]].append(row)
    for m in marks:
        site = m["Site"]
        x, y = float(m["x_px"]), float(m["y_px"])
        # A second pick uses the coloured area, biased at overlapping symbols.
        assert (x - float(m["Colour_x_px"]))**2 + (y - float(m["Colour_y_px"]))**2 < 2.5**2
        key = "RO-" + site
        if m["Decision"] == "pending":
            assert key not in phases
            continue
        if m["Decision"] == "retain":
            assert site == "DF07" and phases[key][0]["Thickness"] == "19"
            continue
        assert m["Decision"] == "add"
        beds = phases[key]
        scale = 14 / (60 * 561.5)
        lon = -72 - 37/60 + (x - 76.5) * scale
        lat = -41 - 20/60 - (y - 643.5) * scale
        assert {(b["Lon"], b["Lat"]) for b in beds} == {(f"{lon:.5f}", f"{lat:.5f}")}
        assert all(b["SectionCompleteness"] == "complete" for b in beds)
        log = logs[site]
        components = list(map(Decimal, log["T2_components_cm"].split()))
        values = [Decimal(b["Thickness"]) for b in beds]
        if components:
            assert sum(values) == sum(components)
        if log["F3_total_cm"]:
            assert sum(values) == Decimal(log["F3_total_cm"])
        if log["T2_layers"] == "A B C D":
            assert [b["Phases"] for b in beds] == list("ABCD")
            assert [b["PhaseAttribution"] for b in beds] == ["certain", "ambiguous", "certain", "certain"]
            assert values == components
        else:
            assert len(values) == 1 and beds[0]["PhaseAttribution"] == "ambiguous"


def test_calbuco_romero_coincident_beds_and_transects():
    case = TABLES["calbuco-2015"]
    groups = sections(case["slug"])
    current = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    old = {r["EvidenceID"]: r for r in read(DATA / "replay/calbuco-2015-pre-romero-reported.csv")}
    assert old.keys() <= current.keys()
    assert {k for k in current.keys() - old.keys() if k.startswith("RO-")} == {
        "RO-CB47", "RO-CB15", "RO-DF13", "RO-DF04", "RO-DF05", "RO-J41", "RO-DF01",
        "RO-DF09", "RO-CB26", "RO-G14", "RO-KAL20"}
    checks = read(DATA / "audits/calbuco-2015/survey-qualifiers.csv")
    revised = {r["EvidenceID"] for r in checks}
    films = {"R-C6": "D|B+C+D", "R-C7": "B+C", "R-C9": "B+C", "R-C32": "B+C+D"}
    assert {k for k in old if old[k] != current[k]} == (
        {"RO-DF07", "RO-DF08"} | revised | films.keys() | {f"V-CAL0{i}" for i in range(73, 80)})
    for key, units in films.items():
        bed, = groups[key]
        assert (bed["Phases"], bed["PhaseAttribution"]) == (units, "ambiguous")
        assert current[key] == dict(old[key], Reference=bed["Reference"])
        assert "Possible match" in bed["Reference"]
    for r in checks:
        key = r["EvidenceID"]
        previous = old[key]
        qualifier = ". ".join(filter(None, (previous["Qualification"], r["Qualification"])))
        assert current[key] == dict(previous, Qualification=qualifier,
                                    Reference=previous["Reference"] + " " + r["Qualification"])
    assert old["RO-DF08"]["Thickness"] == "6"
    # DF08 follows the text in section 4.1 and the station label on Fig. 5B.
    stacks = {
        "DF07": ("A B C D", "3 5 8 3", "19"), "DF08": ("B C D", "1.5 4.5 0.5", "6.5"),
        "DF05": ("A B C D", "2 3 6 2", "13"), "DF09": ("B C", "2 3", "5"),
        "KAL20": ("A B C D", "12.5 14.5 15.5 8", "50.5"),
    }
    for site, (units, values, total) in stacks.items():
        key = "RO-" + site
        assert [r["Phases"] for r in groups[key]] == units.split()
        assert [r["Thickness"] for r in groups[key]] == values.split()
        assert current[key]["Thickness"] == total
        assert all(r["PhaseAttribution"] == "ambiguous" for r in groups[key] if "B" in r["Phases"])
    diffuse, = groups["RO-DF09-1"]
    assert (diffuse["Thickness"], diffuse["Phases"], diffuse["PhaseAttribution"]) == (
        "0.5", "B+C|B+C+D", "ambiguous")
    for site, thickness in {"DF01": "45", "DF04": "24", "DF13": "42", "J41": "41", "G14": "14",
                            "CB47": "17.3", "CB26": "0.05", "CB15": "0.1"}.items():
        bed, = groups["RO-" + site]
        assert bed["Thickness"] == thickness
        assert "Fig. 5" in bed["Reference"]


def test_calbuco_field_dates_and_grain_samples_are_not_pulse_assignments():
    audit = DATA / "audits/calbuco-2015"
    field = {r["EvidenceID"]: r for r in read(audit / "field-notes.csv")}
    checks = read(audit / "survey-qualifiers.csv")
    groups = sections("calbuco-2015")
    survey = expanded_rows("calbuco-2015")
    assert len(checks) == len({r["EvidenceID"] for r in checks}) == 97
    assert len({r["Distal_row"] for r in checks if r["Distal_row"]}) == 31
    for r in checks:
        key = r["EvidenceID"]
        bed, = groups[key]
        assert all(r[k] == field[key][k] for k in ("S3_row", "Map_row"))
        note = r["Qualification"]
        assert bed["Reference"].endswith(note) and survey[key]["Qualification"].endswith(note)
        if "before the 30 April eruption" in note:
            assert field[key]["Measurement_date"] in {"27 Apr 2015", "28 Apr 2015", "29 Apr 2015"}
        if r["Distal_row"]:
            assert f'CalbucoMapLocs M{r["Map_row"]} and CalbucoMapDistalGS K{r["Distal_row"]}' in note
    assert sum("before the 30 April eruption" in r["Qualification"] for r in checks) == 20
    assert sum("Visit day" in r["Qualification"] for r in checks) == 41
    assert "Possible contamination" in survey["V-CAL034"]["Qualification"]
    assert "flagged as contaminated" in survey["V-CAL065"]["Qualification"]
    assert "ash identification" in survey["V-CAL080"]["Qualification"]
    for k in ("V-CAL094", "V-CAL095"):
        assert "two phases" in survey[k]["Qualification"]
        assert groups[k][0]["PhaseAttribution"] == "unknown"


def test_calbuco_workbook_qualifiers_and_units():
    notes = read(DATA / "audits/calbuco-2015/field-notes.csv")
    groups = sections("calbuco-2015")
    totals = {k for k, rows in groups.items() if k.startswith("V-") and rows[0]["SequenceScope"] == "cumulative_all"}
    assert len(totals) == 24 and "V-LB230415-6" in totals
    assert groups["V-LB230415-6"][0]["PhaseAttribution"] == "unknown"
    assert {n["EvidenceID"] for n in notes} == {k for k in groups if k.startswith("V-")}
    assert len({n["S3_row"] for n in notes}) == len(notes) == 156
    assert len({n["Map_row"] for n in notes if n["Map_row"]}) == 111
    for n in notes:
        key = n["EvidenceID"]
        bed, = groups[key]
        # Check the phase observation before CAL112 becomes a whole-section minimum.
        sample = n["S3_cm"]
        if key == "V-CAL006":
            sample = "<0.1"  # local deposit, excluding the 2–3 mm accumulation
        elif key in {"V-CAL028", "V-CAL029", "V-CAL030"}:
            sample = sample.split("-")[0]  # common floor of disputed thresholds
        elif n["Preserved_note"] == "< 1 mm?":
            assert n["S3_cm"] == "0.05" and n["Preserved_mm"] == "0.5"
            sample = "<0.1"
        elif key == "V-CAL093":
            sample = "1.1-1.2"  # the preserved log says 11–12 mm
        expected = [Decimal(v) for v in sample.lstrip("<>").split("-")]
        values = [Decimal(bed[k]) for k in ("Thickness", "Limit_cm", "Lower_cm", "Upper_cm") if bed[k]]
        assert values == expected, key
        assert bed["Kind"] == {"<": "upper_limit", ">": "lower_limit"}.get(
            sample[0], "interval" if len(expected) == 2 else "measurement")
        note = n["Preserved_note"].split("(")[0].split(";")[0]
        if not note:
            continue
        if note == "< 1 mm?":
            assert values == [Decimal("0.1")]
            continue
        scale = 1 if "cm" in note else 10
        assert [Decimal(x) / scale for x in re.findall(r"\d+(?:\.\d+)?", note)] == values, key


def test_helens_section_intervals_and_interim_observations():
    groups = sections("mount-st-helens-1980")
    assert {r["SectionCompleteness"] for r in groups["MSH-USGS-359-C1"]} == {"partial"}
    assert {r["SectionCompleteness"] for r in groups["MSH-USGS-359-C2"]} == {"complete"}
    cap, = [r for r in groups["MSH-USGS-359-B5"] if r["EvidenceID"].endswith("-D")]
    assert (cap["Phases"], cap["PhaseAttribution"]) == ("D|C", "ambiguous")
    path = DATA / "audits/mount-st-helens-1980/reinspection/columns.csv"
    for r in read(path):
        if not r["accepted_id"]:
            continue
        beds = groups[r["accepted_id"]]
        if r["status"] == "graphical":
            printed = r["layers"].split(", ")
            if r["accepted_id"] == "MSH-USGS-359-B5":
                printed[printed.index("D")] = "D|C"  # printed D, conflicting silt symbols
            assert [b["Phases"] for b in beds] == printed
            low, high = map(sum, zip(*map(endpoints, beds)))
            assert low <= Decimal(r["reading_min_cm"]) < Decimal(r["reading_max_cm"]) <= high
        else:
            b, = beds
            assert b["SectionCompleteness"] == "partial"
            if r["status"] == "component":
                assert endpoints(b) == (Decimal(r["reading_min_cm"]), Decimal(r["reading_max_cm"]))
            else:
                assert (b["Kind"], b["Thickness"]) == ("measurement", "1.7")
    mount_adams, = groups["MSH-OBS-50Ea"]
    assert endpoints(mount_adams) == (Decimal("0.635"), Decimal("0.9525"))
    assert (mount_adams["Phases"], mount_adams["PhaseAttribution"]) == ("early-fall", "ambiguous")
    assert mount_adams["SectionCompleteness"] == "partial"
    assert "MSH-OBS-50Ea" not in expanded_rows("mount-st-helens-1980")
    for key, cm in (("20N", "2.54"), ("22N", "5.08")):
        b, = groups["MSH-OBS-" + key]
        assert (b["Thickness"], b["SectionCompleteness"], b["PhaseAttribution"]) == (cm, "partial", "ambiguous")
        assert (b["Phases"], b["SequenceScope"]) == ("early-fall", "phase_subset")


@pytest.mark.parametrize("slug,surveys,totals", [("cordon-caulle-2011", 119, 17), ("fuji-1707", 168, 25)])
def test_expanded_airfall_uses_one_constraint_per_physical_section(slug, surveys, totals):
    ed = TABLES[slug]
    survey = {r["EvidenceID"]: r for r in read(DATA / ed["reported_file"])}
    fit = {r["EvidenceID"]: r for r in read(DATA / ed["file"])}
    groups = sections(slug)
    if slug == "cordon-caulle-2011":
        # One site fix for the two Meliquina plots. Keep the plantation as a companion log.
        groups.pop("PC-B16-MEL-P")
        assert survey["PC-B16-MEL-W"]["Limit_cm"] == "4.76"
    assert fit.keys() == survey.keys() == groups.keys()
    if slug == "fuji-1707":
        # Historical CD06 village accounts each add one section to the field survey.
        surveys += sum(r["EvidenceID"].startswith("CD06-")
                       for r in read(DATA / "audits/fuji-1707/excavations.csv"))
    assert len(survey) == surveys
    assert sum(r["Kind"] == "measurement" for r in survey.values()) == totals
    for key, beds in groups.items():
        if key == "HO-040":
            beds = [r for r in beds if r["EvidenceID"] == "HO-A-040"]
        floor = sum(Decimal(r["Thickness"] or r["Lower_cm"] or r["Limit_cm"])
                    for r in beds if r["Kind"] != "upper_limit")
        obs = survey[key]
        assert {(r["Lon"], r["Lat"]) for r in beds} == {(obs["Lon"], obs["Lat"])}
        if obs["Kind"] in ("upper_limit", "interval"):
            bed, = beds
            if key.startswith("CD06-"):
                assert slug == "fuji-1707" and obs["Kind"] == "interval"
                assert bed["SectionCompleteness"] == "complete" and bed["Phases"] == "ALL"
            else:
                assert key in {"PC-S23-PP", "PC-S23-CNB", "PC-S23-PSC", "PC-S23-PSM", "TK07-021124-02"}
            assert fit[key]["Kind"] == obs["Kind"] == bed["Kind"]
            assert endpoints(fit[key]) == endpoints(obs) == endpoints(bed)
            continue
        # The published edition used only independently documented totals.
        # Later inferences may complete a section without changing its signed bound.
        if obs["Kind"] == "measurement":
            assert beds[0]["SectionCompleteness"] == "complete"
            assert Decimal(obs["Thickness"]) == floor
        else:
            assert obs["Kind"] == "lower_limit" and Decimal(obs["Limit_cm"]) == floor
        assert fit[key]["Kind"] == "measurement" and Decimal(fit[key]["Thickness"]) == floor
        assert fit[key]["Reported_lower_limit_cm"] == obs["Limit_cm"]


def test_hoei_village_returns_and_interim_collections():
    groups = sections("fuji-1707")
    survey = expanded_rows("fuji-1707")
    logged = {r["EvidenceID"]: r for r in read(DATA / "audits/fuji-1707/excavations.csv")
              if r["EvidenceID"].startswith("CD06-")}
    assert logged.keys() == {k for k in groups if k.startswith("CD06-")}
    for key, source in logged.items():
        row, = groups[key]
        assert all(row[k] == source[k] for k in row if k not in ("Vent Lon", "Vent Lat"))
        if row["SectionCompleteness"] == "complete":
            assert row["SequenceScope"] == "cumulative_all"
            assert survey[key]["Kind"] == row["Kind"]
        else:
            assert row["PhaseAttribution"] == "unknown"
            assert survey[key]["Kind"] == "lower_limit"
    assert not {"CD06-025", "CD06-030"} & logged.keys()
    assert endpoints(logged["CD06-002"]) == (Decimal("105"), Decimal("168"))
    assert endpoints(logged["CD06-012"]) == (Decimal("90"), Decimal("96"))
    assert survey["CD06-024"]["Limit_cm"] == "105"
    assert survey["CD06-100"]["Limit_cm"] == "15"
    assert logged["CD06-KOB"]["Upper_cm"] == "2.8"
    assert survey["CD06-KOB"]["Limit_cm"] == "2.5"
    assert survey["CD06-116"]["Thickness"] == "16.5"
    assert survey["CD06-016"]["Upper_cm"] == "117"
    assert survey["CD06-093"]["Limit_cm"] == "48"
    assert logged["CD06-093"]["Upper_cm"] == "90"
    assert survey["CD06-123"]["Lower_cm"] == "45"
    assert survey["CD06-123"]["Upper_cm"] == "48"


def test_hoei_lithologies_share_only_their_own_table_station():
    groups = sections("fuji-1707")
    survey = expanded_rows("fuji-1707")
    tsuya = {k: v for k, v in groups.items() if k.startswith("TS55-")}
    assert len(tsuya) == 20
    pairs = {3: 810, 10: 256, 11: 310, 14: 205, 15: 105, 20: 103, 25: 160, 27: 105}
    assert {int(k[-2:]): int(survey[k]["Thickness"]) for k, beds in tsuya.items()
            if len(beds) == 2} == pairs
    assert Counter(b["Phases"] for beds in tsuya.values() for b in beds) == {
        "TS_acidic": 9, "TS_basaltic": 19}
    for key, beds in tsuya.items():
        assert all(b["PhaseAttribution"] == "ambiguous" and b["SequenceScope"] == "phase_subset"
                   for b in beds)
        if len(beds) == 2:
            assert {b["Phases"] for b in beds} == {"TS_acidic", "TS_basaltic"}
        else:
            assert beds[0]["SectionCompleteness"] == "partial"
            assert survey[key]["Limit_cm"] == beds[0]["Thickness"]
    assert tsuya["TS55-06"][0]["Phases"] == "TS_acidic"
    assert {"TS55-01", "TS55-02", "TS55-09", "TS55-13", "TS55-16", "TS55-21"}.isdisjoint(tsuya)
    assert endpoints(groups["TK07-GS-FJ-10"][0]) == (16, 21)
    assert survey["TK07-GS-FJ-10"]["Limit_cm"] == "16"
    assert endpoints(survey["TK07-021124-02"]) == (24, 32)


def test_boreholes_dunes_and_maar_campaigns():
    toya = expanded_rows("toya")
    assert [toya[k]["Limit_cm"] for k in ("S16-TU1", "S16-TU2", "K14-NB")] == ["200", "60", "5"]
    assert toya["K14-NB"]["Kind"] == "lower_limit"
    assert toya["S07-HU"]["Thickness"] == "10"
    btm = sections("b-tm")
    assert [btm[k][0]["Thickness"] for k in ("BT-SH07", "BT-SH01")] == ["5", "10"]
    # Two independent campaigns have the same lake proxy. Keep the
    # stricter expanded_rows uniqueness check for surveys without proxies.
    cores = read(DATA / TABLES["laacher-see"]["reported_file"])
    lst = {r["EvidenceID"]: r for r in cores}
    assert len(cores) == len(lst)
    positions = defaultdict(set)
    for row in cores:
        positions[float(row["Lon"]), float(row["Lat"])].add(row["EvidenceID"])
    assert [ids for ids in positions.values() if len(ids) > 1] == [{"MFM84", "LST-535"}]
    contacts = read(DATA / "audits/Laacher-See/second-review/pollen-contacts.csv")
    assert {r["EvidenceID"] for r in contacts if r["Survey"] == "yes"} == (
        lst.keys() & {r["EvidenceID"] for r in contacts})
    assert endpoints(lst["LST-626"]) == (Decimal("0.1"), Decimal("0.5"))
    assert lst["LST-510"]["Limit_cm"] == str(70 - 55)
    assert lst["MFM84"]["Limit_cm"] == "4" and lst["LST-535"]["Thickness"] == "7"
    assert all(lst["MFM84"][k] == lst["LST-535"][k] for k in ("Lon", "Lat"))
    assert endpoints(lst["MFM09"]) == (5, 6)
    palmer = expanded_rows("mazama")["S1987-PALMER"]
    assert (palmer["Kind"], palmer["Limit_cm"]) == ("upper_limit", str(412 - 340))


def test_monte_burney_mb2_sections_and_registration():
    slug = "monte-burney-mb2"
    case = TABLES[slug]
    folder = DATA / "audits" / slug
    audit = json.loads((DATA / case["audit"]).read_text())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest

    ledger = read(folder / "ledger.csv")
    groups = sections(slug)
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    fit = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    assert len(ledger) == len(groups) == len(survey) == 35
    assert fit.keys() == groups.keys() == survey.keys() == {r["SectionID"] for r in ledger}
    positions = defaultdict(set)
    for entry in ledger:
        key = entry["SectionID"]
        bed, = groups[key]
        assert entry["contact_basis"].strip()
        assert entry["SectionCompleteness"] == bed["SectionCompleteness"]
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "undifferentiated", "undifferentiated_distal", "unknown")
        assert all(bed[k] == v for k, v in survey[key].items())
        assert all(entry[k] == bed[k] == fit[key][k] for k in ("Site", "Lon", "Lat"))
        positions[bed["Lon"], bed["Lat"]].add(key)
    assert len(positions) == audit["distinct_fitted_coordinates"] == 34
    assert "STU1" not in survey and ("-72.821166667", "-53.482166667") not in positions
    assert positions["-72.8250", "-53.4817"] == {"STU-W"}
    assert positions["-72.8203", "-53.4820"] == {"STU-E"}
    assert {survey[k]["Thickness"] for k in ("STU-W", "STU-E")} == {"1.5"}
    assert survey["ES1"]["Thickness"] == "2"
    assert positions["-72.252725455", "-52.564217832"] == {"ES1"}
    assert positions["-72.943600000", "-52.790716667"] == {"GC1"}
    assert positions["-72.125083333", "-52.511133333"] == {"SKY1"}
    assert positions["-70.967150000", "-53.638016667"] == {"PBR"}
    assert (survey["PAR04"]["Thickness"], survey["BA04"]["Thickness"]) == ("14", "6")
    assert positions["-73.393333333", "-52.693150000"] == {"BA04"}
    assert sorted(sorted(ids) for ids in positions.values() if len(ids) > 1) == [
        ["POR-131", "POR-93"]]
    assert {r["SectionID"] for r in ledger if r["SectionCompleteness"] == "partial"} == {"BA1"}
    assert {k: (r["Lower_cm"], r["Upper_cm"]) for k, r in survey.items()
            if r["Kind"] == "interval"} == {"EO-1": ("2", "4"), "PA-1": ("2", "5"),
                                        "LMK1": ("5", "6"), "TML1": ("0.6", "1.9")}
    assert {k for k, r in survey.items() if r["Kind"] == "lower_limit"} == {"BA1"}
    registration = json.loads((folder / "registration.json").read_text())
    for mark in registration["stations"]:
        if mark["label"] == "BA1":
            key = "BA1"
            assert survey[key]["Limit_cm"] == fit[key]["Thickness"] == "10"
            assert fit[key]["Kind"] == "measurement"
            assert float(survey[key]["Lon"]) == mark["lon"]
            assert float(survey[key]["Lat"]) == mark["lat"]
    assert survey["MD07-3132"]["Thickness"] == "8"
    assert "LMP1" not in survey
    assert survey["VO1"]["Thickness"] == "2"
    assert survey["SK1"]["Thickness"] == "21.5"
    for field in ("Lon", "Lat"):
        assert survey["SK1"][field] == sections("reclus-r1")["SK1"][0][field]
    inventory = json.loads((DATA / case["archive_evidence"]).read_text())
    held = {s["id"] for s in inventory["sites"]}
    assert positions["-72.929361111", "-52.810333333"] == {"GC2"}
    assert positions["-70.931388889", "-53.605833333"] == {"PH"}
    assert (survey["PH"]["Lon"], survey["PH"]["Lat"]) == tuple(
        sections("reclus-r1")["PH"][0][axis] for axis in ("Lon", "Lat"))
    earlier, = (r for r in case["previous_inputs"] if "pre-escarpada" in r["file"])
    before = json.loads((DATA / earlier["archive_evidence"]).read_text())
    assert {s["id"] for s in before["sites"]} == held | {"ES1"}
    assert {"RTB-1", "PMG"} <= held and len(held) == 13
    assert held.isdisjoint(survey)


@pytest.mark.parametrize("slug", ["aso-4", "ytt", "shikotsu-1", "toya", "tajogaite-2021", "reventador-2002"])
def test_new_registers_cover_every_field_station(slug):
    from benchmarks.phase_sources import baseline
    case = baseline(TABLES[slug])
    groups = sections(slug)
    survey = read(DATA / case.get("reported_file", case["file"]))
    for r in survey:
        if r.get("Pseudo"):
            continue
        key = r["EvidenceID"]
        if slug == "aso-4" and key in {"ASO-LEGACY-036", "ASO-LEGACY-065"}:
            # Mixed catcher sample and secondary underwater deposit at Nagate.
            assert Decimal(r["Thickness"]) == {"ASO-LEGACY-036": 2, "ASO-LEGACY-065": 18}[key]
            assert key not in groups and key not in expanded_rows(slug)
            archive = json.loads((DATA / TABLES[slug]["archive_evidence"]).read_text())
            held, = (row for row in archive["sites"] if row["id"] == key)
            assert held["reading"] == "occurrence_only" and held["reported_fallout_limit_cm"] is None
            continue
        if slug == "shikotsu-1" and key == "S139":
            assert Decimal(r["Thickness"]) == 14
            assert key not in groups and key not in expanded_rows(slug)
            archive = json.loads((DATA / TABLES[slug]["archive_evidence"]).read_text())
            held, = (row for row in archive["sites"] if row["id"] == key)
            assert held["reading"] == "attribution_uncertain" and "M-2-03" in held["inspection"]
            continue
        beds = groups[key]
        xy = (r["Lon"], r["Lat"])
        if slug == "ytt":
            from benchmarks.phase_sources import lamont_positions
            fixes = lamont_positions()
            if key in fixes:
                assert xy == fixes[key][0]
                xy = fixes[key][1]
        if slug == "ytt" and key == "T062":
            assert xy == ("37.7", "-3.32")
            xy = ("37.70403", "-3.31676")
        if slug == "ytt" and key == "P01":
            assert xy == ("99.794", "-0.875")
            xy = ("99.79430", "-0.87510")
        if slug == "shikotsu-1":
            from benchmarks.phase_sources import SHIKOTSU_POSITIONS
            if key in SHIKOTSU_POSITIONS:
                before, after = SHIKOTSU_POSITIONS[key]
                assert xy == before
                xy = after
        if slug == "aso-4":
            from benchmarks.phase_sources import ASO_POSITIONS
            if key in ASO_POSITIONS:
                before, after = ASO_POSITIONS[key]
                assert xy == before
                xy = after
        assert all((Decimal(b["Lon"]), Decimal(b["Lat"])) == tuple(map(Decimal, xy)) for b in beds)
        if slug == "shikotsu-1" and key == "S091":
            bed, = beds
            assert endpoints(r) == (300, 420)
            assert endpoints(bed) == endpoints(expanded_rows(slug)[key]) == (300 + 1 + 1, 420 + 1 + 2)
            assert (bed["Phases"], bed["PhaseAttribution"]) == ("Spfa1_package", "ambiguous")
            continue
        if slug == "toya" and key == "T059":
            bed, = beds
            assert r["Kind"] == "upper_limit" and Decimal(r["Limit_cm"]) == 5
            assert bed["Kind"] == "measurement" and bed["Thickness"] == "1"
            assert "Sase et al." in bed["Reference"]
            continue
        if slug == "aso-4" and key in {"ASO-LEGACY-042", "ASO-LEGACY-063"}:
            bed, = beds
            revised = expanded_rows(slug)[key]
            if key == "ASO-LEGACY-042":
                assert Decimal(r["Thickness"]) == 10
                assert revised["Thickness"] == bed["Thickness"] == "9"
            else:
                assert Decimal(r["Thickness"]) == 2
                assert revised["Kind"] == bed["Kind"] == "upper_limit"
                assert revised["Limit_cm"] == bed["Limit_cm"] == "25"
                assert bed["SectionCompleteness"] == "partial"
            continue
        if slug == "aso-4" and key == "ASO-LEGACY-054":
            bed, = beds
            assert endpoints(expanded_rows(slug)[key]) == endpoints(bed) == (6, 6)
            assert "U1436A" in bed["Site"] and "56–58" in bed["Reference"]
            assert bed["PhaseAttribution"] == "unknown"
            continue
        if slug == "aso-4" and key == "ASO-LEGACY-002":
            bed, = beds
            assert Decimal(r["Thickness"]) == 9
            assert endpoints(expanded_rows(slug)[key]) == endpoints(bed) == (9, 10)
            continue
        if slug == "aso-4" and key == "ASO-LEGACY-018":
            bed, = beds
            assert r["Kind"] == "measurement" and Decimal(r["Thickness"]) == 4
            assert (bed["Kind"], bed["Limit_cm"], bed["SectionCompleteness"]) == ("lower_limit", "4", "partial")
            continue
        if slug == "ytt" and key in {"T031", "T035", "T038", "X010"}:
            bed, = beds
            assert endpoints(bed) == endpoints(expanded_rows(slug)[key])
            assert endpoints(bed) == {"T031": (12, 17), "T035": (3, 4), "T038": (7, 9), "X010": (0, 4)}[key]
            assert endpoints(r)[1] == {"T031": 12, "T035": 3, "T038": 9, "X010": 15}[key]
            continue
        if slug == "ytt" and key in {"T023", "N006"}:
            bed, = beds
            assert bed["Lower_cm"] == r["Thickness"] and bed["Kind"] == "interval"
            assert endpoints(bed) == endpoints(expanded_rows(slug)[key])
            continue
        if slug == "ytt" and key in {"P13", "T028"}:
            # A regional interval spans two drilled holes. Each has its own local log.
            a, = beds
            b, = groups[{"P13": "K09", "T028": "K07"}[key]]
            assert (a["Lon"], a["Lat"]) != (b["Lon"], b["Lat"])
            assert endpoints(r) == (min(endpoints(a)[0], endpoints(b)[0]),
                                    max(endpoints(a)[1], endpoints(b)[1]))
            continue
        if key == "S136" and slug == "shikotsu-1":
            # The GSJ estimate follows the general column. Loc. 53 also
            # has a direct field value and a detailed tephra section.
            bed, = beds
            assert r["Kind"] == bed["Kind"] == "measurement"
            assert Decimal(r["Thickness"]) == 520
            assert expanded_rows(slug)[key]["Thickness"] == bed["Thickness"] == "265"
            assert "FY1998" in bed["Reference"]
            continue
        if key == "S060" and slug == "shikotsu-1":
            # WS-7-1, p. 27 labels Spfa-1 >6 m under the flow unit.
            bed, = beds
            assert (bed["Kind"], bed["ThicknessCompleteness"]) == ("lower_limit", "minimum")
            assert Decimal(bed["Limit_cm"]) == Decimal(r["Thickness"]) == 600
            continue
        if key == "OPP-B1" and slug == "shikotsu-1":
            continue  # revised against Figs. 8–9 below
        if slug == "tajogaite-2021" and key.startswith("R"):
            assert sum(Decimal(b["Thickness"]) for b in beds) == Decimal(r["Limit_cm"])
            assert {b["SectionCompleteness"] for b in beds} == {"partial"}
            continue
        bed, = beds
        assert bed["Kind"] == r["Kind"]
        for name in ("Thickness", "Limit_cm", "Lower_cm", "Upper_cm"):
            assert Decimal(bed[name] or 0) == Decimal(r[name] or 0)


def test_joetsu_and_shimokita_horizons():
    aso = sections("aso-4")
    ash, = aso["KAM-M-2"]
    assert endpoints(ash) == endpoints(expanded_rows("aso-4")["KAM-M-2"]) == (5, 5)
    assert ash["SectionCompleteness"] == "complete" and "9.50–9.55" in ash["Reference"]
    kabuto, = beds_with_current_origin("aso-4", "audits/Aso-4/occurrence-review/mizuho.csv")
    assert aso["MIURA95-3"] == [kabuto]
    assert endpoints(kabuto) == endpoints(expanded_rows("aso-4")["MIURA95-3"]) == (2, 2)
    assert endpoints(aso["HOK-SHIBETSU"][0]) == (10, 15)
    bt22, = aso["BIWA-BT22"]
    assert (bt22["Lon"], bt22["Lat"], bt22["Limit_cm"]) == ("136.0509918", "35.2481940", "2")
    for key, cm in (("AS10042", "130"), ("TK2751", "38")):
        bed, = aso[key]
        assert (bed["Phases"], bed["Thickness"], bed["SectionCompleteness"]) == ("4X", cm, "partial")
        assert expanded_rows("aso-4")[key]["Limit_cm"] == cm
    assert aso["SHIROUMA-IS87"][0]["Thickness"] == "3"
    assert expanded_rows("aso-4")["ASO-LEGACY-018"]["Limit_cm"] == "4"
    whole = {f"ASO-LEGACY-{n:03d}" for n in (7, 13, 16, 25, 26, 27, 32, 33, 37, 38, 39, 40, 41, 44)}
    for key in whole | {"OKINAWA-CSH1", "IODP-U1422D", "IODP-U1423B"}:
        bed, = aso[key]
        assert (bed["SectionCompleteness"], bed["PhaseAttribution"]) == ("complete", "unknown")
    assert endpoints(aso["ASO-LEGACY-030"][0]) == (2, 3)
    assert aso["ASO-LEGACY-030"][0]["Lon"] == "143.331925"
    for key, limit in (("MD179-3296", "6"), ("MD179-3312", "1.5")):
        bed, = aso[key]
        assert (bed["Kind"], bed["Limit_cm"]) == ("upper_limit", limit)
    assert aso["ASO-LEGACY-029"][0]["Thickness"] == "5.5"
    shari = read(DATA / "audits/Aso-4/occurrence-review/shari.csv")
    for key, lower, upper in (("HOK-S88-N", "10", "3"), ("HOK-S88-T", "9", "4")):
        assert aso[key] == [r for r in shari if r["SectionID"] == key]
        assert [(r["Phases"], r["Thickness"]) for r in aso[key]] == [("Aso-4l", lower), ("Aso-4u", upper)]
        assert expanded_rows("aso-4")[key]["Thickness"] == "13"
    toya = sections("toya")
    for row in read(DATA / "audits/toya/bansei.csv"):
        assert toya[row["SectionID"]] == [row]
    assert toya["H19-1"][0]["Thickness"] == "6"
    assert endpoints(toya["SJ93-01"][0]) == (8, 23)
    assert toya["BT1"][0]["SectionCompleteness"] == "complete"
    survey = expanded_rows("toya")
    assert toya.keys() == survey.keys()
    for key, limit in zip(("1-2", "1-3", "1-6", "M-1", "M-3"), (20, 50, 17, 10, 5), strict=True):
        site = "KAM-" + key
        ash, = toya[site]
        assert ash["Kind"] == survey[site]["Kind"] == "upper_limit"
        assert ash["Limit_cm"] == survey[site]["Limit_cm"] == str(limit)
    for site, cm in (("HKTO-04", 10), ("HKTO-05", 10), ("HKTO-06", 30)):
        assert endpoints(toya[site][0]) == endpoints(survey[site]) == (cm, cm)
    for field in read(DATA / "audits/toya/ottomo.csv"):
        key = field["EvidenceID"]
        assert toya[key] == [field]
        assert endpoints(field) == endpoints(survey[key])
    assert endpoints(survey["T059"]) == (1, 1)
    assert endpoints(survey["G98-OT"]) == (4, 7)
    for key, bounds in (("OS19-B", (70, 120)), ("ST99-07", (10, 10))):
        assert bounds == endpoints(toya[key][0]) == endpoints(survey[key])
    for field in read(DATA / "audits/toya/ichinohe.csv"):
        key = field["Candidate"]
        bed, = toya[key]
        assert (bed["Lon"], bed["Lat"]) == (field["Lon"], field["Lat"])
        assert endpoints(bed) == endpoints(survey[key]) == endpoints(field)
    assert endpoints(toya["SJ87-02"][0]) == (10, 10)
    assert endpoints(toya["IC18-TA1"][0]) == (3, 10)
    logs = read(DATA / "audits/toya/onodai.csv")
    assert len(logs) == 10
    for r in logs:
        key = r["Candidate"]
        if r["Decision"] not in {"accept", "refine"}:
            assert key not in toya and key not in survey
            continue
        bed, = toya[key]
        assert (bed["Lon"], bed["Lat"]) == (r["Lon"], r["Lat"])
        assert endpoints(bed) == endpoints(survey[key]) == (int(r["Lower_cm"]), int(r["Upper_cm"]))
    assert endpoints(toya["HK96-18"][0]) == (6, 11)
    assert endpoints(toya["HK96-22"][0]) == (3, 13)
    higashino, = toya["T040"]
    assert (higashino["Lon"], higashino["Lat"], higashino["Thickness"]) == ("139.9583", "40.6633", "12")
    assert higashino["SequenceScope"] == "undifferentiated_distal"
    for key, bounds in (("NH01-02", (0, 9)), ("NH01-03", (5, 13)), ("NH01-04", (6, 14)),
                        ("NH01-05", (0, 9)), ("N00-03", (7, 14))):
        ash, = toya[key]
        assert endpoints(ash) == endpoints(survey[key]) == bounds
        assert ash["PhaseAttribution"] == ("unknown" if key == "N00-03" else "ambiguous")
    assert endpoints(survey["O91-D"]) == (15, 20)
    assert toya["K04-02"][0]["Thickness"] == "9"
    for key, interval in (("N08-E", (20, 36)), ("W08-01", (7, 13)), ("W08-02", (4, 11)),
                          ("W08-03", (6, 12)), ("W08-06", (10, 17))):
        ash, = toya[key]
        assert endpoints(ash) == interval
        assert (ash["SequenceScope"], ash["SectionCompleteness"]) == ("undifferentiated_distal", "complete")
    assert endpoints(toya["MI18-01"][0]) == (6, 11)
    assert all(survey[k]["Thickness"] == "10" for k in ("MI18-08", "MI18-10"))
    assert (survey["MI18-11"]["Kind"], survey["MI18-11"]["Limit_cm"]) == ("upper_limit", "14")
    for key, depth in (("G18-03", "2"), ("G18-04", "1"), ("G18-05", "1"), ("G18-14", "1")):
        bed, = toya[key]
        assert (bed["Phases"], bed["Thickness"], bed["SectionCompleteness"]) == ("U1", depth, "partial")
        assert survey[key]["Kind"] == "lower_limit" and survey[key]["Limit_cm"] == depth
    assert survey["G18-18"]["Thickness"] == "15" and survey["K10-C1"]["Thickness"] == "10"
    for key in ("T004", "T007", "T026", "G18-18"):
        bed, = toya[key]
        assert bed["SequenceScope"] == "phase_subset"
        assert bed["PhaseAttribution"] == "ambiguous" and "|" in bed["Phases"]
    assert toya["T054"][0]["Thickness"] == "6.5"
    assert [endpoints(toya[f"OH74-{n:02}"][0]) for n in (3, 6, 8)] == [(11, 22), (8, 18), (4, 15)]
    assert "OH74-04" not in toya  # Y95-S represents this log.
    core, = toya["AM21-R4"]
    assert (core["Phases"], core["Thickness"], core["SectionCompleteness"]) == ("U3_ash", "10", "partial")
    assert expanded_rows("toya")["AM21-R4"]["Limit_cm"] == "10"
    for key, kind, amount in (("T017", "upper_limit", "10"), ("T034", "measurement", "3")):
        bed, = toya[key]
        assert (bed["SectionCompleteness"], bed["Kind"], bed["Thickness"] or bed["Limit_cm"]) == (
            "partial", kind, amount)
    assert endpoints(toya["T050"][0]) == (14, 22)
    shiomi, = sections("shikotsu-1")["S073"]
    assert (shiomi["Phases"], shiomi["PhaseAttribution"], shiomi["Limit_cm"]) == (
        "Spfa1_package", "certain", "100")
    assert shiomi["SectionCompleteness"] == "partial"
    bibi, = sections("shikotsu-1")["S074"]
    assert (bibi["Phases"], bibi["PhaseAttribution"], bibi["Limit_cm"]) == ("Spfa1_package", "certain", "300")
    g2, = sections("shikotsu-1")["S201"]
    assert endpoints(g2) == (4, 7 + 4 + 13)
    assert g2["SectionCompleteness"] == "partial"


def test_opoppu_uses_one_column_and_keeps_the_other_logs_separate():
    groups = sections("shikotsu-1")
    assert [(b["Phases"], b["Thickness"]) for b in groups["OPP-B1"]] == [
        ("B1a", "10"), ("B1b", "220"), ("B1c", "70"), ("B2d", "60")]
    assert [r["Thickness"] for r in groups["OPP-A"]] == ["20", "10"]
    assert groups["OPP-F"][0]["Thickness"] == "30"
    survey = {r["EvidenceID"]: r for r in read(DATA / TABLES["shikotsu-1"]["reported_file"])}
    fumonke, = groups["IRG-2020"]
    assert (fumonke["Lon"], fumonke["Lat"]) == ("141.781666667", "42.777222222")
    assert (fumonke["Phases"], fumonke["SectionCompleteness"]) == ("Spfa1_package", "partial")
    assert (survey["IRG-2020"]["Kind"], survey["IRG-2020"]["Limit_cm"]) == ("lower_limit", "140")
    assert endpoints(survey["N00-02"]) == (17, 24)  # Excludes Kt-1.
    route, = groups["TI00-12"]
    assert (route["Kind"], route["Limit_cm"], route["SectionCompleteness"]) == ("lower_limit", "20", "partial")
    assert set(survey) == set(groups) - {"OPP-A", "OPP-F", "GUIDE-3", "Y10-04", "A9"}
    ceiling, = groups["A9"]
    assert (ceiling["Kind"], ceiling["Limit_cm"], ceiling["SectionCompleteness"]) == ("upper_limit", "244", "partial")
    for key, depth in (("A11", "400"), ("A13", "50")):
        bed, = groups[key]
        assert (bed["Phases"], bed["SectionCompleteness"]) == ("Spfa1_package", "complete")
        assert (survey[key]["Kind"], survey[key]["Thickness"]) == ("measurement", depth)
    assert (survey["A12"]["Kind"], survey["A12"]["Limit_cm"]) == ("lower_limit", "200")
    assert (survey["N18-05"]["Kind"], survey["N18-05"]["Limit_cm"]) == ("upper_limit", "25")
    lens, = groups["Y10-04"]
    assert (lens["Limit_cm"], lens["SectionCompleteness"]) == ("10", "partial")
    assert endpoints(survey["S202"]) == (8, 10)
    assert all(groups[k][0]["PhaseAttribution"] == "ambiguous" for k in ("S202", "N18-05", "Y10-04"))
    for site, cm in {199: 35, 170: 250, 233: 400, 171: 140, 188: 240, 299: 220, 298: 260, 229: 80}.items():
        bed, = groups[f"C80-{site}"]
        assert (bed["Phases"], bed["Thickness"], bed["SectionCompleteness"]) == ("Spfa1_package", str(cm), "complete")
    open_top, = groups["C80-312"]
    assert (open_top["Kind"], open_top["Limit_cm"], open_top["SectionCompleteness"]) == ("lower_limit", "150", "partial")
    a2, = groups["GUIDE-3"]
    assert (a2["Phases"], a2["SectionCompleteness"]) == ("A2a_fall+A2b_fall", "partial")
    assert a2["Kind"] == "upper_limit" and a2["Limit_cm"] == "10"
    for key in ("MD179-3296-14-044", "MD179-3299-14-135", "MD179-3304-08-139.1"):
        bed, = groups[key]
        assert bed["Phases"] == "pumice_fall|coignimbrite_ash|pumice_fall+coignimbrite_ash"
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("phase_subset", "ambiguous")
    assert survey["OPP-B1"]["Limit_cm"] == "360"
    assert endpoints(survey["S201"]) == (4, 24)
    assert survey["S060"]["Limit_cm"] == "600"
    assert (survey["K83-KR"]["Lower_cm"], survey["K83-KR"]["Upper_cm"]) == ("230", "250")
    assert survey["K83-SZ"]["Thickness"] == "670"
    pit = groups["H01-GZ"]
    assert [r["Phases"] for r in pit] == [f"Spfa1_L{i}" for i in range(5, 0, -1)]
    assert [r["Thickness"] or r["Limit_cm"] for r in pit] == ["30", "150", "130", "90", "90"]
    assert (survey["H01-GZ"]["Kind"], survey["H01-GZ"]["Limit_cm"]) == ("lower_limit", "490")


def test_tajogaite_road_and_conflicting_roof_log():
    groups = sections("tajogaite-2021")
    assert [b["Thickness"] for b in groups["R13"]] == ["20", "8", "16", "26"]
    assert sum(1 for rows in groups.values() if rows[0]["SectionCompleteness"] == "complete") == 265
    assert tuple(map(sum, zip(*map(endpoints, groups["DSLP-6"])))) == (61, 62)
    survey = {r["EvidenceID"]: r for r in read(DATA / TABLES["tajogaite-2021"]["reported_file"])}
    assert len(survey) == 286 and {"DSLP-6", "LP68"}.isdisjoint(survey)
    assert [(r["Phases"], r["Thickness"]) for r in groups["DSLP-7"]] == [("below_D", "6.5"), ("above_D", "18")]
    assert all(r["SectionCompleteness"] == "partial" for r in groups["DSLP-7"])
    assert (survey["DSLP-7"]["Kind"], survey["DSLP-7"]["Limit_cm"]) == ("lower_limit", "24.5")
    assert survey["DSLP-18"]["Limit_cm"] == "60"
    assert survey["LM"]["Thickness"] == "100"
    assert endpoints(survey["LP5"]) == (Decimal("73.10"), Decimal("73.97"))


def test_hongo_and_the_unresolved_ho_i_contact():
    groups = sections("fuji-1707")
    assert [(r["Phases"], r["Thickness"]) for r in groups["HO-072"]] == [
        ("A|A+B", "0.2"), ("post_basal", "1.8")]
    for r in groups["HO-072"]:
        assert (r["Lon"], r["Lat"]) == ("139.76354327", "35.70977285")
        assert r["PhaseAttribution"] == "ambiguous"
    tat, = groups["TAT15-II"]
    assert (tat["Limit_cm"], tat["Kind"], tat["SectionCompleteness"]) == ("42", "lower_limit", "partial")
    assert {r["SectionCompleteness"] for r in groups["HO-072"]} == {"complete"}
    assert groups["HO-060"][0]["SectionCompleteness"] == "partial"
    for key in ("020418-3", "020804-2", "020804-5"):
        row, = groups["GS732-" + key]
        assert (row["Phases"], row["PhaseAttribution"]) == ("A|B|A+B", "ambiguous")
        assert row["SectionCompleteness"] == "partial"


def test_ytt_hole_register_and_contact_ranges():
    def decimal_degrees(source):
        degrees, *minutes = map(Decimal, source.split())
        return degrees + sum(minutes, Decimal(0)) / 60

    groups = sections("ytt")
    unit2, marine, previous, *_ = TABLES["ytt"]["previous_inputs"]
    old = {r["EvidenceID"]: r for r in read(DATA / previous["reported_file"])}
    current = expanded_rows("ytt")
    stations = read(DATA / "audits/YTT/marine-stations.csv")
    baseline = {r["EvidenceID"]: r for r in read(DATA / marine["reported_file"])}
    assert old.keys() == baseline.keys()
    prior = {r["EvidenceID"]: r for r in read(DATA / unit2["reported_file"])}
    assert all(prior[k] == v for k, v in baseline.items())
    contacts = {k: dict(prior[k], Kind="interval", Thickness="", Lower_cm=prior[k]["Thickness"], Upper_cm=v)
                for k, v in (("T023", "7.5"), ("N006", "23.5"))}
    expected = dict(prior, **contacts, P01=dict(prior["P01"], Lon="99.79430", Lat="-0.87510"),
                    T062=dict(prior["T062"], Lon="37.70403", Lat="-3.31676"))
    logs = read(DATA / "audits/YTT/lamont.csv")
    assert len({r["EvidenceID"] for r in logs}) == 28
    for core in logs:
        k = core["EvidenceID"]
        if k == "X011":
            assert k not in current and k not in groups and core["Lat"] == "3.75666667"
            continue
        assert (core["Prior_Lon"], core["Prior_Lat"]) == (prior[k]["Lon"], prior[k]["Lat"])
        for axis, column in (("lon", "Lon"), ("lat", "Lat")):
            if column == "Lon" and k in {"T030", "P10"}:
                assert core[column] == prior[k][column]
                continue
            degrees, minutes = map(Decimal, core["Log_" + axis].split())
            value = degrees + minutes.copy_sign(degrees) / 60
            assert abs(value - Decimal(core[column])) <= Decimal("0.000000005")
        expected[k] = dict(prior[k], Lon=core["Lon"], Lat=core["Lat"])
        if core["Split_top_cm"]:
            width = int(core["Split_base_cm"]) - int(core["Split_top_cm"])
            if k == "X010":
                expected[k]["Limit_cm"] = str(width)
            else:
                lo, hi = sorted((width, int(prior[k]["Thickness"])))
                expected[k].update(Kind="interval", Thickness="", Lower_cm=str(lo), Upper_cm=str(hi))
    assert current["T038"]["Lat"] == "2.94333333" and current["T040"]["Lat"] == "0.86166667"
    assert current == expected
    chala, = groups["T062"]
    assert "DCH-CHL16-1B-21H-2" in chala["Reference"] and "ICDP5061EH43001" in chala["Reference"]
    assert chala["Thickness"] == current["T062"]["Thickness"] == "0.03"
    assert current.keys() - old.keys() == {"BN26-1", "BN26-2"}
    for key in current.keys() - old.keys():
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["Phases"], bed["PhaseAttribution"]) == (
            "single_phase", "Unit2_ash", "certain")
        assert (bed["Kind"], bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == (
            "measurement", "complete", "partial")
        assert current[key]["Kind"] == "lower_limit" and current[key]["Limit_cm"] == bed["Thickness"] == "5"
    moved = {k for k, v in baseline.items() if (v["Lat"], v["Lon"]) != (old[k]["Lat"], old[k]["Lon"])}
    assert len(moved) == 15 and moved == {v["record_id"] for v in stations}
    for position in stations:
        bed, = groups[position["record_id"]]
        assert position["position_doi"] in bed["Reference"]
        for column, field in (("Lat", "latitude"), ("Lon", "longitude")):
            source = decimal_degrees(position[field + "_source"])
            assert abs(source - Decimal(bed[column])) <= Decimal("0.000000005")
    assert endpoints(groups["T021"][0]) == (45 - 40, 44 - 38)
    assert endpoints(groups["P14"][0]) == (59 - 46, 59 - 45)
    assert all(groups[k][0]["SectionCompleteness"] == "partial" for k in ("T027", "T028", "P13", "P14"))


def test_revisited_marine_and_terrace_logs():
    groups = sections("ytt")
    for key in ("T018", "T021", "T023", "T026", "T027", "T028", "N005", "N006",
                "N004", "K01", "K05", "K06", "K07"):
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "ambiguous")
    for key, cm in (("X002", "20"), ("T010", "2")):
        bed, = groups[key]
        assert (bed["SectionCompleteness"], bed["Thickness"]) == ("partial", cm)
    japan = sections("shikotsu-1")
    for key in ("S198", "S213"):
        bed, = japan[key]
        assert bed["PhaseAttribution"] == "ambiguous" and len(bed["Phases"].split("|")) == 3
    aso = sections("aso-4")
    for number, bounds in (("02", (0, 9)), ("03", (7, 14)), ("05", (0, 9))):
        bed, = aso["NH01-" + number]
        assert endpoints(bed) == bounds
    assert "NH01-04" not in aso


def test_ytt_companion_recoveries_are_not_extra_regional_stations():
    groups = sections("ytt")
    regional = expanded_rows("ytt")
    assert groups.keys() - regional.keys() == {
        "N004", "U1443D", "K01", "K04", "K05", "K06", "K07", "K09", "T024"}
    assert endpoints(groups["K04"][0]) == (5, Decimal("5.5"))
    assert groups["T024"][0]["Thickness"] == "6"
    assert all(groups[k][0]["SectionCompleteness"] == "partial" for k in ("K04", "T024"))
    positions = read(DATA / "audits/YTT/core-positions.csv") + read(DATA / "audits/YTT/companion-353.csv")
    assert len({r["hole"] for r in positions}) == len(positions) == 11
    for r in positions:
        row, = groups[r["SectionID"]]
        assert r["regional_id"] in regional
        assert row["SequenceScope"] == "undifferentiated_distal"
        assert r["position_doi"] in row["Reference"]
        for column, field in (("Lat", "latitude"), ("Lon", "longitude")):
            deg, minutes = r[field][:-2].split("°")
            value = Decimal(deg) + Decimal(minutes) / 60
            assert abs(Decimal(row[column]) - value) <= Decimal("0.000000005")
    for key, cm in (("N004", "19"), ("K05", "11"), ("K06", "20")):
        row, = groups[key]
        assert (row["Kind"], row["Limit_cm"], row["SectionCompleteness"]) == ("lower_limit", cm, "partial")
    assert endpoints(groups["T028"][0]) == (19, 42)
    assert endpoints(groups["K07"][0]) == (34, 50)
    assert endpoints(groups["K01"][0]) == (5, 6)
    assert groups["U1443D"][0]["Thickness"] == str(150 - 140 + 12)
    assert groups["P13"][0]["Thickness"] == "23"
    assert groups["K09"][0]["Thickness"] == "14"


def test_helens_preserved_beds():
    slug = "mount-st-helens-1980"
    editions = [item for item in TABLES[slug]["previous_inputs"] if item.get("reported_file")]
    prior = read(DATA / editions[7]["reported_file"])
    current = expanded_rows(slug)
    # The historical editions use the later workbook's whole-mm values.
    # Only the Ritzville reference and precision changed. Test the original
    # tenths against Table 2 in the Cutler resurvey check below.
    ritzville = {f"MSH-NAC-R{i:02d}" for i in range(1, 8)}
    for count, edition in zip((274, 273, 271, 269, 217, 216, 213), editions[:7], strict=True):
        earlier = read(DATA / edition["reported_file"])
        for now, then in zip(list(current.values())[:count], earlier, strict=True):
            if then["EvidenceID"] in ritzville:
                assert "Cutler et al. (2020)" in then["Reference"]
                assert "Cutler et al. (2018), Table 2" in now["Reference"]
                assert round(Decimal(now["Limit_cm"]) * 10) == Decimal(then["Limit_cm"]) * 10
                then = dict(then, Limit_cm=now["Limit_cm"], Reference=now["Reference"])
            assert now == then
    assert len(prior) == 206 and all(current[r["EvidenceID"]] == r for r in prior)
    groups = sections(slug)
    for suffix, mm in {"3166": "20", "3167": "5", "3168": "0.25", "3180": "5", "3186": "7"}.items():
        key = "MSH-UA" + suffix
        bed, = groups[key]
        assert bed["SectionCompleteness"] == "partial" and bed["Kind"] == "lower_limit"
        assert Decimal(current[key]["Limit_cm"]) == Decimal(bed["Limit_cm"]) == Decimal(mm) / 10
    assert groups["MSH-UA3180"][0]["Phases"] == "A3"
    for key, mm in (("MSH-SK83-GP", "9.5"), ("MSH-SK83-BB", "6.4")):
        bed, = groups[key]
        assert Decimal(bed["Thickness"]) == Decimal(current[key]["Thickness"]) == Decimal(mm) / 10
        assert bed["SequenceScope"] == "undifferentiated_distal" and bed["SectionCompleteness"] == "complete"
    external = read(DATA / "audits/mount-st-helens-1980/reinspection/ritzville-external.csv")
    for field in external:
        key = "MSH-G81-" + field["field"]
        if field["field"] in {"B", "C", "F"}:
            assert key not in current
            continue
        assert not field["inside_screen"]
        bed, = groups[key]
        assert bed["Kind"] == "lower_limit" and bed["SectionCompleteness"] == "partial"
        assert (bed["Lon"], bed["Lat"]) == (field["longitude"], field["latitude"])
        assert Decimal(current[key]["Limit_cm"]) * 10 == Decimal(field["observed_mm"])
    for suffix in ("JD1", "JD10", "JD14", "JD17", "JD21", "TB12", "UA3166", "UA3167", "UA3168", "UA3186"):
        bed, = groups["MSH-" + suffix]
        assert bed["Phases"] == "undifferentiated" and bed["PhaseAttribution"] == "ambiguous"
    for key in ("MSH-MORTON", "MSH-MOSSYROCK"):
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "ambiguous")
    skille = read(DATA / "sources/mount-st-helens-1980/reinspection/skille-1983.csv")
    for key, place in (("MSH-SK83-CL", "Chatcolet Lake"), ("MSH-SK83-HL", "Hidden Lake")):
        bed, = groups[key]
        lake, = (r for r in skille if r["place"] == place and r["site_type"] == "deep")
        assert lake["overburden_mm_autumn_1982"] == "12.7"
        assert Decimal(bed["Limit_cm"]) == Decimal(current[key]["Limit_cm"]) == Decimal(lake["ash_mm_autumn_1982"]) / 10
        assert (bed["Kind"], bed["SequenceScope"], bed["SectionCompleteness"]) == (
            "lower_limit", "undifferentiated_distal", "partial")
    assert groups["MSH-SK83-HL"][0]["Lon"] != groups["MSH-SK83-CL"][0]["Lon"]
    for lake, side in (("GP", "W"), ("HL", "E")):
        deep, = groups["MSH-SK83-" + lake]
        shallow, = groups["MSH-SK83-" + lake + side]
        assert (shallow["Kind"], shallow["Limit_cm"], shallow["SectionCompleteness"]) == (
            "lower_limit", "0.63", "partial")
        assert (float(deep["Lon"]) < float(shallow["Lon"])) == (side == "E")
    pits = read(DATA / "audits/mount-st-helens-1980/heard.csv")
    selected = {r["accepted_id"] for r in pits if r["decision"] == "conditional_minimum"}
    assert {k for k in current if k.startswith("MSH-H12-")} == selected
    assert {k for k in groups if k.startswith("MSH-H12-")} == selected
    for pit in pits:
        if pit["accepted_id"] not in selected:
            assert not pit["accepted_id"] and not any(pit["pit"] in r["Site"] for r in current.values())
            continue
        bed, = groups[pit["accepted_id"]]
        top, base = map(int, pit["depth_cm"].split("-"))
        assert (bed["Lon"], bed["Lat"]) == (pit["longitude"], pit["latitude"])
        assert (bed["Kind"], bed["SectionCompleteness"], bed["PhaseAttribution"]) == (
            "lower_limit", "partial", "unknown")
        assert bed["Limit_cm"] == pit["ash_cm"] == current[pit["accepted_id"]]["Limit_cm"] == str(abs(base - top))
    for key, inches in (("MSH-ST13A1", "2.5"), ("MSH-ST14A2", "3.75"), ("MSH-PF80", "6")):
        pumice, = groups[key]
        assert (pumice["Phases"], pumice["PhaseAttribution"], pumice["SectionCompleteness"]) == (
            "B", "ambiguous", "partial")
        assert Decimal(pumice["Thickness"]) == Decimal(current[key]["Limit_cm"]) == Decimal(inches) * Decimal("2.54")
    for suffix, kind, field, cm in (("S", "measurement", "Thickness", "1"),
                                    ("NE", "upper_limit", "Limit_cm", "0.01")):
        key = "MSH-BC87-" + suffix
        bed, = groups[key]
        assert bed["SequenceScope"] == "undifferentiated_distal"
        assert bed["Kind"] == current[key]["Kind"] == kind
        assert bed[field] == current[key][field] == cm


def test_may_1980_cooperative_observer_ash_depths():
    from fractions import Fraction

    slug = "mount-st-helens-1980"
    groups = sections(slug)
    survey = expanded_rows(slug)
    ledger = read(DATA / "audits" / slug / "coop.csv")
    accepted = [r for r in ledger if r["Decision"] in ("include", "phase only")]
    assert len({r["EvidenceID"] for r in accepted}) == len(accepted)
    assert {k for k in groups if k.startswith("MSH-COOP-")} == {r["EvidenceID"] for r in accepted}
    for r in accepted:
        key = "MSH-COOP-" + r["COOPID"]
        bed, = groups[key]
        assert bed["EvidenceID"] == key == r["EvidenceID"]
        assert bed["PhaseAttribution"] == "unknown"
        assert (bed["Lon"], bed["Lat"]) == (r["Lon"], r["Lat"])
        assert len(r["PDF_SHA256"]) == len(r["HOMR_SHA256"]) == 64
        assert r["DocumentURL"] in bed["Reference"]
        if r["Kind"] == "lower_limit":
            assert (key, r["Decision"], r["UnitBasis"], r["Inches"]) == ("MSH-COOP-245735", "include", "mass transfer", "")
            assert (bed["ThicknessCompleteness"], bed["SectionCompleteness"]) == ("minimum", "partial")
            assert bed["Kind"] == survey[key]["Kind"] == "lower_limit"
            assert bed["Limit_cm"] == survey[key]["Limit_cm"] == r["Limit_cm"] == "0.1"
            continue
        whole = r["Decision"] == "include"
        assert (key in survey) == whole == (bed["SectionCompleteness"] == "complete")
        values = [sum(Fraction(x) for x in part.split()) for part in r["Inches"].split("–")]
        fields = ["Thickness"] if len(values) == 1 else ["Lower_cm", "Upper_cm"]
        for field, inches in zip(fields, values):
            assert float(bed[field]) == pytest.approx(2.54 * float(inches), abs=1e-9)
            if whole:
                assert survey[key][field] == bed[field]
    assert "MSH-COOP-246635" not in survey
    assert survey["MSH-COOP-246640"]["Thickness"] == "0.0254"
    assert endpoints(survey["MSH-COOP-455608"]) == (Decimal("7.62"), Decimal("12.7"))


def test_airport_reports_keep_one_interim_depth_per_station():
    from fractions import Fraction
    stations = read(DATA / "audits/mount-st-helens-1980/hourly.csv")
    groups = sections("mount-st-helens-1980")
    survey = expanded_rows("mount-st-helens-1980")
    used = [r for r in stations if r["Decision"] == "include"]
    assert len(used) == len({r["Station"] for r in used}) == 7
    assert {r["ICAO"] for r in used if r["UnitBasis"] == "inferred"} == {"KYKM", "KSKA"}
    for r in used:
        key = "MSH-ISD-" + r["Station"]
        bed, = groups[key]
        assert bed["EvidenceID"] == r["EvidenceID"] == key
        assert len(r["JSON_SHA256"]) == len(r["HOMR_SHA256"]) == 64
        assert bed["Kind"] == survey[key]["Kind"] == "lower_limit"
        assert bed["Limit_cm"] == survey[key]["Limit_cm"] == r["Limit_cm"]
        assert Fraction(r["Limit_cm"]) == Fraction(r["Inches"]) * Fraction("2.54")
        assert (bed["Lon"], bed["Lat"]) == (r["Lon"], r["Lat"])
        assert (bed["SectionCompleteness"], bed["ThicknessCompleteness"]) == ("partial", "minimum")
        assert bed["PhaseAttribution"] == "unknown"


def test_ishikari_open_profiles_and_provisional_correlations():
    for slug, key, value in (("shikotsu-1", "H10-54", "75"), ("toya", "H10-31", "20")):
        bed, = sections(slug)[key]
        assert (bed["SectionCompleteness"], bed["ThicknessCompleteness"]) == ("partial", "minimum")
        assert bed["Limit_cm"] == expanded_rows(slug)[key]["Limit_cm"] == value
    toya = sections("toya")
    for key in ("MID-1", "MID-2", "MID-3", "MID-4", "H10-61", "H10-31"):
        row, = toya[key]
        assert (row["Phases"], row["SequenceScope"], row["PhaseAttribution"]) == (
            "U2_ash|U5_U6_ash", "phase_subset", "ambiguous")
    for key in ("S130", "S144"):
        row, = sections("shikotsu-1")[key]
        assert (row["Phases"], row["PhaseAttribution"]) == ("Spfa1_package", "ambiguous")


def test_cutler_resurvey_keeps_positive_preserved_sites_once():
    from benchmarks.helens_airfall import BOOK_HASH, FOLDER, sheet

    slug = "mount-st-helens-1980"
    groups = sections(slug)
    current = expanded_rows(slug)
    book = dict(sheet(FOLDER / "Cutler-thickness.xlsx", 1, expected_sha256=BOOK_HASH))
    ledger = read(DATA / "audits" / slug / "cutler-sites.csv")
    assert [int(r["Row"]) for r in ledger] == list(range(2, 88))
    selected = {r["SectionID"] for r in ledger if r["Decision"] == "add"}
    assert len(selected) == 52 and set(list(current)[217:269]) == selected
    # Cutler et al. (2018), Table 2 gives tenths of a millimetre for Ritzville.
    ritzville = {f"R{i:02d}": Decimal(mm) for i, mm in enumerate(
        ("32.3", "43.7", "39.3", "35.7", "33.7", "20.7", "31.0"), 1)}
    for r in ledger:
        src = book[int(r["Row"])]
        assert (src["A"], src["B"], src["C"]) == (r["Site"], r["Team"], r["Year"])
        if not Decimal(src["F"]) or src["A"].startswith("GP") or src["A"] in {"UA 3172", "UA 3173"}:
            assert not r["SectionID"]
            continue
        key = r["SectionID"]
        bed, = groups[key]
        assert (bed["Site"], bed["Kind"], bed["SectionCompleteness"]) == (src["A"], "lower_limit", "partial")
        assert (bed["Lon"], bed["Lat"]) == (f'{float(src["E"]):.6f}', f'{float(src["D"]):.6f}')
        assert Decimal(current[key]["Limit_cm"]) == Decimal(bed["Limit_cm"])
        mm = Decimal(bed["Limit_cm"]) * 10
        if src["A"] in ritzville:
            assert mm == ritzville[src["A"]]
            assert round(mm) == Decimal(src["F"])
            assert "2018), Table 2" in bed["Reference"]
        else:
            assert abs(mm - Decimal(src["F"])) < Decimal("0.000005")
        if key in selected:
            assert bed["SequenceScope"] == "undifferentiated_distal"
            assert bed["PhaseAttribution"] == ("ambiguous" if src["B"] == "MSB" else "unknown")


def test_bounded_distal_beds_and_interim_ash():
    groups = sections("ytt")
    for key in ("T006", "T007"):
        b, = groups[key]
        assert (b["SectionCompleteness"], b["SequenceScope"]) == ("complete", "undifferentiated_distal")
    assert groups["P03"][0]["SectionCompleteness"] == "partial"
    groups = sections("reventador-2002")
    ledger = read(DATA / "audits/reventador-2002/localities.csv")
    assert groups.keys() == {r["accepted_id"] for r in ledger if r["accepted_id"]}
    assert {"S4", "S5"}.isdisjoint(groups)
    assert all(len({b["SectionCompleteness"] for b in beds}) == 1 for beds in groups.values())
    assert {k for k, beds in groups.items() if beds[0]["SectionCompleteness"] == "partial"} == (
        {f"S{i}" for i in range(1, 48) if i not in (4, 5)} | {"SEQU"})
    assert "20% of the uncompacted thickness" in groups["S31"][0]["Reference"]
    assert "5 November" in groups["S50"][0]["Reference"] and "6 November" in groups["S50"][0]["Reference"]
    for number in range(37, 48):
        bed, = groups[f"S{number}"]
        assert "5 November" in bed["Reference"]
        assert (bed["Phases"], bed["SequenceScope"]) == ("interim", "phase_subset")
    assert groups["S48"][0]["SequenceScope"] == "undifferentiated_distal"
    for key in ("S14", "S15"):
        assert endpoints(groups[key][0]) == (0, Decimal("0.05"))


def test_hudson_ho_repeated_drives_and_top_contacts():
    slug = "hudson-ho"
    case = TABLES[slug]
    folder = DATA / "audits" / slug
    audit = json.loads((DATA / case["audit"]).read_text())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    groups = sections(slug)
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert read(DATA / case["file"]) == list(survey.values())
    assert len(groups) == len(survey) == len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 11
    ledger = read(folder / "ledger.csv")
    assert groups.keys() == survey.keys() == {r["SectionID"] for r in ledger}
    for record in ledger:
        key = record["SectionID"]
        bed, = groups[key]
        assert all(bed[k] == v for k, v in survey[key].items())
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "undifferentiated", "undifferentiated_distal", "unknown")
        assert bed["ThicknessCompleteness"] == QUALIFIERS[bed["Kind"]]
        assert bed["SectionCompleteness"] == record["SectionCompleteness"]
        assert record["contact_basis"].strip()
        if key == "LLT0115A":
            assert record["record_cm"] == "19-23" and endpoints(bed) == (19, 23)
        else:
            assert record["record_cm"] == bed["Thickness"]
    assert int(survey["MPOLLUX"]["Thickness"]) == 1151 - 1109
    assert (survey["PC1103E"]["Lon"], survey["PC1103E"]["Lat"]) == ("-71.718888000", "-45.574722000")
    assert groups["PC1106A"][0]["SectionCompleteness"] == "partial"
    assert groups["PC1105B"][0]["SectionCompleteness"] == "complete"
    drives = read(folder / "drives.csv")
    principal = {r["core"]: r for r in drives if r["decision"] == "principal"}
    assert len(drives) == 17 and len(principal) == 7
    assert principal.keys() == {r["station_representative"] for r in drives}
    assert principal.keys() == survey.keys() - {"CAST01", "LS0604A", "MPOLLUX", "LLT0115A"}
    assert all(survey[k]["Thickness"] == r["Ho_cm"] for k, r in principal.items())
    assert [(r["core"], r["span_cm"], r["Ho_cm"]) for r in drives
            if r["span_cm"] and r["span_cm"] != r["Ho_cm"]] == [("PC1105B", "12", "18")]
    assert Decimal(survey["CAST01"]["Thickness"]) == (Decimal("9.17") - Decimal("8.58")) * 100
    assert survey["LS0604A"]["Thickness"] == "2"
    assert len(read(folder / "analyses.csv")) == 62
    assert {r["SectionID"] for r in read(folder / "positions.csv")} == principal.keys()


def test_mentolat_men1_local_totals_and_distal_beds():
    slug = "mentolat-men1"
    case = TABLES[slug]
    audit = json.loads((DATA / case["audit"]).read_text())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    ledger = read(DATA / Path(case["audit"]).parent / "ledger.csv")
    groups = sections(slug)
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert read(DATA / case["file"]) == list(survey.values())
    assert len(ledger) == len(groups) == len({(r["Lon"], r["Lat"]) for r in ledger}) == 17
    assert groups.keys() == survey.keys() == {r["SectionID"] for r in ledger}
    for entry in ledger:
        key = entry["SectionID"]
        bed, = groups[key]
        assert all(bed[k] == v for k, v in survey[key].items())
        assert (bed["Lon"], bed["Lat"]) == (entry["Lon"], entry["Lat"])
        assert bed["SectionCompleteness"] == entry["SectionCompleteness"]
        assert entry["contact_basis"].strip()
        assert bed["ThicknessCompleteness"] == QUALIFIERS[bed["Kind"]]
        if key in {"T-03", "T-36"}:
            assert (bed["Phases"], bed["SequenceScope"]) == ("ALL", "cumulative_all")
        else:
            assert (bed["Phases"], bed["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")
        if bed["Kind"] == "measurement":
            assert bed["Thickness"] == entry["record_cm"]
    assert {k: bed["SectionCompleteness"] for k, (bed,) in groups.items()} == {
        k: "partial" if k == "PC0901A" else "complete" for k in survey}
    assert {r["SectionID"] for r in ledger if "Infer " in r["contact_basis"]} == {
        "LS0604A", "PC0901A", "PC0904A", "PC14-01-11-14", "PC14-01-25-30", "PC14-02-06-10"}
    assert [survey[k]["Thickness"] for k in ("T-03", "T-36", "LLM0115B", "LJU0115B")] == ["18", "15", "1", "0.5"]
    assert float(survey["T-36"]["Lat"]) == pytest.approx(-(45 + 23.7 / 60))
    assert float(survey["T-36"]["Lon"]) == pytest.approx(-(72 + 29 / 60))
    assert [r["record_cm"] for r in ledger if r["source"] == "S16"] == [
        "4", "2-3", "3", "2", "2", "2", "1", "1", "2"]
    assert endpoints(survey["PC0902A"]) == (630 - 628, 3)
    marine, diffuse = survey["MD07-3117"], survey["LS0604A"]
    assert (marine["Kind"], marine["Lower_cm"], marine["Upper_cm"]) == ("interval", "7", "9")
    assert (diffuse["Kind"], diffuse["Limit_cm"]) == ("upper_limit", "5")
    assert marine["Thickness"] == diffuse["Thickness"] == ""


def test_kolumbo_casts_and_fall_interval_below_ignimbrite():
    slug = "kolumbo-1650"
    case = TABLES[slug]
    audit = json.loads((DATA / case["audit"]).read_bytes())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    tsv = (DATA / "sources/minoan/pangaea_937486.tsv").read_text(encoding="utf-8")
    casts = defaultdict(list)
    for row in csv.DictReader(tsv.split("*/\n")[1].splitlines(), delimiter="\t"):
        casts[row["Event"]].append(row)
    stations = read((DATA / case["audit"]).parent / "stations.csv")
    assert len(stations) == len({s["Event"] for s in stations}) == 60
    assert {s["Event"] for s in stations if int(s["TableRows"])} == casts.keys()
    groups = sections(slug)
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    fitted = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    assert len(groups) == 13 and groups.keys() == survey.keys() == fitted.keys()
    assert len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 13
    assert groups.keys() == {s["EvidenceID"] for s in stations if s["EvidenceID"]} | {"U1592A"}
    ash, = groups["U1592A"]
    assert ash["Thickness"] == survey["U1592A"]["Thickness"] == fitted["U1592A"]["Thickness"] == "6"
    assert ash["SectionCompleteness"] == "complete" and "Table S4" in ash["Reference"]
    excluded = set()
    for station in stations:
        event = station["Event"]
        assert len(casts[event]) == int(station["TableRows"])
        layers = [r for r in casts[event] if r["Eruption"].startswith("Kolumbo")]
        if not layers:
            assert not station["EvidenceID"] and not station["Sample"]
            continue
        assert station["Basis"] and station["Glass"]
        assert station["Sample"] == " | ".join(r["Sample label"] + " " + r["Eruption"] for r in layers)
        assert station["Source_cm"] == " | ".join(r["Thick [cm]"] or "blank" for r in layers)
        if not station["EvidenceID"]:
            excluded.add(event)
            continue
        key = "P" + event.split("_")[1].zfill(4)
        assert key == station["EvidenceID"]
        bed, = groups[key]
        assert all(bed[k] == v for k, v in survey[key].items())
        assert (bed["Phases"], bed["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")
        assert bed["SectionCompleteness"] == station["SectionCompleteness"] == (
            "partial" if key in {"P07-1", "P16-2"} else "complete")
        if key == "P16-2":
            ig, layer = layers
            assert (ig["Eruption"], ig["Thick [cm]"]) == ("Kolumbo IG", "79.0")
            assert layer["Eruption"] == "Kolumbo Fall" and not layer["Thick [cm]"]
            assert (bed["Kind"], bed["Thickness"], bed["Limit_cm"]) == ("lower_limit", "", "31")
            assert fitted[key]["Reported_lower_limit_cm"] == "31"
        else:
            layer, = layers
            assert bed["Kind"] == "measurement" and Decimal(bed["Thickness"]) == Decimal(layer["Thick [cm]"])
        assert (bed["Lon"], bed["Lat"]) == (layer["Longitude"], layer["Latitude"])
        assert layer["Sample label"] in station["Glass"]
        cm = 100 * (Decimal(layer["Depth bot [m]"]) - Decimal(layer["Depth top [m]"]))
        assert cm == Decimal(bed["Thickness"] or bed["Limit_cm"]) == Decimal(fitted[key]["Thickness"]) > 0
    assert excluded == {"POS513_12-1", "POS513_26-1", "POS513_57-1", "POS513_58-2"}


def test_cape_tripiti_pumice_catcher_and_distal_beds():
    slug = "cape-tripiti"
    case = TABLES[slug]
    audit = json.loads((DATA / case["audit"]).read_bytes())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    tsv = (DATA / "sources/minoan/pangaea_937486.tsv").read_text(encoding="utf-8")
    source = list(csv.DictReader(tsv.split("*/\n")[1].splitlines(), delimiter="\t"))
    ledger = read((DATA / case["audit"]).parent / "stations.csv")
    stations = {s["Event"]: s for s in ledger}
    assert len(stations) == len(ledger) == 60
    assert {s["Event"] for s in ledger if int(s["TableRows"])} == {r["Event"] for r in source}
    layers = [r for r in source if r["Eruption"] == "CapeTripiti"]
    assert len(layers) == 7
    assert {s["Event"] for s in ledger if s["Sample"]} == {r["Event"] for r in layers}
    groups = sections(slug)
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    fitted = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    assert len(groups) == 9 and groups.keys() == survey.keys() == fitted.keys()
    assert len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 9
    assert int(survey["U1600A"]["Thickness"]) == 128 - 105
    assert "Tentative CA5" in survey["U1600A"]["Reference"]
    assert groups.keys() == {"SAN15-39", "KL49", "U1600A"} | {s["EvidenceID"] for s in ledger if s["EvidenceID"]}
    for key, (bed,) in groups.items():
        assert all(bed[k] == v for k, v in survey[key].items())
        assert bed["Kind"] == "measurement" and bed["Thickness"] == fitted[key]["Thickness"]
        assert bed["SectionCompleteness"] == ("partial" if key in {"P20-1", "SAN15-39"} else "complete")
        if key == "SAN15-39":
            assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == ("CTP", "single_phase", "certain")
        else:
            assert (bed["Phases"], bed["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")
    for r in layers:
        station = stations[r["Event"]]
        assert station["Sample"] == r["Sample label"] + " CapeTripiti"
        assert station["Source_cm"] == r["Thick [cm]"] and r["Sample label"] in station["Glass"]
        key = station["EvidenceID"]
        if r["Event"] == "POS513_41-1":
            assert not key and "pod" in station["Glass"]
            continue
        assert key == "P" + r["Event"].split("_")[1]
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"]) == (r["Longitude"], r["Latitude"])
        assert station["SectionCompleteness"] == bed["SectionCompleteness"]
        cm = Decimal(bed["Thickness"])
        assert cm == Decimal(r["Thick [cm]"]) > 0
        if key == "P20-1":
            assert r["Sample label"] == "20_CC" and cm == 2
            assert not r["Depth top [m]"] and not r["Depth bot [m]"]
        else:
            assert cm == 100 * (Decimal(r["Depth bot [m]"]) - Decimal(r["Depth top [m]"]))
    # Wulf et al. (2020), Table S1-1 (1 m) and Table 2 (depths in cm).
    for key, cm, lon, lat in [
        ("SAN15-39", 100, 25 + 20/60 + 38.04/3600, 36 + 24/60 + 50.44/3600),
        ("KL49", 249 - 242, 25 + 33/60 + 51.6/3600, 36 + 8/60 + 46.2/3600),
    ]:
        bed, = groups[key]
        assert Decimal(bed["Thickness"]) == cm
        assert (bed["Lon"], bed["Lat"]) == (f"{lon:.8f}", f"{lat:.8f}")


def test_belbashani_revised_stratigraphy_and_same_section_sums():
    slug = "belbashani"
    case = TABLES[slug]
    audit = DATA / case["audit"]
    for path, digest in json.loads(audit.read_bytes())["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    ledger = read(audit.parent / "stations.csv")
    logs = {int(s["Log2024"]): s for s in ledger if s["Log2024"]}
    assert logs.keys() == set(range(1, 19))
    assert sorted(int(s["Location2025"]) for s in ledger if s["Location2025"]) == list(range(1, 28))
    assert len(ledger) == 18 + 27 - 9
    assert {n: int(s["Location2025"]) for n, s in logs.items() if s["Location2025"]} == {
        1: 1, 2: 2, 3: 3, 5: 6, 6: 7, 7: 11, 8: 17, 9: 16, 11: 19,
    }
    groups = sections(slug)
    reported = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    fitted = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    # Old quarry PSK-19/21 is Ulukışla. Never stack it on the new PSK-261 log.
    assert logs[2]["PSK2025"] == "19/21" and not logs[2]["SectionID"]
    assert logs[11]["PSK2025"] == "261"
    assert reported.keys() == fitted.keys() == groups.keys() == {f"BP{n:02d}" for n in logs if n != 2}
    assert len({(r["Lon"], r["Lat"]) for r in reported.values()}) == 17
    for n, station in logs.items():
        if station["Location2025"]:
            assert station["Lon2024"] == station["Lon2025"]
            assert abs(Decimal(station["Lat2024"]) - Decimal(station["Lat2025"])) <= Decimal("0.000005")
        if n == 2:
            continue
        key = station["SectionID"]
        row = reported[key]
        assert (row["Lon"], row["Lat"]) == (station["Lon2024"], station["Lat2024"])
        partial = n in (1, 9, 10, 14, 15, 16)
        status = "partial" if partial else "complete"
        assert {p["SectionCompleteness"] for p in groups[key]} == {status}
        assert (row["Kind"] == "lower_limit") == partial
        if n in (5, 6, 11):
            assert [p["Phases"] for p in groups[key]] == ["B1p", "B1a"] + (["B2"] if n == 11 else [])
        else:
            assert len(groups[key]) == 1
        if n in (3, 11):
            lo, hi = (200, 230) if n == 3 else (1000 + 20 + 40 + 100, 1160 + 30 + 120 + 80)
            for r in (row, fitted[key]):
                assert (r["Kind"], r["Lower_cm"], r["Upper_cm"]) == ("interval", str(lo), str(hi))
        else:
            total = Decimal(station["Table_m"]) * 100 + (20 if n in (5, 6) else 0)
            assert total == Decimal(row["Limit_cm"] or row["Thickness"]) == Decimal(fitted[key]["Thickness"])
    assert reported["BP11"]["Beds_cm"] == "1000+20+140-370"
    assert [(p["Lower_cm"], p["Upper_cm"]) for p in groups["BP11"] if p["Phases"] == "B2"] == [("140", "370")]


@pytest.mark.parametrize("slug,width,sample", [
    ("upper-scoriae-2", 147 - 127, 281),
    ("upper-scoriae-1", 42 - 35, 325),
    ("middle-pumice", 58 - 54, 337),
    ("cape-thera", (150 - 134) + 23, 372),
])
def test_anafi_discrete_beds(slug, width, sample):
    case = TABLES[slug]
    bed, = sections(slug)["U1592A"]
    for key in ("reported_file", "file"):
        row, = (r for r in read(DATA / case[key]) if r["EvidenceID"] == "U1592A")
        assert all(bed[k] == v for k, v in row.items() if k != "Reported_lower_limit_cm")
    assert float(bed["Lat"]) == pytest.approx(36 + 33.9358 / 60, abs=5e-9)
    assert float(bed["Lon"]) == pytest.approx(25 + 45.6784 / 60, abs=5e-9)
    assert (bed["Kind"], bed["Thickness"]) == ("measurement", str(width))
    assert (bed["SequenceScope"], bed["Phases"]) == ("undifferentiated_distal", "undifferentiated")
    assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"
    assert f"S2 1592A row {sample}" in bed["Reference"]


def test_upper_scoriae_2_rim_and_cored_fallout():
    slug = "upper-scoriae-2"
    case = TABLES[slug]
    folder = (DATA / case["audit"]).parent
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    fits = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    groups = sections(slug)
    assert len(groups) == 27 and groups.keys() == survey.keys() == fits.keys()
    assert len({(r["Lon"], r["Lat"]) for r in survey.values()}) == 27
    for key, span in (("U1593A", 112 - 96), ("U1593B", 121 - 120)):
        bed, = groups[key]
        assert bed["SectionCompleteness"] == "partial"
        assert bed["Kind"] == "lower_limit" and bed["Phases"] == "undifferentiated"
        assert bed["Limit_cm"] == fits[key]["Thickness"] == fits[key]["Reported_lower_limit_cm"] == str(span)
    marks = read(folder / "marks.csv")
    assert [r["Mark"] for r in marks] == [f"D{i:02d}" for i in range(1, 17)]
    assert [int(r["Read_cm"]) for r in marks] == [
        25, 30, 40, 60, 84, 75, 60, 38, 41, 30, 30, 27, 20, 15, 31, 16,
    ]
    for i, mark in enumerate(marks, 1):
        key = mark["EvidenceID"]
        bed, = groups[key]
        assert (bed["Phases"], bed["SequenceScope"]) == ("US2-A", "single_phase")
        assert mark["Recheck_cm"] == mark["Read_cm"]
        assert bed["SectionCompleteness"] == ("partial" if i >= 6 else "complete")
        if i == 5:  # Cape Skaros, tabulated section within registration uncertainty
            assert key == "SAN15-27" and "D05" not in groups and bed["Thickness"] == "50"
            assert (bed["Lon"], bed["Lat"]) == ("25.41847778", "36.43243056")
        else:
            assert key == mark["Mark"]
            assert (bed["Lon"], bed["Lat"]) == (mark["Lon"], mark["Lat"])
            assert bed["Limit_cm" if i >= 6 else "Thickness"] == mark["Read_cm"] == fits[key]["Thickness"]

    text = (DATA / "sources/minoan/pangaea_937486.tsv").read_text(encoding="utf-8")
    source = list(csv.DictReader(text.split("*/\n")[1].splitlines(), delimiter="\t"))
    ledger = read(folder / "stations.csv")
    stations = {r["Event"]: r for r in ledger if r["Sample"]}
    assert len(ledger) == 60 and sum(int(r["TableRows"]) for r in ledger) == len(source)
    layers = [r for r in source if re.fullmatch(r"Upper *Scoriae? *2", r["Eruption"], re.I)]
    assert len(layers) == len(stations) == 7
    assert set(groups) == {r["EvidenceID"] for r in marks + list(stations.values())} | {"KL49", "U1592A", "U1593A", "U1593B"}
    for layer in layers:
        record = stations[layer["Event"]]
        key = record["EvidenceID"]
        station, cast = layer["Event"].split("_")[1].split("-")
        assert key == f"P{int(station):02d}-{cast}"
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"]) == (layer["Longitude"], layer["Latitude"])
        assert layer["Sample label"] in record["Glass"]
        assert record["Source_cm"] == layer["Thick [cm]"]
        span = 100 * (Decimal(layer["Depth bot [m]"]) - Decimal(layer["Depth top [m]"]))
        if key == "P09-1":
            assert Decimal(bed["Lower_cm"]) == span == 12
            assert Decimal(bed["Upper_cm"]) == Decimal(record["Source_cm"]) == 13
            assert fits[key]["Kind"] == "interval"
        elif key == "P27-1":
            assert record["Source_cm"] == ">5.0" and bed["Kind"] == "lower_limit"
            assert bed["Limit_cm"] == fits[key]["Thickness"] == "5"
        else:
            assert Decimal(bed["Thickness"]) == Decimal(record["Source_cm"]) == span
    assert Decimal(survey["KL49"]["Thickness"]) == Decimal("663.5") - 660
    for key, (bed,) in groups.items():
        assert all(bed[k] == v for k, v in survey[key].items())
        if key.startswith("P") or key == "KL49":
            assert (bed["Phases"], bed["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")
            assert bed["SectionCompleteness"] == ("partial" if key in {"KL49", "P27-1"} else "complete")


def test_mazama_section_104_discards_only_the_disturbed_cap():
    rows = {b["Phases"]: b for b in sections("mazama")["Y1990-A104"]}
    assert {k: v["Thickness"] for k, v in rows.items()} == {"LPU": "4", "DAB": "0.5", "UPU": ""}
    assert rows["UPU"]["Limit_cm"] == "30"
    assert rows["UPU"]["Kind"] == "lower_limit"
    assert {r["SectionCompleteness"] for r in rows.values()} == {"partial"}


def test_pirehueico_f_is_one_undivided_fall_at_the_paired_field_locality():
    bed, = sections("mocho-pirehueico")["MC5-F"]
    assert (bed["Thickness"], bed["Phases"], bed["PhaseAttribution"]) == ("20", "MC5_bulk", "unknown")
    assert (Decimal(bed["Lon"]), Decimal(bed["Lat"])) == (Decimal("-71.895392"), Decimal("-39.853387"))
    assert "MC9-F" not in sections("mocho-huilo")


def test_sunset_crater_samples_have_no_invented_depths():
    groups = sections("sunset-crater-1085")
    samples = read(DATA / "audits/sunset-crater-1085/sampled-units.csv")
    keys = {(r["SectionID"], r["Unit"]) for r in samples}
    assert len(keys) == len(samples) == 28
    assert len({key for key, _ in keys} & groups.keys()) == 21
    assert {key for key, _ in keys} - groups.keys() == {"T16", "T43"}
    for key, unit in keys:
        for bed in groups.get(key, []):
            assert bed["SectionCompleteness"] == "partial"
            assert unit not in bed["Phases"].split("+")


def test_minoan_contacts_and_mode_qualifiers():
    groups = sections("minoan")
    assert [(b["Phases"], b["Thickness"]) for b in groups["D26-175"]] == [("A", "8"), ("CIA", "54")]
    assert all(b["ThicknessCompleteness"] == b["SectionCompleteness"] == "complete"
               and b["PhaseAttribution"] == "ambiguous" for b in groups["D26-175"])
    for key in ("D26-130", "K23-052", "D26-075"):
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "ambiguous")
    vema, = groups["K23-059"]
    assert (vema["Phases"], vema["Limit_cm"], vema["SectionCompleteness"]) == ("CIA|A+CIA", "59", "partial")


def test_mediterranean_core_logs_preserve_locations_and_interval_totals():
    positions = {}
    for slug, count in (("campanian-ignimbrite", 27), ("minoan", 4)):
        case = TABLES[slug]
        archive, = (e for e in case["previous_inputs"] if e.get("phase_baseline"))
        ledger = read((DATA / case["audit"]).with_name("marine-stations.csv"))
        shifts = {r["id"]: r for r in ledger}
        assert len(shifts) == len(ledger) == count
        for table, field in (("reported_file", "EvidenceID"), ("phases_file", "SectionID")):
            seen = set()
            current = read(DATA / case[table])
            if slug == "campanian-ignimbrite":
                editions = {e["file"]: e for e in case["previous_inputs"]}
                ohrid = read(DATA / editions["replay/campanian-ignimbrite-pre-aegean398-fitting.csv"][table])
                marine = read(DATA / editions["replay/campanian-ignimbrite-pre-ohrid-fitting.csv"][table])
                # The Italian station replay is checked separately. Compare every other
                # row in sequence, including the seafloor navigation amendments.
                rosi = read(DATA / "audits/Campanian-Ignimbrite/occurrence-review/rosi.csv")
                italy = {r["SectionID"] for r in rosi if r["Decision"] in {"add", "revise", "replace"}}
                italy |= {"S2-" + r["Marti_S2"] for r in rosi if r["Decision"] == "retire"}
                assert len(italy) == 13
                current = [r for r in current if r[field] not in italy]
                previous_ohrid = ohrid
                ohrid = [r for r in ohrid if r[field] not in italy]
                stations = read(DATA / "audits/Campanian-Ignimbrite/occurrence-review/field-20261229/stations.csv")
                revised = {r["EvidenceID"] for r in stations if r["prior_kind"]}
                extra = [r["EvidenceID"] for r in stations if not r["prior_kind"]]
                # Compare the two earlier surveys by physical section. Y-5 at
                # RC9-189 now has two entries in the register, one in the survey.
                if table == "phases_file":
                    companion = current.pop()
                    assert companion["SectionID"] == "ODP-964B"
                    assert endpoints(companion) == (1, Decimal("3.5"))
                    assert companion["SectionCompleteness"] == "partial"
                    assert companion["Lon"] != next(r["Lon"] for r in current if r[field] == "ODP-964A")
                    assert "ODP-964B" not in expanded_rows(slug)
                # Verify each revised navigation fix on every disjoint bed,
                # then undo only that correction for the historical comparison.
                headers = read((DATA / case["audit"]).with_name("vema.csv"))
                fixes = {r["EvidenceID"]: r for r in headers}
                assert len(fixes) == len(headers) == 14
                affected = [row for row in current if row[field] in fixes]
                assert {r[field] for r in affected} == fixes.keys()
                for row in affected:
                    fix = fixes[row[field]]
                    assert (row["Lon"], row["Lat"]) == (fix["Lon"], fix["Lat"])
                    assert row["Reference"].endswith(fix["Citation_suffix"])
                    row.update(Lon=fix["Prior_Lon"], Lat=fix["Prior_Lat"],
                               Reference=row["Reference"].removesuffix(fix["Citation_suffix"]))
                vema = current[-1]
                assert (vema[field], vema["Lon"], vema["Lat"], vema["Thickness"]) == (
                    "SH80-V10-64", "24.1", "34.383", "4")
                tail = ["U1598A", "U1599A", *extra, vema[field]]
                assert [r[field] for r in current[-len(tail):]] == tail
                earlier = current[:-len(tail)]
                if table == "phases_file":
                    contact_keys = {"T1-" + name for name in CI_CONTACTS}
                    for key in contact_keys:
                        old_beds = [r for r in ohrid if r[field] == key]
                        new_beds = [r for r in earlier if r[field] == key]
                        for beds in (old_beds, new_beds):
                            assert {(r["Lon"], r["Lat"]) for r in beds} == {
                                (old_beds[0]["Lon"], old_beds[0]["Lat"])}
                            assert {r["SectionCompleteness"] for r in beds} == {"complete"}
                        assert sum(Decimal(r["Thickness"]) for r in old_beds) == sum(
                            Decimal(r["Thickness"]) for r in new_beds)
                    earlier = [r for r in earlier if r[field] not in contact_keys]
                    ohrid_compare = [r for r in ohrid if r[field] not in contact_keys]
                else:
                    ohrid_compare = ohrid
                for before, after in zip(ohrid_compare, earlier, strict=True):
                    key = before[field]
                    if table == "phases_file" and key in {"ENG-RC9-179", "ENG-RC9-181", "ENG-V14-132"}:
                        assert after == dict(before, PhaseAttribution="ambiguous", Reference=after["Reference"])
                        assert "Fig. 5b" in after["Reference"]
                        continue
                    if key not in revised:
                        assert before == after
                        continue
                    allowed = {"Reference", "Lon", "Lat"}
                    if key == "S2-Romania1":
                        allowed = {"Reference", "Kind", "Limit_cm", "Lower_cm", "Upper_cm", "ThicknessCompleteness"}
                        assert endpoints(after) == (10, 30)
                    assert {k for k in before if before[k] != after[k]} <= allowed
                for station in stations:
                    point, = (r for r in current if r[field] == station["EvidenceID"])
                    assert (point["Lon"], point["Lat"], point["Kind"]) == (
                        station["lon"], station["lat"], station["kind"])
                current = previous_ohrid
                cores = {"OH-Co1200", "OH-Co1201"}
                assert [r for r in current if r[field] not in cores] == [
                    r for r in marine if r[field] != "OH-NE"]
                assert {r[field]: r["Thickness"] for r in current if r[field] in cores} == {
                    "OH-Co1200": "35", "OH-Co1201": "16"}
                current = marine
            if slug == "minoan":
                overlay = next(x for x in case["previous_inputs"] if "pre-aegean" in x["file"])
                before_pulses = next(x for x in case["previous_inputs"] if "pre-pulse-overlay" in x["file"])
                current = read(DATA / overlay[table])
                marine = read(DATA / before_pulses[table])
                if table == "reported_file":
                    assert current[:-1] == marine and current[-1]["EvidenceID"] == "EV-S36"
                else:
                    for before, after in zip(marine, current, strict=True):
                        if after["SectionID"] == "EV-S36":
                            assert before["SectionID"] == after["EvidenceID"]
                            assert {k for k in after if before[k] != after[k]} <= {
                                "SectionID", "Lon", "Lat", "Site", "Reference"}
                        else:
                            assert before == after
                current = marine
            for orig, row in zip(read(DATA / archive[table]), current, strict=True):
                key = row[field]
                if (slug == "campanian-ignimbrite" and table == "phases_file"
                        and key in {"T1-" + name for name in CI_MODE_CONFLICTS}):
                    assert orig["PhaseAttribution"] == "unknown"
                    orig = dict(orig, PhaseAttribution="ambiguous")
                if key not in shifts:
                    assert orig == row
                    continue
                seen.add(key)
                r = shifts[key]
                assert (orig["Lon"], orig["Lat"]) == (r["old_longitude"], r["old_latitude"])
                assert (row["Lon"], row["Lat"]) == (r["longitude"], r["latitude"])
                ref = "Reference" if "Reference" in row else "Refs"
                assert row == dict(orig, Lon=r["longitude"], Lat=r["latitude"],
                                   **{ref: orig[ref] + " | Position from " + r["source"] + "."})
            assert seen == shifts.keys()
        for row in read(DATA / case["reported_file"]):
            site = row["Site"].split(" (")[0]
            if site.startswith(("TR17", "V10-")):
                xy = (Decimal(row["Lon"]), Decimal(row["Lat"]))
                assert positions.setdefault(site, xy) == xy
        for r in ledger:
            if r["latitude_d"]:
                for c in ("latitude", "longitude"):
                    deg = Decimal(r[c + "_d"]) + Decimal(r[c + "_min"]) / 60
                    assert abs(Decimal(r[c]) - deg) <= Decimal("5e-9")
    assert positions["V10-49"] == (Decimal("26.83666667"), Decimal("36.08333333"))
    for slug, key in (("minoan", "K23-056"), ("campanian-ignimbrite", "ENG-V10-49")):
        core, = sections(slug)[key]
        assert (core["Lon"], core["Lat"]) == ("26.83666667", "36.08333333")
    assert positions["V10-58"] == (Decimal("26.3"), Decimal("35.67166667"))


def test_kurile_lake_ko_sections_and_lake_register():
    slug = "kurile-lake-ko"
    case = TABLES[slug]
    folder = (DATA / case["audit"]).parent
    groups = sections(slug)
    survey = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    fits = {r["EvidenceID"]: r for r in read(DATA / case["file"])}
    assert len(groups) == 84 and len(survey) == 67 and fits.keys() == survey.keys()
    for station, cm in (("98KAM2.1", "6"), ("115M-96-2", "10")):
        bed, = groups[station]
        assert (bed["Phases"], bed["PhaseAttribution"]) == ("undifferentiated", "ambiguous")
        assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"
        assert bed["Thickness"] == survey[station]["Thickness"] == cm
    key = "LV28-43-5"
    assert groups[key][0]["SectionCompleteness"] == "partial"
    assert survey[key]["Limit_cm"] == fits[key]["Reported_lower_limit_cm"] == "3"
    cliff, = read(folder / "shumshu.csv")
    assert int(cliff["Base_cm"]) - int(cliff["Top_cm"]) == 19
    assert (cliff["Lon"], cliff["Lat"]) == ("156.1951500", "50.7201500")
    assert survey["IKIP00-SUM1"]["Thickness"] == cliff["Reported_cm"] == "19"
    ledger = read(folder / "magadan.csv")
    repeats = {r["EvidenceID"] for r in ledger if r["Decision"] == "overlap"}
    assert repeats == {"GOLUBOY", "PRY", "EK4", "ALUT"} and repeats <= survey.keys()
    magadan = {r["EvidenceID"]: r for r in ledger if r["Adopted_cm"]}
    assert set(magadan) == {f"G14-{n:02d}" for n in (1, 4, 6, 8, 9, 10, 12, 13)}
    assert set(magadan) == {key for key in survey if key.startswith("G14-")}
    for key in (*magadan, "IKIP00-SUM1"):
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["SectionCompleteness"]) == ("undifferentiated_distal", "complete")
        for field in ("Lon", "Lat", "Thickness", "Kind", "Limit_cm", "Lower_cm", "Upper_cm"):
            assert bed[field] == survey[key][field] == fits[key][field]
        if key in {"G14-04", "G14-06", "G14-08", "G14-09", "G14-10"}:
            assert bed["Kind"] == "upper_limit"
            assert Decimal(bed["Limit_cm"]) == 100 * Decimal(magadan[key]["Maximum_m"].replace(",", "."))
    assert endpoints(survey["G14-12"]) == (1, Decimal("1.5"))
    assert endpoints(survey["G14-13"]) == (5, 10)
    assert survey["G14-01"]["Thickness"] == "3"
    # Figure 6 gives YA / GA in cm. The first field alone belongs to KO.
    marks = read(folder / "paramushir.csv")
    expected = {"B06": "10/6", "B11": "8/5", "B15": "8/4", "B14": "10/1+",
                "C04": "6/", "B10": "10/3", "E1": "10/", "E2": "9/"}
    assert len(marks) == len(expected)
    assert {m["EvidenceID"] for m in marks} == {"H11-" + code for code in expected}
    for mark in marks:
        key = mark["EvidenceID"]
        assert mark["YA_GA_cm"] == expected[key[4:]]
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
        assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"
        assert not survey[key]["Beds_cm"]
        x, y = float(mark["Fig3_x"]), float(mark["Fig3_y"])
        lon = 155 + 20 / 60 + (x - 464.5 - 0.032 * (y - 35)) / (12 * 204)
        lat = 50 + 20 / 60 - (y - 203.2 + 0.032 * (x - 110)) / (12 * 318.5)
        for row in (bed, survey[key], fits[key]):
            assert row["Thickness"] == mark["YA_cm"] == mark["YA_GA_cm"].split("/")[0]
            assert row["Lon"] == mark["Lon"] == f"{lon:.6f}"
            assert row["Lat"] == mark["Lat"] == f"{lat:.6f}"
    ko, = groups["KBP08-48"]
    assert endpoints(ko) == endpoints(survey["KBP08-48"]) == (7, 11)
    assert (ko["Lon"], ko["Lat"]) == ("154.8185000", "49.4016667")
    assert {k for k, beds in groups.items() if beds[0]["SectionCompleteness"] == "partial"} == {
        "K05", "K07", "Chs-4", "Chs-4a", "LV28-43-5", "LV29-108-4", "LV29-108-5", "LV29-112-2"}
    for key, top, base, lon, lat in [
        ("LV29-108-4", 313, 315, "153.584316667", "52.021850000"),
        ("LV29-112-2", 499, 510, "154.289483333", "50.224950000"),
    ]:
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"]) == (lon, lat)
        assert (bed["SequenceScope"], bed["PhaseAttribution"]) == ("undifferentiated_distal", "unknown")
        assert (bed["Kind"], survey[key]["Limit_cm"], fits[key]["Thickness"]) == (
            "lower_limit", str(base - top), str(base - top))
    thin, = groups["LV29-108-5"]
    assert (thin["Lon"], thin["Lat"]) == ("153.583433333", "52.022166667")
    assert thin["Kind"] == "lower_limit" and "395.5 cm" in thin["Reference"]
    assert Decimal(thin["Limit_cm"]) * 10 == 2
    assert survey["LV29-108-5"]["Limit_cm"] == fits["LV29-108-5"]["Thickness"] == "0.2"
    assert "LV29-106-2" not in groups
    assert len({(r["Lon"], r["Lat"]) for r in survey.values()}) == len(survey)
    marks = read(folder / "marks.csv")
    assert [m["SectionID"] for m in marks] == [f"K{i:02d}" for i in range(1, 12)]
    for mark in marks:
        key = mark["SectionID"]
        beds = groups[key]
        assert [r["Phases"] for r in beds] == [u for u in ("I", "II", "III") if mark[u + "_cm"]]
        assert all(b["SequenceScope"] == "single_phase" for b in beds)
        assert all(b["Lon"] == mark["Lon"] and b["Lat"] == mark["Lat"] for b in beds)
        span = tuple(map(sum, zip(*(endpoints(b) for b in beds))))
        if key in {"K05", "K07"}:
            assert survey[key]["Kind"] == "lower_limit"
            assert span[0] == Decimal(survey[key]["Limit_cm"]) == Decimal(fits[key]["Thickness"])
        else:
            assert span == endpoints(survey[key]) == endpoints(fits[key])
    assert survey["K03"]["Beds_cm"] == "5+40+20"
    assert survey["K05"]["Limit_cm"] == "380"
    assert endpoints(fits["K06"]) == (490, 498)

    pry, = groups["PRY"]
    # The finer log excludes 0.8 cm of silt. Even the remaining ash may include wash-in.
    for row in (pry, survey["PRY"], fits["PRY"]):
        assert row["Kind"] == "upper_limit" and Decimal(row["Limit_cm"]) == 14 - Decimal("0.8")
        assert (row["Lat"], row["Lon"]) == ("61.0271000", "151.7101000")
        assert "10.1017/qua.2022.47" in row["Reference"]
    assert pry["ThicknessCompleteness"] == "upper_limit"
    assert pry["SectionCompleteness"] == "complete" and pry["SequenceScope"] == "undifferentiated_distal"
    for core, cm in {"EK4": "1.5", "E4-5": "2", "Che-5": "2", "ALUT": "2",
                     "GOLUBOY": "12", "JUL": "0.2", "ELGENNYA": "1.3", "SMOR": "0.1"}.items():
        bed, = groups[core]
        assert bed["Thickness"] == cm and bed["SequenceScope"] == "undifferentiated_distal"
        assert (core in fits) == (core != "E4-5")
    assert "CKB-2" not in groups
    assert "Che84" not in groups and "Che84" not in survey
    assert all(groups["E4-5"][0][k] == survey["Gr-13"][k] for k in ("Lat", "Lon"))

    wells = read(folder / "wells.csv")
    assert len(wells) == len({r["Well"] for r in wells}) == 68
    for well in wells:
        key = well["Well"]
        assert (key in survey) == (well["Decision"] == "fit")
        if key not in groups:
            continue
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"]) == (well["Lon"], well["Lat"])
        assert (bed["Phases"], bed["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")
        if key == "Shchya-1":
            assert (well["Core_cm"], well["KO_depth_cm"]) == ("347", "244")
            assert bed["Thickness"] == "0.2" and "10.1111/bor.12316" in bed["Reference"]
            continue
        if key == "Gulb-1":
            assert endpoints(bed) == (Decimal("0.05"), Decimal("0.2"))
            continue
        top, base = map(Decimal, well["KO_depth_cm"].rstrip("?").split("-"))
        if key in {"Chs-4", "Chs-4a"}:
            assert base == Decimal(well["Core_cm"]) and Decimal(bed["Limit_cm"]) == base - top
        elif key == "Gz-1":
            assert endpoints(bed) == (base - Decimal("196.5"), base - top)
        else:
            assert Decimal(bed["Thickness"]) == base - top
    mixed = [r for r in read(folder / "okhotsk.csv") if r["Label"].startswith("K0")]
    assert len(mixed) == 4 and all(r["Station"] not in groups for r in mixed)


def test_vourvoulos_fall_marks_phira_revisit_and_lc21_contacts():
    slug = "vourvoulos"
    case = TABLES[slug]
    groups = sections(slug)
    rows = read(DATA / case["reported_file"])
    assert read(DATA / case["file"]) == rows
    assert len(rows) == len(groups) == len({(r["Lon"], r["Lat"]) for r in rows}) == 30
    for row in rows:
        bed, = groups[row["EvidenceID"]]
        assert all(bed[k] == value for k, value in row.items())
        assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"
        if bed["SectionID"] != "LC21":
            assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
                "V-A", "single_phase", "certain")

    marks = read((DATA / case["audit"]).with_name("marks.csv"))
    assert [int(m["Read_cm"]) for m in marks] == [
        80, 70, 55, 82, 78, 56, 48, 25, 24, 19, 17, 13, 12, 10, 6, 5, 5, 4, 8, 6, 8, 7, 12, 8, 8, 95, 80,
    ]
    for i, mark in enumerate(marks, 1):
        assert mark["EvidenceID"] == mark["Mark"] == f"D{i:02d}"
        bed, = groups[mark["Mark"]]
        assert (bed["Lon"], bed["Lat"], bed["Thickness"]) == (mark["Lon"], mark["Lat"], mark["Read_cm"])

    # Table S1-1 repeats the 1 m quarry bed as SAN16-03a.
    assert "SAN16-03a" not in groups
    for key, lon, lat, cm in [("SAN15-02", "25.43216111", "36.41273056", "100"),
                              ("SAN16-03b", "25.42972222", "36.41877778", "70")]:
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"], bed["Thickness"]) == (lon, lat, cm)
    ash, = groups["LC21"]
    assert (ash["Lon"], ash["Lat"]) == ("26.58000", "35.66000")
    assert Decimal(ash["Thickness"]) == (Decimal("9.709") - Decimal("9.707")) * 100
    assert (ash["Phases"], ash["SequenceScope"], ash["PhaseAttribution"]) == (
        "undifferentiated", "undifferentiated_distal", "unknown")


def test_raluan_scoria_original_labels_and_adelaide_sections():
    case = TABLES["raluan-scoria"]
    groups = sections(case["slug"])
    marks = read((DATA / case["audit"]).with_name("marks.csv"))
    field = read(DATA / case["reported_file"])
    fitted = read(DATA / case["file"])
    assert len(marks) == len(groups) == len({(r["Lon"], r["Lat"]) for r in field}) == 26
    assert [m["First_cm"] for m in marks] == (
        "70 60 580 400 35 9 25 23 10 55 46 15 25 10 15 8 8 20 >5 16 16 17 7 12 8 8".split()
    )
    # The later redraw drops a label and a qualifier. It adds no independent sections.
    assert [(m["Mark"], m["Copy_cm"]) for m in marks if m["Copy_cm"] != m["First_cm"]] == [
        ("R07", ""), ("R19", "5"),
    ]
    assert [(m["Mark"], m["Easting"], m["Northing"]) for m in marks if m["Easting"]] == [
        ("R03", "410050", "9534250"), ("R04", "409900", "9534100"),
    ]
    for mark, row, point in zip(marks, field, fitted, strict=True):
        key = mark["Mark"]
        bed, = groups[key]
        assert key == row["EvidenceID"] == point["EvidenceID"] == bed["EvidenceID"]
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "RS", "single_phase", "certain")
        assert all(bed[k] == v for k, v in row.items())
        assert (bed["Lon"], bed["Lat"]) == (mark["Lon"], mark["Lat"])
        cm = mark["Reread_cm"].lstrip(">")
        assert cm == mark["First_cm"].lstrip(">") == point["Thickness"]
        assert point["Kind"] == "measurement"
        if key in {"R04", "R19"}:
            assert (bed["SectionCompleteness"], bed["ThicknessCompleteness"]) == ("partial", "minimum")
            assert (bed["Kind"], bed["Thickness"], bed["Limit_cm"]) == ("lower_limit", "", cm)
            assert point["Reported_lower_limit_cm"] == cm
        else:
            assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"
            assert (bed["Kind"], bed["Thickness"], point["Reported_lower_limit_cm"]) == ("measurement", cm, "")


def test_rincon_two_distinct_eruptions_at_one_core():
    for slug, unit, cm, coverage in (("cordon-caulle-2011", "T4", "1", "complete"),
                                     ("calbuco-2015", "T5", "2", "partial")):
        key = "D18-TOT90217-" + unit
        bed, = sections(slug)[key]
        assert (bed["Lon"], bed["Lat"]) == ("-71.774066667", "-40.732650000")
        assert bed["SequenceScope"] == "undifferentiated_distal"
        assert bed["SectionCompleteness"] == coverage
        assert bed["Thickness"] == expanded_rows(slug)[key]["Thickness"] == cm


def test_bahia_craft_two_dated_beds():
    six, = sections("cordon-caulle-2011")["L24-PIE1-10422-T6"]
    seven, = sections("calbuco-2015")["L24-PIE1-10422-T7"]
    assert (six["Lon"], six["Lat"]) == (seven["Lon"], seven["Lat"]) == ("-71.629777778", "-40.785500000")
    assert endpoints(six) == (Decimal("3.5"), Decimal("3.5"))
    assert endpoints(seven) == (Decimal("0.3"), 1)
    assert seven["Kind"] == "interval" and "radiograph" in seven["Reference"]


def test_matsumoto_separate_trenches_and_gsj_profiles():
    at, = sections("aira-osumi")["AT-MAT-T1"]
    ka, = sections("kikai-akahoya")["KA-MAT-T5"]
    bunmei = sections("sakurajima-bunmei")
    t6, = bunmei["GSJ-1D-08"]
    other, = bunmei["MAT-17E"]
    assert [v["Thickness"] for v in (at, ka, t6, other)] == ["18", "18", "0.3", "0.2"]
    assert {v["SequenceScope"] for v in (at, ka, t6, other)} == {"undifferentiated_distal"}
    assert {(v["Lon"], v["Lat"], v["SectionCompleteness"]) for v in (at, ka, t6)} == {
        ("131.37349", "31.99062", "complete")}
    assert other["SectionCompleteness"] == "partial"
    survey = {r["EvidenceID"]: r for r in read(DATA / TABLES["sakurajima-bunmei"]["reported_file"])}
    assert "MAT-17E" not in survey and survey["GSJ-1D-08"]["Thickness"] == "0.3"
    assert {k for k, r in survey.items() if "estimate of typical thickness" in r["Reference"]} == {
        "GSJ-1" + key for key in ("A-03", "A-05", "A-08", "D-33", "D-39", "D-44", "D-45")}


def test_itsuki_and_uenohara_excavation_logs():
    aira = sections("aira-osumi")["AT-TAG-H16"]
    assert [(r["Phases"], r["Thickness"]) for r in aira] == [("AT1", "17"), ("A-Tm_fall", "6")]
    assert {r["SectionCompleteness"] for r in aira} == {"partial"}
    total = expanded_rows("aira-osumi")["AT-TAG-H16"]
    assert (total["Kind"], total["Limit_cm"]) == ("lower_limit", "23")

    primary = expanded_rows("sakurajima-satsuma")
    assert "GSJ-1D-26" not in primary
    assert primary["GSJ-1B-12"]["Limit_cm"] == "12"
    assert primary["GSJ-1F-02"]["Thickness"] == "4"
    ka = sections("kikai-akahoya")
    cells = {k: v[0] for k, v in ka.items() if k.startswith("KA-TAG-")}
    assert len(cells) == len({(r["Lon"], r["Lat"]) for r in cells.values()}) == 9
    assert {k: r["Limit_cm"] for k, r in cells.items() if r["Kind"] == "lower_limit"} == {
        "KA-TAG-H16": "17", "KA-TAG-F6": "7", "KA-TAG-G16": "20", "KA-TAG-E8": "20"}
    assert cells["KA-TAG-G14"]["Thickness"] == "24"
    assert endpoints(ka["KA-UEN-E7"][0]) == (21, 23)
    assert not cells.keys() & expanded_rows("kikai-akahoya").keys()


def test_documentary_and_soil_profile_qualifiers():
    akechi, = sections("sakurajima-anei")["T11-15-AK"]
    assert akechi["SectionCompleteness"] == "partial"
    # Convert 6–7 go per 36 square shaku and check the outward rounding.
    for n, bound in zip((6, 7), endpoints(akechi)):
        cm = Decimal("0.0064827") * n * 1000 / (36 * 33)
        assert 0 < (cm - bound if n == 6 else bound - cm) < Decimal("0.01")
    assert endpoints(expanded_rows("sakurajima-anei")["T11-15-AK"]) == endpoints(akechi)
    katmai = sections("novarupta-1912")
    assert [katmai["SWAN-" + code][0]["Thickness"] for code in ("COVI", "THFO", "HAM")] == ["3", "6", "2"]
    mixed, = katmai["SWAN-NAK"]
    assert (mixed["SectionCompleteness"], mixed["Kind"], mixed["Limit_cm"]) == ("complete", "upper_limit", "2")
    cap, = sections("aniakchak-1931-t1")["PR126A-56"]
    assert (cap["PhaseAttribution"], cap["Phases"], cap["Limit_cm"]) == ("ambiguous", "T2|T1+T2", "50")


def test_cotopaxi_layer_5_map_and_transect_crosswalk():
    case = TABLES["cotopaxi-layer-5"]
    groups = sections(case["slug"])
    ledger = read((DATA / case["audit"]).with_name("marks.csv"))
    paired = DATA / "audits" / "cotopaxi"
    prior = {m["figure_id"]: m["cm"] for m in read(paired / "marks.csv") if m["layer"] == "5"}
    assert len(prior) == 25
    assert {m["ID"]: m["Map_cm"] for m in ledger if m["Map_cm"]} == prior
    assert {m["ID"]: m["Repeat_cm"] for m in ledger if m["Repeat_cm"]} == prior
    assert len(ledger) == 28 and {int(m["Fig1a_ID"]) for m in ledger} == set(range(1, 29))
    assert [(m["ID"], m["Table_cm"], m["EvidenceID"]) for m in ledger if not m["Map_cm"]] == [
        ("DW13", "35", "DW13"), ("XW53", "33", "XW53"), ("U01", "", ""),
    ]
    transects = [m for m in ledger if m["Table_cm"]]
    assert len(transects) == 12 and sum(bool(m["Map_cm"]) for m in transects) == 10
    assert {(m["Axis"], Decimal(m["Table_km"]), m["Table_cm"]) for m in transects} == {
        (t["axis"], Decimal(t["km"]), t["cm"]) for t in read(paired / "transects.csv")
    }
    field = read(DATA / case["reported_file"])
    assert field == read(DATA / case["file"])
    assert len(groups) == len(field) == len({(m["Lon"], m["Lat"]) for m in field}) == 27
    for mark, row in zip((m for m in ledger if m["EvidenceID"]), field, strict=True):
        key = row["EvidenceID"]
        bed, = groups[key]
        assert key == mark["ID"] == mark["EvidenceID"]
        assert (row["Lon"], row["Lat"]) == (mark["Lon"], mark["Lat"])
        if mark["Table_cm"] and mark["Map_cm"]:
            assert mark["Table_cm"] == mark["Map_cm"]
        cm = "27.5" if key == "CP001" else mark["Table_cm"] or mark["Map_cm"]
        assert cm == mark["Accepted_cm"] == row["Thickness"]
        assert all(bed[k] == v for k, v in row.items())
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "L5", "single_phase", "certain")
        assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"


def test_cotopaxi_layer_3_whole_beds_and_lithic_only_station():
    case = TABLES["cotopaxi-layer-3"]
    groups = sections(case["slug"])
    ledger = read((DATA / case["audit"]).with_name("marks.csv"))
    paired = read(DATA / "audits" / "cotopaxi" / "marks.csv")
    prior = {m["figure_id"]: m["cm"] for m in paired if m["layer"] == "3"}
    assert len(ledger) == len(prior) == 19
    for column in ("Map_cm", "Repeat_cm", "Accepted_cm"):
        assert {m["ID"]: m[column] for m in ledger} == prior
    assert [m["ID"] for m in ledger if not m["EvidenceID"]] == ["CP013"]
    assert not prior["CP013"] and "CP013" not in groups
    field = read(DATA / case["reported_file"])
    assert field == read(DATA / case["file"])
    assert len(field) == len(groups) == len({(m["Lon"], m["Lat"]) for m in field}) == 18
    for mark, row in zip((m for m in ledger if m["EvidenceID"]), field, strict=True):
        key = row["EvidenceID"]
        bed, = groups[key]
        assert key == mark["ID"] == mark["EvidenceID"]
        assert (row["Lon"], row["Lat"]) == (mark["Lon"], mark["Lat"])
        assert row["Thickness"] == prior[key]
        assert all(bed[k] == v for k, v in row.items())
        assert (bed["Phases"], bed["SequenceScope"], bed["PhaseAttribution"]) == (
            "ALL", "cumulative_all", "certain")
        assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"


def test_maca_mac1_fall_and_distal_core_crosswalk():
    slug = "maca-mac1"
    case = TABLES[slug]
    audit = json.loads((DATA / case["audit"]).read_text())
    for path, digest in audit["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    records = read(DATA / case["reported_file"])
    fitted = read(DATA / case["file"])
    groups = sections(slug)
    ledger = read(DATA / Path(case["audit"]).parent / "ledger.csv")
    assert len(records) == len(groups) == len({(r["Lon"], r["Lat"]) for r in records}) == 14
    totals = {"T-35": ("10", "15"), "T-36": ("12", "15")}
    measured = {"LEs14": "10", "PC1003A": "2", "PC1001D": "2", "PC1201A": "1",
                "PC1103E": "1", "PC1106A": "8", "PC1203A": "8",
                "CAS-T3": "2", "ESC-T3": "5.5"}
    distal_ranges = {"LLT0115A": ("3", "4")}
    ceilings = {"MD07-3117": "14"}
    assert groups.keys() == (totals.keys() | measured.keys() | distal_ranges.keys()
                             | ceilings.keys() | {"PC1002A"})
    for row, fit, entry in zip(records, fitted, ledger, strict=True):
        key = row["EvidenceID"]
        bed, = groups[key]
        assert key == entry["SectionID"] == fit["EvidenceID"]
        assert all(bed[k] == v for k, v in row.items())
        assert all(bed[k] == entry[k] for k in ("Lon", "Lat", "SectionCompleteness"))
        assert bed["SectionCompleteness"] == ("partial" if key == "PC1002A" else "complete")
        if key in totals:
            assert (bed["Phases"], bed["SequenceScope"]) == ("ALL", "cumulative_all")
            assert (fit["Lower_cm"], fit["Upper_cm"]) == totals[key]
            assert row["Kind"] == fit["Kind"] == "interval"
        else:
            assert (bed["Phases"], bed["SequenceScope"]) == (
                "undifferentiated", "undifferentiated_distal")
        if key in distal_ranges:
            assert bed["PhaseAttribution"] == "unknown" and bed["ThicknessCompleteness"] == "range"
            for event in (row, fit):
                assert event["Kind"] == "interval" and not event["Thickness"]
                assert (event["Lower_cm"], event["Upper_cm"]) == distal_ranges[key]
        if key in measured:
            assert row["Kind"] == fit["Kind"] == "measurement"
            assert row["Thickness"] == fit["Thickness"] == measured[key]
        if key in ceilings:
            assert row["Kind"] == fit["Kind"] == "upper_limit"
            assert row["Limit_cm"] == fit["Limit_cm"] == ceilings[key]
        if key == "PC1002A":
            assert row["Kind"] == "lower_limit" and fit["Kind"] == "measurement"
            assert row["Limit_cm"] == fit["Reported_lower_limit_cm"] == fit["Thickness"] == "7"


def test_driftwood_station_register_and_disjoint_fall():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "makushin-driftwood"
    case = TABLES[slug]
    verify_phase_sums(case)
    beds = sections(slug)
    reported = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert len(reported) == len(beds) == 85
    assert sum(len(group) for group in beds.values()) == 137
    assert sum(group[0]["SectionCompleteness"] == "complete" for group in beds.values()) == 28

    src = DATA / "sources" / "unalaska-holocene"
    layers = {r["row"]: r for r in read(src / "layers.csv")}
    gps = {r["row"]: r for r in read(src / "stations.csv")}
    assert layers["895"]["layer_type"] == "soil" and layers["895"]["thickness_typical"] == "28"
    assert layers["896"]["contact_upper"] == layers["896"]["contact_lower"] == "planar parallel"
    marker, = beds["D0896"]
    assert marker["SectionCompleteness"] == marker["ThicknessCompleteness"] == "complete"
    assert reported["D0896"]["Thickness"] == marker["Thickness"] == layers["896"]["thickness_typical"] == "2"
    assert "NOT THE TOP" in layers["97"]["stratlayer_desc"] and reported["D0097"]["Limit_cm"] == "17"
    assert layers["876"]["stratlayer_color"].strip() == "orange" and "orange" in reported["D0876"]["Reference"]
    ledger = read(DATA / "audits" / slug / "lerner-layers.csv")
    candidates = {k for k, r in layers.items()
                  if "drift" in (r["tephra_guess"] + r["stratlayer_desc"]).lower()}
    assert {r["Layers"] for r in ledger} == candidates | {"1274"}
    assert len(ledger) == len(candidates) + 1
    sums = defaultdict(Decimal)
    for mark in ledger:
        source = layers[mark["Layers"]]
        assert mark["Layer"] == source["stratlayer_name"]
        key = mark["SectionID"]
        if not key:
            continue
        assert source["layer_type"] == ("soil" if mark["Layers"] == "1274" else "tephra fall")
        assert "reworked" not in (source["contact_lower"], source["contact_upper"]) or mark["Layers"] == "1654"
        station = gps[mark["Stations"]]
        assert station["StationID"].upper() == mark["GPS"] == reported[key]["Site"]
        for axis in ("Lon", "Lat"):
            coord = station["Long_nad83" if axis == "Lon" else "Lat_nad83"]
            assert float(reported[key][axis]) == pytest.approx(float(coord), abs=5e-8)
        # Only the centimetre of ash at the base of 1274 enters the stack.
        value = source["thickness_typical"] or source["thickness_min"]
        factor = {"meters": 100, "centimeters": 1}[source["thickness_units"]]
        sums[key] += 1 if mark["Layers"] == "1274" else Decimal(value) * factor
    assert len(sums) == 45
    for key, cm in sums.items():
        row = reported[key]
        assert cm == Decimal(row["Limit_cm"] or row["Thickness"] or row["Lower_cm"]), key
    assert reported["D1654"]["Limit_cm"] == "265"
    assert reported["D1687"]["Lower_cm"] == "1.8"
    assert reported["D1687"]["Upper_cm"] == "2.3"
    assert reported["D0150"]["Thickness"] == "100" and "B03" not in beds
    assert reported["B06"]["Limit_cm"] == "250"
    assert reported["D1517"]["Limit_cm"] == "6.5"
    assert [r["Layers"] for r in ledger if r["SectionID"] == "D1517"] == ["1523"]
    lerner = read(DATA / "audits" / slug / "lerner.csv")
    assert len(lerner) == 28
    assert {r["UsedID"] for r in lerner if r["Site"].startswith("AL09-")} == {
        f"AL09-{i:02d}" for i in range(1, 20)}
    for r in lerner:
        key = r["UsedID"]
        assert key in reported
        if r["Site"].startswith("Bean_"):
            assert r["Site"] not in reported and not r["Sum_cm"]
            continue
        assert Decimal(r["Sum_cm"]) == Decimal(reported[key]["Thickness"] or reported[key]["Limit_cm"])
    assert reported["AL09-01"]["Limit_cm"] == "116.4"
    assert reported["AL09-04"]["Thickness"] == "151"
    assert reported["AL09-08"]["Limit_cm"] == "97.5"
    assert {r["Phases"] for r in beds["AL09-08"]} == {"PM", "PU", "Mcap"}
    assert reported["AL09-19"]["Thickness"] == "19"


def test_okmok_station_overlay_and_censored_phase_sums():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    case = TABLES["okmok-ii"]
    verify_phase_sums(case)
    groups = sections(case["slug"])
    audit = DATA / Path(case["audit"]).parent
    files = json.loads((DATA / case["audit"]).read_text())["files"]
    for name in ("ledger.csv", "marks.csv", "unalaska.csv"):
        assert sha256((audit / name).read_bytes()).hexdigest() == files[f"audits/okmok-ii/{name}"]
    ledger = read(audit / "ledger.csv")
    marks = read(audit / "marks.csv")
    assert len(marks) == len({r["Mark"] for r in marks}) == 72
    # Independent of the accepted position, recover each original dot from
    # the printed graticule. Sampled coastlines are not station controls.
    registration = {
        "3": (0.0002702702702702, -168.5033783784, -0.0001594264364991, 53.62882282955),
        "4": (0.0002726146120105, -168.4793804000, -0.0001607846192524, 53.61824725568),
        "5": (0.0002722940719726, -168.4780184298, -0.0001606898815683, 53.61979697634),
    }
    for mark in marks:
        dx, west, dy, north = registration[mark["Figure"]]
        assert abs(dx * int(mark["X_px"]) + west - float(mark["RawLon"])) < 6e-8
        assert abs(dy * int(mark["Y_px"]) + north - float(mark["RawLat"])) < 6e-8
    mapped = {row["SectionID"] for row in ledger}
    assert len(mapped) == len(ledger) == 41
    assert sum(len(groups[k]) for k in mapped) == 140
    stations = DATA / "sources/unalaska-holocene"
    fixes = {r["row"]: r for r in read(stations / "stations.csv")}
    samples = {r["row"]: r for r in read(stations / "samples.csv")}
    layers = {r["row"]: r for r in read(stations / "layers.csv")}
    transect = read(audit / "unalaska.csv")
    distal = {r["SectionID"] for r in transect}
    assert not mapped & distal and mapped | distal == groups.keys()
    assert len(distal) == 9 and sum(len(groups[k]) for k in distal) == len(transect) == 11
    for row in transect:
        bed, = [r for r in groups[row["SectionID"]] if r["Phases"] == row["LocalBed"]]
        station = fixes[row["StationsRow"]]
        sample = samples[row["SamplesRow"]]
        layer = layers[row["LayersRow"]]
        assert station["StationID"].upper() == row["Station"] == sample["StationID"].upper()
        assert layer["stratlayer_sample"].upper().replace("-", "") == sample["SampleID"].upper().replace("-", "")
        assert sample["ATNumber"].strip() == row["ATNumber"]
        for axis in ("Long", "Lat"):
            assert abs(Decimal(bed[axis[:3]]) - Decimal(station[axis + "_nad83"])) <= Decimal("5e-8")
        assert bed["PhaseAttribution"] == "ambiguous"
        assert bed["SectionCompleteness"] == row["SectionCompleteness"]
        assert (bed["Thickness"] or f"{bed['Lower_cm']}-{bed['Upper_cm']}") == row["Reported_cm"]
        if row["LayersRow"] == "2206":
            assert layer["thickness_max"] == "5" and sample["Description"].startswith("6 cm")
        else:
            assert (layer["thickness_typical"] or
                    f"{layer['thickness_min']}-{layer['thickness_max']}") == row["Reported_cm"]
    assert sum(entry["SectionCompleteness"] == "complete" for entry in ledger) == 11
    for entry in ledger:
        key = entry["SectionID"]
        picks = [m for m in marks if m["SectionID"] == key]
        assert [m["Mark"] for m in picks] == entry["Marks"].split()
        assert all(m["Anchor"] == entry["Anchor"] for m in picks)
        anchor, = [m for m in picks if m["Mark"] == entry["Anchor"]]
        for mark in picks:
            east = (float(mark["RawLon"]) - float(anchor["RawLon"])) * 66540
            north = (float(mark["RawLat"]) - float(anchor["RawLat"])) * 111290
            if mark["A_alignment"] == "translation":
                assert mark["Figure"] == "3"
                east -= 472.18
                north += 526.14
            distance = (east**2 + north**2)**0.5
            assert abs(distance - float(mark["Residual_m"])) < 0.08
            assert distance < 330
        readings = ", ".join(m["Literal_cm"] for m in picks)
        assert readings == entry["Components_cm"]
        for part, reading in zip(groups[key], readings.split(", "), strict=True):
            for axis in ("Lon", "Lat"):
                assert abs(float(anchor["Raw" + axis]) - float(part[axis])) < 0.0000006
                assert all(m[axis] == part[axis] for m in picks)
            assert part["SectionCompleteness"] == entry["SectionCompleteness"]
            sign = {"lower_limit": ">", "upper_limit": "<", "measurement": ""}[part["Kind"]]
            assert reading == part["Phases"] + " " + sign + (part["Thickness"] or part["Limit_cm"])
    totals = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert len(totals.keys() & mapped) == 34 and distal <= totals.keys()
    assert endpoints(totals["OK-U2310"]) == (6, 8)
    assert totals["OK-U2317"]["Thickness"] == "11"
    assert totals["OK-U2206"]["Limit_cm"] == "4"
    assert groups.keys() - totals.keys() == {
        "OK-A03", "OK-A06", "OK-A07", "OK-A15", "OK-A18", "OK-C02", "OK-C32"}
    assert endpoints(totals["OK-A09"]) == (Decimal("44.5"), Decimal("44.9"))
    assert totals["OK-B06"]["Limit_cm"] == "1.5" and totals["OK-C15"]["Limit_cm"] == "19.9"
    assert totals["OK-A16"]["Limit_cm"] == "3" and totals["OK-C20"]["Limit_cm"] == "2.5"


def test_pelee_p1_registration_and_local_fallout():
    import numpy as np

    from benchmarks.minimum_fit_inputs import verify_phase_sums

    case = TABLES["pelee-p1"]
    audit = DATA / Path(case["audit"]).parent
    verify_phase_sums(case)
    groups = sections(case["slug"])
    ledger = {r["SectionID"]: r for r in read(audit / "ledger.csv")}
    assert len(groups) == len(ledger) == 68 and groups.keys() == ledger.keys()
    for filename, checksum in json.loads((DATA / case["audit"]).read_bytes())["files"].items():
        assert sha256((DATA / filename).read_bytes()).hexdigest() == checksum

    def point(row, prefix):
        return np.array([int(row[prefix + axis]) for axis in "xy"])

    def field(key, lon, lat):
        row = groups[key][0]
        assert row["Lon"] == ledger[key]["Lon"] and row["Lat"] == ledger[key]["Lat"]
        np.testing.assert_allclose([float(row["Lon"]), float(row["Lat"])], [lon, lat], atol=5.1e-7, rtol=0)

    # Re-estimate both panel registrations from the non-fallout controls.
    ties = read(audit / "ties.csv")
    design = np.array([[*point(t, "Fig1_"), 1] for t in ties])
    marks = read(audit / "marks.csv")
    assert len(marks) == len({m["Mark"] for m in marks}) == 57
    assert [m["Mark"] for m in marks if not m["SectionID"]] == ["A8"]
    offsets = defaultdict(dict)
    for panel in ("A", "C"):
        transform = np.linalg.lstsq(design, [point(t, panel + "_") for t in ties], rcond=None)[0]
        for m in marks:
            if m["Panel"] != "P1" + panel:
                continue
            raw = ([int(m["X"]), int(m["Y"])] - transform[2]) @ np.linalg.inv(transform[:2])
            x, y = point(m, "Fig1_")
            assert np.linalg.norm(raw - [x, y]) < 3.5
            key = m["SectionID"]
            if not key:
                continue
            offsets[key][panel] = raw
            field(key, -61 - 10/60 + ((x - 644) * 5000/387 + 137) / 107620,
                  14 + 50/60 - (y - 404) / (12 * 714) + 442 / 110648)
            bed, = (b for b in groups[key] if b["Phases"] == m["Panel"])
            literal = m["Literal_cm"].removesuffix("?")
            assert literal == (bed["Thickness"] or ">" + bed["Limit_cm"])
            if m["AC_offset_m"]:
                assert abs(np.linalg.norm(raw - offsets[key]["A"]) * 12.92 - float(m["AC_offset_m"])) < .051
    assert len(offsets) == 48 and sum(len(pair) == 2 for pair in offsets.values()) == 8
    assert {b["Phases"] for b in groups["MP-12"]} == {"P1A", "P1C", "BU1"}
    assert {b["Phases"] for b in groups["MP-12a"]} == {"P1A"}
    assert ledger["MP-10"]["Event_cm"] == "268-282"
    assert ledger["MP-101"]["Event_cm"] == "203"

    # The two 1989 papers share samples. Use the numbered survey only
    # once and preserve the mixed-age and mixed-facies exclusions.
    old = {r["Mark"]: r for r in read(audit / "legacy.csv")}
    assert len(old) == 92 and sum(bool(r["SectionID"]) for r in old.values()) == 20
    anchors = "T21 T20 T45 T25 T26 T17 T13 T12 T58".split()
    xy = {i: np.array([int(r["X"]), int(r["Y"])]) for i, r in old.items()}
    transform = np.linalg.lstsq([[*xy[k], 1] for k in anchors],
                                [xy[old[k]["Crosswalk"]] for k in anchors], rcond=None)[0]
    for key, row in old.items():
        if not row["SectionID"]:
            continue
        assert not row["Crosswalk"] and float(row["Distance_km"]) > 4.5
        uv = xy[key] if key.startswith("B") else [*xy[key], 1] @ transform
        x, y = (uv - [453, 239]) * 2000/71
        field(row["SectionID"], -61.166474 + x/107620, 14.810134 - y/110648)
        bed, = groups[row["SectionID"]]
        assert bed["SectionCompleteness"] == "partial" and bed["Phases"] == "undifferentiated"
        assert row["Literal_cm"] == (bed["Thickness"] or ">" + bed["Limit_cm"])


def test_cape_thera_marks_quarry_and_marine_contacts():
    import numpy as np

    slug = "cape-thera"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    rows = read(DATA / case["reported_file"])
    totals = {r["EvidenceID"]: r for r in rows}
    assert len(rows) == len(groups) == len({(r["Lon"], r["Lat"]) for r in rows}) == 30
    assert totals.keys() == groups.keys()
    assert {k for k, beds in groups.items() if len(beds) > 1} == {"SAN15-04"}
    assert {k for k, beds in groups.items() if beds[0]["SectionCompleteness"] == "complete"} == {
        "P28-1", "KL51", "LC21", "TR172-27", "U1593B", "U1592A",
    }

    controls = read(audit / "controls.csv")
    pixels = np.array([[float(c["MapX"]), float(c["MapY"]), 1.] for c in controls])
    shore = np.array([[25 + int(c["DEMCol"]) / 3600, 37 - int(c["DEMRow"]) / 3600] for c in controls])
    fit = np.array([c["Role"] == "fit" for c in controls])
    assert (sum(fit), sum(~fit)) == (10, 9)
    affine = np.linalg.lstsq(pixels[fit], shore[fit], rcond=None)[0]
    residual = np.linalg.norm((pixels @ affine - shore) * [89580, 110970], axis=1)
    np.testing.assert_allclose(residual, [float(c["Offset_m"]) for c in controls], atol=.051)
    marks = read(audit / "marks.csv")
    assert [int(m["Read_cm"]) for m in marks] == [
        130, 128, 120, 85, 84, 83, 78, 72, 63, 58, 45, 46, 40, 46, 33, 16, 14, 11, 8, 7, 9, 8,
    ]
    for i, mark in enumerate(marks, 1):
        key = mark["Mark"]
        assert mark["EvidenceID"] == key == f"D{i:02d}"
        bed, = groups[key]
        assert (bed["Lon"], bed["Lat"], bed["Thickness"]) == (mark["Lon"], mark["Lat"], mark["Read_cm"])
        xy = [float(mark["MapX"]), float(mark["MapY"]), 1.]
        np.testing.assert_allclose(xy @ affine, [float(bed["Lon"]), float(bed["Lat"])], atol=5.1e-8, rtol=0)
        assert float(mark["Elevation_m"]) > 0
        assert bed["Phases"] == "CTR-A" and bed["ThicknessCompleteness"] == "complete"
        assert bed["PhaseAttribution"] == ("ambiguous" if i <= 3 else "certain")
        assert totals[key]["Kind"] == "lower_limit" and totals[key]["Limit_cm"] == bed["Thickness"]

    # No second copy of the 70 cm pair, no M6 and no borrowed opening ash.
    dark, light = groups["SAN15-04"]
    assert [(b["Phases"], b["Thickness"]) for b in (dark, light)] == [("CTR-Aa", "20"), ("CTR-Ab", "50")]
    for bed in (dark, light):
        assert (bed["Lon"], bed["Lat"]) == ("25.43097500", "36.41100833")
    assert totals["SAN15-04"]["Limit_cm"] == "70"
    casts = read(audit / "stations.csv")
    assert len(casts) == 60 and sum(int(c["TableRows"]) for c in casts) == 159
    assert {c["Event"] for c in casts if c["EvidenceID"]} == {"POS513_28-1", "POS513_40-1"}
    for cast in casts:
        if cast["EvidenceID"]:
            row = totals[cast["EvidenceID"]]
            assert (row["Lon"], row["Lat"]) == (cast["Lon"], cast["Lat"])
            assert float(cast["FixOffset_m"]) < 6
    for key, value in {"P28-1": "2", "P40-1": "4", "KL51": "0.2", "LC21": "42",
                       "TR172-27": "2", "U1593B": ("3", "12")}.items():
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["Phases"]) == ("undifferentiated_distal", "undifferentiated")
        assert all(bed[k] == v for k, v in totals[key].items())
        if key == "U1593B":
            assert (bed["Lower_cm"], bed["Upper_cm"]) == value
        elif key == "P40-1":
            assert bed["Kind"] == "lower_limit" and bed["Limit_cm"] == value
        else:
            assert bed["Thickness"] == value


def test_middle_pumice_fall_partition_and_core_contacts():
    import numpy as np

    slug = "middle-pumice"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    rows = read(DATA / case["reported_file"])
    totals = {r["EvidenceID"]: r for r in rows}
    assert len(rows) == len(groups) == len({(r["Lon"], r["Lat"]) for r in rows}) == 35
    assert totals.keys() == groups.keys()
    assert {k for k, beds in groups.items() if len(beds) > 1} == {"D27"}
    assert {k for k, beds in groups.items() if beds[0]["SectionCompleteness"] == "complete"} == {
        "P37-1", "P40-1", "KL51", "U1593B", "U1592A",
    }

    controls = read(audit / "controls.csv")
    pixels = np.array([[float(c["MapX"]), float(c["MapY"]), 1.] for c in controls])
    shore = np.array([[25 + int(c["DEMCol"]) / 3600, 37 - int(c["DEMRow"]) / 3600] for c in controls])
    fit = np.array([c["Role"] == "fit" for c in controls])
    assert (sum(fit), sum(~fit)) == (10, 9)
    affine = np.linalg.lstsq(pixels[fit], shore[fit], rcond=None)[0]
    residual = np.linalg.norm((pixels @ affine - shore) * [89580, 110970], axis=1)
    np.testing.assert_allclose(residual, [float(c["Offset_m"]) for c in controls], atol=.051)
    marks = read(audit / "marks.csv")

    assert [int(m["Read_cm"]) for m in marks] == [
        1070, 875, 600, 450, 350, 360, 270, 250, 260, 258, 280, 260, 250, 190,
        150, 365, 420, 500, 360, 300, 240, 280, 250, 260, 220, 275, 144, 18,
    ]
    for i, mark in enumerate(marks, 1):
        key = mark["Mark"]
        assert mark["EvidenceID"] == key == f"D{i:02d}"
        xy = [float(mark["MapX"]), float(mark["MapY"]), 1.]
        ll = xy @ affine
        original = [float(mark["AffineLon"]), float(mark["AffineLat"])]
        np.testing.assert_allclose(ll, original, atol=5.1e-8, rtol=0)
        if key == "D27":
            # Use the islet's own centre to translate the local measurement.
            ll += [25 + 1252 / 3600, 37 - 2220 / 3600] - np.array([185.5, 482.5, 1.]) @ affine
        np.testing.assert_allclose(ll, [float(mark["Lon"]), float(mark["Lat"])], atol=5.1e-8, rtol=0)
        assert float(mark["Elevation_m"]) > 0
        bed = groups[key][-1]
        assert (bed["Lon"], bed["Lat"], bed["Thickness"]) == (mark["Lon"], mark["Lat"], mark["Read_cm"])
        assert bed["Phases"] == "MP-A" and bed["ThicknessCompleteness"] == "complete"
        assert totals[key]["Kind"] == "lower_limit"
        assert totals[key]["Limit_cm"] == ("288" if key == "D27" else bed["Thickness"])

    assert [(b["Phases"], b["Thickness"]) for b in groups["D27"]] == [("MP-A0", "144"), ("MP-A", "144")]
    for key, phase, cm in [("SAN15-03", "MP-A", "200"), ("SAN15-09", "MP-C", "70")]:
        bed, = groups[key]
        assert bed["Phases"] == phase and bed["Thickness"] == totals[key]["Limit_cm"] == cm
        assert bed["SectionCompleteness"] == "partial"
    casts = read(audit / "stations.csv")
    assert len(casts) == 60 and sum(int(c["TableRows"]) for c in casts) == 159
    assert {c["Event"] for c in casts if c["EvidenceID"]} == {"POS513_37-1", "POS513_40-1"}
    dispersed, = [c for c in casts if c["Event"] == "POS513_28-1"]
    assert dispersed["Source_cm"] == "9.0" and dispersed["Decision"] == "occurrence only"
    for key in ("P37-1", "P40-1", "KL51", "U1593B"):
        bed, = groups[key]
        assert (bed["SequenceScope"], bed["Phases"]) == ("undifferentiated_distal", "undifferentiated")
        assert all(bed[k] == v for k, v in totals[key].items())
    for key, low, high in [("P37-1", "13", "14"), ("U1593B", "21", "24")]:
        row = totals[key]
        assert (row["Kind"], row["Lower_cm"], row["Upper_cm"]) == ("interval", low, high)
    assert totals["P40-1"]["Thickness"] == "1" and totals["KL51"]["Thickness"] == "2.5"


def test_laacher_paired_lakes_and_schwanengrabenrinne():
    groups = sections("laacher-see")
    logs = read(DATA / "audits/Laacher-See/second-review/lotter.csv")
    assert {r["Core"] for r in logs} == {"AE1", "AE3", "RL250", "RL300", "Schwanengrabenrinne"}
    for log in logs:
        bed, = groups[log["SectionID"]]
        assert all(log[k] == v for k, v in bed.items())
        cm = (Decimal(log["Base_m"]) - Decimal(log["Top_m"])) * 100
        assert cm == endpoints(bed)[0]
        if log["EPD_mm"]:
            assert cm * 10 == Decimal(log["EPD_mm"])
        assert bed["SectionCompleteness"] == "complete"
    assert endpoints(groups["LST-624"][0]) == (Decimal("0.1"), Decimal("0.5"))
    for first, second in (("LST-611", "AE3"), ("LST-624", "RL300")):
        assert all(groups[first][0][k] == groups[second][0][k] for k in ("Lon", "Lat"))
        assert groups[first][0]["SectionID"] != groups[second][0]["SectionID"]


def test_laacher_lake_contacts_and_swiss_boreholes():
    groups = sections("laacher-see")
    folder = DATA / "audits/Laacher-See/second-review"
    contacts = read(folder / "eifel.csv")
    assert len(contacts) == 13
    for core in contacts:
        cm = 100 * (Decimal(core["base_m"]) - Decimal(core["top_m"]))
        assert cm == Decimal(core["gross_cm"]) > 0
        key = core["accepted_id"]
        if not key:
            assert core["core"] in {"SM2", "JW3"}
            assert "ELSA-" + core["core"] not in groups
            continue
        row, = groups[key]
        assert (row["Lon"], row["Lat"]) == (core["lon"], core["lat"])
        if core["core"] == "DE3":
            assert endpoints(row) == (1, 1) and row["SectionCompleteness"] == "partial"
        else:
            assert endpoints(row)[1] == cm
        if core["core"].startswith("AU") or core["core"] == "DE4":
            assert row["Kind"] == "upper_limit"
    swiss = {r["id"]: r for r in read(folder / "swiss.csv")}
    assert len(swiss) == 8
    assert (swiss["LST-638"]["east"], swiss["LST-638"]["north"]) == ("677780", "239060")
    for key, log in swiss.items():
        row, = groups[key]
        assert (row["Lon"], row["Lat"]) == (log["lon"], log["lat"])
        assert row["SectionCompleteness"] == "complete"
        if key == "LST-630":
            assert endpoints(row) == (0, Decimal("0.5"))
        else:
            mm = [Decimal(x) for x in log["mm"].lstrip("~").split("–")]
            assert endpoints(row) == (mm[0] / 10, mm[-1] / 10)
            assert row["PhaseAttribution"] == "ambiguous"


def test_nussbaumer_cores_have_distinct_logs_and_no_inherited_member():
    groups = sections("laacher-see")
    original, = groups["LST-632"]
    assert "Trüttlikon" not in original["Site"]
    assert original["PhaseAttribution"] == "ambiguous"
    assert original["Thickness"] == "0.5"
    coords = {(original["Lon"], original["Lat"])}
    logs = read(DATA / "audits/Laacher-See/second-review/roesch.csv")
    mm = {"Nu 1": 5, "Nu 4": 3, "Nu 8": 10, "Nu 10": 2}
    assert {log["core"] for log in logs} == set(mm)
    for log in logs:
        bed, = groups[log["section"]]
        position = log["lon"], log["lat"]
        assert (bed["Lon"], bed["Lat"]) == position and position not in coords
        coords.add(position)
        thickness = Decimal(log["base_cm"]) - Decimal(log["top_cm"])
        assert thickness * 10 == mm[log["core"]]
        assert endpoints(bed) == (thickness, thickness)
        assert bed["SectionCompleteness"] == bed["ThicknessCompleteness"] == "complete"
        assert bed["SequenceScope"] == "undifferentiated_distal"
        assert bed["PhaseAttribution"] == "unknown" and bed["Phases"] == "undifferentiated"


def test_upper_scoriae_1_falls_share_only_the_photographed_face():
    import numpy as np

    slug = "upper-scoriae-1"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    rows = read(DATA / case["reported_file"])
    totals = {r["EvidenceID"]: r for r in rows}
    assert len(rows) == len(groups) == len({(r["Lon"], r["Lat"]) for r in rows}) == 43
    assert totals.keys() == groups.keys()
    assert {k for k, beds in groups.items() if len(beds) > 1} == {"KAT"}
    assert {k for k, beds in groups.items() if beds[0]["SectionCompleteness"] == "complete"} == {
        "P08-2", "P37-1", "P39-2", "P40-1", "P46-1", "KL49", "U1592A",
    }
    assert [(b["Phases"], b["Limit_cm"]) for b in groups["KAT"]] == [("US1-L", "75"), ("US1-U", "25")]
    assert totals["KAT"]["Limit_cm"] == "100"
    assert "D02" not in totals and "SAN15-11" not in totals
    assert groups["SAN15-12"][0]["Thickness"] == totals["SAN15-12"]["Limit_cm"] == "150"

    controls = read(audit / "controls.csv")
    pixels = np.array([[float(c["MapX"]), float(c["MapY"]), 1.] for c in controls])
    shore = np.array([[25 + int(c["DEMCol"]) / 3600, 37 - int(c["DEMRow"]) / 3600] for c in controls])
    fit = np.array([c["Role"] == "fit" for c in controls])
    assert (sum(fit), sum(~fit)) == (10, 9)
    affine = np.linalg.lstsq(pixels[fit], shore[fit], rcond=None)[0]
    marks = read(audit / "marks.csv")
    assert [int(m["Read_cm"]) for m in marks] == [
        48, 80, 82, 90, 83, 79, 77, 80, 60, 61, 69, 85, 90, 105, 119, 121, 131,
        140, 180, 203, 220, 216, 205, 173, 170, 163, 158, 120, 170, 193, 175, 200, 24,
    ]
    for i, mark in enumerate(marks, 1):
        key = mark["Mark"]
        assert key == f"D{i:02d}" and mark["First_cm"] == mark["Read_cm"]
        ll = np.array([float(mark["MapX"]), float(mark["MapY"]), 1.]) @ affine
        raw = [float(mark["AffineLon"]), float(mark["AffineLat"])]
        np.testing.assert_allclose(ll, raw, atol=5.1e-8, rtol=0)
        if 24 <= i <= 27:
            ll += np.array([3, -5]) / 3600
        np.testing.assert_allclose(ll, [float(mark["Lon"]), float(mark["Lat"])], atol=5.1e-8, rtol=0)
        assert float(mark["Elevation_m"]) > 0
        if key == "D02":
            assert mark["EvidenceID"] == "KAT"
            continue
        bed, = groups[key]
        assert mark["EvidenceID"] == key and bed["Phases"] == "US1-L"
        assert (bed["Lon"], bed["Lat"], bed["Thickness"]) == (mark["Lon"], mark["Lat"], mark["Read_cm"])
        assert totals[key]["Kind"] == "lower_limit" and totals[key]["Limit_cm"] == bed["Thickness"]

    casts = read(audit / "stations.csv")
    assert len(casts) == 60 and sum(int(c["TableRows"]) for c in casts) == 159
    assert {c["EvidenceID"]: c["Source_cm"] for c in casts if c["EvidenceID"]} == {
        "P08-2": "13.0", "P30-2": ">3.0", "P37-1": "26.0", "P39-2": "12.0",
        "P40-1": "20.0", "P46-1": "5.0",
    }
    assert next(c["Decision"] for c in casts if c["Event"] == "POS513_14-1") == "exclude"
    for key, kind, value in [
        ("P30-2", "lower_limit", "3"), ("U1593A", "lower_limit", "77"), ("KL49", "upper_limit", "5"),
    ]:
        bed, = groups[key]
        assert (bed["Kind"], bed["Limit_cm"]) == (kind, value)
        assert (bed["SequenceScope"], bed["Phases"]) == ("undifferentiated_distal", "undifferentiated")


def test_lower_pumice_2_map_quarry_and_marine_bed():
    import numpy as np

    slug = "lower-pumice-2"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    totals = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert len(groups) == len(totals) == 21 and totals.keys() == groups.keys()
    assert len({(r["Lon"], r["Lat"]) for r in totals.values()}) == 21
    controls = read(audit / "controls.csv")
    design = np.array([[float(r["MapX"]), float(r["MapY"]), 1.] for r in controls])
    posts = np.array([[25 + int(r["DEMCol"]) / 3600, 37 - int(r["DEMRow"]) / 3600] for r in controls])
    fit = np.array([r["Role"] == "fit" for r in controls])
    assert (fit.sum(), (~fit).sum()) == (10, 9)
    matrix = np.linalg.lstsq(design[fit], posts[fit], rcond=None)[0]
    offsets = np.linalg.norm((design @ matrix - posts) * [89580, 110970], axis=1)
    np.testing.assert_allclose(offsets, [float(r["Offset_m"]) for r in controls], atol=.051)
    marks = read(audit / "marks.csv")
    assert len(marks) == 18 and [r["Mark"] for r in marks if not r["EvidenceID"]] == ["D05"]
    for mark in marks:
        key = mark["Mark"]
        xy = np.array([float(mark["MapX"]), float(mark["MapY"]), 1.]) @ matrix
        np.testing.assert_allclose(xy, [float(mark["Lon"]), float(mark["Lat"])], atol=5.1e-8, rtol=0)
        assert float(mark["Elevation_m"]) > 0 and float(mark["Landward_m"]) > 0
        assert mark["Read_cm"] == mark["First_cm"]
        if key == "D05":
            assert key not in totals and mark["Read_cm"] == "1720"
            continue
        bed, = groups[key]
        assert bed["EvidenceID"] == mark["EvidenceID"] == key
        assert (bed["Phases"], bed["SequenceScope"], bed["SectionCompleteness"]) == (
            "ALL", "cumulative_all", "complete")
        assert bed["Thickness"] == mark["Read_cm"] == totals[key]["Thickness"]
        assert (bed["Lon"], bed["Lat"]) == (mark["Lon"], mark["Lat"])

    for site, basal in (("ANW", 5), ("ANE", 4)):
        beds = groups[site]
        assert [b["Phases"] for b in beds] == ["LP2-A2-1", "LP2-A2-2", "LP2-A3"]
        assert [int(b["Thickness"]) for b in beds[:2]] == [basal, 35]
        assert all(b["SectionCompleteness"] == "complete" for b in beds)
        assert {(b["Lat"], b["Lon"]) for b in beds} == {(totals[site]["Lat"], totals[site]["Lon"])}
    top = groups["ANW"][2]
    assert (top["Lower_cm"], top["Upper_cm"]) == ("80", "100")
    assert (totals["ANW"]["Lower_cm"], totals["ANW"]["Upper_cm"]) == ("120", "140")
    assert groups["ANE"][2]["Thickness"] == "65" and totals["ANE"]["Thickness"] == "104"

    quarry = groups["PHI"]
    assert [(b["EvidenceID"], b["Phases"], int(b["Thickness"])) for b in quarry] == [
        ("SAN15-13", "LP2-A2-1", 50), ("SAN15-14", "LP2-A2-2", 150), ("SAN15-15", "LP2-A3", 1200)]
    assert all(b["SectionCompleteness"] == "partial" for b in quarry)
    assert (totals["PHI"]["Kind"], totals["PHI"]["Limit_cm"]) == ("lower_limit", "1400")
    core, = groups["KL51"]
    assert (core["SequenceScope"], core["Thickness"], core["SectionCompleteness"]) == (
        "undifferentiated_distal", "6", "complete")
    assert (core["Lon"], core["Lat"]) == ("27.28770", "34.80830")


def test_cerro_blanco_station_matches_and_disjoint_fall_logs():
    import numpy as np
    from pyproj import Geod

    slug = "cerro-blanco"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    totals = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert len(groups) == 18 and groups.keys() == totals.keys()
    assert len({(r["Lon"], r["Lat"]) for r in totals.values()}) == 18
    samples = read(audit / "register.csv")
    assert len({r["Register"] for r in samples}) == len(samples) == 61
    for key, total in totals.items():
        refs = [r for r in samples if r["Station"] == key]
        assert refs and all(r["Register"] in total["Reference"] for r in refs)
        assert {(r["Lon"], r["Lat"]) for r in refs} == {(total["Lon"], total["Lat"])}
    marks = read(audit / "marks.csv")
    assert [r["Mark"] for r in marks] == [f"M{i:02d}" for i in range(1, 25)]
    grid = np.array([[float(r["X"]), float(r["Y"]), 1.] for r in marks])
    controls = [i for i, r in enumerate(marks) if r["Role"] == "fit"]
    assert len(controls) == 10
    fixes = [[float(marks[i][k]) for k in ("RegisterLon", "RegisterLat")] for i in controls]
    mapped = grid @ np.linalg.lstsq(grid[controls], fixes, rcond=None)[0]
    geod = Geod(ellps="WGS84")
    for r, point in zip(marks, mapped, strict=True):
        if r["Offset_km"]:
            offset = geod.inv(*point, float(r["RegisterLon"]), float(r["RegisterLat"]))[2]
            assert abs(offset - float(r["Offset_km"]) * 1000) < .6
            assert offset < (800 if r["Station"] == "CB38" else 30)
    excluded = {"CB34", "CB44", "CB45", "CB46", "CB47", "CB50"}
    assert not excluded.intersection(groups)
    beds = defaultdict(dict)
    for r in read(audit / "logs.csv"):
        height = float(r["Base"]) - float(r["Top"])
        assert abs(height - float(r["Height_pt"])) < .011
        assert round(height * 100 / 54.31) == int(r["Read_cm"])
        if r["Section"] not in excluded:
            beds[r["Section"]][r["Symbol"]] = int(r["Read_cm"])
    for r in marks:
        if r["Decision"] == "Use mapped package":
            key = r["Station"]
            assert key not in beds
            beds[key]["ALL"] = int(Decimal(r["Label_m"]) * 100)
    assert beds == {k: {b["Phases"]: int(b["Thickness"]) for b in v} for k, v in groups.items()}
    assert beds["CB37"] == {"CB21": 5, "CB22": 40}
    assert beds["CB38"] == {"CB21": 5, "CB22": 13}
    for k, units in beds.items():
        partial = k in {"CB01", "CB116", "CB118"}
        assert {b["SectionCompleteness"] for b in groups[k]} == ({"partial"} if partial else {"complete"})
        assert int(totals[k]["Limit_cm" if partial else "Thickness"]) == sum(units.values())


def test_akutan_logged_sections_and_sampling_windows():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "akutan-1600"
    record = TABLES[slug]
    verify_phase_sums(record)
    beds = sections(slug)
    totals = {r["EvidenceID"]: r for r in read(DATA / record["reported_file"])}
    marks = read(DATA / "audits" / slug / "waythomas.csv")
    mapped = {r["SectionID"] for r in marks}
    assert len(mapped) == 13 and len(beds) == len(totals) == 28
    for mark in marks:
        key = mark["SectionID"]
        single, = beds.pop(key)
        total = totals.pop(key)
        for axis in ("Lon", "Lat"):
            assert single[axis] == total[axis] == mark[axis]
        assert "Waythomas" in single["Reference"]
        if key in {"W85", "W81"}:
            assert single["Kind"] == "lower_limit" and total["Limit_cm"] == mark["Label_cm"]
    assert len(beds) == len(totals) == 15
    assert sum(map(len, beds.values())) == 27
    assert {k for k, v in beds.items() if v[0]["SectionCompleteness"] == "partial"} == {
        "A1952", "A2320", "FB", "LV"}
    src = DATA / "sources" / "unalaska-holocene"
    layers = {r["row"]: r for r in read(src / "layers.csv")}
    gps = {r["row"]: r for r in read(src / "stations.csv")}
    ledger = read(DATA / "audits" / slug / "layers.csv")
    mentions = {k for k, r in layers.items() if "akutan" in
                (r["tephra_guess"] + r["stratlayer_desc"]).lower()}
    assert len(mentions) == 29
    assert {m["Layers"] for m in ledger} == mentions | {"465", "467", "1954", "2140", "2177", "2178"}
    bounds = defaultdict(list)
    for mark in ledger:
        r = layers[mark["Layers"]]
        assert mark["Layer"] == r["stratlayer_name"]
        key = mark["SectionID"]
        if not key:
            continue
        st = gps[mark["Stations"]]
        assert st["StationID"].upper() == mark["GPS"] == totals[key]["Site"]
        assert mark["Layer"].upper().startswith(mark["GPS"])
        for field, col in (("Lon", "Long_nad83"), ("Lat", "Lat_nad83")):
            assert float(totals[key][field]) == pytest.approx(float(st[col]), abs=5e-8)
        assert r["layer_type"] == "tephra fall" and r["thickness_units"] == "centimeters"
        assert r["contact_lower"] != "reworked" or mark["Layers"] == "2321"
        bounds[key].append(tuple(Decimal(r["thickness_typical"] or r["thickness_" + end])
                                 for end in ("min", "max")))
    assert set(bounds) == set(beds) - {"FB", "LV"}
    for key, values in bounds.items():
        # Soil divides alternative whole beds at two sites. Elsewhere sum in log order.
        if key in {"A1916", "A2174"}:
            values = [(min(v[0] for v in values), max(v[1] for v in values))]
        assert len(values) == len(beds[key])
        for row, (lo, hi) in zip(beds[key], reversed(values), strict=True):
            assert Decimal(row["Thickness"] or row["Lower_cm"]) == lo
            assert Decimal(row["Thickness"] or row["Upper_cm"]) == hi
    assert layers["2139"]["layer_type"] == "soil"
    assert layers["2139"]["stratlayer_sample"] == "23MKJFL580B"
    assert totals["A2140"]["Thickness"] == "1"
    assert totals["A1952"]["Limit_cm"] == "10"
    assert totals["A2320"]["Limit_cm"] == "22"
    assert totals["A2290"]["Thickness"] == "65"
    assert (totals["A2324"]["Lower_cm"], totals["A2324"]["Upper_cm"]) == ("65", "66")
    assert (beds["FB"][0]["Lower_cm"], beds["FB"][0]["Upper_cm"]) == ("150", "180")
    assert (totals["FB"]["Limit_cm"], totals["LV"]["Limit_cm"]) == ("150", "20")


def test_fuji_omuro_whole_outcrops_and_unit_stacks():
    from benchmarks.minimum_fit_inputs import verify_phase_sums
    from benchmarks.pacific_fuji_sources import coordinate, source_hashes, table, workbook

    slug = "fuji-omuro"
    record = TABLES[slug]
    verify_phase_sums(record)
    beds = sections(slug)
    totals = {r["EvidenceID"]: r for r in read(DATA / record["reported_file"])}
    assert len(totals) == len(beds) == len({(r["Lon"], r["Lat"]) for r in totals.values()}) == 39
    assert sum(map(len, beds.values())) == 44
    audit = DATA / "audits" / slug
    sites = read(audit / "localities.csv")
    hashes = source_hashes()
    register = table(hashes, "702_1")
    assert len(sites) == 233
    assert sum(bool(r["O_cm"]) for r in sites) == 34
    for k, site in enumerate(sites, 1):
        raw = register[k + 3]
        assert site["Loc"] == raw["A"] == str(k)
        assert site["O_cm"] == raw.get("O", "")
        size = raw.get("P", "")
        assert site["P_clast_cm"] == (coordinate(size) if size[:1].isdigit() else size)
        if not site["O_cm"]:
            assert site["SectionID"] == ("TKZ" if k == 175 else "")
            continue
        row = totals[site["SectionID"]]
        assert row["Site"] == (raw["C"].zfill(8) if k == 169 else raw["C"])
        for field, col in (("Lon", "F"), ("Lat", "E")):
            assert Decimal(row[field]) == Decimal(coordinate(raw[col]))
        assert raw["O"] == (row["Thickness"] or ">" + row["Limit_cm"])

    profiles = workbook(hashes, "gsj_openfile_732_3.xlsx")
    for key in ("FJ702-067", "FJ702-068"):
        log = profiles[totals[key]["Site"]]
        assert [b["Thickness"] for b in beds[key]] == [log[15]["B"], log[14]["B"]]
        assert all("大室山" in log[j]["C"] for j in (14, 15))
    assert profiles["181113-2"][30]["B"] == totals["TKZ"]["Thickness"] == "10"
    assert beds["TKZ"][0]["PhaseAttribution"] == "ambiguous"
    assert [(b["Phases"], b["Thickness"]) for b in beds["OM705"]] == [
        ("I", "260"), ("II", "220"), ("III", "120"), ("IV", "105")]
    assert totals["OM705"]["Thickness"] == "705"
    assert {k: r["Limit_cm"] for k, r in totals.items() if r["Kind"] == "lower_limit"} == {
        "FJ702-164": "50", "FJ702-196": "376", "NE54p": "10", "NE56": "18", "NE325": "40"}
    assert endpoints(beds["NE56"][0]) == (18, 30)


def test_fuji_omuro_nakano_station_transform():
    import numpy as np

    marks = read(DATA / "audits" / "fuji-omuro" / "stations.csv")
    totals = {r["EvidenceID"]: r for r in read(DATA / TABLES["fuji-omuro"]["reported_file"])}
    assert len(marks) == 12
    assert {r["SectionID"] for r in marks if r["Use"] == "map"} == {"NE54p", "NE56", "NE325", ""}

    def design(mark):
        x, y = int(mark["X_px"]), int(mark["Y_px"])
        return np.array([[1, 0, x, y], [0, 1, -y, x]])

    def metres(mark):
        r = totals[mark["SectionID"]]
        return [(float(r["Lon"]) - 138.79) * 90780, (float(r["Lat"]) - 35.45) * 110950]

    controls = [m for m in marks if m["Use"] == "control"]
    params = np.linalg.lstsq(np.vstack(list(map(design, controls))),
                             np.ravel(list(map(metres, controls))), rcond=None)[0]
    for mark in marks:
        estimate = design(mark) @ params
        if mark["Use"] == "map":
            if mark["SectionID"]:
                np.testing.assert_allclose(estimate, metres(mark), atol=0.01)
        else:
            residual = np.linalg.norm(estimate - metres(mark))
            assert round(residual) == int(mark["Residual_m"])
            if mark["Use"] == "held":
                assert residual < 40


def test_aguilera_a1_stern_inventory_and_southern_markers():
    from benchmarks.minimum_fit_inputs import verify_phase_sums
    from pyproj import Transformer

    slug = "aguilera-a1"
    verify_phase_sums(TABLES[slug])
    survey = sections(slug)
    assert len(survey) == 21
    assert all(len(v) == 1 for v in survey.values())
    beds = {k: v[0] for k, v in survey.items()}
    assert {(r["SequenceScope"], r["SectionCompleteness"]) for r in beds.values()} == {
        ("undifferentiated_distal", "complete")
    }
    audit = DATA / "audits" / slug
    inventory = read(audit / "stern.csv")
    assert len(inventory) == 17
    assert {r["Key"] for r in inventory if r["Decision"] != "use"} == {"ES283", "LR-1"}
    assert beds["90-01"]["Thickness"] == "1"
    used = {r["Key"] for r in inventory if r["Decision"] == "use"}
    assert used == set(beds) - {"LCHG", "CH1", "SK1", "BW2", "ES1", "OTW2"}
    for entry in inventory:
        if entry["Key"] not in used:
            continue
        bed = beds[entry["Key"]]
        assert bed["Thickness"] == entry["Width_cm"]
        if entry["Key"] in ("VN108", "LG1508"):
            continue
        parts = re.findall(r"(\d+)°([\d.]+)", entry["Printed"])
        expected = [-int(deg) - float(minutes) / 60 for deg, minutes in parts]
        assert [float(bed["Lat"]), float(bed["Lon"])] == pytest.approx(expected, abs=1e-9)
    assert beds["VN108"]["Lat"] != beds["LG1508"]["Lat"]
    assert beds["SK1"]["Thickness"] == "0.5"
    for key in ("CH1", "ES1", "BW2", "OTW2"):
        assert beds[key]["Lower_cm"] == ("0.15" if key == "CH1" else "0.1")
        assert beds[key]["Upper_cm"] == "0.2"
    grid = json.loads((audit.parent / "monte-burney-mb2" / "registration.json").read_text())
    east, dx, north, dy = grid["E0_sx_N0_sy"]
    project = Transformer.from_crs(32718, 4326, always_xy=True)
    for core in read(audit / "cores.csv"):
        bed = beds[core["SectionID"]]
        if core["Basis"] == "B05":
            xy = float(core["B05E"]), float(core["B05N"])
        else:
            xy = east + dx * float(core["Fig2x"]), north - dy * float(core["Fig2y"])
        assert (float(bed["Lon"]), float(bed["Lat"])) == pytest.approx(project.transform(*xy), abs=1e-9)


def test_oruanui_contacts_and_core_qualifiers():
    from decimal import ROUND_HALF_UP
    from benchmarks.minimum_fit_inputs import verify_phase_sums
    from benchmarks.nz_airfall import NZMG

    slug = "taupo-oruanui"
    verify_phase_sums(TABLES[slug])
    logs = sections(slug)
    waipara = read(DATA / "audits/taupo-oruanui/waipara.csv")
    poukawa = read(DATA / "audits/taupo-oruanui/poukawa.csv")
    iodp = read(DATA / "audits/taupo-oruanui/iodp.csv")
    assert endpoints(logs["IODP-U1526B"][0]) == (0, 8)
    rock_garden = read(DATA / "audits/taupo-oruanui/rock-garden.csv")
    assert endpoints(logs["GeoB20824-4"][0]) == (2, 2)
    sandiford = read(DATA / "audits/taupo-oruanui/sandiford.csv")
    mamaku = read(DATA / "audits/taupo-oruanui/mamaku.csv")
    assert [r["Thickness"] for r in sandiford] == ["2", "2.2"]
    assert [r["Limit_cm"] for r in mamaku] == ["20", "40", "30", "70", "15"]
    assert all(r["SectionCompleteness"] == "partial" for r in mamaku)
    waikato = read(DATA / "audits/taupo-oruanui/waikato.csv")
    assert [r["Limit_cm"] for r in waikato] == ["18", "7", "10", "7", "15", "10", "6", "7", "12", "10", "25"]
    assert all(r["Kind"] == "lower_limit" and r["SectionCompleteness"] == "partial" for r in waikato)
    additions = waipara + poukawa + iodp + rock_garden + sandiford + mamaku + waikato
    assert len(logs) == 79 + len(additions) and sum(map(len, logs.values())) == 184 + len(additions)
    assert endpoints(logs["HR80-TA"][0]) == (30, 30)
    assert logs["HR80-D3"][0]["Limit_cm"] == "12" and logs["HR80-D3"][0]["SectionCompleteness"] == "partial"
    for row in additions:
        assert logs[row["SectionID"]] == [row]
    assert (logs["N94-FB"][0]["Lon"], logs["N94-FB"][0]["Lat"]) == ("172.78141", "-43.05819")
    assert [endpoints(logs[k][0]) for k in ("N94-OMI", "N94-FB", "SO213-79-2")] == [
        (5, 5), (5, 5), (0, 13)]
    assert "SO213-76-2" not in logs
    reports = json.loads((DATA / TABLES["taupo-oruanui"]["archive_evidence"]).read_text())["sites"]
    assert {r["id"]: r["reading"] for r in reports}["SO213-76-2"] == "occurrence_only"
    assert sum(beds[0]["SectionCompleteness"] == "complete" for beds in logs.values()) == (
        52 + len(waipara) + len(iodp) + len(rock_garden) + len(sandiford))
    for bed in read(DATA / "audits/taupo-oruanui/pacific.csv"):
        assert logs[bed["SectionID"]] == [bed]
    assert endpoints(logs["RR0503-79JPC"][0]) == (0, 41)
    assert endpoints(logs["RR0503-83JPC"][0]) == (6, 6)
    station, = logs["TAN1613-07"]
    assert (station["Lon"], station["Lat"]) == ("175.34000", "-41.77633")
    assert endpoints(station) == (Decimal("0.1"), Decimal("0.2"))
    assert logs["ZG12-PUK"][0]["Kind"] == "lower_limit"
    for key, minimum in (("TK73-PO", 57), ("TK73-TS", 30), ("T73-164", 11)):
        bed, = logs[key]
        assert (bed["Kind"], bed["Limit_cm"]) == ("lower_limit", str(minimum))
    for key, cm in (("T73-455", 13), ("T73-456", 13), ("T73-505", 18)):
        bed, = logs[key]
        assert endpoints(bed) == (cm, cm) and bed["SectionCompleteness"] == "complete"
    for key, lo, hi in (("BH", 6, 6), ("CF", 7, 7), ("LF", 0, 5), ("OT", 0, 7)):
        bed, = logs["PB84-" + key]
        assert endpoints(bed) == (lo, hi)
        assert bed["SectionCompleteness"] == ("complete" if lo else "partial")
    table_flat, = logs["CS75-TF"]
    assert endpoints(table_flat) == (155 - 125, 165 - 115)
    tiromoana, = logs["K73-T1"]
    basal, = logs["K73-TM"]
    assert (tiromoana["Kind"], tiromoana["Limit_cm"], tiromoana["SectionCompleteness"]) == (
        "upper_limit", "7", "complete")
    assert (basal["Kind"], basal["SectionCompleteness"]) == ("lower_limit", "partial")
    assert Decimal(basal["Limit_cm"]) == (25 + 10 + 25) / 10
    audit = DATA / "audits" / slug
    widths = defaultdict(Decimal)
    last = {}
    for r in read(audit / "contacts.csv"):
        key = r["SectionID"]
        base, top = Decimal(r["Base_px"]), Decimal(r["Top_px"])
        assert top < base == last.get(key, base)
        last[key] = top
        if r["Reading"] in ("X", "M"):
            continue
        unit = r["Reading"].rstrip("?!")
        widths[key, unit] += (base - top) * Decimal(r["Scale_mm"]) / Decimal(r["Scale_px"]) / 10
    assert len(last) == 32
    assert {unit for _, label in widths for unit in label.split("+")} == {f"F{i}" for i in range(1, 11)}
    assert ("W01-1288", "F3") not in widths
    assert ("W01-2623", "F3") not in widths
    for key in last:
        for bed in logs[key]:
            value = widths.pop((key, bed["Phases"]))
            assert value.quantize(Decimal(".1"), rounding=ROUND_HALF_UP) == Decimal(
                bed["Thickness"] or bed["Limit_cm"])
    assert not widths
    for r in read(audit / "sections.csv"):
        if r["Grid"].startswith("CI/"):
            continue
        bed = logs[r["SectionID"]][0]
        xy = NZMG.transform(int(r["E_m"]), int(r["N_m"]))
        assert xy == pytest.approx((float(bed["Lon"]), float(bed["Lat"])), abs=1e-6)
    cores = read(audit / "cores.csv")
    assert len(cores) == 35
    # Kohn (1973), p. 63, distinguishes muddy hosts (9 and 10)
    # from the two mineral-checked clean beds (21 and 24).
    slope = {"F681", "F595", "F592", "F591"}
    for key, cm in (("On2018B", "3"), ("OB16-T02", "2.5")):
        bed, = logs[key]
        assert (bed["Thickness"], bed["SequenceScope"]) == (cm, "undifferentiated_distal")
    for core in cores:
        key = core["Core"]
        if key in slope:
            top, base = map(int, core["Kk_depth_cm"].split("-"))
            assert core["Fig7D_cm"] == "-"
            bed, = logs[key]
            if key in {"F681", "F595"}:
                assert (bed["Kind"], bed["Limit_cm"], bed["Thickness"]) == ("upper_limit", str(base - top), "")
            else:
                assert (bed["Kind"], bed["Thickness"]) == ("measurement", str(base - top))
        elif core["Reported_cm"] == "-":
            assert key not in logs
            continue
        bed, = logs[key]
        assert bed["SequenceScope"] == "undifferentiated_distal"
        for axis, coord in (("Longitude", "Lon"), ("South", "Lat")):
            d, m = core[axis].rstrip("EW").split(":")
            sign = 1 if core[axis].endswith("E") else -1
            assert float(bed[coord]) == pytest.approx(sign * (int(d) + float(m) / 60), abs=1e-8)
    assert logs["S794"][0]["Kind"] == "upper_limit"
    assert endpoints(logs["S936"][0]) == (2, 4)
    assert logs["Q585"][0]["Limit_cm"] == "0.5"
    assert logs["U950"][0]["Thickness"] == "6"
    for key, width in {"M12-R006": 8, "ODP-1124B": 144 - 127, "ODP-1125A": 74 - 63}.items():
        bed, = logs[key]
        assert (bed["Kind"], bed["Thickness"]) == ("measurement", str(width))
        assert (bed["Phases"], bed["SectionCompleteness"]) == ("undifferentiated", "complete")
        assert float(bed["Lat"]) < 0 and float(bed["Lon"]) < -176


def test_whakamaru_field_contacts_and_drill_registers():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "whakamaru-rangitawa"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    audit = DATA / "audits" / slug
    field = read(audit / "sections.csv")
    cores = read(audit / "wu-cores.csv")
    assert len(field) == 28 and len(cores) == 9
    ps, = [r for r in cores if r["SectionID"] == "PS75-100-4"]
    assert (ps["Bed_depth_cm"], ps["Samples_cm"], ps["Published_cm"]) == ("1293–1295", "", "2")
    assert set(groups) == {r["SectionID"] for r in field + cores}
    assert sum(map(len, groups.values())) == 47
    assert sum(b[0]["SectionCompleteness"] == "partial" for b in groups.values()) == 7

    # Protect the paired local readings and the cuts below reworked tops.
    cuts = {"CUR": 20, "GAL": 10, "RAN": 18, "OTA": 90, "HUT": 6, "NAP": 60}
    paired = [r for r in field if r["Basal_cm"] != "-"]
    assert len(paired) == 10
    for row in paired:
        basal, later = groups[row["SectionID"]]
        assert (basal["Phases"], later["Phases"]) == ("Basal", "Later")
        assert basal["Thickness"] == row["Basal_cm"]
        cut = cuts.get(row["SectionID"].removeprefix("M26-"), 0)
        assert later["Kind"] == ("lower_limit" if cut else "measurement")
        assert int(basal["Thickness"]) + int(later["Limit_cm"] or later["Thickness"]) == (
            int(row["Published_cm"]) - cut
        )

    def degrees(value):
        main, *parts = map(Decimal, value.split())
        offset = sum(part / 60**i for i, part in enumerate(parts, 1))
        return main - offset if main < 0 else main + offset

    for row in field + cores:
        beds = groups[row["SectionID"]]
        for axis, key in (("Lon", "Longitude"), ("Lat", "Latitude")):
            raw = row[key] if key in row else row["Archive_" + axis.lower()]
            assert abs(Decimal(beds[0][axis]) - degrees(raw)) <= Decimal("1e-9")
        if row in cores:
            assert beds[0]["SequenceScope"] == "undifferentiated_distal"
            cap = row["SectionID"] in {"RC9-113", "1124D"}
            assert beds[0]["Kind"] == ("upper_limit" if cap else "measurement")
            assert (beds[0]["Limit_cm"] or beds[0]["Thickness"]) == row["Published_cm"]


def test_aramaki_summit_identification_and_flank_stacks():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "fuji-aramaki"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    ledger = read(DATA / "audits" / slug / "localities.csv")
    profiles = {r["page"]: r for r in read(DATA / "sources/fuji-holocene/summit-sections.csv")}
    assert len(ledger) == 233
    assert {r["SectionID"] for r in ledger if r["AO_cm"]} == set(groups) - {"FJ626-09", "FJ626-11"}
    assert all(not r["SectionID"] for r in ledger if r["AM_S20_cm"])
    for page, key in [("9", "FJ626-09"), ("11", "FJ626-11"), ("19", "FJ626-19")]:
        for bed in groups[key]:
            assert bed["Site"].endswith(profiles[page]["site_id"])
            assert Decimal(bed["Lat"]) == Decimal(profiles[page]["latitude"])
            assert Decimal(bed["Lon"]) == Decimal(profiles[page]["longitude"])

    # The 230/180 pair belongs to p. 19. Page 20 reports only a clast size.
    mixed, = (r for r in ledger if r["Loc"] == "93")
    assert (mixed["AO_cm"], mixed["AP_clast_cm"], mixed["SourceID"]) == ("230", "180", "020730-4")
    base, top = groups[mixed["SectionID"]]
    assert base["Thickness"] == "80" and top["Limit_cm"] == "150"
    assert top["ThicknessCompleteness"] == "minimum"
    station, = json.loads((DATA / TABLES[slug]["archive_evidence"]).read_text())["sites"]
    assert station["id"] not in groups and station["reading"] == "occurrence_only"
    assert station["name"].endswith(profiles["20"]["site_id"])
    assert endpoints(groups["FJ626-11"][0]) == (70, 80)
    assert endpoints(groups["FJ702-058"][0]) == (0, 50)
    assert [b["Thickness"] for b in groups["FJ702-071"]] == ["4", "3"]
    assert [b["Thickness"] for b in groups["FJ702-124"]] == ["7", "11"]


def test_futatsuzuka_fall_partition_and_revised_correlations():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "fuji-futatsuzuka"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    ledger = read(DATA / "audits" / slug / "localities.csv")
    assert len(ledger) == 233
    assert {r["SectionID"] for r in ledger if r["BI_cm"]} == set(groups)
    assert len(groups) == 12
    assert all(f"FJ702-{n}" not in groups for n in (115, 120, 125, 126, 127))

    # Two primary beds under the flood deposit. The 167 cm total is a check only.
    assert [(r["Phases"], r["Thickness"]) for r in groups["FJ702-071"]] == [
        ("Tbase", "135"), ("Ttop", "32")
    ]
    ash, = groups["FJ702-124"]
    assert (ash["Thickness"], ash["SequenceScope"], ash["PhaseAttribution"]) == (
        "12", "undifferentiated_distal", "ambiguous"
    )
    minimum, = groups["FJ702-141"]
    assert (minimum["Kind"], minimum["Limit_cm"], minimum["SectionCompleteness"]) == (
        "lower_limit", "80", "partial"
    )
    # GS-FJ-23 also has a 4 cm clast diameter and a separate 4 cm Nft bed.
    assert endpoints(groups["FJ702-186"][0]) == (8, 8)
    for r in ledger:
        if r["BI_cm"]:
            bed = groups[r["SectionID"]][0]
            assert bed["Site"].endswith(r["SourceID"])
            for field in ("Lon", "Lat"):
                assert Decimal(bed[field]) == Decimal(r["Printed" + field])


def test_fuji_su1_whole_fall_excludes_fissure_and_younger_scoria():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "fuji-su-1"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    survey = read(DATA / "audits" / slug / "localities.csv")
    assert len(survey) == 233
    readings = {int(r["Loc"]): r for r in survey if r["BM_cm"]}
    assert len(readings) == 19
    assert {n for n, r in readings.items() if not r["SectionID"]} == {95, 117}
    assert {r["SectionID"] for r in readings.values() if r["SectionID"]} == set(groups)
    assert len(groups) == 17
    assert sum(bool(r["OFR732_log"]) for r in survey) == 13
    for n, record in readings.items():
        if n in (95, 117):
            assert not record["Accepted_cm"]
            continue
        bed, = groups[record["SectionID"]]
        assert bed["SectionCompleteness"] == "complete"
        assert bed["Thickness"] == record["Accepted_cm"]
        assert bed["Thickness"] == ("9.5" if n == 71 else record["BM_cm"])
        if record["OFR732_log"]:
            assert Decimal(record["Base_cm"]) - Decimal(record["Top_cm"]) == Decimal(bed["Thickness"])
        for axis in ("Lon", "Lat"):
            assert Decimal(bed[axis]) == Decimal(record["Printed" + axis])

    for n, cm in ((125, "18"), (126, "23")):
        assert readings[n]["CE_SU3_cm"] == "6"
        assert groups[f"FJ702-{n}"][0]["Thickness"] == cm
    assert groups["FJ702-136"][0]["SequenceScope"] == "undifferentiated_distal"
    trench, = groups["FJ702-182"]
    assert (trench["Phases"], trench["PhaseAttribution"], trench["Thickness"]) == ("O", "ambiguous", "8")


def test_fuji_nishifutatsuzuka_whole_scoria_and_shared_makuiwa_section():
    from benchmarks.minimum_fit_inputs import verify_phase_sums
    from benchmarks.pacific_fuji_miyaji import bounds

    slug = "fuji-nishifutatsuzuka"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    audit = DATA / "audits" / slug
    survey = read(audit / "localities.csv")
    historical = read(audit / "historical.csv")
    assert len(survey) == 233 and len(groups) == 15
    assert all(len(g) == 1 and g[0]["SectionCompleteness"] == "complete" for g in groups.values())
    readings = [r for r in survey if r["CC_cm"]]
    assert len(readings) == 12
    assert sum(bool(r["OFR732_log"]) for r in readings) == 4
    assert {r["SectionID"] for r in readings} | {r["id"] for r in historical} == set(groups)
    for r in readings:
        bed, = groups[r["SectionID"]]
        assert bed["Thickness"] == r["CC_cm"] == r["Accepted_cm"]
        assert bed["SequenceScope"] == "cumulative_all"
        for axis in ("Lon", "Lat"):
            assert Decimal(bed[axis]) == Decimal(r["Printed" + axis])
        if r["OFR732_log"]:
            assert Decimal(r["Base_cm"]) - Decimal(r["Top_cm"]) == Decimal(bed["Thickness"])
    assert groups["FJ702-134"][0]["Thickness"] == "20"  # Exclude the overlying spatter.
    assert groups["FJ702-121"][0]["Thickness"] == "5"
    assert groups["FJ702-182"][0]["Thickness"] == "10"
    assert {r["station"] for r in historical if r["id"] == "MY88-218"} == {"216", "218"}
    assert "FJ702-218" not in groups
    for r in historical:
        bed, = groups[r["id"]]
        low, high = bounds(float(r["top_px"]), float(r["base_px"]))
        if r["id"] == "MY88-218":
            assert bed["Thickness"] == "40" and low <= 40 <= high
        else:
            assert bed["ThicknessCompleteness"] == "range"
            assert (bed["Lower_cm"], bed["Upper_cm"]) == (str(low), str(high))
            assert not bed["Thickness"]
    bed, = groups["MY88-230"]
    assert (bed["Phases"], bed["PhaseAttribution"]) == ("Nft", "ambiguous")
    assert groups["MY88-933"][0]["SequenceScope"] == "undifferentiated_distal"


def test_akutan_nateekin_sections_contacts_and_sample_windows():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "akutan-nateekin"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    logs = read(DATA / "audits" / slug / "layers.csv")
    stations = {r["StationID"].upper(): r for r in
                read(DATA / "sources" / "unalaska-holocene" / "stations.csv")}
    waythomas, = read(DATA / "audits" / slug / "waythomas.csv")
    shared, = groups.pop("W76")
    assert shared["SectionID"] == waythomas["SectionID"] and waythomas["Published_section"] == "61/76"
    assert shared["SectionCompleteness"] == "complete" and endpoints(shared) == (10, 20)
    assert len(groups) == 36 and sum(map(len, groups.values())) == 51
    assert {r["SectionID"] for r in logs if r["SectionID"]} == set(groups)
    assert sum(g[0]["SectionCompleteness"] == "partial" for g in groups.values()) == 10
    totals = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    assert len({(r["Lon"], r["Lat"]) for r in totals.values()}) == len(groups) + 1
    assert endpoints(totals.pop("W76")) == (10, 20)
    assert "N1735" not in totals  # 1732 marks all values below as placeholders.
    assert endpoints(totals["N400"]) == (2, 4)
    assert totals["S128"]["Limit_cm"] == groups["S128"][0]["Thickness"] == "2"
    assert groups["S128"][0]["ThicknessCompleteness"] == "complete"
    for key, rows in groups.items():
        station = stations[totals[key]["Site"]]
        for axis in ("Long", "Lat"):
            coord = Decimal(station[axis + "_nad83"])
            assert all(abs(Decimal(row[axis[:3]]) - coord) <= Decimal("0.00000005")
                       for row in rows)
    linked = {int(r["Row"]) for r in logs if r["Table"] == "Layers" and r["SectionID"]}
    assert {931, 933, 1711, 1712, 2217, 2218} <= linked
    assert linked.isdisjoint({18, 329, 439, 596, 915, 918, 932, 985, 1146, 2127})
    assert totals["N931"]["Limit_cm"] == "9.5"  # Fall on either side of probable flow.
    assert totals["N81"]["Kind"] == "upper_limit" and totals["N81"]["Limit_cm"] == "40"
    assert totals["N1830"]["Thickness"] == "25"  # Already includes the 12 cm base.
    assert (totals["N2217"]["Lower_cm"], totals["N2217"]["Upper_cm"]) == ("25", "30")
    assert totals["K209"]["Thickness"] == "45" and len(groups["K209"]) == 1
    assert totals["K216"]["Kind"] == "lower_limit" and totals["K216"]["Limit_cm"] == "55"
    assert {r["Phases"] for r in groups["K216"]} == {"Gbase", "Gmiddle", "Gtop"}


def test_makushin_valley_airfall_sections():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "makushin-valley"
    verify_phase_sums(TABLES[slug])
    groups = sections(slug)
    totals = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    assert len(groups) == len(totals) == 35 and sum(map(len, groups.values())) == 60
    assert sum(g[0]["SectionCompleteness"] == "partial" for g in groups.values()) == 23
    source = DATA / "sources" / "unalaska-holocene"
    stations = {r["row"]: r for r in read(source / "stations.csv")}
    layers = {}
    for row in read(source / "layers.csv"):
        if row["station_id"]:
            name = row["station_id"].upper()
        layers[row["row"]] = dict(row, station=name)
    sums = defaultdict(lambda: [Decimal(), Decimal()])
    logs = read(DATA / "audits" / slug / "layers.csv")
    used = {r["LayersRow"]: r["SectionID"] for r in logs if r["SectionID"]}
    assert len(logs) == len({r["LayersRow"] for r in logs})
    assert set(used.values()) == set(groups)
    for log in logs:
        layer = layers[log["LayersRow"]]
        assert (log["Value"], log["Min"], log["Max"], log["Units"]) == (
            layer["thickness_typical"], layer["thickness_min"], layer["thickness_max"],
            layer["thickness_units"])
        if key := log["SectionID"]:
            assert layer["layer_type"] == "tephra fall"
            station = stations[log["StationsRow"]]
            assert station["StationID"].upper() == totals[key]["Site"] == log["Station"]
            assert layer["station"] == log["Station"]
            number = int(log["LayersRow"])
            scale = {"meters": 100, "centimeters": 1}[log["Units"]]
            lo = Decimal(log["Value"] or log["Min"]) * scale
            hi = Decimal(log["Value"] or log["Max"]) * scale
            if number == 884:  # CFE1 below the pumice measured in this row.
                lo = hi = 5
            elif number == 1642:  # Only the sampled top is documented.
                lo = hi = 20
            if number != 660:  # Extra clast concentration pinches out.
                sums[key][0] += lo
            sums[key][1] += 53 if number == 592 else hi
            for axis in ("Long", "Lat"):
                coord = Decimal(station[axis + "_nad83"])
                assert abs(Decimal(totals[key][axis[:3]]) - coord) <= Decimal("0.00000005")
    for key, row in totals.items():
        lo, hi = sums[key]
        assert lo == Decimal(row["Thickness"] or row["Limit_cm"] or row["Lower_cm"])
        if row["Kind"] != "lower_limit":
            assert hi == Decimal(row["Thickness"] or row["Upper_cm"])
    assert set(used).isdisjoint({"82", "107", "167", "411", "1530", "1657", "1837", "1863"})
    assert used["445"] == "M445" and totals["M445"]["Thickness"] == "2.5"
    assert totals["M445"]["Lon"] != totals["M2224"]["Lon"]
    complete = {"M105-Ash": (105, 106), "M248-Ash": (247,), "M361-Ash": (360,),
                "M415-Lower": (415,), "M415-Ash": (408,), "M486-Ash": (486,),
                "M619-Ash": (625, 626), "M1663-Upper": (1663,), "M1663-Ash": (1661, 1662)}
    for identity, numbers in complete.items():
        key = identity.split("-")[0]
        bed, = [r for r in groups[key] if r["EvidenceID"] == identity]
        assert bed["ThicknessCompleteness"] == "complete" and bed["Kind"] == "measurement"
        assert bed["SectionCompleteness"] == "partial" and totals[key]["Kind"] == "lower_limit"
        for number in numbers:
            layer = layers[str(number)]
            assert used[str(number)] == key
            assert layer["contact_lower"] == layer["contact_upper"] == "planar parallel"
    assert totals["M884"]["Thickness"] == "5"  # Quoted CFE1 below the 3 cm pumice.
    assert totals["M1634"]["Thickness"] == "141.5"  # 39 cm ash in two parts, once.
    assert totals["M1642"]["Limit_cm"] == "51"  # Reject the 100 cm placeholder.
    assert totals["M585"]["Limit_cm"] == "240"
    upper, = [r for r in groups["M585"] if r["Phases"] == "Upper"]
    assert (upper["Lower_cm"], upper["Upper_cm"]) == ("195", "223")
    assert (totals["M659"]["Lower_cm"], totals["M659"]["Upper_cm"]) == ("45", "52")
    assert {r["Phases"] for r in groups["M2224"]} == {"Lower", "Ash"}


def test_futamata_falls_exclude_the_two_current_deposits():
    beds = sections("sakurajima-bunmei")["JMA-V45"]
    contacts = [(165, 221), (221, 291), (291, 360), (705, 795), (795, 853), (853, 1075), (1520, 1856)]
    assert [int(b["Thickness"]) for b in beds] == [base - top for top, base in contacts]
    assert len({b["Phases"] for b in beds}) == len(beds)
    assert all(b["SequenceScope"] == "single_phase" and b["PhaseAttribution"] == "certain" for b in beds)
    total = expanded_rows("sakurajima-bunmei")["JMA-V45"]
    assert {(b["Lon"], b["Lat"]) for b in beds} == {(total["Lon"], total["Lat"])}
    assert int(total["Thickness"]) == 1856 - 165 - (705 - 360) - (1520 - 1075) == 901


def test_jma_contacts_and_host_ceilings():
    for slug, key, top, base in [
        ("sakurajima-anei", "JMA-V43", 515, 802), ("aira-osumi", "JMA-V35", 6253, 6310),
        ("kikai-akahoya", "JMA-V23", 72, 122), ("kikai-akahoya", "JMA-V48", 405, 480),
    ]:
        bed, = sections(slug)[key]
        assert (bed["Kind"], bed["Limit_cm"], bed["Thickness"]) == ("upper_limit", str(base - top), "")
        assert (bed["SectionCompleteness"], bed["PhaseAttribution"]) == ("partial", "unknown")
        if slug != "kikai-akahoya":
            assert endpoints(expanded_rows(slug)[key]) == (0, base - top)
    ash, = sections("aso-4")["JMA-V12"]
    assert endpoints(ash) == (1820 - 1800, 20)
    kikai = sections("kikai-akahoya")
    assert endpoints(kikai["JMA-V40"][0]) == (2845 - 2814, 31)
    assert endpoints(kikai["JMA-V42"][0]) == (20, 6795 - 6770)
    for row in read(DATA / "audits/kikai-akahoya/boreholes.csv"):
        assert kikai[row["SectionID"]] == [row]
        assert row["SequenceScope"] == "undifferentiated_distal"
        assert row["SectionID"] not in expanded_rows("kikai-akahoya")


def test_toya_terrace_scales_and_repeat_screen():
    survey = expanded_rows("toya")
    sites = sections("toya")
    ledger = read(DATA / "audits/toya/terrace-register.csv")
    held = {r["EvidenceID"] for r in ledger if r["Decision"] == "hold"}
    assert held == {"MY88-05", "MY88-15"}
    assert not held.intersection(survey.keys() | sites.keys())
    accepted = {r["EvidenceID"]: r for r in ledger if r["Decision"] == "accept"}
    assert set(accepted) == {k for k in survey if k.startswith(("MY88-", "AZ95-"))}
    assert len(accepted) == 21
    for key, pick in accepted.items():
        bed, = sites[key]
        assert (bed["Lon"], bed["Lat"]) == (pick["Lon"], pick["Lat"])
        assert endpoints(bed) == endpoints(survey[key])
        if pick["Method"] == "Scaled":
            pixels = int(pick["BaseY"]) - int(pick["TopY"])
            error, lo, hi = (6, 99, 103) if key.startswith("AZ95-") else (2, 60, 64)
            assert endpoints(bed) == (100 * (pixels - error) // hi, -(-100 * (pixels + error) // lo))


def test_field_sections_at_villa_la_angostura():
    logs = sections("cordon-caulle-2011")
    # The lake and road are at 43 minutes south of 40°S, two minutes north of print.
    lake, = logs["PC-C12-LP"]
    assert float(lake["Lat"]) == pytest.approx(-40 - 43/60 - 12/3600, abs=1e-8)
    assert float(lake["Lon"]) == pytest.approx(-71 - 47/60 - 51/3600, abs=1e-8)
    assert (lake["Kind"], lake["Limit_cm"], lake["SectionCompleteness"]) == ("lower_limit", "30", "partial")
    for key, seconds in (("PC-C12-TC", (19, 39, 50)), ("PC-C12-CPEM", (55, 38, 49))):
        bed, = logs[key]
        lat_sec, lon_min, lon_sec = seconds
        assert float(bed["Lat"]) == pytest.approx(-40 - 45/60 - lat_sec/3600, abs=1e-8)
        assert float(bed["Lon"]) == pytest.approx(-71 - lon_min/60 - lon_sec/3600, abs=1e-8)
        assert (bed["Kind"], bed["Limit_cm"], bed["SectionCompleteness"]) == (
            "lower_limit", "30", "partial")


def test_shinji_and_kyushu_sections_are_distinct_from_unit_a_and_iyo():
    logs = sections("kikai-akahoya")
    opening = expanded_rows("kikai-akahoya")
    new = read(DATA / "audits/kikai-akahoya/shinji.csv")
    assert len(new) == len({(r["Lon"], r["Lat"]) for r in new}) == 10
    for bed in new:
        assert logs[bed["SectionID"]] == [bed]
        assert bed["SectionID"] not in opening
        assert bed["SequenceScope"] == "undifferentiated_distal"
    assert endpoints(logs["KA-NKW1"][0]) == (Decimal("0.5"), Decimal("2.5"))
    for key, limit in (("KA-KOK-K2", "20"), ("KA-KSM3", "3")):
        bed, = logs[key]
        assert (bed["Kind"], bed["Limit_cm"]) == ("lower_limit", limit)
    for key in ("KA-NKW4", "KA-NKW5", "KA-NIH5"):
        bed, = logs[key]
        assert (bed["Kind"], bed["SectionCompleteness"]) == ("upper_limit", "partial")
    aira = sections("aira-osumi")
    survey = expanded_rows("aira-osumi")
    for bed in beds_with_current_origin("aira-osumi", "audits/aira-osumi/seto.csv"):
        key = bed["EvidenceID"]
        assert aira[key] == [bed]
        assert endpoints(bed) == endpoints(survey[key])
        assert bed["PhaseAttribution"] == "unknown"
    assert endpoints(survey["AT-KASH94"]) == (150, 150)
    assert endpoints(survey["AT-AYA33"]) == (100, 100)
    assert endpoints(survey["AT-T82-06"]) == (7, 20)
    iyo, = aira["AT-IYO8"]
    assert (iyo["Thickness"], iyo["PhaseAttribution"]) == ("50", "unknown")
    assert expanded_rows("aira-osumi")["AT-IYO8"]["Thickness"] == "50"


def excavation_caps(slug):
    groups = sections(slug)
    walls = read(DATA / "sources" / slug / "excavations.csv")
    for bed in walls:
        assert groups[bed["SectionID"]] == [bed]
        assert bed["Kind"] == "upper_limit" and bed["SectionCompleteness"] == "complete"
    return {r["SectionID"]: r["Limit_cm"] for r in walls}


def test_sakurajima_p17_inventory():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-p17"
    verify_phase_sums(TABLES[slug])
    ledger = read(DATA / "audits" / slug / "stations.csv")
    marks = {int(r["Mark"]): r for r in ledger}
    caps = excavation_caps("sakurajima-p17")
    assert len(marks) == len(ledger) == 48
    assert set(marks) == set(range(24, 40)) | set(range(40, 86, 2)) | set(range(86, 95))
    rows = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    kept = [r for r in ledger if r["Kind"]]
    assert len(kept) == 31 and len(rows) == len(kept) + 2 + len(caps) - 1
    assert rows.keys() - {r["SectionID"] for r in kept} == {"P17-core-A", "P17-core-B"} | (caps.keys() - {"P17-27"})
    for r in kept:
        row = rows[r["SectionID"]]
        assert all(row[f] == r[f] for f in ("Kind", "Lon", "Lat"))
        if r["SectionID"] == "P17-27":
            assert r["Selected_cm"] == "13"
            assert row["Limit_cm"] == str(9 + 13 + 6)
        else:
            assert (row["Limit_cm"] or row["Thickness"]) == r["Selected_cm"]
    for copy, original in [(66, 29), (91, 44)]:
        assert marks[copy]["Decision"] == "repeat"
        assert marks[copy]["SectionID"] == marks[original]["SectionID"]
    assert rows["P17-44"]["Thickness"] == "31" and marks[91]["Reread_cm"] == ">15"
    assert rows["P17-44"]["Lon"] == marks[91]["NativeLon"]
    assert rows["P17-58"]["Thickness"] == "8" and marks[35]["Decision"] == "occurrence"
    assert marks[84]["Decision"] == "density current" and not marks[84]["SectionID"]
    assert {k: r["Limit_cm"] for k, r in rows.items() if r["Kind"] == "upper_limit"} == {
        "P17-26": "16", **caps, "P17-36": "35", "P17-80": str(371 - 361)}
    beds = read(DATA / TABLES[slug]["phases_file"])
    assert {r["SectionID"] for r in beds if r["SequenceScope"] == "cumulative_all"} == {
        "P17-87", "P17-88", "P17-89", "P17-90", "P17-core-B"}
    cores = read(DATA / "audits" / slug / "cores.csv")
    assert len(cores) == 4 and len(beds) == 35 + len(caps) - 1
    indexed = {r["EvidenceID"]: r for r in beds}
    for pick in cores:
        row = indexed[pick["EvidenceID"]]
        assert all(row[f] == pick[f] for f in ("SectionID", "Lon", "Lat", "Phases"))
        px = Decimal(pick["Fig2_base"]) - Decimal(pick["Fig2_top"])
        cm = round(100 * px / Decimal(pick["PixelsPerMetre"]))
        assert row["Thickness"] == pick["Thickness_cm"] == str(cm)
    assert rows["P17-core-A"]["Thickness"] == str(8 + 26 + 39)
    assert rows["P17-core-B"]["Thickness"] == "60"


def test_misti_sacarosa_station_registration_and_logged_beds():
    """Replay the corrected graticule, qualifiers and three UTM columns."""
    import numpy as np
    from pyproj import Transformer

    slug = "misti-sacarosa"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    totals = expanded_rows(slug)
    check_section_counts(slug, groups)
    assert groups.keys() == totals.keys()

    def pixel(r):
        return [float(r["X_px"]), float(r["Y_px"]), 1.]

    ticks = read(audit / "ticks.csv")
    axes = []
    for axis in ("longitude", "latitude"):
        points = [r for r in ticks if r["Axis"] == axis]
        axes.append(np.linalg.lstsq([pixel(r) for r in points],
                                    [float(r["Used"]) for r in points], rcond=None)[0])
    marks = read(audit / "marks.csv")
    assert [r["ID"] for r in marks] == [f"H{i:02d}" for i in range(1, 38)] + ["X75"]
    assert marks[-1]["Kind"] == "unassigned" and "X75" not in groups
    for r in marks[:-1]:
        key = r["ID"]
        bed, = groups[key]
        assert (bed["Phases"], bed["SequenceScope"]) == ("ALL", "cumulative_all")
        location = np.asarray(axes) @ pixel(r)
        partial = r["First_cm"].startswith(">")
        assert bed["SectionCompleteness"] == ("partial" if partial else "complete")
        for row in (bed, totals[key]):
            assert row["Kind"] == r["Kind"] == ("lower_limit" if partial else "measurement")
            assert row["Limit_cm" if partial else "Thickness"] == r["First_cm"].lstrip(">")
        fixes = [[float(q["Lon"]), float(q["Lat"])] for q in (r, bed, totals[key])]
        assert np.allclose(fixes, location, rtol=0, atol=6e-8)

    utm = Transformer.from_crs(32719, 4326, always_xy=True)
    logs = {r["ID"]: r for r in read(audit / "logs.csv")}
    assert set(logs) == {"C04", "C06", "C16"}
    for key, e, n, beds in (("C04", 233454, 8198282, [45, 52]),
                            ("C06", 231326, 8192392, [45, 65]),
                            ("C16", 233192, 8189292, [10, 20, 60, 4])):
        r = logs[key]
        assert (int(r["E"]), int(r["N"])) == (e, n)
        assert [int(x) for x in r["Base_to_top_cm"].split("+")] == beds
        assert int(r["Printed_cm"]) == (101 if key == "C16" else sum(beds))
        assert int(totals[key]["Thickness"]) == int(r["Used_cm"]) == sum(beds)
        assert {b["Phases"]: int(b["Thickness"]) for b in groups[key]} == {
            "Lower": beds[0], "Upper": sum(beds[1:])}
        for row in [totals[key], *groups[key]]:
            assert np.allclose([float(row["Lon"]), float(row["Lat"])],
                               utm.transform(e, n), rtol=0, atol=6e-8)


def test_zavaritskii_1831_sections_and_locations():
    """Replay station registration and the two depth scales at Vodopadny."""
    import numpy as np

    slug = "zavaritskii-1831"
    case = TABLES[slug]
    audit = (DATA / case["audit"]).parent
    groups = sections(slug)
    totals = expanded_rows(slug)
    check_section_counts(slug, groups)
    assert groups.keys() == totals.keys()
    assert {k: r["Limit_cm"] for k, r in totals.items() if r["Kind"] == "lower_limit"} == {
        "SM01118": "90", "B24": "25", "U-KOM1": "7", "U7608": "5", "C-31": "10",
    }
    house, = groups["C-31"]
    assert house["Limit_cm"] == "10" and house["ThicknessCompleteness"] == "minimum"
    assert house["SectionCompleteness"] == "partial" and house["PhaseAttribution"] == "ambiguous"
    assert totals["C-V154"]["Thickness"] == "6.5"
    pairs = {k for k, rows in groups.items() if len(rows) > 1}
    assert pairs == {"SM5607", "SM11607", "SM10007", "SM9107", "SM1607", "SM117"}
    for key in pairs:
        basal, upper = groups[key]
        assert (basal["Phases"], upper["Phases"]) == ("BasalAsh", "CoarseFall")
        assert Decimal(basal["Thickness"]) + Decimal(upper["Thickness"]) == Decimal(totals[key]["Thickness"])

    logs = {r["Pick"]: r for r in read(audit / "logs.csv")}
    for key, row in logs.items():
        height = float(row["Base"]) - float(row["Top"])
        span = float(row["TickEnd"]) - float(row["Tick0"])
        assert abs(height * float(row["Axis_span_cm"]) / span - float(row["Read_cm"])) < .16, key
        event = totals[row["SectionID"]]
        assert Decimal(row["Used_cm"]) == Decimal(event["Thickness"] or event["Limit_cm"])
    assert logs["D09"]["Read_cm"] == "13.3"
    assert totals["SM9107"]["Thickness"] == "6.5"
    assert [totals["U" + k]["Lon"] for k in ("7508", "7608", "8108")] == [
        "150.3186333", "150.3191", "150.32035",
    ]

    controls = read(audit / "controls.csv")
    marks = read(audit / "marks.csv")
    assert len({r["ID"] for r in marks}) == len(marks) == 49
    for mark in marks:
        for axis, coord, component in (("E", "X", "Lon"), ("N", "Y", "Lat")):
            points = [(float(r["Position"]), float(r["Degrees"])) for r in controls
                      if r["Panel"] == mark["Panel"] and r["Axis"] == axis]
            line = np.polyfit(*zip(*points), 1)
            estimate = np.polyval(line, float(mark[coord]))
            assert abs(estimate - float(mark["Map" + component])) < 5.1e-7
            if mark["SectionID"] == mark["ID"] or mark["ID"] in {"R11607", "R9107"}:
                assert totals[mark["SectionID"]][component] == mark["Map" + component]
    assert "B10" not in totals and "B11" not in totals
    assert totals["SM117"]["Thickness"] == "50"
    assert totals["SM34"]["Thickness"] == "30"


def test_monte_burney_mb1_sections_and_contacts():
    """Keep the two Ruta 257 cuts separate and preserve the field bounds."""
    slug = "monte-burney-mb1"
    case = TABLES[slug]
    groups = sections(slug)
    audit = (DATA / case["audit"]).parent
    sites = {r["SectionID"]: r for r in read(audit / "sections.csv")}
    totals = expanded_rows(slug)
    check_section_counts(slug, groups)
    assert groups.keys() == sites.keys() == totals.keys()
    positions = defaultdict(set)
    for key, (r,) in groups.items():
        assert r["Phases"] == "undifferentiated" and r["SequenceScope"] == "undifferentiated_distal"
        assert r["SectionCompleteness"] == sites[key]["SectionCompleteness"] == (
            "partial" if key == "TG" else "complete")
        assert all(r[k] == sites[key][k] == totals[key][k] for k in ("Lon", "Lat"))
        positions[r["Lon"], r["Lat"]].add(key)
    assert [keys for keys in positions.values() if len(keys) > 1] == [{"R21", "R23"}]
    assert totals["R21"]["Thickness"] == totals["R23"]["Thickness"] == "4"
    assert totals["TG"]["Kind"] == "lower_limit" and totals["TG"]["Limit_cm"] == "5"
    assert {k: (r["Lower_cm"], r["Upper_cm"]) for k, r in totals.items() if r["Kind"] == "interval"} == {
        "GC2": ("0.1", "0.2"), "SK1": ("2", "3"), "EO-2": ("2", "5"),
        "ROH-2": ("3", "5"), "AR-1": ("10", "12"),
    }
    for key, top, bottom in (("CH1", "515.1", "515.3"), ("PBR", "368", "371"),
                             ("ES1", "302", "328"), ("LMP3", "47.5", "50")):
        assert Decimal(totals[key]["Thickness"]) == Decimal(bottom) - Decimal(top)

    def signed_degrees(dms):
        degree, minute, second = map(float, dms.split())
        return -(degree + minute / 60 + second / 3600)

    register = {r["station"]: r for r in read(DATA / "sources/reclus-r1/D18-sites.csv")}
    for key in ("EO-2", "ROH-2", "AR-1"):
        for axis, label in (("Lon", "longitude_W"), ("Lat", "latitude_S")):
            assert abs(float(totals[key][axis]) - signed_degrees(register[key][label])) < 1e-9


def test_michinmahuida_lepue_separates_surges_gaps_and_holes():
    """Reconcile logged fallout with the maxima and incomplete exposures."""
    slug = "michinmahuida-lepue"
    case = TABLES[slug]
    groups = sections(slug)
    ledger = read((DATA / case["audit"]).parent / "sections.csv")
    sites = {r["SectionID"]: r for r in ledger if r["Decision"] != "excluded"}
    totals = {r["EvidenceID"]: r for r in read(DATA / case["reported_file"])}
    assert sites.keys() == groups.keys() == totals.keys() | {"PIL"}
    assert len(sites) == 55 and sum(len(g) for g in groups.values()) == 62
    wet, = groups["T20"]
    assert (wet["Phases"], wet["Thickness"], wet["ThicknessCompleteness"],
            wet["SectionCompleteness"]) == ("W", "50", "complete", "partial")
    for key, beds in groups.items():
        site = sites[key]
        assert all(all(b[k] == site[k] for k in ("Lon", "Lat", "SectionCompleteness")) for b in beds)
        if key in totals:
            assert site["Decision"] == totals[key]["Kind"]
    assert len({(r["Lon"], r["Lat"]) for r in sites.values()}) == len(sites)
    assert [(b["Phases"], b["Thickness"]) for b in groups["S9D"]] == [("M1", "30"), ("W", "26")]
    assert totals["S9D"]["Thickness"] == "56"
    assert [(b["Phases"], endpoints(b)) for b in groups["LZ"]] == [
        ("M1", (0, 1)), ("W", (2, 2)), ("M2", (8, 8))]
    assert endpoints(totals["LZ"]) == (10, 11)
    assert groups["PIL"][0]["SectionCompleteness"] == "partial"
    assert endpoints(groups["PIL"][0]) == (0, 13)
    assert {k: int(r["Limit_cm"]) for k, r in totals.items() if r["Kind"] == "lower_limit"} == {
        "S4": 72, "S6": 105, "S8": 176, "P4": 170, "S1": 54, "S13": 50, "T20": 50,
        "SL2": 5, "SL3": 8, "3098": 30, "3100": 25}
    assert [(totals[k]["Lat"], totals[k]["Thickness"]) for k in ("1233C", "1233D")] == [
        ("-41.00005000", "8"), ("-41.00015000", "12")]
    for key in ("CQR", "PUN"):
        assert -74 < float(totals[key]["Lon"]) < -73
    assert not {"P1", "LEP", "TEO", "S9B"} & groups.keys()


def test_sakurajima_p15_fall_inventory():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-p15"
    record = TABLES[slug]
    verify_phase_sums(record)
    audit = DATA / "audits" / slug
    ledger = read(audit / "stations.csv")
    marks = {int(r["Mark"]): r for r in ledger}
    caps = excavation_caps("sakurajima-p15")
    assert len(ledger) == 25
    assert set(marks) == set(range(17, 25)) | set(range(25, 42, 2)) | set(range(43, 51))
    assert marks[41]["Decision"] == "density current" and not marks[41]["SectionID"]
    assert marks[47]["Reread_cm"] == "scat" and marks[47]["Decision"] == "repeat"
    assert marks[27]["SectionID"] == marks[47]["SectionID"] == "P15-27"
    beds = read(DATA / record["phases_file"])
    rows = {r["SectionID"]: r for r in beds}
    assert len(beds) == len(rows) == 13 + len(caps)
    assert rows["P15-27"]["Thickness"] == "11"
    assert rows["P15-27"]["Lon"] == marks[47]["NativeLon"]
    assert {k: r["Limit_cm"] for k, r in rows.items() if r["Kind"] == "upper_limit"} == {
        "P15-18": "15", "P15-19": "11", **caps}
    assert rows["P15-18"]["PhaseAttribution"] == "ambiguous"
    assert {r["SectionCompleteness"] for r in beds} == {"complete"}
    assert {k for k, r in rows.items() if r["SequenceScope"] == "cumulative_all"} == {
        "P15-45", "P15-46", "P15-core-A", "P15-core-B"}
    assert {i for i, r in marks.items() if r["Kind"]} == {
        18, 19, 25, 27, 29, 31, 33, 35, 37, 45, 46}
    for r in ledger:
        if r["Kind"]:
            row = rows[r["SectionID"]]
            assert all(row[key] == r[key] for key in ("Kind", "Lon", "Lat"))
            assert (row["Limit_cm"] or row["Thickness"]) == r["Selected_cm"]
    cores = read(audit / "cores.csv")
    assert {r["SectionID"] for r in cores} == {"P15-core-A", "P15-core-B"}
    for r in cores:
        span = float(r["Fig2_base"]) - float(r["Fig2_top"])
        row = rows[r["SectionID"]]
        assert round(span * 100 / 208) == int(row["Thickness"]) == int(r["Thickness_cm"])
        assert (row["Lon"], row["Lat"]) == (r["Lon"], r["Lat"])


def test_sakurajima_p12_uwaba_inventory():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-p12"
    record = TABLES[slug]
    verify_phase_sums(record)
    audit = DATA / "audits" / slug
    ledger = read(audit / "stations.csv")
    marks = {int(r["Mark"]): r for r in ledger}
    caps = excavation_caps("sakurajima-p12")
    assert len(ledger) == 29
    assert set(marks) == set(range(23, 30)) | set(range(30, 58, 2)) | set(range(58, 66))
    assert {i for i, r in marks.items() if not r["SectionID"]} == {23, 24, 27, 28, 29, 60}
    beds = read(DATA / record["phases_file"])
    rows = {r["SectionID"]: r for r in beds}
    assert len(beds) == len(rows) == len({(r["Lon"], r["Lat"]) for r in beds}) == 22 + len(caps)
    assert {r["SectionCompleteness"] for r in beds} == {"complete"}
    assert all(row["Kind"] == "measurement" for k, row in rows.items() if k not in caps)
    assert {i for i, r in marks.items() if r["Decision"] == "repeat"} == {40, 52}
    for repeated, kept, first, selected in [(40, 61, "22", "15"), (52, 25, "8", "8")]:
        key = marks[kept]["SectionID"]
        assert marks[repeated]["SectionID"] == key
        assert marks[repeated]["Reread_cm"] == first
        assert not marks[repeated]["Kind"]
        assert rows[key]["Thickness"] == selected
        assert rows[key]["Lon"] == marks[kept]["NativeLon"]
    for r in ledger:
        if r["Kind"]:
            row = rows[r["SectionID"]]
            assert all(row[k] == r[k] for k in ("Kind", "Lon", "Lat"))
            assert row["Thickness"] == r["Selected_cm"] == r["Reread_cm"]
    assert [rows[f"P12-{i}"]["Thickness"] for i in (46, 54, 56)] == ["42", "15", "10"]
    assert {k for k, r in rows.items() if r["SequenceScope"] == "cumulative_all"} == {
        "P12-54", "P12-56", "P12-58", "P12-59", "P12-61", "P12-62", "P12-63",
        "P12-64", "P12-65", "P12-core-B"}
    core, = read(audit / "cores.csv")
    row = rows["P12-core-B"]
    span = float(core["Fig2_base"]) - float(core["Fig2_top"])
    assert round(span * 100 / 208) == int(row["Thickness"]) == 58
    assert (row["Lon"], row["Lat"]) == (core["Lon"], core["Lat"])


def test_sakurajima_p7_takatoge_sections():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-p7"
    record = TABLES[slug]
    verify_phase_sums(record)
    audit = DATA / "audits" / slug
    ledger = read(audit / "stations.csv")
    marks = {int(r["Mark"]): r for r in ledger}
    caps = excavation_caps("sakurajima-p7")
    assert len(ledger) == len(marks) == 40
    assert set(marks) == set(range(21, 31)) | set(range(31, 69, 2)) | set(range(69, 80))
    assert {i for i, r in marks.items() if not r["SectionID"]} == {21, 23, 25, 27, 29, 30, 69, 76}
    assert marks[45]["SectionID"] == marks[75]["SectionID"] == "P7-75"
    assert marks[45]["Decision"] == "repeat" and not marks[45]["Kind"]
    beds = read(DATA / record["phases_file"])
    by_site = defaultdict(list)
    for r in beds:
        by_site[r["SectionID"]].append(r)
    assert len(beds) == 35 + len(caps)
    assert len(by_site) == len({(r["Lon"], r["Lat"]) for r in beds}) == 34 + len(caps)
    assert {r["SectionID"] for r in beds if r["SectionCompleteness"] == "partial"} == {"P7-41"}
    assert by_site["P7-41"][0]["Limit_cm"] == "22"
    assert by_site["P7-41"][0]["Kind"] == "lower_limit"
    assert {r["SectionID"]: (r["Lower_cm"], r["Upper_cm"]) for r in beds
            if r["Kind"] == "interval"} == {"P7-26": ("8", "24"), "P7-65": ("1", "2")}
    for mark in ledger:
        assert mark["First_cm"] == mark["Reread_cm"]
        if not mark["Kind"]:
            continue
        row, = by_site[mark["SectionID"]]
        assert all(row[k] == mark[k] for k in ("Kind", "Lon", "Lat"))
        value = row["Thickness"] or row["Limit_cm"] or row["Lower_cm"] + "-" + row["Upper_cm"]
        assert value == mark["Selected_cm"]
    assert [by_site[f"P7-{i}"][0]["Thickness"] for i in (61, 63, 67, 75)] == ["2", "1", "380", "60"]
    assert by_site["P7-65"][0]["SequenceScope"] == "undifferentiated_distal"
    assert by_site["P7-F"][0]["Thickness"] == "250"
    assert by_site["P7-D"][0]["Thickness"] == "24"
    core = by_site["P7-core-A"]
    assert [(r["Phases"], r["Thickness"], r["PhaseAttribution"]) for r in core] == [
        ("A-pumice", "8", "certain"), ("A-ash", "24", "ambiguous")]
    for r, pick in zip(core, read(audit / "cores.csv"), strict=True):
        span = float(pick["Fig2_base"]) - float(pick["Fig2_top"])
        assert round(span * 100 / float(pick["PixelsPerMetre"])) == int(r["Thickness"])
        assert (r["Lon"], r["Lat"]) == (pick["Lon"], pick["Lat"])


def test_atitlan_w_fall_and_distal_cores():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "atitlan-w"
    record = TABLES[slug]
    verify_phase_sums(record)
    audit = DATA / "audits" / slug
    marks = read(audit / "stations.csv")
    assert [int(r["Mark"]) for r in marks] == list(range(1, 42))
    beds = read(DATA / record["phases_file"])
    sites = {r["SectionID"]: r for r in beds}
    assert len(sites) == len(beds) == 25
    assert len({(r["Lon"], r["Lat"]) for r in beds}) == 24
    assert Counter(r["SequenceScope"] for r in beds) == {
        "cumulative_all": 18, "undifferentiated_distal": 7,
    }
    for m in marks:
        if m["SectionID"]:
            r = sites[m["SectionID"]]
            assert (m["Longitude"], m["Latitude"]) == (r["Lon"], r["Lat"])
            if m["Unit"]:
                assert Decimal(m["Label"]) * {"m": 100, "cm": 1}[m["Unit"]] == Decimal(r["Thickness"])
    assert [m["Label"] for m in marks[16:27]] == ["X"] * 11
    assert all(not m["SectionID"] for m in marks[16:27] + marks[31:39])
    assert {r["SectionID"] for r in beds if r["SectionCompleteness"] == "partial"} == {"G17-70"}
    assert (sites["G17-70"]["Kind"], sites["G17-70"]["Limit_cm"]) == ("lower_limit", "200")
    assert sites["G17-42"]["Thickness"] == "200" and "G17-36" not in sites
    assert [sites[f"W-G{i}"]["Thickness"] for i in range(28, 32)] == ["5", "5", "3", "6"]
    # The two PI-7 holes have one site locator. They are separate records of the same bed.
    assert [(sites[h]["Lon"], sites[h]["Lat"], sites[h]["Thickness"])
            for h in ("7A-30E-3", "7B-40E-1")] == [
        ("-89.79474", "16.99539", "8"), ("-89.79474", "16.99539", "12"),
    ]
    assert "M66-229" not in sites
    assert sites["M66-230"]["Thickness"] == "4"
    assert "269–273" in sites["M66-230"]["Reference"]
    receipt = json.loads((audit / "provenance.json").read_text())
    for path, digest in receipt["files"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest


def test_tenpyo_hoji_stations_and_log_picks():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-tenpyo-hoji"
    verify_phase_sums(TABLES[slug])
    audit = DATA / "audits" / slug
    groups = sections(slug)
    assert len(groups) == 25 and all(len(beds) == 1 for beds in groups.values())
    beds = {key: rows[0] for key, rows in groups.items()}
    assert len({(r["Lon"], r["Lat"]) for r in beds.values()}) == len(groups)
    assert {k for k, r in beds.items() if r["SequenceScope"] == "cumulative_all"} == {
        "P4-54", "P4-55", "P4-56"}
    assert {k for k, r in beds.items() if r["SectionCompleteness"] == "partial"} == {"P4-B"}
    assert {k: r["Limit_cm"] for k, r in beds.items() if r["Kind"] == "upper_limit"} == {
        "P4-KJW02": "12", "P4-KJT07S": "15"}
    inventory = read(audit / "stations.csv")
    marks = {int(row["Mark"]): row for row in inventory}
    assert len(inventory) == len(marks) == 22
    assert set(marks) == {18, 19, *range(20, 53, 2), 54, 55, 56}
    assert marks[19]["First_cm"] == "scat?" and not marks[19]["SectionID"]
    for i, mark in marks.items():
        assert mark["First_cm"] == mark["Reread_cm"]
        if i != 19:
            row = beds[f"P4-{i}"]
            assert mark["SectionID"] == row["SectionID"]
            assert mark["Selected_cm"] == mark["First_cm"] == row["Thickness"]
            assert all(mark[k] == row[k] for k in ("Lon", "Lat", "Kind"))
    assert [beds[f"P4-{i}"]["Thickness"] for i in (18, 20, 52)] == ["5", "26", "2"]
    logs = read(audit / "logs.csv")
    assert [pick["SectionID"] for pick in logs] == ["P4-core-A", "P4-B"]
    for pick in logs:
        row = beds[pick["SectionID"]]
        assert all(pick[k] == row[k] for k in ("Lon", "Lat", "Kind"))
        span = float(pick["Log_base"]) - float(pick["Log_top"])
        cm = span * 100 / float(pick["PixelsPerMetre"])
        if pick["SectionID"] == "P4-B":
            assert row["Kind"] == "lower_limit" and int(row["Limit_cm"]) == int(cm) == 8
        else:
            assert int(row["Thickness"]) == round(cm) == 19


def test_take_pumice_beds_and_map_totals():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-take"
    verify_phase_sums(TABLES[slug])
    audit = DATA / "audits" / slug
    groups = sections(slug)
    totals = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    assert totals.keys() == groups.keys()
    assert len(groups) == len({(r["Lon"], r["Lat"]) for r in totals.values()}) == 21
    assert {k for k, v in groups.items() if v[0]["SectionCompleteness"] == "partial"} == {
        "P5-T03", "P5-T04"}
    marks = read(audit / "stations.csv")
    assert len(marks) == 24
    assert {int(m["Mark"]) for m in marks if not m["SectionID"]} == {18, 19, 20, 21, 24, 27}
    for m in marks:
        if key := m["SectionID"]:
            row = totals[key]
            assert all(m[k] == row[k] for k in ("Lon", "Lat", "Kind"))
            assert m["Selected_cm"] == (row["Thickness"] or row["Lower_cm"] + "–" + row["Upper_cm"])
    logs = defaultdict(list)
    for r in read(audit / "logs.csv"):
        key = r["SectionID"]
        width = float(r["Fig2_base"]) - float(r["Fig2_top"])
        assert int(r["Scaled_cm"]) == round(width * 500 / 472)
        if r["Mark"]:
            assert float(r["Offset_m"]) < 45 and float(r["LeaveOut_m"]) < 88
        if r["Decision"] == "phase":
            logs[key].append(r)
        elif r["Decision"] == "check only":
            assert abs(int(r["Scaled_cm"]) - int(totals[key]["Thickness"])) <= 1
        else:
            assert r["Unit"] == "T03g" and r["Decision"] == "unresolved ash"
    assert set(logs) == {k for k, v in groups.items() if len(v) > 1} == {
        "P5-T03", "P5-T04", "P5-T05"}
    for key, beds in logs.items():
        assert all(float(a["Fig2_top"]) >= float(b["Fig2_base"]) for a, b in zip(beds, beds[1:]))
        assert [r["Unit"] for r in beds] == [r["Phases"] for r in groups[key]]
        expected = [int(r["Scaled_cm"]) for r in beds]
        if key == "P5-T05":  # Preserve the more precise mapped sum.
            expected = [round(169 * width / (59 + 100)) for width in (59, 100)]
        assert [int(r["Thickness"]) for r in groups[key]] == expected
    assert totals["P5-T03"]["Limit_cm"] == "161"
    assert totals["P5-T04"]["Limit_cm"] == "66"
    assert totals["P5-T05"]["Thickness"] == "169"
    assert totals["P5-core-B"]["Kind"] == "upper_limit"
    assert totals["P5-core-B"]["Limit_cm"] == "60"


def test_sakurajima_p11_sueyoshi_sections():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-p11"
    record = TABLES[slug]
    verify_phase_sums(record)
    audit = DATA / "audits" / slug
    ledger = read(audit / "stations.csv")
    marks = {int(r["Mark"]): r for r in ledger}
    assert len(ledger) == 70
    assert set(marks) == set(range(40, 71)) | set(range(71, 119, 2)) | set(range(119, 134))
    assert Counter(r["Decision"] for r in ledger) == {
        "measurement": 50, "lower_limit": 1, "upper_limit": 2,
        "interval": 2, "repeat": 1, "occurrence": 14,
    }
    assert marks[49]["SectionID"] == marks[85]["SectionID"] == "P11-49"
    assert marks[49]["Reread_cm"] == marks[85]["Reread_cm"] == "44"
    assert marks[85]["Decision"] == "repeat" and not marks[85]["Kind"]
    beds = read(DATA / record["phases_file"])
    rows = {r["SectionID"]: r for r in beds}
    walls = read(DATA / "sources/sakurajima-p11/osumi.csv")
    assert len(beds) == 67 + len(walls) and len(rows) == 59 + len(walls)
    tateyama = [r for r in walls if r["SectionID"].startswith("P11-TATE")]
    assert [endpoints(r) for r in tateyama] == [(21, 29), (27, 35), (21, 29)]
    sekiyama = [r for r in walls if r["SectionID"].startswith("P11-SN")]
    assert len(sekiyama) == 14
    assert [endpoints(r) for r in sekiyama[:3]] == [(21, 29), (31, 38), (13, 20)]
    assert endpoints(rows["P11-SND2"]) == (19, 26)
    karimata = [r for r in walls if r["SectionID"].startswith("P11-KMT")]
    assert len(karimata) == 9 and endpoints(rows["P11-KMTH51"]) == (43, 53)
    assert all(rows[r["SectionID"]] == r for r in walls)
    assert len({(r["Lon"], r["Lat"]) for r in beds}) == 56 + len(walls)
    assert {k for k, r in rows.items() if r["SectionCompleteness"] == "partial"} == (
        {"P11-129", "P11-KIRI-T1", "P11-SNE3", "P11-SKYH28", "P11-CH30", "P11-CH47", "P11-CH49"}
        | {r["SectionID"] for r in tateyama + karimata}
        | {r["SectionID"] for r in walls if r["SectionID"].startswith(("P11-NHD", "P11-NOK", "P11-KKT", "P11-TJ"))}
        | {r["SectionID"] for r in walls
           if r["SectionID"].startswith(("P11-KYO", "P11-ODO", "P11-INA", "P11-JZK"))
           and r["SectionID"] not in {"P11-ODOF4", "P11-ODOF5"}})
    for key, widths in {"P11-43": [5, 2, 9], "P11-45": [6, 1, 14],
                        "P11-KIRI-T9": [5, 1, 7], "P11-KIRI-T10": [10, 1, 12]}.items():
        assert [int(r["Thickness"]) for r in beds if r["SectionID"] == key] == widths
    assert {k: r["Limit_cm"] for k, r in rows.items() if r["Limit_cm"]} == {
        "P11-65": "8", "P11-113": "29", "P11-129": "20", "P11-KIRI-T1": "5", "P11-SNE3": "17",
        "P11-HRJ12": "41", "P11-HRJ13": "52", "P11-HRJ16": "50",
        "P11-HRJ17": "48", "P11-HRJ19": "51", "P11-HRJ20": "47", "P11-YANA": "40",
    }
    assert rows["P11-129"]["Kind"] == "lower_limit"
    opening = sections("kikai-akahoya")
    for key in ("HRJ12", "HRJ13", "HRJ16", "HRJ17", "HRJ19", "HRJ20"):
        host, pumice = rows["P11-" + key], opening["KA-" + key][0]
        assert (host["Lon"], host["Lat"]) == (pumice["Lon"], pumice["Lat"])
        assert (host["Kind"], host["PhaseAttribution"]) == ("upper_limit", "ambiguous")
    assert rows["P11-120"]["Phases"] == "ALL" and rows["P11-120"]["Thickness"] == "40"
    assert [rows[f"P11-{i}"]["Thickness"] for i in (109, 111, 117)] == ["120", "130", "450"]
    assert marks[50]["Source"] == "GSJ 737 T14"
    survey = {r["EvidenceID"]: r for r in read(DATA / record["reported_file"])}
    assert rows.keys() - survey.keys() == {"P11-KIRI-T1", "P11-KIRI-T9", "P11-KIRI-T10"}
    for m in ledger:
        if m["Kind"]:
            row = survey[m["SectionID"]]
            assert all(m[k] == row[k] for k in ("Lon", "Lat", "Kind"))
            value = row["Thickness"] or row["Limit_cm"] or f'{row["Lower_cm"]}–{row["Upper_cm"]}'
            assert m["Selected_cm"] == value
    core, = read(audit / "cores.csv")
    row = rows["P11-core-B"]
    span = float(core["Fig2_base"]) - float(core["Fig2_top"])
    assert round(span * 100 / float(core["PixelsPerMetre"])) == int(row["Thickness"]) == 10
    assert (core["Lon"], core["Lat"]) == (row["Lon"], row["Lat"])


def test_sakurajima_p13_overlay_and_preservation():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "sakurajima-p13"
    record = TABLES[slug]
    verify_phase_sums(record)
    audit = DATA / "audits" / slug
    marks = {int(r["Mark"]): r for r in read(audit / "stations.csv")}
    caps = excavation_caps("sakurajima-p13")
    assert set(marks) == set(range(21, 29)) | set(range(29, 157, 2)) | set(range(157, 174))
    totals = {r["EvidenceID"]: r for r in read(DATA / record["reported_file"])}
    assert len(totals) == len({(r["Lon"], r["Lat"]) for r in totals.values()}) == 80 + len(caps)
    for i, j in [(35, 163), (49, 165), (117, 167), (133, 158)]:
        assert marks[i]["SectionID"] == marks[j]["SectionID"] == f"P13-{j}"
        assert marks[i]["Decision"] == "repeat" and not marks[i]["Kind"]
    assert marks[49]["Reread_cm"] == "65" and totals["P13-165"]["Thickness"] == "13"
    for m in marks.values():
        if m["Kind"]:
            r = totals[m["SectionID"]]
            assert all(m[k] == r[k] for k in ("Lon", "Lat", "Kind"))
            assert m["Selected_cm"] == (r["Thickness"] or r["Limit_cm"])
    beds = defaultdict(list)
    for r in read(DATA / record["phases_file"]):
        beds[r["SectionID"]].append(r)
    assert beds.keys() == totals.keys()
    assert {k for k, v in beds.items() if v[0]["SectionCompleteness"] == "partial"} == {
        "P13-65", "P13-9-2",
    }
    assert beds["P13-65"][0]["Thickness"] == totals["P13-65"]["Limit_cm"] == "12"
    assert beds["P13-9-2"][0]["ThicknessCompleteness"] == "minimum"
    assert totals["P13-9-2"]["Limit_cm"] == "28"
    assert {k for k, v in totals.items() if v["Kind"] == "upper_limit"} == {"P13-25", "P13-26"} | caps.keys()
    logs = read(audit / "logs.csv")
    assert [r["Section_cm"] for r in logs] == ["88", "23", "42", "37", "7", "10", "13", "19"]
    for log in logs:
        parts = beds[log["SectionID"]]
        assert all(r["SequenceScope"] == "single_phase" for r in parts)
        assert "+".join(r["Phases"] for r in parts) == log["BaseToTop_units"]
        assert "+".join(r["Thickness"] for r in parts) == log["BaseToTop_cm"]
        assert totals[log["SectionID"]]["Thickness"] == log["Section_cm"]
    for c in read(audit / "cores.csv"):
        span = float(c["Fig2_base"]) - float(c["Fig2_top"])
        assert round(100 * span / float(c["PixelsPerMetre"])) == int(totals[c["SectionID"]]["Thickness"])


def test_fuji_s17_revised_units_and_graphic_bounds():
    from benchmarks.minimum_fit_inputs import verify_phase_sums
    from benchmarks.pacific_fuji_miyaji import bounds

    slug = "fuji-s17"
    verify_phase_sums(TABLES[slug])
    audit = DATA / "audits" / slug
    groups = sections(slug)
    reported = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    stations = read(audit / "stations.csv")
    trenches = read(audit / "trenches.csv")
    historical = read(audit / "historical.csv")
    assert (len(stations), len(trenches), len(historical)) == (234, 20, 21)
    ids = [r["SectionID"] for r in stations + trenches + historical if r["SectionID"]]
    assert len(ids) == len(set(ids)) == len(groups) == 29
    assert set(ids) == set(groups) == set(reported)
    assert {s for s in ids if groups[s][0]["SectionCompleteness"] == "partial"} == {
        "FJ702-055", "MY88-917", "MY88-980"}
    assert [r["Thickness"] for r in groups["FJ702-059"]] == ["100", "80", "80"]
    assert [r["Thickness"] for r in groups["FJ702-124"]] == ["12", "2.5", "5", "10"]
    assert len([r for r in stations if r["OFR732_log"]]) == 16
    for r in stations:
        if r["OFR732_log"]:
            assert Decimal(r["Base_cm"]) - Decimal(r["Top_cm"]) == Decimal(r["Accepted_cm"])
            assert min(Decimal(r["Soil_above_cm"]), Decimal(r["Soil_below_cm"])) > 0
    assert reported["FJ702-115"]["Thickness"] == "2.5"
    assert reported["FJ732-201005-1"]["Thickness"] == "6"
    assert reported["FJ702-055"]["Limit_cm"] == "400"
    assert reported["FJ702-117"]["Kind"] == "upper_limit"
    assert reported["FJ702-117"]["Limit_cm"] == "300"
    assert "MY88-573" not in groups and "FJ702-109" not in groups
    assert {r["station"] for r in historical if r["SectionID"]} == {
        "100", "507", "514", "883", "917", "980"}
    for r in historical:
        if r["SectionID"]:
            bed, = groups[r["SectionID"]]
            assert bounds(float(r["top_px"]), float(r["base_px"])) == (
                int(bed["Lower_cm"]), int(bed["Upper_cm"]))
    for r in trenches:
        if r["SectionID"]:
            bed, = groups[r["SectionID"]]
            span = float(r["base_px"]) - float(r["top_px"])
            scale = (float(r["end_px"]) - float(r["start_px"])) / float(r["metres"])
            assert 0 < float(bed["Lower_cm"]) < 100 * span / scale < float(bed["Upper_cm"])


def test_iwami_ceiling_and_northern_spfa_sections():
    for slug, source, expected in (
        ("toya", "iwami.csv", {"SM07-25": ("20", "", ""), "SM07-26": ("20", "", "")}),
        ("shikotsu-1", "ito-2000.csv", {"I00-J5": ("", "1", "6.5"), "I00-O7": ("", "2.5", "8.5")}),
    ):
        stations = sections(slug)
        survey = expanded_rows(slug)
        records = read(DATA / "audits" / slug / source)
        assert {r["EvidenceID"] for r in records} == expected.keys()
        assert len({(r["Lon"], r["Lat"]) for r in records}) == len(records)
        for row in records:
            key = row["EvidenceID"]
            bed, = stations[key]
            assert row == bed
            for r in (bed, survey[key]):
                assert (r["Limit_cm"], r["Lower_cm"], r["Upper_cm"]) == expected[key]
                assert not r["Thickness"]


def test_ishikari_ash_contacts_and_shikotsu_package():
    toya = expanded_rows("toya")
    # Appendix 5 logs. The 10 cm sample windows at M-1, 3 and 4
    # recover only part of the logged bed.
    for n, (top, base) in enumerate(((463, 480), (465, 480), (455, 485), (470, 500)), 1):
        assert toya[f"MID-{n}"]["Thickness"] == str(base - top)
    for key, kind, cm in [("IWA-2", "upper_limit", "10"), ("IWA-5", "lower_limit", "70")]:
        assert (toya[key]["Kind"], toya[key]["Limit_cm"]) == (kind, cm)
    assert endpoints(toya["H10-61"]) == (15, 40)
    sp = sections("shikotsu-1")
    assert sp["S124"][0]["PhaseAttribution"] == "ambiguous"
    for k in ("H10-05", "S132", "S133", "S134", "S135", "S136", "S138"):
        bed, = sp[k]
        assert (bed["Phases"], bed["PhaseAttribution"]) == ("Spfa1_package", "certain")
        assert bed["SectionCompleteness"] == ("partial" if k in {"S132", "S133", "S138"} else "complete")
    assert endpoints(sp["H10-05"][0]) == (25, 59)
    # FY1998 text and detailed Fig. 7, not the doubled Fig. 6 column.
    assert sp["S136"][0]["Thickness"] == "265"
    assert sp["S138"][0]["Limit_cm"] == "200"


def test_pacific_horizons_use_layer_thickness_and_distinct_eruption_depths():
    aso = sections("aso-4")
    survey = expanded_rows("aso-4")
    for core, depth, cm in [("2B", 224, 7), ("3", 444, 4), ("7", 358, 10)]:
        key = f"KR0215-PC{core}"
        bed, = aso[key]
        assert bed["Thickness"] == survey[key]["Thickness"] == str(cm)
        assert f"at {depth} cm" in bed["Reference"]
        assert bed["SequenceScope"] == "undifferentiated_distal"
    sp, = sections("shikotsu-1")["MR00-PC02"]
    deep, = aso["ASO-LEGACY-008"]
    assert (sp["Lon"], sp["Lat"]) == (deep["Lon"], deep["Lat"])
    assert (sp["Thickness"], sp["PhaseAttribution"]) == ("27", "ambiguous")
    assert "647.5–674.5" in sp["Reference"] and "1148.5–1154.5" in deep["Reference"]
    assert Decimal(deep["Thickness"]) == 6
    site, = sections("sakurajima-bunmei")["P3-SAKA"]
    assert endpoints(site) == (10, 15)
    assert "conditional" in site["Reference"]


def test_hudson_h2_separate_cores_and_preserved_bounds():
    from benchmarks.minimum_fit_inputs import verify_direct_sections

    slug = "hudson-h2"
    verify_direct_sections(TABLES[slug])
    audit = DATA / "audits" / slug
    groups = sections(slug)
    ledger = read(audit / "ledger.csv")
    assert len(groups) == len(ledger) == 25
    basal, = groups["LCA18"]
    assert (basal["Thickness"], basal["PhaseAttribution"]) == ("2", "ambiguous")
    assert [groups[k][0]["Thickness"] for k in ("RI3", "JA4", "94T-47", "MP-473", "Mir-1")] == [
        "39", "17", "24", "25", "8"]
    assert [groups["94T-39/66"][0][k] for k in ("Lower_cm", "Upper_cm")] == ["38", "49"]
    assert all(groups[k][0]["PhaseAttribution"] == "ambiguous" for k in ("CAS-09-1", "MP-473", "Mir-1"))
    for site in ledger:
        row, = groups[site["SectionID"]]
        assert row["SequenceScope"] == "undifferentiated_distal"
        assert all(row[k] == site[k] for k in ("Lon", "Lat", "SectionCompleteness"))
    assert {k for k, (r,) in groups.items() if r["SectionCompleteness"] == "partial"} == {
        "PC1203A", "CAS-09-1", "WP542"}
    lakes = [groups[r["SectionID"]][0] for r in ledger if r["Source"] == "W15"]
    assert [r["Thickness"] or r["Limit_cm"] for r in lakes] == [
        "53", "24", "24", "14", "12", "14", "8", "11"]
    assert {k: r["Limit_cm"] for k, (r,) in groups.items() if r["Kind"] == "lower_limit"} == {
        "PC1203A": "11", "CAS-09-1": "2", "WP542": "5"}
    assert {k: r["Limit_cm"] for k, (r,) in groups.items() if r["Kind"] == "upper_limit"} == {
        "PC0904B": "2", "MD07-3117": "35", "RC": "14"}
    assert groups["CAST01"][0]["Thickness"] == "20"
    assert groups["CAS-09-1"][0]["Lon"] != groups["CAST01"][0]["Lon"]
    assert Decimal(groups["LEs14"][0]["Thickness"]) == Decimal("148.8") - Decimal("148.6")
    assert [groups["SCH"][0][k] for k in ("Lower_cm", "Upper_cm")] == ["11", "20"]
    archive = json.loads((audit / "archive-sites.json").read_text())
    assert set(groups).isdisjoint(site["id"] for site in archive["sites"])


def test_hudson_h1_disjoint_sections_and_contact_limits():
    from benchmarks.minimum_fit_inputs import verify_direct_sections

    slug = "hudson-h1"
    verify_direct_sections(TABLES[slug])
    audit = DATA / "audits" / slug
    groups = sections(slug)
    ledger = read(audit / "ledger.csv")
    assert {site["SectionID"] for site in ledger} == set(groups)
    assert len(groups) == len(ledger) == 64
    assert endpoints(groups["PC0902A"][0]) == (14, 18)
    assert endpoints(groups["ES1"][0]) == (0, 4)
    assert [groups[k][0]["Thickness"] for k in ("A-DOWN", "A-UP", "D-93692", "UDA")] == [
        "14", "2", "4", "5"]
    assert [groups[k][0]["Thickness"] for k in ("LC", "TA")] == ["5", "4"]
    for k, x, y in (("MCa", -72.97522, -47.64356), ("T1", -68.14835335, -54.8198584),
                    ("MIS", -67.80688477, -53.71741104)):
        row, = groups[k]
        assert (float(row["Lon"]), float(row["Lat"])) == (x, y)
    assert [groups[k][0]["Thickness"] for k in ("RI2", "JA1", "94T-47", "LME-CP")] == [
        "81", "6", "95", "14.5"]
    assert [groups[k][0]["Thickness"] for k in ("CAR98-2L", "CAR99-7P", "CAR99-9P")] == ["1", "6", "2"]
    fagnano = [groups[k][0] for k in ("LF06-PC16", "LF06-PC12")]
    assert [(float(r["Lon"]), float(r["Lat"]), r["Thickness"]) for r in fagnano] == [
        (-67.52290, -54.56452, "4.5"), (-67.91520, -54.56845, "3.5")]
    for site in ledger:
        row, = groups[site["SectionID"]]
        assert (row["Phases"], row["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")
        assert all(row[k] == site[k] for k in ("Lon", "Lat", "SectionCompleteness"))
        assert (row["SectionCompleteness"] == "partial") == (row["Kind"] == "lower_limit")
    assert {k: r["Limit_cm"] for k, (r,) in groups.items() if r["Kind"] == "lower_limit"} == {
        "LMA0608B": "10", "LLA0607A": "9", "94T-65": "50"}
    # Stern (1992) Table 1 locates the two Ruta 257 cuts about 3 km apart.
    route = [groups[k][0] for k in ("90-22", "90-23G")]
    assert len({(r["Lon"], r["Lat"]) for r in route}) == 1
    assert [r["Thickness"] for r in route] == ["15", "15"]
    assert [groups[k][0]["Thickness"] for k in ("PTA03", "LPA")] == ["2", "9.6"]
    assert Decimal(groups["CH1"][0]["Thickness"]) == Decimal("480.2") - Decimal("480")
    assert [groups["GC2"][0][k] for k in ("Lower_cm", "Upper_cm")] == ["0.1", "0.2"]
    archive = json.loads((audit / "archive-sites.json").read_text())
    assert set(groups).isdisjoint(site["id"] for site in archive["sites"])


def test_fuji_ginmeisui_summit_stacks_and_prime_correlations():
    from benchmarks.minimum_fit_inputs import verify_phase_sums
    from benchmarks.pacific_fuji_miyaji import bounds

    slug = "fuji-ginmeisui"
    verify_phase_sums(TABLES[slug])
    audit = DATA / "audits" / slug
    groups = sections(slug)
    reported = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    stations = read(audit / "stations.csv")
    trenches = read(audit / "trenches.csv")
    historical = read(audit / "historical.csv")
    assert (len(stations), len(trenches), len(historical)) == (236, 20, 21)
    ids = [r["SectionID"] for r in stations + trenches + historical if r["SectionID"]]
    assert len(ids) == len(set(ids)) == len(groups) == 32
    assert set(ids) == set(groups) == set(reported)
    assert {s for s in ids if groups[s][0]["SectionCompleteness"] == "partial"} == {
        "FJ626-010825-6", "FJ702-057", "FJ702-058"}
    stacks = {k: [r["Thickness"] for r in v] for k, v in groups.items() if len(v) > 1}
    assert stacks == {"FJ702-055": ["50", "230", "200"], "FJ702-059": ["170", "30"],
                      "FJ702-093": ["120", "100"]}
    assert sum(bool(r["AE_cm"]) for r in stations) == 24
    assert sum(bool(r["OFR732_log"]) for r in stations) == 18
    for r in stations:
        if r["OFR732_log"] or r["OFR626_page"]:
            value = reported[r["SectionID"]]
            assert Decimal(r["Base_cm"]) - Decimal(r["Top_cm"]) == Decimal(
                value["Thickness"] or value["Limit_cm"])
    assert reported["FJ702-058"]["Limit_cm"] == "100"
    assert reported["FJ702-125"]["Thickness"] == "10"
    assert reported["FJ732-201005-1"]["Thickness"] == "8"
    assert {"FJ702-092", "MY88-573", "MY88-356"}.isdisjoint(groups)
    assert {r["station"] for r in historical if r["SectionID"]} == {"100", "883"}
    assert {r["key"] for r in trenches if r["SectionID"]} == {"A05", "A06"}
    for r in historical:
        if r["SectionID"]:
            bed, = groups[r["SectionID"]]
            assert bounds(float(r["top_px"]), float(r["base_px"])) == (
                int(bed["Lower_cm"]), int(bed["Upper_cm"]))
    for r in trenches:
        if r["SectionID"]:
            bed, = groups[r["SectionID"]]
            span = float(r["base_px"]) - float(r["top_px"])
            scale = (float(r["end_px"]) - float(r["start_px"])) / float(r["metres"])
            assert 0 < float(bed["Lower_cm"]) < 100 * span / scale < float(bed["Upper_cm"])


def test_glacier_peak_g_inventory_and_separate_core_limits():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "glacier-peak-g"
    verify_phase_sums(TABLES[slug])
    records = read(DATA / "audits" / slug / "stations.csv")
    assert len({r["Key"] for r in records}) == len(records) == 158
    inventory = {r["Key"]: r["SectionID"] for r in records}
    assert not any(inventory[i] for i in ("3", "66", "122", "137"))
    groups = sections(slug)
    assert inventory["u08"] == "BE82-G01"
    assert set(groups) == (set(inventory.values()) - {""}) | {
        "HER14-DIS", "M14-TU1", "SF15-PTT", "BE82-G02", "BE82-G15", "MLC-T485",
        "BTP08B-G", "NT-844", "NT-2634", "NT-49414", "NT-49416", "NT-46292", "NT-46730",
        "L22-SD-G"}
    total = {r["EvidenceID"]: r for r in read(DATA / TABLES[slug]["reported_file"])}
    assert set(total) == set(groups)
    assert total[inventory["54"]]["Thickness"] == "1"
    # Gerloff Plate 2 includes deformed margins at Upper Cold Lake.
    assert inventory["63"] == "G09-063" and inventory["57"] != inventory["63"]
    cold, = groups[inventory["63"]]
    for r in (cold, total[inventory["63"]]):
        assert (r["Kind"], r["Limit_cm"], r["Thickness"]) == ("upper_limit", "16", "")
    assert cold["PhaseAttribution"] == "ambiguous"
    assert total["L22-SD-G"]["Limit_cm"] == "10"
    moss, = groups["MLC-T485"]
    assert endpoints(moss) == endpoints(total["MLC-T485"]) == (Decimal("0.7"), 1)
    assert moss["PhaseAttribution"] == "ambiguous" and "MLC-T485" not in sections("glacier-peak-b")
    # S1 no. 70 only reports burial depth. The two lake limits come from separate logs.
    assert not inventory["70"] and "G09-070" not in total
    assert [total[inventory[k]]["Limit_cm"] for k in ("8", "55")] == ["8", "2"]
    assert total["SF15-PTT"]["Thickness"] == "0.8"
    assert total[inventory["59"]]["Thickness"] == "0.8"  # 8 mm graded, separate 8 mm rewash
    assert {k: [r["Thickness"] for r in v] for k, v in groups.items() if len(v) > 1} == {
        inventory["49"]: ["1", "2"]}
    assert total[inventory["49"]]["Thickness"] == "3"
    assert total[inventory["116"]]["Thickness"] == "169"
    assert total[inventory["34"]]["Thickness"] == "1"
    assert total[inventory["94"]]["Upper_cm"] == "0.3"
    assert total[inventory["120"]]["Limit_cm"] == "0.1"
    cores = [total[inventory[k]] for k in ("51-1", "51-2", "51-f")]
    assert len({(r["Lon"], r["Lat"]) for r in cores}) == 1
    assert {(r["Lon"], r["Lat"]) for r in cores} == {("-114.3506096", "46.7037686")}
    assert [r["Limit_cm"] for r in cores] == ["0.2", "0.5", ""]
    assert cores[-1]["Thickness"] == "0.4"
    assert {k for k, v in groups.items() if v[0]["SectionCompleteness"] == "partial"} == {
        inventory["51-1"], inventory["51-2"], "M14-TU1", "BE82-G01", "BE82-G02"}
    assert [total[k]["Limit_cm"] for k in ("BE82-G01", "BE82-G02")] == ["70", "100"]
    assert total["BE82-G15"]["Thickness"] == "180"
    assert groups["M14-TU1"][0]["Upper_cm"] == "2"
    assert total["M14-TU1"]["Limit_cm"] == "1"
    assert total["HER14-DIS"]["Limit_cm"] == "24"


def test_glacier_peak_b_core_identity_and_bed_bounds():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "glacier-peak-b"
    verify_phase_sums(TABLES[slug])
    audit = DATA / "audits" / slug
    inventory = read(audit / "stations.csv")
    keys = {r["Key"]: r["SectionID"] for r in inventory}
    assert len(inventory) == len(keys) == 158
    assert not any(keys[k] for k in ("2", "59", "66", "122", "125", "137"))
    groups = sections(slug)
    assert len(groups) == 34 and keys["u08"] == "BE82-B01"
    assert set(groups) - set(keys.values()) == {
        "YL16-1A", "CUB17-1B", "JEN13-1C", "JEN13-2E", "JEN16-1A", "TAG13-2A",
        "BE82-B02", "BE82-B04", "BE82-B15", "BTP08B-B", "NT-533", "NT-49451", "NT-74625"}
    rush, = groups["NT-74625"]
    assert endpoints(rush) == (0, Decimal("576.5") - Decimal("568.0"))
    assert rush["PhaseAttribution"] == "ambiguous" and "NT-74625" not in sections("glacier-peak-g")
    g = sections("glacier-peak-g")
    for table, key, depth in [(g, "BTP08B-G", "699.5"), (groups, "BTP08B-B", "697.5")]:
        layer, = table[key]
        assert (layer["Lon"], layer["Lat"], layer["Thickness"], layer["PhaseAttribution"]) == (
            "-110.6046", "44.9539", "0.5", "ambiguous")
        assert depth in layer["Reference"]
    assert all(len(beds) == 1 for beds in groups.values())
    rows = {k: v[0] for k, v in groups.items()}
    assert {k for k, r in rows.items() if r["SequenceScope"] == "cumulative_all"} == {
        keys["76"], keys["103"], keys["116"], "BE82-B01", "BE82-B02", "BE82-B04", "BE82-B15"}
    assert [rows[k]["Thickness"] for k in ("BE82-B01", "BE82-B02", "BE82-B15")] == ["40", "120", "210"]
    floor = rows["BE82-B04"]
    assert (floor["Limit_cm"], floor["Kind"], floor["SectionCompleteness"]) == ("200", "lower_limit", "partial")
    g = sections("glacier-peak-g")
    for n in ("01", "02", "15"):
        b, other = rows["BE82-B" + n], g["BE82-G" + n][0]
        assert (b["Lon"], b["Lat"]) == (other["Lon"], other["Lat"])
    assert "BE82-G04" not in g
    assert rows[keys["116"]]["Thickness"] == "111"
    assert rows[keys["16"]]["Thickness"] == "0.8"
    assert rows[keys["130"]]["Thickness"] == "0.3"
    cores = [rows[keys[k]] for k in ("51-1", "51-2", "51-f")]
    assert len({(r["Lon"], r["Lat"]) for r in cores}) == 1
    assert [r["Limit_cm"] for r in cores] == ["5", "10", "0.2"]
    frank_dot = rows[keys["134"]]
    assert (frank_dot["Lon"], frank_dot["Lat"]) == ("-110.3954", "44.4390")
    for r in (frank_dot, rows["YL16-1A"]):
        assert (r["Lower_cm"], r["Upper_cm"]) == ("0.1", "0.2")
        assert r["PhaseAttribution"] == "ambiguous"
    assert rows["CUB17-1B"]["Limit_cm"] == "2"
    assert [float(rows[k]["Limit_cm"]) for k in (
        "JEN13-1C", "JEN13-2E", "JEN16-1A", "TAG13-2A")] == [
            234.5 - 211.5, 2, 448 - 423.5, 42 - 13]
    scores = read(audit / "jenny-registration.csv")
    for window in ("upper", "lower", "laminae"):
        matches = [r for r in scores if r["photo_window"] == window]
        assert len(matches) == 8
        assert max(matches, key=lambda r: float(r["correlation"]))["candidate"] == "13-2 second"


def test_nisyros_upper_pumice_fall_and_core_contacts():
    from math import ceil, floor

    from benchmarks.minimum_fit_inputs import verify_direct_sections

    slug = "nisyros-upper-pumice"
    verify_direct_sections(TABLES[slug])
    audit = DATA / "audits" / slug
    rows = {k: v[0] for k, v in sections(slug).items()}
    assert Counter(r["Phases"] for r in rows.values()) == {"A": 13, "undifferentiated": 10}
    assert {k for k, r in rows.items() if r["SectionCompleteness"] == "partial"} == {
        "UP03", "UP04", "UP05", "P51-1", "P53-1"}
    for station in read(audit / "outcrops.csv"):
        r = rows[station["EvidenceID"]]
        assert r["Phases"] == "A" and r["PhaseAttribution"] == "certain"
        value = station["Reading_m"]
        field = "Limit_cm" if value.startswith(">") else "Thickness"
        assert Decimal(r[field]) == 100 * Decimal(value.lstrip(">"))
    casts = read(audit / "stations.csv")
    assert len(casts) == 60 and sum(int(c["TableRows"]) for c in casts) == 159
    for c in casts:
        if c["EvidenceID"]:
            r = rows[c["EvidenceID"]]
            assert (r["Lon"], r["Lat"]) == (c["EventLon"], c["EventLat"])
    assert rows["P51-1"]["Lat"] == "36.615237"
    assert rows["P52-1"]["Thickness"] == "8"
    assert rows["ML01-4"]["Thickness"] == str(1200 - 1189)
    for band in read(audit / "bands.csv"):
        r = rows[band["EvidenceID"]]
        width = int(band["Base_px"]) - int(band["Top_px"])
        low = floor((width - 2) * 1100 / 354)
        high = ceil((width + 2) * 1100 / 354)
        assert r["Lower_cm"] == (str(low) if low > 0 else "")
        assert r["Upper_cm" if low > 0 else "Limit_cm"] == str(high)


@pytest.mark.parametrize("slug,panels,dy_pt,vent_pt", [
    ("nisyros-upper-pumice", "cd", 0, (198.736, 389.776)),
    ("nisyros-lower-pumice", "ab", 240.949, (401.647 - 246.756, 217.038)),
])
def test_nisyros_panel_registration(slug, panels, dy_pt, vent_pt):
    import numpy as np
    from pyproj import Transformer

    audit = DATA / "audits" / slug
    points = read(audit / "controls.csv")
    x, y, u, v = np.array([[float(p[k]) for k in ("PanelX", "PanelY", "MapX", "MapY")]
                           for p in points]).T
    panel = np.column_stack((x, y, np.ones(len(points))))
    grid = np.column_stack((511000 + ((u + 322) / .7 - 500.56) / .188747,
                            4053000 - ((v + 184) / .7 - 290.24) / .18898))
    fit = np.array([p["Role"] == "fit" for p in points])
    assert fit.sum() == 9 and (~fit).sum() == 8
    transform = np.linalg.lstsq(panel[fit], grid[fit], rcond=None)[0]
    residual = np.linalg.norm(panel @ transform - grid, axis=1)
    assert max(residual[~fit]) < 280
    degrees = Transformer.from_crs(32635, 4326, always_xy=True)

    def location(x, y):
        utm = np.array([4 * (x - 54), 4 * (y + dy_pt - 310), 1]) @ transform
        return tuple(f"{a:.6f}" for a in degrees.transform(*utm))

    vent = location(*vent_pt)
    logs = sections(slug)
    for p in read(audit / "outcrops.csv"):
        row, = logs[p["EvidenceID"]]
        x1, y1, x2, y2 = (float(p[panel + key]) for panel in panels for key in ("X_pt", "Y_pt"))
        assert location(x1, y1) == (row["Lon"], row["Lat"]) == (p["Lon"], p["Lat"])
        assert vent == (row["Vent Lon"], row["Vent Lat"])
        offset = np.array([x2 - 246.756 - x1, y2 - y1, 0]) * 4 @ transform
        assert round(np.linalg.norm(offset), 1) == float(p["Shift_m"])


def test_nisyros_lower_pumice_distinct_lobes_and_partial_contacts():
    from benchmarks.minimum_fit_inputs import verify_phase_sums

    slug = "nisyros-lower-pumice"
    verify_phase_sums(TABLES[slug])
    audit = DATA / "audits" / slug
    logs = sections(slug)
    assert all(len(group) == 1 for group in logs.values())
    rows = {key: group[0] for key, group in logs.items()}
    assert len({(r["Lon"], r["Lat"]) for r in rows.values()}) == len(rows) == 97
    assert Counter(r["Phases"] for r in rows.values()) == {
        "U3a+U3b": 39, "U4": 54, "U3a": 1, "U3b": 1, "undifferentiated": 2}
    assert {k: (r["Kind"], r["Limit_cm"]) for k, r in rows.items()
            if r["SectionCompleteness"] == "partial"} == {
        "GH-b": ("lower_limit", "10"), "GH-c": ("upper_limit", "200"),
        "LP09": ("lower_limit", "300"), "LP13": ("lower_limit", "600"),
        "P52-1": ("lower_limit", "21")}
    casts = read(audit / "stations.csv")
    assert len(casts) == 60 and sum(int(r["TableRows"]) for r in casts) == 159
    for cast in casts:
        if cast["EvidenceID"]:
            r = rows[cast["EvidenceID"]]
            assert r["SequenceScope"] == "undifferentiated_distal"
            assert (r["Lon"], r["Lat"]) == (cast["EventLon"], cast["EventLat"])
            assert Decimal(r["Thickness"] or r["Limit_cm"]) == Decimal(cast["Source_cm"].lstrip(">"))
    assert rows["P39-2"]["Thickness"] == str(458 - 450)
    assert rows["P52-1"]["Limit_cm"] == str(300 - 279)
    labels = read(audit / "labels.csv")
    assert {r["EvidenceID"] for r in labels if not r["Lon"]} == {"C2", "C8"}
    for pick in labels + read(audit / "outcrops.csv"):
        key = pick["EvidenceID"]
        if key in {"C2", "C8"}:
            assert key not in rows
            continue
        row = rows[key]
        assert (row["Lon"], row["Lat"]) == (pick["Lon"], pick["Lat"])
        assert row["Phases"] == ("U3a+U3b" if key.startswith("U3-") else "U4")
        value = pick["Reading_m"]
        assert value == pick["Review_m"]
        assert Decimal(row["Limit_cm" if value.startswith(">") else "Thickness"]) == (
            Decimal(value.lstrip(">")) * 100)


def test_nisyros_lower_pumice_1991_label_registration():
    import numpy as np
    from pyproj import Transformer

    audit = DATA / "audits" / "nisyros-lower-pumice"
    degrees = Transformer.from_crs(32635, 4326, always_xy=True)
    controls = read(audit / "landmarks.csv")
    for unit, origin, scale, tolerance in [("3", (730, 970), 1, 54), ("4", (1150, 245), 1.6, 201)]:
        marks = [c for c in controls if c["Unit"] == unit]
        x, y, u, v = np.array([[float(c[k]) for k in ("X", "Y", "U", "V")] for c in marks]).T
        east = 511000 + (origin[0] + u / scale - 500.56) / .188747
        north = 4053000 - (origin[1] + v / scale - 290.24) / .18898
        design = np.column_stack((x - 1j * y, np.ones(len(marks))))
        fit = np.array([c["Role"] == "fit" for c in marks])
        assert fit.sum() == 5 and (~fit).sum() == 4
        grid = east + 1j * north
        transform = np.linalg.lstsq(design[fit], grid[fit], rcond=None)[0]
        assert max(abs(design[~fit] @ transform - grid[~fit])) < tolerance
        for pick in read(audit / "labels.csv"):
            if pick["EvidenceID"].startswith("U" + unit):
                z = transform[0] * complex(int(pick["X_px"]), -int(pick["Y_px"])) + transform[1]
                assert tuple(f"{v:.6f}" for v in degrees.transform(z.real, z.imag)) == (
                    pick["Lon"], pick["Lat"])
    logs = sections("nisyros-lower-pumice")
    for key, x, y in [("GH-b", 506, 207), ("GH-c", 708, 231)]:
        row, = logs[key]
        east = 511000 + (1300 + x / 3 - 500.56) / .188747
        north = 4053000 - (1530 + y / 3 - 290.24) / .18898
        assert tuple(f"{v:.6f}" for v in degrees.transform(east, north)) == (row["Lon"], row["Lat"])


def test_tokachi_field_log_intervals():
    for slug, n in [("shikotsu-1", 2), ("toya", 5)]:
        ledger = read(DATA / "audits" / slug / "tokachi-loam.csv")
        beds = sections(slug)
        assert sum(r["Decision"] == "accept" for r in ledger) == n
        for log in ledger:
            key = log["Column"]
            if log["Decision"] != "accept":
                assert key not in beds
                continue
            bed, = beds[key]
            if slug == "toya" and key == "Y95-M":
                # The type section text supersedes the later drawing.
                assert bed["Kind"] == "measurement" and bed["SectionCompleteness"] == "complete"
                assert endpoints(bed) == (25, 25)
                assert (log["Lower_cm"], log["Upper_cm"]) == ("9", "20")
                continue
            assert bed["Kind"] == "interval" and bed["SectionCompleteness"] == "complete"
            assert endpoints(bed) == (Decimal(log["Lower_cm"]), Decimal(log["Upper_cm"]))
    sp = sections("shikotsu-1")
    assert sp["S076"][0]["PhaseAttribution"] == "certain"
    assert sp["S076"][0]["Phases"] == "Spfa1_package"
    assert sp["S076"][0]["Thickness"] == "60"
    assert endpoints(sp["Y95-NK"][0]) == (47, 58)
    assert endpoints(sections("toya")["Y95-NK"][0]) == (9, 20)


def test_lamont_split_log_positions():
    logs = read(DATA / "audits/los-chocoyos/split-positions.csv")
    beds = sections("los-chocoyos")
    survey = expanded_rows("los-chocoyos")
    assert len({r["Core"] for r in logs}) == len(logs) == 25
    for log in logs:
        key = log["SectionID"]
        deg = Decimal(log["Lat_deg_signed"])
        lat = abs(deg) + Decimal(log["Lat_min"]) / 60
        lon = -Decimal(log["West_deg"]) - Decimal(log["West_min"]) / 60
        bed, = beds[key]
        for row in (bed, survey[key], log):
            assert abs(Decimal(row["Lat"]) - lat.copy_sign(deg)) <= Decimal("5e-9")
            assert abs(Decimal(row["Lon"]) - lon) <= Decimal("5e-9")
        assert log["Core"] in bed["Site"]


def test_los_chocoyos_lamont_contacts_and_hemisphere():
    beds = sections("los-chocoyos")
    assert Decimal(beds["RC13-140"][0]["Lat"]) == -2 - Decimal("51.9") / 60
    for key, top, base in [("RC13-140", 378, 379), ("V15-26", 474, 478),
                           ("V20-18", 250, 252), ("RC10-265", 515, 516),
                           ("G16", 543, 544), ("G17", 391, 392)]:
        bed, = beds[key]
        assert endpoints(bed) == (base - top, base - top)
        assert f"{top}–{base} cm" in bed["Reference"]
        assert bed["SequenceScope"] == "undifferentiated_distal"
    assert Decimal(beds["P02"][0]["Thickness"]) == Decimal("6.5")


def test_erimo_and_itai_sections_follow_the_logged_contacts():
    erimo = read(DATA / "audits/shikotsu-1/imai.csv")
    sp = sections("shikotsu-1")
    assert Counter(r["Decision"] for r in erimo) == {"add": 12, "hold": 7, "occurrence": 20}
    new = {"IM60-" + r["Figure2"]: r for r in erimo if r["Decision"] == "add"}
    assert new.keys() == {k for k in sp if k.startswith("IM60-")}
    survey = expanded_rows("shikotsu-1")
    for key, log in new.items():
        bed, = sp[key]
        assert (bed["Phases"], bed["PhaseAttribution"]) == ("Spfa1_package", "certain")
        for row in (bed, survey[key]):
            assert (row["Lon"], row["Lat"]) == (log["Lon"], log["Lat"])
            if key == "IM60-B":
                assert row["Kind"] == "lower_limit" and row["Limit_cm"] == log["Lower_cm"] == "164"
                assert bed["SectionCompleteness"] == "partial" and not log["Upper_cm"]
            else:
                assert bed["SectionCompleteness"] == "complete"
                assert endpoints(row) == (Decimal(log["Lower_cm"]), Decimal(log["Upper_cm"]))
    at = sections("aira-osumi")
    logs = read(DATA / "audits/aira-osumi/itai.csv")
    assert len(logs) == 5 and len({(r["Lon"], r["Lat"]) for r in logs}) == 5
    for log in logs:
        key = log["EvidenceID"]
        bed, = at[key]
        assert (bed["SectionCompleteness"], bed["PhaseAttribution"]) == ("complete", "unknown")
        if key == "AT-BB55":
            assert bed["Thickness"] == log["Thickness"] == "44"
        else:
            assert endpoints(bed) == {"AT-IT-F14": (5, 10), "AT-IT-J16": (12, 17),
                                      "AT-IT-O16": (9, 13), "AT-IT-P11": (7, 12)}[key]


def test_general_carrera_road_intervals_bound_the_second_fall():
    groups = sections("hudson-1991")
    survey = expanded_rows("hudson-1991")
    fields = {r["EvidenceID"]: r for r in read(DATA / "audits/hudson-1991/aysen-fields.csv")}
    for number in (2, 3, 7, 8, 13, 16, 18, 20, 22):
        key = f"H91-BR{number:02}"
        source = fields[key]
        bed, = groups[key]
        assert bed["Phases"] == "II-A+II-B+II-C+II-late" and bed["SectionCompleteness"] == "partial"
        assert endpoints(bed) == (Decimal(source["Lower_cm"]), Decimal(source["Upper_cm"]))
        assert (survey[key]["Kind"], survey[key]["Limit_cm"]) == ("lower_limit", source["Lower_cm"])
    assert "H91-BR12" not in groups
