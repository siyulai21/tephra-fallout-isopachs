"""Replay the Kikai–Akahoya Unit A survey and the wider airfall register offline."""
import argparse
import csv
import io
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
import json
import re

from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD, publication_files
from benchmarks.phase_sources import phase_bytes, phase_row, reported_bed
from benchmarks.sakurajima_satsuma import csv_bytes, sheet


SLUG = "kikai-akahoya"
BOOK = SOURCE / SLUG / "1-s2.0-S0377027326000144-mmc2.xlsx"
DIGEST = "d3809e9338720dbeb88d20ae4291f05b3e5b0d0b168429b341ecb7a90c16602b"
CITE = "Haruta, Maeno & Suzuki (2026), Supplement 2"
VENT = (130.305, 30.793)
UNIT_A = "A0+A1+A2+A3+A4a+A4b"
DEFINITION = ("Primary Plinian Unit A fallout of the 7.3 ka Kikai–Akahoya eruption. "
              "Exclude Unit B and the later climactic deposits. Bracket the uncertain fall share of A2.")
TABS = {3: "A0", 4: "A1_proximal", 5: "A1(tk1)", 6: "A2", 7: "A3", 8: "A4a_proximal",
        9: "A4a(tk2-9)", 10: "tk8", 11: "A4b(tk10-12)", 12: "A total", 13: "none_UnitAB"}
# Figure 3, linked to the authors' outcrop codes through worksheet 2.
NAMES = {1: "Heikenojo 1", 2: "Heikenojo 2", 3: "Sakamoto", 4: "Nagahama 1",
         5: "Nagahama 2", 6: "Oura", 8: "Akasaki", 9: "Komoriko", 10: "Utsunzaki",
         11: "Takeshima Harbor", 12: "Koabi", 13: "Sataura 1", 14: "Sataura 2",
         15: "Takenoura", 16: "Kachiji", 17: "Mobiki", 18: "Himekado", 19: "Minamikata",
         20: "Sowada"}


def number(raw):
    """Remove OOXML binary roundoff, retaining the literal cell separately."""
    return format(float(raw), ".12g")


def source_rows():
    """Use observation dates, never derive dates from outcrop identifiers."""
    for index, title in TABS.items():
        for line, cells in sheet(BOOK, index, expected_sha256=DIGEST):
            if line == 1:
                if cells["D"] != ("date of observation" if index == 13 else "thickness(cm)"):
                    raise ValueError(f"Unexpected column in {title}")
                continue
            if line == 2 and index in (4, 5, 8, 10, 11):
                continue  # clast axis subheadings
            if index == 5 and cells == {"T": "0"}:
                continue  # unused rows with zero in a clast-axis column only
            key = cells["A"]
            if not re.fullmatch(r"\d{10}", key):
                raise ValueError(f"Unknown station {key} in {title}")
            day = int(cells["D" if index == 13 else "E"])
            yield dict(outcrop=key, sheet=title, row=line, longitude=cells["B"], latitude=cells["C"],
                       raw_cm=cells["D"] if index != 13 else "", date=(date(1899, 12, 30) +
                       timedelta(days=day)).isoformat(), note=cells.get("X" if index != 13 else "E", ""))


def decide(r, key, units):
    """Read one site total, then check subunits, contact notes and the measured sections."""
    raw = r["source_value_cm"]
    note = r["field_note"]
    if key == "2022050304":
        accept(r, "lower_limit", 16, "Total and A4b marked rew. A1(tk1) alone preserves 16 cm of fallout.")
    elif raw == "rew.":
        hold(r, "unclear_thickness", "Reworked total and A4b. No separately quantified primary component.")
    elif raw == "triv.":
        hold(r, "occurrence_only", "Qualitative entry in both A total and A4b. No numeric scale or preservation calibration.")
    elif note == "patch":
        hold(r, "unclear_thickness", "Local A4b patch height alone cannot recover original continuous bed thickness. "
             + ("Also listed on none_UnitAB at this position and date." if key == "2023051012" else
                "Neither continuity nor fraction preserved is specified."))
    elif key == "2022102602":
        accept(r, "lower_limit", 14, "Nagahama 2 includes a reworked A1. Retain A0 + A3 + A4a = 1 + 3 + 10 cm.")
    elif key == "2022102301":
        accept(r, "lower_limit", 165, "Sataura 1 has uncertain basal A1 and reworking in Fig. 3b. "
               "Retain the identified A4a component alone.")
    elif key in ("2022050404", "2022050409", "2022050410", "2023010711"):
        accept(r, "lower_limit", number(raw), "Reported sum accounts only for quantified beds. "
               "An additional A1 or A4a entry is qualitative (triv. or obs.).")
    elif raw.startswith(">"):
        accept(r, "lower_limit", raw[1:], "Published minimum of Unit A. " +
               (note.capitalize() + "." if note else "Proximal incomplete thickness. Preserve the inequality."))
    elif "A2" in units:
        # A2 can be current or co-current fallout. Do not assign all of it to either process.
        # Where subunit arithmetic fails, allow the less restrictive lower endpoint.
        a2 = Decimal(units["A2"]["raw_cm"])
        total = Decimal(raw)
        secure = Decimal(r["component_cm"]) - a2
        low = min(total - a2, secure)
        accept(r, "interval", low, "A2 may be PDC or co-PDC fall. Use the lesser of total minus A2 "
               "and independently summed non-A2 components as the floor, with the measured package as ceiling.", total)
    elif raw.startswith("c.a."):
        accept(r, "measurement", raw[4:], "Approximate Unit A thickness as reported. No numerical error supplied.")
    elif key == "2023020301":
        accept(r, "measurement", 119, "Koabi total measured with A4a on 2023-02-03. The 25 cm A1 is "
               "from a different visit. Do not replace the direct reading with a cross-visit sum.")
    else:
        accept(r, "measurement", number(raw), "Authors' field thickness of the whole Unit A package. "
               "Component entries describe the same section.")


def miyawaki():
    """The site register and layer table locate a single excavated-area average."""
    source = SOURCE / SLUG / "miyawaki.csv"
    if sha256(source.read_bytes()).hexdigest() != "b893f785c4cabf443a7fa4b3bb9e16b8d55c8dea2dd341f26af8051e8e8ad61c":
        raise ValueError("Miyawaki field transcription changed")
    unit, = [s for s in read_csv(source) if s["unit"] == "Ⅴc"]

    def decimal_dms(field):
        deg, minutes, seconds = map(int, re.findall(r"\d+", unit[field]))
        return f"{deg + minutes/60 + seconds/3600:.9f}"

    row = record("KA-MIY88", "Miyawaki, Ōsaki", decimal_dms("longitude_dms_E"), decimal_dms("latitude_dms_N"),
                 unit["average_cm"], "Excavation area mean",
                 "Miyawaki excavation report 28 (2020), site 88, p. 15 and pp. 116–117, layer Vc",
                 " / ".join(unit[k] for k in ("site", "unit", "description", "latitude_dms_N", "longitude_dms_E")))
    accept(row, "measurement", unit["average_cm"], "Field mean of Kōya pumice fall (Vc). Sand units Vb and Vd "
           "and later Akahoya ash Va are logged separately. The excavation register locates the 9,000 m² exposure.")
    return row


def comparison_profiles(groups):
    """Check the four cross-referenced outcrops against Nishihara et al. (2022), Table S2."""
    linked = {}
    for key, units in groups.items():
        for source in units.values():
            match = re.search(r"(Loc[.]\d+(?:-\d+)?) of Nishihara", source["note"])
            if match:
                linked[match[1]] = key
    if set(linked) != {"Loc.4", "Loc.5", "Loc.7-2", "Loc.8-1"}:
        raise ValueError("Check the field aliases again")
    book = SOURCE / "sakurajima-satsuma" / "nishihara-2022-tables.xlsx"
    for line, c in sheet(book, 2):
        if line == 5 and c["AA"] != "K-Ah":
            raise ValueError("Unexpected exotic tephra column")
        if line < 7:
            continue
        name = c.get("C") or c["B"]
        key = linked.pop(name, None)
        distance = ""
        if key:
            pair = groups[key]
            loc = pair.get("A total") or pair["none_UnitAB"]
            metres = GEOD.inv(float(c["E"]), float(c["D"]), float(loc["longitude"]), float(loc["latitude"]))[2]
            distance = f"{metres:.1f}"
        raw = c.get("AA", "")
        yield dict(table_s2_row=line, locality=name, longitude=c["E"], latitude=c["D"], K_Ah_raw_cm=raw,
                   haruta_id="KA-" + key if key else "", separation_m=distance,
                   decision=("K-Ah without a separated Unit A thickness." if raw else
                             "No K-Ah entry. Column AA gives no Unit A evidence."))
    if linked:
        raise ValueError(f"Unmatched field aliases: {linked}")


def opening_beds(site, units):
    """Use one component log or one package, never both. Keep the log's own fix."""
    key = site["id"]
    beds = []
    for tab, s in units.items():
        if tab in {"A total", "none_UnitAB", "tk8"} or not re.fullmatch(r">?[\d.]+", s["raw_cm"]):
            continue
        unit = tab.split("_")[0].split("(")[0]
        if key == "KA-2022102301" and unit == "A1":  # Sataura, reworking in Fig. 3b
            continue
        beds.append((unit, s))
    # Only A0 at 2506, split visits at Koabi and Oura. Use the reported A package.
    if not beds or key in {"KA-2022102506", "KA-2023020301", "KA-2023020401"}:
        yield phase_row(key, key, site["site"], site["longitude"], site["latitude"], VENT,
                        UNIT_A, site["value_cm"], site["reference"], scope="phase_subset",
                        kind=site["kind"], upper=site["upper_cm"] or None)
        return
    if len({(s["longitude"], s["latitude"], s["date"]) for _, s in beds}) != 1:
        raise ValueError(f"Non-coincident component records at {key}")
    for unit, s in beds:
        raw = s["raw_cm"]
        ref = f"{CITE}, {s['sheet']} row {s['row']}, {s['outcrop']} ({s['date']})"
        kind = "lower_limit" if raw.startswith(">") else "measurement"
        if unit == "A2":
            kind = "upper_limit"
            ref += ", Figs. 3–4, gross A2 bounds possible co-PDC fall"
        yield phase_row(f"{key}-{unit}", key, site["site"], number(s["longitude"]), number(s["latitude"]),
                        VENT, unit, number(raw.lstrip(">")), ref, kind=kind,
                        attribution="ambiguous" if unit == "A2" else "certain")


def distal_beds(profiles):
    """K-Ah identifies the eruption but does not establish which phases reached each log."""
    def marker(key, site, lon, lat, cm, ref, kind="measurement"):
        return phase_row(key, key, site, lon, lat, VENT, "undifferentiated", cm, ref,
                         kind=kind, scope="undifferentiated_distal", attribution="unknown")

    for profile in profiles:
        raw = profile["K_Ah_raw_cm"]
        if raw in {"", "obs"}:
            continue
        loc = profile["locality"].replace(" ", "")
        yield marker("KA-N22-" + loc.removeprefix("Loc."), "Nishihara " + loc,
                     number(profile["longitude"]), number(profile["latitude"]), number(raw.lstrip(">")),
                     f"Nishihara et al. (2022), Table S2 AA{profile['table_s2_row']}, {loc} K-Ah",
                     "lower_limit" if raw.startswith(">") else "measurement")

    yield marker("KA-T-1", "Tanegashima T-1", number(130 + 59/60 + 24.43/3600),
                 number(30 + 38/60 + 36.35/3600), 40,
                 "Moriwaki et al. (2011), §2.2, Fig. 2, T-1 K-Ah confined to top 0.4 m, "
                 "possible flow contribution", "upper_limit")
    yield marker("KA-MD98-2195", "East China Sea MD98-2195", number(128 + 56.63/60), number(31 + 38.33/60),
                 (Decimal("6.0") - Decimal("5.1")) * 100,
                 "Moriwaki et al. (2011), §2.1, Figs. 1–2, gross K-Ah interval 5.1–6.0 m", "upper_limit")
    yield marker("KA-U1428A", "East China Sea U1428A", number(129 + 2.0003/60), number(31 + 40.6391/60),
                 118 - 73, "IODP Exp. 346, Sites U1428 and U1429, Table T1 and Lithostratigraphy, "
                 "346-U1428A-1H-2, 73–118 cm, VCD p. 1")
    yield marker("KA-SG06-0967", "Lake Suigetsu SG06-0967", "135.8825000", "35.5855556", "2.8",
                 "Albert et al. (2019), Table 1, B-05-04, base 967.2 cm, Nakagawa et al. SG06 site")
    yield marker("KA-KH82-4-8", "Philippine Sea KH82-4-8", number(132 + 45.9/60), number(28 + 23.1/60),
                 24 - 19, "Machida & Arai (1988), Table 2, F10 #1 K-Ah, 19–24 cm, EPMA")
    yield marker("KA-KH76-2-7", "Philippine Sea KH76-2-7", number(137 + 21/60), number(29 + 23.8/60),
                 44 - 32, "Machida & Arai (1988), Table 2, H10 #1 K-Ah, 32–44 cm")
    yield marker("KA-CSH1", "Okinawa Trough CSH1", "128.72333333", "31.22833333", 106 - 74,
                 "Zou et al. (2020), §4.1, Fig. 3a, CSH1 K-Ah, 74–106 cm, tentative correlation")
    yield marker("KA-KR01-09-PC3", "Okinawa Trough KR01-09 PC-3", "127.61748667", "27.96515500", 103 - 99,
                 "Kawamura et al. (2007), doi:10.5575/geosoc.113.184, p. 185, Figs. 1–2, PC-3 K-Ah 99–103 cm.")
    yield marker("KA-KR01-09-PC5", "Okinawa Trough KR01-09 PC-5", "127.33512333", "27.59356000", 15,
                 "Kawamura et al. (2007), doi:10.5575/geosoc.113.184, p. 185, Figs. 1–2, PC-5 K-Ah 225.5–240.5 cm. Possible focusing.")

    yield marker("KA-BIW07-1", "Lake Biwa BIW07-1", number(136 + 5.9/3600),
                 number(35 + 12/60 + 57.5/3600), 2,
                 "Takemura et al. (2010), Tables 1–2, BIW07-1 section 5-1, K-Ah 5.45–5.47 m")
    yield marker("KA-BIW07-2", "Lake Biwa BIW07-2", number(136 + 3/60 + .1/3600),
                 number(35 + 15/60 + 7.6/3600), 3,
                 "Takemura et al. (2010), Tables 1–2, BIW07-2 section 2-3, K-Ah 1.45–1.48 m")
    yield marker("KA-BIW07-4", "Lake Biwa BIW07-4", number(136 + 12/60 + 57.68/3600),
                 number(35 + 20/60 + .97/3600), "4.5",
                 "Takemura et al. (2010), Tables 1–2, BIW07-4 section 4-2, K-Ah 2.605–2.650 m")
    yield phase_row("KA-HK19", "KA-HK19", "Hii delta HK19", number(132 + 52/60 + 14.5/3600),
                    number(35 + 25/60 + 33.8/3600), VENT, "undifferentiated", 1,
                    "Seto et al. (2023), pp. 48, 50–51, 54, 57, Figs. 1, 5a, HK19 core 29, "
                    "K-Ah 22.49 to 22.50 or 22.51 m", kind="interval", upper=2,
                    scope="undifferentiated_distal", attribution="unknown")

    yield phase_row("KA-B5-3U", "KA-B5-3U", "Lake Biwa, 1,400 m core, B5-3U",
                    "136.0109963", "35.2215294", VENT, "undifferentiated", 1.5,
                    "Danhara et al. (2010), doi:10.4116/jaqua.49.101, Tables 4 and 6, B5-3U at 12.9 m. "
                    "Excludes reworked B3-3. Position from Kuwae et al. (1997), p. 114, inferred Tokyo datum.",
                    kind="interval", upper=1.8, scope="undifferentiated_distal", attribution="unknown")

    yield marker("KA-MW97", "Aso, N13 buried soil NNE of Nakadake", "131.1070578", "32.9152975", 20,
                 "Miyabuchi & Watanabe (1997), doi:10.18940/kazan.42.6_403, pp. 404–405, Figs. 1–2. "
                 "K-Ah within N13 Andisol, inferred Tokyo datum.")

    yield phase_row("KA-YOKOO", "KA-YOKOO", "Yokoo midden, Oita, excavation 100",
                    "131.6772", "33.2047", VENT, "undifferentiated", 30,
                    "Fujiwara, Machida & Shiochi (2010), doi:10.4116/jaqua.49.23, pp. 24–31, Figs. 1C, 3–4. "
                    "About 30 cm of Unit VI fall survives below a truncated top. Excludes tsunami beds I–V.",
                    kind="lower_limit", scope="undifferentiated_distal", attribution="unknown")

    yield marker("KA-MAT-T5", "Matsumoto excavation, Kunitomi, T-5", "131.37349", "31.99062", 18,
                 "Miyazaki Prefectural Archaeological Center (2001), report 44, "
                 "doi:10.24484/sitereports.3823, pp. 72–74, Fig. 43, T-5. "
                 "K-Ah, 3 cm pumice with accretionary lapilli and 15 cm fine ash. "
                 "Excavation proxy from Fig. 3, inferred Tokyo datum.")

    # Uenohara, log 1. Exclude mixed 5a above the primary 5b marker.
    yield phase_row("KA-UEN-E7", "KA-UEN-E7", "Uenohara E-7 south wall", "130.80173", "31.712545",
                    VENT, "undifferentiated", 21,
                    "Kagoshima report 23 (1997), doi:10.24484/sitereports.22907, pp. 20–21, 69. "
                    "Fig. 1, graphic interval across 5b. Excavation proxy GSJ 737 D44:E44.",
                    kind="interval", upper=23, scope="undifferentiated_distal", attribution="unknown")

    # Site means for primary horizons only. Do not add the overlying soils.
    for code, site, lon, lat, cm, table in (
        ("16", "宮ヶ原遺跡", "130.942222", "31.554722", 5, "p. 20, Table 2, Vc"),
        ("21", "野方前段遺跡 B", "130.928055", "31.503611", 12, "p. 168, Table 2, Vc"),
        ("24", "柿木段遺跡 2", "130.908055", "31.483055", 40, "p. 206, Table 1, VIb"),
    ):
        yield marker("KA-1A-" + code, site, lon, lat, cm,
                     f"Kagoshima report 173 (2012), doi:10.24484/sitereports.22656, {table}. "
                     f"Mean primary K-Ah thickness. Site proxy GSJ 737 1A-{code}. Exclude secondary cover.")

    # Separate pits within a 10 m grid, not replicate constraints on Unit A.
    for cell, lon, lat, cm, upper, note in (
        ("H16", "130.82795", "32.39931", 17, None, "pp. 187–189, log 1, 2 + 15 cm to excavation plane"),
        ("G14", "130.82778", "32.39948", 24, None, "pp. 187–189, log 2 north wall, 2 + 22 cm under cover"),
        ("G16", "130.82797", "32.39940", 20, None, "pp. 187–189, log 3, base outside section"),
        ("F6", "130.82696", "32.39968", 7, None, "pp. 187–189, log 4, top outside section"),
        ("B6", "130.82705", "32.40003", 20, None, "p. 14, description of 5-4, about 20 cm below 3a"),
        ("D3", "130.82669", "32.39991", 18, 21, "pp. 12, 14, Fig. 5-2, scaled 3b under 3a"),
        ("D7", "130.82721", "32.39981", 18, 21, "pp. 12, 14, Fig. 5-3, scaled 3b under 3a"),
        ("A7", "130.82728", "32.40008", 17, 19, "pp. 12, 14, Fig. 5-5, scaled 3b under 3a"),
        ("E8", "130.82729", "32.39971", 20, None, "pp. 12, 15, Fig. 5-8, scaled remnant after grading"),
    ):
        key = "KA-TAG-" + cell
        kind = "interval" if upper else "measurement" if cell in {"B6", "G14"} else "lower_limit"
        yield phase_row(key, key, "Tōji Taguchi A, Itsuki " + cell, lon, lat, VENT, "undifferentiated", cm,
                        f"Kumamoto report 206 (2002), doi:10.24484/sitereports.15599, {note}. "
                        "K-Ah marker. Fig. 6 grid proxy, inferred Tokyo datum.",
                        kind=kind, upper=upper, scope="undifferentiated_distal", attribution="unknown")

    # Primary K-Ah markers. The second 20 cm at trench 8 is redeposited.
    yield marker("KA-1A-20", "天神段遺跡２", "130.928055", "31.508888", 10,
                 "Kagoshima report 6 (2016), doi:10.24484/sitereports.22418, pp. 267–268, Table 1. "
                 "Vc fallout between Vb and VI. Excavation proxy GSJ 737 D21:E21.")
    yield marker("KA-1B-04", "栫遺跡 trench 8", "130.717152", "31.869736", 20,
                 "Kagoshima report 78 (2004), doi:10.24484/sitereports.64899, p. 11. "
                 "Below secondary ash and above light brown soil. Excavation proxy GSJ 737 D36:E36.")
    yield marker("KA-MK09-8", "Lake Mikata east shore MK09-8", "135.89942", "35.56078", 7,
                 "Ishimura et al. (2010), doi:10.5026/jgeography.119.775, pp. 780, 783–785, Table 3. "
                 "K-Ah at 7.74–7.81 m. Fig. 2 position proxy.")
    for r in read_csv(SOURCE / SLUG / "hokuriku.csv"):
        yield marker(r["EvidenceID"], r["Site"], r["Lon"], r["Lat"], r["amount_cm"],
                     r["Reference"], r["Kind"])
    for r in read_csv(ROOT / "data/audits/kikai-akahoya/outcrops.csv"):
        yield dict(reported_bed(r, VENT, r["Reference"]), SectionCompleteness=r["SectionCompleteness"])


def miyawaki_beds(site):
    """Register two area means within one excavation, omitting the injected sands."""
    key = site["id"]
    layers = {r["unit"]: r for r in read_csv(SOURCE / SLUG / "miyawaki.csv")}
    for layer, suffix, unit, scope in (("Ⅴc", "Vc", UNIT_A, "phase_subset"), ("Ⅴa", "Va", "D", "single_phase")):
        ref = f"Miyawaki excavation report 28 (2020), site 88, p. 15 and pp. 116–117, layer {layer}, area mean"
        yield phase_row(f"{key}-{suffix}", key, site["site"], site["longitude"], site["latitude"],
                        VENT, unit, layers[layer]["average_cm"], ref, scope=scope)


YANAGISAKO = ("Kagoshima Prefectural Archaeological Center (2024), report 227, "
              "doi:10.24484/sitereports.142176, Table 2, p. 11, photo 4. ")
POSITION_NOTE = " Longitude corrected by 1′ west using Figs. 1–2 and GSI."


def kumano_beds():
    """Nishida & Harada, Table 1. Use bed widths separately from core depths."""
    for row in read_csv(SOURCE / SLUG / "gh82-2.csv"):
        key, station = row["EvidenceID"], row["Station"]
        minutes = row["N_min"]
        note = "Visible marine bed, possible settling loss."
        if station == "70":
            minutes = "40.9"
            note = "Latitude 40.9′ from Figs. 1 and 4 in place of 49.9′. Possible settling loss."
        elif row["Sample"] == "N025":
            note = "Minor foreign glass likely (p. 34). Possible settling loss."
        lon = Decimal(row["E_deg"]) + Decimal(row["E_min"]) / 60
        lat = Decimal(row["N_deg"]) + Decimal(minutes) / 60
        ref = (f"Nishida & Harada (1987), hdl:10105/2058, Tables 1–2, pp. 31–32. "
               f"GH82-2 station {station}, {row['Sample']}, K-Ah at {row['AshDepth_cm']} cm. {note}")
        yield phase_row(key, key, f"Kumano Basin · GH82-2 station {station}", f"{lon:.7f}", f"{lat:.7f}",
                        VENT, "undifferentiated", row["Thickness_cm"], ref,
                        scope="undifferentiated_distal", attribution="unknown")


def honshu_beds():
    """NJ88 gives both contacts in cm. NKM-1 gives bed thickness in mm."""
    yield phase_row("KA-NJ88", "KA-NJ88", "Lake Nojiri, NJ88", "138.2132419", "36.8294562",
                    VENT, "undifferentiated", str(Decimal("387.2") - 387),
                    "Kumon, Kawai & Inouchi (2003), doi:10.4116/jaqua.42.13, pp. 14–15, Fig. 2. "
                    "BW387, K-Ah at 387–387.2 cm. Historical Tokyo datum assumed.",
                    scope="undifferentiated_distal", attribution="unknown")
    yield phase_row("KA-NKM-1", "KA-NKM-1", "Naka-ikemi Moor, NKM-1", "136.086111111", "35.663888889",
                    VENT, "undifferentiated", str(Decimal(1) / 10),
                    "Miyamoto et al. (1995), doi:10.5026/jgeography.104.6_865, pp. 866, 869–870, Table 1. "
                    "K-Ah stated as 1 mm within 5.28–5.29 m. Moor proxy from doi:10.34596/hisbot.12.2_61, p. 62.",
                    scope="undifferentiated_distal", attribution="unknown")


def phase_register(rows, groups, profiles, yana):
    beds, partial = [], set()
    for site in rows:
        if not site["kind"]:
            continue
        key = site["id"]
        if key == "KA-MIY88":
            beds.extend(miyawaki_beds(site))
        elif key == "KA-YANA":
            # The Unit A field holds VIIb only. Register both local beds below.
            continue
        elif key == "KA-KY":
            partial.add(key)
            beds.append(phase_row(key, key, site["site"], site["longitude"], site["latitude"], VENT,
                                  UNIT_A, site["value_cm"], site["reference"], scope="phase_subset",
                                  attribution="certain"))
        else:
            partial.add(key)
            beds.extend(opening_beds(site, groups[key.removeprefix("KA-")]))
    beds.extend(distal_beds(profiles))
    partial.update({"KA-T-1", "KA-MD98-2195", "KA-N22-1", "KA-YOKOO"})
    whole = {"KA-MIY88", "KA-KH82-4-8", "KA-KH76-2-7", "KA-CSH1", "KA-U1428A", "KA-SG06-0967"}
    whole.update({"KA-KR01-09-PC3", "KA-KR01-09-PC5"})
    whole.update({"KA-1A-20", "KA-1B-04", "KA-MW97", "KA-MAT-T5", "KA-UEN-E7",
                  "KA-1A-16", "KA-1A-21", "KA-1A-24",
                  "KA-TAG-G14", "KA-TAG-B6", "KA-TAG-D3", "KA-TAG-D7", "KA-TAG-A7"})
    whole.update({"KA-BIW07-1", "KA-BIW07-2", "KA-BIW07-4", "KA-HK19", "KA-B5-3U", "KA-MK09-8"})
    for r in read_csv(SOURCE / SLUG / "hokuriku.csv"):
        {"complete": whole, "partial": partial}[r["coverage"]].add(r["EvidenceID"])
    whole.update(r["SectionID"] for r in beds
                 if r["SectionID"].startswith("KA-N22-") and r["Kind"] != "lower_limit"
                 and r["SectionID"] not in partial)
    key = yana["id"]
    place = key, yana["site"], yana["longitude"], yana["latitude"], VENT
    beds.append(phase_row(key + "-VIIb", *place, UNIT_A, yana["value_cm"], yana["reference"],
                          kind="upper_limit", scope="phase_subset"))
    beds.append(phase_row(key + "-VIIa", *place, "D", "30", YANAGISAKO +
                          "VIIa Akahoya ash over VIIb, assigned to D by superposition." + POSITION_NOTE))
    whole.add(key)
    for bed in kumano_beds():
        whole.add(bed["SectionID"])
        beds.append(bed)
    kagoshima = phase_bytes(beds, complete=whole, partial=partial)
    for bed in honshu_beds():
        whole.add(bed["SectionID"])
        beds.append(bed)
    return kagoshima, phase_bytes(beds, complete=whole, partial=partial)


def machida_beds(ledger):
    """Read the cm columns of Tables 2 and 4, leaving currents out of both falls."""
    to_wgs = Transformer.from_crs(4301, 4326, always_xy=True)

    def angle(value):
        deg, minutes = value.split(":")
        return int(deg) + float(minutes) / 60

    for r in read_csv(ledger):
        use, number = r["Use"], r["Sample"]
        if use == "hold":
            continue
        key = "KA-M78-" + number
        north = angle(r["North"]) + (1 if number == "59-28" else 0)
        lon, lat = to_wgs.transform(angle(r["East"]), north)
        page = "148" if r["Table"] == "2" else "156" if number in {"80203", "P-73"} else "155"
        ref = (f"Machida & Arai (1978), doi:10.4116/jaqua.17.143, Table {r['Table']}, "
               f"p. {page}, {number}. {r['Note']} Tokyo datum assumed.")
        status = "partial" if use in {"A", "D"} or r["afa_cm"].startswith(">") else "complete"
        for column, suffix, units, scope in (
            ("pfa_cm", "-A", UNIT_A, "phase_subset"),
            ("afa_cm", "-D", "D", "single_phase"),
        ):
            value = r[column]
            if not value:
                continue
            kind, upper = "measurement", None
            if value[0] in "<>":
                kind = "lower_limit" if value[0] == ">" else "upper_limit"
                value = value[1:]
            elif "-" in value:
                kind = "interval"
                value, upper = sorted(value.split("-"), key=Decimal)
            if use == "bed":
                suffix, units, scope = "", "undifferentiated", "undifferentiated_distal"
            yield dict(phase_row(key + suffix, key, r["Site"], f"{lon:.6f}", f"{lat:.6f}", VENT,
                                 units, value, ref, kind=kind, upper=upper, scope=scope,
                                 attribution="unknown" if use == "bed" else "certain"),
                       SectionCompleteness=status)


def nearby_sites(rows):
    """Locate the three nearest accepted outcrops for each non-quantitative station."""
    accepted = [r for r in rows if r["kind"]]
    for r in rows:
        if not r["reading"] or r["accepted_id"]:
            continue
        origin = (float(r["longitude"]), float(r["latitude"]))
        az, _, distance = GEOD.inv(*VENT, *origin)
        near = sorted((GEOD.inv(*origin, float(s["longitude"]), float(s["latitude"]))[2], s["id"], s)
                      for s in accepted)
        for rank, (metres, identifier, site) in enumerate(near[:3], 1):
            yield dict(id=r["id"], bearing_deg=f"{az % 360:.2f}", vent_km=f"{distance / 1000:.3f}",
                       rank=rank, neighbour=identifier, separation_km=f"{metres / 1000:.3f}",
                       kind=site["kind"], value_cm=site["value_cm"], upper_cm=site["upper_cm"])


def build():
    audit = ROOT / "data/audits" / SLUG
    inputs = ROOT / "data/inputs"
    rows, crosswalk, components = [], [], []
    aliases = {}
    for line, cells in sheet(BOOK, 2, expected_sha256=DIGEST):
        if line == 1:
            continue
        loc, value = int(cells["A"]), cells["B"]
        identifier = f"KA-{value}"
        if loc in (1, 7):
            lat, lm, ls, lon, om, os = map(float, re.findall(r"[\d.]+", value))
            identifier = f"KA-L{loc:02d}"
            site = record(identifier, NAMES.get(loc, "Satsuma Iwojima") + f" (Loc. {loc})",
                          f"{lon + om/60 + os/3600:.8f}", f"{lat + lm/60 + ls/3600:.8f}",
                          "", "Text location only", f"{CITE}, comparison row {line}", value)
            hold(site, "unclear_thickness" if loc == 1 else "unresolved_horizon",
                 ("Fig. 3a shows reworking and section breaks. No tabulated in-place A measurement."
                  if loc == 1 else "Fig. 9b documents Unit B. No measured A at this text location."))
            rows.append(site)
        else:
            aliases[value] = loc
        crosswalk.append(dict(location=loc, row=line, workbook_entry=value, evidence_id=identifier))

    # Reconcile even those outcrops present only in subunits or the non-detection survey.
    groups = defaultdict(dict)
    for source in source_rows():
        key, tab = source["outcrop"], source["sheet"]
        if tab in groups[key]:
            raise ValueError(f"Repeated {tab} at {key}")
        groups[key][tab] = source
    totals = {k for k, units in groups.items() if "A total" in units}
    absent = {k for k, units in groups.items() if "none_UnitAB" in units}
    if (len(totals), len(absent), totals & absent, groups.keys() - totals - absent) != (
            227, 142, {"2023051012"}, {"2022102202"}) or aliases.keys() - totals:
        raise ValueError("Unexpected section or comparison lists")

    for key in sorted(groups):
        units = groups[key]
        target = units.get("A total") or units.get("none_UnitAB") or units["A1_proximal"]
        tab = target["sheet"]
        loc = aliases.get(key)
        title = NAMES.get(loc, "Kikai") + f" {key}" + (f" (Loc. {loc})" if loc else "")
        total = tab == "A total"
        raw = target["raw_cm"] if total else ""
        classification = {"A total": "Unit A field section", "none_UnitAB": "No A/B reported",
                          "A1_proximal": "Co-located component profile"}[tab]
        ref = f"{CITE}, {tab} row {target['row']}, {key} ({target['date']})"
        if loc:
            ref += f", Loc. {loc}"
        profile = " / ".join(f"{t} r{s['row']} {s['raw_cm']}" for t, s in units.items())
        r = record("KA-" + key, title, number(target["longitude"]), number(target["latitude"]),
                   raw, classification, ref, profile.strip())
        quantities = []
        for t, source in units.items():
            offset = GEOD.inv(float(target["longitude"]), float(target["latitude"]),
                              float(source["longitude"]), float(source["latitude"]))[2]
            if offset > 6:
                raise ValueError(f"Component coordinates need review at {key}")
            role = {"A total": "reported total", "tk8": "nested within A4a(tk2-9)",
                    "none_UnitAB": "survey check"}.get(t, "component")
            if role == "component" and re.fullmatch(r">?[\d.]+", source["raw_cm"]):
                quantities.append(Decimal(number(source["raw_cm"].lstrip(">"))))
            components.append(dict(**source, id=r["id"], role=role, separation_m=f"{offset:.3f}"))
        r.update(component_cm=str(sum(quantities)) if quantities else "",
                 field_note=units.get("A4b(tk10-12)", {}).get("note", ""),
                 survey_note=units.get("none_UnitAB", {}).get("note", ""))
        if total:
            decide(r, key, units)
        elif key == "2022102202":
            for t, s in units.items():
                other = groups["2022102201"][t]
                if any(other[k] != s[k] for k in ("date", "longitude", "latitude")):
                    raise ValueError("Takeshima Harbor profiles no longer coincide")
            hold(r, "", "A1, A2 and A4a share the coordinates and date of 2022102201. "
                 "Use its explicit A total once. The alternate section has no independent position.", "KA-2022102201")
        else:
            hold(r, "inspected_no_bed", "No Unit A or B recorded. " + r["survey_note"].rstrip(".") +
                 ". No demonstrated detection limit or minimum preservation of earlier fallout.")
        rows.append(r)

    rows.append(miyawaki())
    # Table 1 and the mapped bridge resolve the thickness independently of
    # the inconsistent printed longitude. The overlying sand is a separate unit.
    ky = record("KA-KY", "Kushira River, Yoshimoto Bridge, KY core", "130.9650", "31.3730",
                "21", "K-KyP core interval",
                "Matsushita (2002), doi:10.4116/jaqua.41.301, Table 1, Fig. 1, pp. 302–305. "
                "K-KyP at 18.82–19.03 m. Bridge proxy, printed longitude inconsistent with Fig. 1.",
                "K-KyP 18.82–19.03 m")
    accept(ky, "measurement", "21", "Kōya pumice fall only. Exclude pumice-bearing sand above.")
    rows.append(ky)
    yana = record("KA-YANA", "Yanagisako · 柳迫遺跡, Sōo", "131.0066667", "31.6986111", "6",
                  "VIIb host thickness", YANAGISAKO + "VIIb contains initial Akahoya fall pumice. "
                  "Conditional host ceiling." + POSITION_NOTE, "Table 2, VIIb below VIIa")
    accept(yana, "upper_limit", "6", "The light-brown pumice unit contains initial fallout. "
           "The ceiling assumes local retention within VIIb without substantial compaction. "
           "Exclude the overlying 30 cm ash.")
    rows.append(yana)
    for r in rows:
        for field in ("component_cm", "field_note", "survey_note"):
            r.setdefault(field, "")
    files = publication_files(SLUG, VENT, DEFINITION, rows,
                              inputs / f"{SLUG}-kagoshima-reported.csv", inputs / f"{SLUG}-kagoshima-fitting.csv")
    files[audit / "sections.csv"] = csv_bytes(list(components[0]), components)
    files[audit / "numbered-locations.csv"] = csv_bytes(list(crosswalk[0]), crosswalk)
    profiles = list(comparison_profiles(groups))
    for filename, records in (("neighbours.csv", nearby_sites(rows)), ("nishihara.csv", profiles)):
        data = list(records)
        files[audit / filename] = csv_bytes(list(data[0]), data)
    kagoshima, phases = phase_register(rows, groups, profiles, yana)
    receipt = audit / "provenance.json"
    files[audit / "kagoshima-provenance.json"] = json_bytes(dict(
        json.loads(files.pop(receipt)), phases_sha256=sha256(kagoshima).hexdigest(),
        previous_audit="audits/kikai-akahoya/ky-provenance.json",
        accounts="audits/kikai-akahoya/kumano.md",
        principal_limits=[dict(evidence_id=yana["id"], interpreted_upper_cm=int(yana["value_cm"]),
                               derivation=yana["reference"], qualifications=yana["decision"])]))
    current = json.loads(files[audit / "kagoshima-provenance.json"])
    current.update(previous_revision="6fbcc53afae1814123b9690014b47303861fa506",
                   previous_audit="audits/kikai-akahoya/kagoshima-provenance.json",
                   accounts="audits/kikai-akahoya/honshu.md",
                   rows_reviewed=current["rows_reviewed"] + 2,
                   prior_phase_sha256=current["phases_sha256"],
                   phases_sha256=sha256(phases).hexdigest(),
                   distal_sources={
                       "10.4116/jaqua.42.13": "4fe8790650c38a16fb3d4f7e80397b13219ebb21e70493ccd66be3af9b2d7e48",
                       "10.5026/jgeography.104.6_865": "f2e87437e35c5b921bd52fa5991e77b6a59ebd5ebcf857e404997152dea25d2f",
                   })
    files[audit / "honshu-provenance.json"] = json_bytes(current)

    # None of the JMA records resolves Unit A. Preserve the opening survey.
    ledger = audit / "boreholes.csv"
    logs = read_csv(ledger)
    if [r["SectionID"] for r in logs] != ["JMA-V40", "JMA-V42", "JMA-V23", "JMA-V48"]:
        raise ValueError("Check the JMA K-Ah core register")
    combined = phases + phase_bytes(logs).split(b"\n", 1)[1]
    base = "https://www.data.jma.go.jp/vois/data/tokyo/STOCK/kaisetsu/CCPVE/CORE/core_"
    cores = {
        "09": "db41689eb3fe659fbbda69ce6b56badb9910b4d87c710ec76960cb38b16e6ef8",
        "08": "d4455a60078154a6f289f9f0ccea698f4dbe20ddf1ed5e62e9742f472adbb85d",
        "06": "3da3abc0b934acce563e51ca3c062ae28739989dfc708191a553958d1a681cd9",
        "H23_02": "26d81d7ff6d41b028892f1697224dddc7e3444f2fbcb23eb7dee759264f9aaa4",
    }
    current["distal_sources"].update({f"{base}{k}.pdf": v for k, v in cores.items()})
    current.update(previous_revision="0da40736e8bf73a73e6bc0af6c7d543f88983109",
                   previous_audit="audits/kikai-akahoya/honshu-provenance.json",
                   accounts="audits/kikai-akahoya/boreholes.md",
                   rows_reviewed=current["rows_reviewed"] + len(logs),
                   prior_phase_sha256=current["phases_sha256"],
                   phases_sha256=sha256(combined).hexdigest(),
                   ledger="audits/kikai-akahoya/boreholes.csv",
                   ledger_sha256=sha256(ledger.read_bytes()).hexdigest())
    files[audit / "boreholes-provenance.json"] = json_bytes(current)

    # Each additional section constrains the eruption register
    # independently of Haruta's Unit A survey.
    register = combined
    editions = (
        ("shinji", "boreholes", "8c9edf5aa7ce589e8d106fa9f659616cd2ef5842",
         ["KA-SB1", "KA-BP1", "KA-SJ96", "KA-NKW1", "KA-NKW4", "KA-NKW5",
          "KA-KSM2", "KA-KSM3", "KA-KOK-K2", "KA-NIH5"]),
        ("inland", "shinji", "85db8d620349241472f733a4d072d799d6ceea80",
         ["KA-KASH94", "KA-AYA33", "KA-NB3"]),
        ("okinawa", "inland", "d5b63bd1ea3b8ce9c9dc5c381de2f930199c7dcb",
         ["KA-KR07-12-PC01", "KA-KY07-04-01"]),
        ("hosoike", "okinawa", "7fc1d628117f13d133320324c07a8820679192ce", ["KA-HS-B3", "KA-HS-C1"]),
        ("atoe", "hosoike", "8164a7a89ac6785d3dfb79a0001b87d720c5f83d", ["KA-MIK2"]),
        ("machida", "atoe", "0d4aa68f45f1823bc8c3e1e841b6d21776c15cbe", None),
        ("fuse", "machida", "0902c3de120f86c4fe9020507c06aec5a8f54754",
         ["KA-T82-D", "KA-T82-06", "KA-T82-08", "KA-T82-12A", "KA-U06-T2"]),
        ("pollen", "fuse", "f950df79fd8d772b80d26cf62ad1f0850bf54e47",
         ["KA-IKENOKOC", "KA-YAMAKADO", "KA-TORIHAMA", "KA-YACHIDAI", "KA-HS-M82", "KA-IWAYA"]),
        ("excavations", "pollen", "ae0f2a4b660dd50675555a69a5e51dfd98dfa661",
         ["KA-KIRI-E"] * 4 + ["KA-KIRI-T9"] * 3 + ["KA-KIRI-T10"] * 3 + ["KA-TACHI"] * 2
         + ["KA-HOSO", "KA-KAWA-C"] + ["KA-KAWA-A"] * 2 + ["KA-NEKO"] + ["KA-KAWAKAMI"] * 2),
        ("osumi", "excavations", "9e653aa23d84b60151911f5a9100dea7180019c7",
         ["KA-TATE4", "KA-TATE5", "KA-TATE6", "KA-NAGA1", "KA-NAGA1", "KA-NAGA2", "KA-NAGA2",
          "KA-KASU", "KA-KAJI", "KA-TERA", "KA-1A-20"]),
    )
    for edition, previous, revision, expected in editions:
        ledger = audit / f"{edition}.csv"
        if edition == "machida":
            # This ledger partitions some sections into separate opening and ash beds.
            beds = list(machida_beds(ledger))
            reviewed = len(read_csv(ledger))
            current.pop("source_ledger")
            current.pop("source_ledger_sha256")
            current["distal_sources"]["10.4116/jaqua.17.143"] = (
                "247be2a490a0eeb312b9f8bb737186806c6dd6e5afd3eb9cc0657eadb435ff4d")
        else:
            sources = audit / f"{edition}-sources.csv"
            beds = read_csv(ledger)
            reviewed = len(beds)
            if [r["SectionID"] for r in beds] != expected:
                raise ValueError(f"Check the {edition} K-Ah register")
            current.update(source_ledger=f"audits/{SLUG}/{sources.name}",
                           source_ledger_sha256=sha256(sources.read_bytes()).hexdigest())
        if edition == "osumi":
            # Tenjindan Vc is the existing 10 cm pumice. Preserve its
            # position in earlier editions and revise coverage only here.
            tenjin = beds.pop()
            prior = list(csv.DictReader(io.StringIO(register.decode())))
            original, = [r for r in prior if r["SectionID"] == "KA-1A-20"]
            if (original["Thickness"] != "10" or tenjin["SectionCompleteness"] != "partial"
                    or any(tenjin[k] != v for k, v in original.items()
                           if k not in {"Reference", "SectionCompleteness"})):
                raise ValueError("Check the Tenjindan Vc section")
            original.update(tenjin)
            register = phase_bytes(prior)
        register += phase_bytes(beds).split(b"\n", 1)[1]
        current.update(previous_revision=revision,
                       previous_audit=f"audits/{SLUG}/{previous}-provenance.json",
                       accounts=f"audits/{SLUG}/{edition}.md",
                       rows_reviewed=current["rows_reviewed"] + reviewed,
                       prior_phase_sha256=current["phases_sha256"],
                       phases_sha256=sha256(register).hexdigest(),
                       ledger=f"audits/{SLUG}/{ledger.name}",
                       ledger_sha256=sha256(ledger.read_bytes()).hexdigest())
        if edition == "osumi":
            # The Kagoshima ledger includes the Sōo and Shibushi wall sections.
            # Preserve the earlier receipt digest before extending its ledger.
            for batch, base in (
                ("futagozuka", "7e7b98421775f74dd63e91fbeb88507dace29068"),
                ("ishibachidani", "e0941f2abbf95105c4f95d908037e23129ef38b3"),
                ("tenjindan", "48f8d6aa80ebafc7919c167ef7175189e186bf11"),
                ("tenjindan-2", "e524b28238e0255c0eecb525ae412ec115d61d55"),
                ("minamimizugasako", "a6edb97d342eb6e7974b97d363565d742d375b1a"),
                ("kinki", "0a5f2b64796418e24049d911125cc893a81a5e09"),
                ("karimata", "9fa5c43d3aa2c7e154bddccc3f7270f5350e6241"),
                ("kajikibori", "2f5dbc4a164c84f356adad6b1036816624d5dc3a"),
                ("haramura", "6feb13eb704e3125edfe302433d2251e77c685ec"),
                ("utoue", "54ace44767f1ae45f7cba44c45bf1378f611014d"),
                ("nakatsuno", "69d90302a4a205a2841348cbec8792aaa290406c"),
                ("ichiki", "089b76367bad07b7ac1077dc459d3c5aa90ce4ce"),
                ("inarizako", "6e3cb6e42ec931d7383bc021ef08095f25052164"),
                ("kanoya", "8748fc4d1a15d52f53eabf40e11887e410770081"),
                ("maeyama", "8222b938992fa9ed31dc20b6117c24a15d72cf40"),
                ("fuseno", "cd1c1a6ca7e1fd11b4e6d08c2ec76c756f5b4ba0"),
                ("takarabe", "68c1311b77f55e88cac6564187438a7dbb876aa8"),
            ):
                previous_receipt = sha256(json_bytes(current)).hexdigest()
                if batch != "futagozuka":
                    current.update(previous_ledger_sha256=current["ledger_sha256"],
                                   previous_source_ledger=current["source_ledger"],
                                   previous_source_ledger_sha256=current["source_ledger_sha256"])
                extra = audit / f"{batch}.csv"
                reports = audit / f"{batch}-sources.csv"
                additions = read_csv(extra)
                if batch in {"minamimizugasako", "kajikibori", "inarizako", "fuseno"}:
                    # Individual walls supersede each excavation's standard column.
                    prior = list(csv.DictReader(io.StringIO(register.decode())))
                    key = {"minamimizugasako": "KA-MINB", "kajikibori": "KA-KAJI",
                           "inarizako": "KA-MAKIY", "fuseno": "KA-NAK99"}[batch]
                    summary, = (r for r in prior if r["SectionID"] == key)
                    if key == "KA-NAK99" and (summary["Lower_cm"], summary["Upper_cm"]) != ("20", "60"):
                        raise ValueError("Check the Nakao VI summary")
                    if key == "KA-MAKIY" and (summary["Thickness"], summary["SectionCompleteness"]) != ("5", "partial"):
                        raise ValueError("Check the Makiyama Vb summary")
                    if key == "KA-KAJI" and (summary["Thickness"], summary["SectionCompleteness"]) != ("10", "partial"):
                        raise ValueError("Check the Kajikibori VIb summary")
                    if key == "KA-MINB" and (summary["Lower_cm"], summary["Upper_cm"]) != ("20", "40"):
                        raise ValueError("Check the Shibushi site summary")
                    register = phase_bytes([r for r in prior if r != summary])
                register += phase_bytes(additions).split(b"\n", 1)[1]
                all_beds = list(csv.DictReader(io.StringIO(register.decode())))
                sections = {r["SectionID"]: r["SectionCompleteness"] for r in all_beds}
                current.update(previous_revision=base,
                               accounts=f"audits/{SLUG}/{batch}.md",
                               rows_reviewed=current["rows_reviewed"] + len(additions),
                               prior_phase_sha256=current["phases_sha256"],
                               phases_sha256=sha256(register).hexdigest(),
                               ledger=f"audits/{SLUG}/{extra.name}",
                               ledger_sha256=sha256(extra.read_bytes()).hexdigest(),
                               source_ledger=f"audits/{SLUG}/{reports.name}",
                               source_ledger_sha256=sha256(reports.read_bytes()).hexdigest(),
                               phase_rows=len(all_beds), section_counts=Counter(sections.values()),
                               previous_ledger=current["ledger"], previous_receipt_sha256=previous_receipt,
                               kokotsuka_audit="audits/kokotsuka.md",
                               kokotsuka_audit_sha256=sha256((audit.parent / "kokotsuka.md").read_bytes()).hexdigest(),
                               nishiharadan_audit="audits/nishiharadan.md",
                               nishiharadan_audit_sha256=sha256((audit.parent / "nishiharadan.md").read_bytes()).hexdigest(),
                               shibushi_audit="audits/shibushi-walls.md",
                               shibushi_audit_sha256=sha256((audit.parent / "shibushi-walls.md").read_bytes()).hexdigest(),
                               wall_audit="audits/soo-trenches.md",
                               wall_audit_sha256=sha256((audit.parent / "soo-trenches.md").read_bytes()).hexdigest())
                if batch in {"kajikibori", "haramura", "utoue", "nakatsuno", "ichiki", "inarizako", "kanoya", "maeyama", "fuseno", "takarabe"}:
                    account = audit.parent / "kajikibori.md" if batch == "kajikibori" else audit / f"{batch}.md"
                    current.update(accounts=str(account.relative_to(audit.parent.parent)),
                                   accounts_sha256=sha256(account.read_bytes()).hexdigest())
                if batch in {"karimata", "utoue", "nakatsuno", "ichiki", "inarizako", "kanoya", "maeyama", "fuseno", "takarabe"}:
                    # Keep the occurrence-only localities outside the Unit A survey.
                    if "occurrence_ledger" in current:
                        current.setdefault("prior_occurrence_ledgers", {})[
                            current["occurrence_ledger"]] = current["occurrence_ledger_sha256"]
                    ledger_path = audit / f"{batch}-occurrences.csv"
                    occurrences = read_csv(ledger_path)
                    archive = audit / "archive-sites.json"
                    probes = json.loads(files[archive])
                    for site in occurrences:
                        probes["sites"].append(dict(site, longitude=float(site["longitude"]),
                                                   latitude=float(site["latitude"])))
                    files[archive] = json_bytes(probes)
                    current.update(archive_records=len(probes["sites"]),
                                   rows_reviewed=current["rows_reviewed"] + len(occurrences),
                                   occurrence_ledger=f"audits/{SLUG}/{ledger_path.name}",
                                   occurrence_ledger_sha256=sha256(ledger_path.read_bytes()).hexdigest())
        files[audit / f"{edition}-provenance.json"] = json_bytes(current)
    files[inputs / f"{SLUG}-phases.csv"] = register
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Kikai source replay disagrees with {path}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
