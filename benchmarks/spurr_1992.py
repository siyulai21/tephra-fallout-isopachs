"""Replay the three Crater Peak surveys and the 1992 sequence. No model is fitted."""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.phase_sources import observer_beds, phase_bytes
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks import spurr_1992_geodesy as geo
from src.empirical_isopach.core.fitting import fitting_bytes

SOURCE = geo.SOURCE
AUDIT = ROOT / "data/audits/spurr-1992"
INPUT = ROOT / "data/inputs"
DATE = {8: "27 June 1992", 11: "18 August 1992", 16: "16–17 September 1992"}
DOI = "https://doi.org/10.3133/ofr01370"
BULLETIN = "https://doi.org/10.3133/b2139"
GVP_JUNE = "https://doi.org/10.5479/si.GVP.BGVN199205-313040"
FINGER = "CP92-J-FL"
MANLEY = "CP92-J-MHS"
# Resolve provenance using the actual printed table pages, not TOC numbers.
PAGES = {1: {30: 12}, 3: {32: 37, 33: 31}, 5: {35: 37, 36: 39}}
UNKNOWN = {"", "NM", "trace", "light", "no ash", "0"}
# Flagged before looking at any fit. The table values are retained in the ledger
# and reconstructed unmodified in the corresponding sensitivity tables.
WITHHOLD = {
    (11, 8): "Ash diffused through granular snow. The 10 mm span and 384 g/m² imply 38.4 kg/m³. "
             "No confined ash bed or quantified transfer between host and bed.",
    (11, 22): "Both samples imply more than the study's dense-rock reference even at 2 mm "
              "(2800 and 2728 kg/m³). Thickness rounding, surface or area mismatch unresolved.",
    (11, 27): "The field note questions reworking on the cabin porch. The primary contribution "
              "and direction of bias are unknown.",
    (16, 6): "In snow. At 0.5 mm the paired 2405 g/m² implies 4810 kg/m³. No supported correction.",
    (16, 49): "On metal, 1605 g/m² at 0.5 mm implies 3210 kg/m³. The other sample has 1461 g/m² "
              "but no depth. No supported correction.",
}
# These notes complement the complete line-by-line transcription and numerical checks.
NOTES = {
    (8, 1): "North of the crater. On snow like stations 2–8. Near-vent mixed emplacement remains possible.",
    (8, 2): "Field J3 has a depth but no area sample. Adopt Table 2 row 3 after Figure 8 and the p. 3 check.",
    (8, 3): "Field J2 starts the six measured-area samples. Table 2 row 2 matches Figure 8 and p. 3.",
    (11, 2): "Uneven deposit. Preserve both recorded endpoints.",
    (11, 3): "High apparent density. The ridge height in the note and topography disagree. Retain with a location challenge.",
    (11, 4): "CRP ridge. The elevation check is weaker here than on the lower glacier.",
    (11, 13): "Three depth ranges at one numbered site. The first is excluded from the loading average. "
              "Retain the observed local depth envelope, with a separate two-sample alternative.",
    (11, 17): "Reported depth despite no suitable collection surface.",
    (11, 30): "The 1 mm observation is from the car hood. Do not pair it with the Hope station average.",
    (11, 34): "Both samples record 1.5 mm. The second supplies the preferred loading.",
    (11, 47): "Use field 49 picnic-table depth only. WRD measured rainfall-collector loading, with no depth.",
    (16, 1): "Between glaciers at the reported 7750-foot level. Thick proximal fallout with possible admixture.",
    (16, 3): "Table 6 on the east side of Straight Creek Glacier better matches the field description than Figure 16.",
    (16, 5): "The Capps–Straight divide and relative height favor Table 6 over the position interpolated from Figure 16.",
    (16, 7): "The incomplete second collection reports the same depths as the first.",
    (16, 25): "Frozen at base of snowpack. Unquantified compaction or redistribution possible.",
    (16, 42): "Truck and snow samples record the same range despite divergent loadings.",
    (16, 43): "All readings agree. The loading average excludes the bridge curb.",
    (16, 51): "Both depths agree. Prefer Table 6 over the crowded 7/51 symbols. The better sample "
              "requires a high bulk density even at the top of the range.",
    (16, 54): "Observed, not collected. Keep the published threshold at the printed location and test "
              "both the Figure 16 position and omission.",
}
SPECIAL_HOLDS = {
    (11, 1): "No depth on the Kidazgeni glacier. Neither the digitized position nor the plate agrees "
             "with 2300 feet on the modern DEM. Preserve the measured mass only.",
    (11, 19): "Redistributed, discontinuous light ash. No local bed depth.",
    (11, 35): "Possible redistribution on an unmeasured bed. Loading alone gives no depth.",
    (11, 38): "The depth field says trace despite a zero in the loading-summary field. Preserve a positive occurrence.",
    (11, 40): "No depth for any of three measured-area samples.",
    (11, 41): "Irregular surface and no depth. Loadings differ between samples.",
    (11, 42): "The 23 cm describes overlying snow, not the ash.",
    (11, 45): "No local depth at Valdez. The preliminary community comparison in BGVN 17(7) is unresolved.",
    (11, 46): "No local depth at Cordova. The preliminary community comparison in BGVN 17(7) is unresolved.",
    (11, 48): "Two Yakutat samples have the same printed mass and area but different loadings. Neither has a depth.",
    (16, 2): "Diffuse ash in snow at CRP. Its coordinate, station register and plate are offset. No depth.",
    (16, 4): "The four to six inches describe the snow containing scattered clasts. No continuous ash depth.",
    (16, 12): "Poor surface distribution and no measured thickness.",
    (16, 27): "The second collection was probably redistributed. Neither sample has a measured thickness.",
    (16, 29): "Obvious redistribution. No direct thickness or intact surface.",
    (16, 39): "Frozen in snow. No measured thickness.",
    (16, 50): "The second sample is preferred for loading. Neither has a depth.",
    (16, 53): "Measured on paper with no ash thickness. Figure 16 and Table 6 disagree on position.",
    (16, 56): "Light dusting without a numerical local threshold.",
}


def definition(fig):
    return (f"Crater Peak, Mount Spurr, {DATE[fig]} local time. All primary airborne fallout "
            "from this eruption alone. Preserve source intervals and upper limits. "
            "Exclude flow deposits, mixed snow horizons without a bed constraint, and other episodes.")


def filenames(fig):
    stem = f"spurr-1992-{geo.MONTH[fig]}-mcgimsey-2001"
    return tuple(ROOT / "data/replay" / f"{stem}-{part}.csv" for part in ("reported", "fitting"))


def registry(fig):
    month = geo.MONTH[fig]
    report, fit = filenames(fig)
    name = f"Crater Peak, Mount Spurr, {month.title()} 1992"
    return dict(name=name, slug=f"spurr-1992-{month}",
                validation_design="wrapped-outer-only-v1",
                presentation=dict(title=name, age=DATE[fig], target="All phases of this eruption's primary airborne fallout",
                                  age_source=DOI),
                file=f"replay/{fit.name}", reported_file=f"replay/{report.name}",
                audit=f"audits/spurr-1992/{month}/provenance.json", audit_case="principal",
                archive_evidence=f"audits/spurr-1992/{month}/archive-sites.json")


def table(rows):
    rows = list(rows)
    return csv_bytes(list(rows[0]), rows)


def normalized(n):
    return format(Decimal(n).normalize(), "f")


def depth(s, divisor=1):
    """Parse only the thickness column. Unsupported tokens fail closed."""
    if s in UNKNOWN:
        return None
    m = re.fullmatch(r"(<)?(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?", s)
    if not m:
        raise ValueError(f"Unexpected depth field {s!r}")
    sign, lo, hi = m.groups()
    a, b = Decimal(lo)/divisor, Decimal(hi or lo)/divisor
    if a <= 0 or (hi and (sign or a >= b)):
        raise ValueError(f"Invalid depth {s!r}")
    return ("upper_limit" if sign else "interval" if hi else "measurement", a, b)


def cm_text(s):
    parsed = depth(s, 10)
    if parsed is None:
        return s
    kind, a, b = parsed
    return ("<" if kind == "upper_limit" else "") + normalized(a) + ("–"+normalized(b) if a < b else "")


def readings():
    groups = defaultdict(list)
    page_lines = defaultdict(list)
    for item in read_csv(SOURCE / "samples.csv"):
        fig, station = geo.FIGURE[int(item["table"])], int(item["station"])
        page = int(item["pdf_page"])
        if not 1 <= station <= geo.COUNT[fig] or page not in PAGES[int(item["table"])]:
            raise ValueError(f"Invalid sample address {item}")
        page_lines[page].append(int(item["row"]))
        groups[fig, station].append(item)
    for pages in PAGES.values():
        for page, count in pages.items():
            if page_lines[page] != list(range(1, count+1)):
                raise ValueError(f"Review missing or duplicated rows on PDF page {page}")
    if len(groups) != sum(geo.COUNT.values()):
        raise ValueError("Unrepresented station")
    return groups


def paired_loading(item):
    """Same line only. Do not substitute another sample's or a group mean's loading."""
    if not item["area_m2"] or not item["mass_g"]:
        return None
    printed = item["loading_g_m2"] or item["average_or_best_g_m2"]
    return Decimal(printed)


def sample_check(item, row):
    """Audit the mass arithmetic and apparent densities without inferring any depths."""
    mm = item["thickness_mm"]
    d, loading = depth(mm), paired_loading(item)
    calculated = difference = lo = hi = ""
    if loading is not None:
        raw = Decimal(item["mass_g"])/Decimal(item["area_m2"])
        calculated = f"{raw:.5f}"
        difference = f"{loading-raw:.5f}"
        if d:
            kind, a, b = d
            lo = f"{loading/b:.2f}"
            if kind != "upper_limit":
                hi = f"{loading/a:.2f}"
    return dict(id=row["id"], table=item["table"], pdf_page=item["pdf_page"], row=item["row"],
                field=item["field"], sample=item["sample"], thickness_mm=mm, area_m2=item["area_m2"],
                mass_g=item["mass_g"], printed_g_m2=item["loading_g_m2"],
                average_or_best_g_m2=item["average_or_best_g_m2"], calculated_g_m2=calculated,
                printed_minus_calculated_g_m2=difference, implied_min_kg_m3=lo, implied_max_kg_m3=hi,
                disposition="depth considered" if d else "no numerical depth",
                station_decision=row["kind"] or row["reading"], accepted_id=row["accepted_id"])


def assemble(lines):
    choices = {s["thickness_mm"] for s in lines if depth(s["thickness_mm"])}
    if not choices:
        return None
    if len(choices) > 1:
        if choices != {"2-4", "4-5", "6-8"} or (lines[0]["table"], lines[0]["station"]) != ("3", "13"):
            raise ValueError(f"Unexpected different replicate depths {lines}")
        return "interval", Decimal(".2"), Decimal(".8")
    return depth(next(iter(choices)), 10)


def source_note(fig, n):
    if fig == 8:
        if n <= 8:
            return "3 July 1992. Miller and Beget. On top of snowpack."
        return "22 September 1993. McGimsey and Neal. Within old 1992 snow."
    if fig == 11:
        if n >= 45:
            return "Onsite observers and citizens. No station date stated in Table 3."
        return "Most collected by McGimsey and Neal, 21 August–9 September 1992. Individual date unspecified."
    return ("Most collected by McGimsey, Neal, Gardner and Keith, 17 September–5 October 1992. "
            "Individual date unspecified.")


def station_record(s, lines):
    fig, n = pair = (s.figure, s.number)
    fields = " / ".join(dict.fromkeys(l["field"] for l in lines if l["field"]))
    name = f"{geo.MONTH[fig].title()} station {n}" + (f" ({fields})" if fields else "")
    raw = list(dict.fromkeys(l["thickness_mm"] for l in lines))
    table_no = int(lines[0]["table"])
    ref = (f"McGimsey et al. (2001), USGS OFR 01-370, Table {table_no} station {n}, "
           f"Table {table_no+1} row {geo.join(fig, n)}, Fig. {fig}. {DOI}")
    notes = " / ".join(dict.fromkeys(l["note"] for l in lines if l["note"]))
    label = ("Measured-area survey" if any(l["mass_g"] for l in lines) else "Field observation")
    if fig == 11 and n >= 45:
        label = "Local observer"
    x, y = s.corrected
    row = record(s.id, name, f"{x:.8f}", f"{y:.8f}", " / ".join(cm_text(z) for z in raw),
                 label, ref, notes)
    row.update(source_mm=" / ".join(raw), field=fields, observations=len(lines), survey=source_note(fig, n),
               sample_rows=" ".join(f"{l['pdf_page']}.{l['row']}" for l in lines),
               position_review=s.panel["detail"])
    quantity = assemble(lines)
    if pair in WITHHOLD:
        hold(row, "unclear_thickness", WITHHOLD[pair])
    elif quantity:
        kind, a, b = quantity
        if fig == 8 and n in (9, 10):
            row["reference"] += f" Neal et al. (1995), USGS Bulletin 2139, Fig. 2, p. 68. {BULLETIN}"
            accept(row, "upper_limit", normalized(b),
                   "The field authors identify percolation across recrystallized snow and anomalous thickening. "
                   "Assume the original bed fits within the widest observed span. Test omission and literal range.")
        else:
            reason = {"measurement": "Published station depth.", "interval": "Published local range.",
                      "upper_limit": "Explicit field upper limit."}[kind]
            accept(row, kind, normalized(a), (reason + " " + NOTES.get(pair, "")).strip(),
                   normalized(b) if kind == "interval" else "")
    elif pair in {(11, 18), (11, 39), (16, 55)}:
        hold(row, "inspected_no_bed", "No visible ash reported. No local recognition threshold or quantitative zero.")
    else:
        hold(row, "occurrence_only", SPECIAL_HOLDS.get(pair, (
            "Published trace without a numerical depth or station-specific collection threshold."
            if "trace" in raw else "Loading without a paired ash thickness. Local density is unknown.")))
    return row


def finger_lake():
    name, (x, y) = geo.gazetteer()["1402052"]
    row = record(FINGER, f"{name} (Tyonek D-6)", f"{x:.8f}", f"{y:.8f}", "about 0.3",
                 "Contemporary named-place report",
                 f"Global Volcanism Program (1992), BGVN 17(5), 27 June account. GNIS 1402052. {GVP_JUNE}",
                 "Sand-sized ash at Finger Lake. Report gives roughly 100 km north.")
    row.update(source_mm="", field="", observations=1, survey="27 June eruption account. Observer and surface unspecified.",
               sample_rows="", position_review="place-checks.csv")
    accept(row, "measurement", "0.3",
           "One named lake fits the northern bearing, 80 km from Crater Peak and separate from the numbered stations. "
           "Use the rounded report at the lake reference point. The exact exposure and uncertainty are unresolved.")
    return row


def manley_hot_springs():
    name, (x, y) = geo.gazetteer()["1405922"]
    row = record(MANLEY, name, f"{x:.8f}", f"{y:.8f}", "about 0.1–0.2",
                 "Named-place report in a two-place summary",
                 f"Eichelberger et al. (1995), USGS Bulletin 2139, p. 11. About 1–2 mm at Denali National Park "
                 f"and Manley Hot Springs. GNIS 1405922. See also pp. 67 and 133. {BULLETIN}",
                 "Reported ashfall at 420 km. The separate glass sample SS-2 identifies the town, "
                 "without a measured ash thickness or a documented common exposure.")
    row.update(source_mm="about 1–2", field="", observations=1,
               survey="27 June eruption account. Exact observation time, surface and observer unspecified.",
               sample_rows="", position_review="place-checks.csv")
    accept(row, "interval", "0.1",
           "The depth statement explicitly identifies the town. Retain the full approximate envelope. "
           "Its two endpoints need not have been measured here. The town lies 424 km from the vent. "
           "Test omission and relaxing the lower endpoint because of uncertain reporting and support.", "0.2")
    return row


def review():
    v = geo.vent_audit()
    vent = v["accepted_lonlat"]
    p = geo.positions()
    checks = geo.plate_checks(p)
    stations = list(geo.stations(p, checks))
    lines = readings()
    rows = {fig: [] for fig in DATE}
    samples = []
    for s in stations:
        source = lines[s.figure, s.number]
        row = station_record(s, source)
        rows[s.figure].append(row)
        samples.extend(sample_check(line, row) for line in source)
    rows[8].extend([finger_lake(), manley_hot_springs()])
    if len(samples) != 156:
        raise ValueError("Expected one decision for each tabulated sample or observation")
    output = {
        AUDIT / "vent.json": json_bytes(v),
        AUDIT / "station-positions.csv": table(geo.station_row(s, p, vent) for s in stations),
        AUDIT / "plate-registration.csv": table(checks.values()),
        AUDIT / "sample-checks.csv": table(samples),
        AUDIT / "terrain.csv": table(geo.terrain_records(stations, vent)),
        AUDIT / "seismic-controls.csv": table(geo.seismic_controls(stations, vent)),
        AUDIT / "place-checks.csv": table(geo.place_checks(stations, vent)),
        AUDIT / "neighbours.csv": table(geo.neighbours(stations)),
    }
    for fig, decisions in rows.items():
        month = geo.MONTH[fig]
        slug = f"spurr-1992/{month}"
        report, fit = filenames(fig)
        edition = publication_files(slug, vent, definition(fig), decisions, report, fit, source_dir=SOURCE)
        path = AUDIT / month / "provenance.json"
        receipt = json.loads(edition[path])
        receipt.update(
            station_table=next(t for t, f in geo.FIGURE.items() if f == fig),
            numbered_stations=geo.COUNT[fig], figure=fig,
            sample_lines=sum(len(group) for (f, _), group in lines.items() if f == fig),
            additional_places=[FINGER, MANLEY] if fig == 8 else [],
            position_rule="OFR NAD27 via NOAA Alaska grid, then EPSG:1188. GNIS in NAD83.",
            vent_rule="B2139 Fig. 1 p. 82 approximate vent, not a summit.",
            station_decisions=dict(Counter(r["kind"] or r["reading"] for r in decisions)),
        )
        edition[path] = json_bytes(receipt)
        output.update(edition)
    return output, rows, stations, v


ARCHIVED_ORIGINALS = {
    "tyonek-b6-1958.tif",
    "usgs-b2139-p082.png",
    "usgs-ofr-01-370.pdf",
}


def verify_originals():
    evidence = read_csv(SOURCE / "files.csv")
    listed = {r["file"] for r in evidence}
    actual = {p.name for p in SOURCE.iterdir() if p.is_file() and p.name != "files.csv" and p.suffix != ".md"}
    missing = listed - actual
    extra = actual - listed
    if extra or not missing.issubset(ARCHIVED_ORIGINALS) or len(evidence) != len(listed):
        raise ValueError(f"Review the source manifest. Unmatched files {sorted(actual ^ listed)}")
    for r in evidence:
        path = SOURCE / r["file"]
        if not path.is_file() and r["file"] in ARCHIVED_ORIGINALS:
            print(f"{r['file']}: absent locally (archived in v0-data-sources-archive); bytes not verified live.")
            continue
        if sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Source bytes changed at {r['file']}")


def sequence_files(editions):
    """Reconcile the frozen episode surveys, dated observer logs and CP5."""
    phases, minima, held = [], [], []
    receipts = {}
    completeness = {"measurement": "complete", "interval": "range", "upper_limit": "upper_limit"}
    for fig, episode in ((8, "Jun"), (11, "Aug"), (16, "Sep")):
        report, _ = filenames(fig)
        archive = AUDIT / geo.MONTH[fig] / "archive-sites.json"
        receipts.update({p: editions[p] for p in (report, archive)})
        held.extend(json.loads(editions[archive])["sites"])
        for r in csv.DictReader(StringIO(editions[report].decode())):
            phases.append(dict(r, SectionID=r["EvidenceID"], Phases=episode, SequenceScope="single_phase",
                               PhaseAttribution="certain", ThicknessCompleteness=completeness[r["Kind"]]))

    # The station logs refine two June localities without duplicating them.
    # Keep the historical episode files frozen and include new September sites.
    coop = AUDIT / "coop.csv"
    receipts[coop] = coop.read_bytes()
    positions = {r["EvidenceID"]: i for i, r in enumerate(phases)}
    for bed in observer_beds(coop):
        key = bed["EvidenceID"]
        if key in positions:
            i = positions[key]
            if key not in {"CP92-J-FL", "CP92-J-MHS"} or phases[i]["Phases"] != bed["Phases"]:
                raise ValueError(f"Check duplicate observer report at {key}")
            phases[i] = bed
        else:
            phases.append(bed)

    # The two samples share one bed. MP 164 locates the bench within 2.4 m of
    # the Table 1 GPS under NAD83. No tie to an individual explosion is secure.
    position = AUDIT / "archives/mp164-wallace.csv"
    pit, = (r for r in read_csv(position) if r["stationid"] == "01KW-CP5")
    receipts[position] = position.read_bytes()
    sources = AUDIT / "archives/sources.csv"
    receipts[sources] = sources.read_bytes()
    phases.append({
        "EvidenceID": "CP92-CP5", "SectionID": "01KW-CP5-Pit2a", "Site": "K’idazq’eni bench, Pit 2 unit a",
        "Lon": pit["long_nad83"], "Lat": pit["lat_nad83"], "Thickness": "",
        "Vent Lon": phases[0]["Vent Lon"], "Vent Lat": phases[0]["Vent Lat"],
        "Kind": "lower_limit", "Limit_cm": "5", "Lower_cm": "", "Upper_cm": "",
        "Phases": "undifferentiated", "SequenceScope": "phase_subset",
        "PhaseAttribution": "unknown", "ThicknessCompleteness": "minimum",
        "Reference": "Wallace (2003), Table 1 and Appendix A V, AT-210 and AT-251, 5 cm preserved. "
                     "MP 164 station 01KW-CP5, NAD83. https://avo.alaska.edu/explore/reference/3405",
    })
    # Gardner et al. (1998), Figs. 4–5. Retain June just once, at the
    # USGS station. Allow for the discrepancy in the basal September scale.
    archive_dir = AUDIT / "archives"
    for name in ("placements", "gardner-pixels", "gardner-sections"):
        ledger = archive_dir / f"{name}.csv"
        receipts[ledger] = ledger.read_bytes()
    marks = {r["mark"]: r for r in read_csv(archive_dir / "placements.csv") if r["case"] == "vent-bar"}
    for log in read_csv(archive_dir / "gardner-sections.csv"):
        mark, kind = log["mark"], log["decision"]
        xy = marks[mark]
        if kind == "duplicate":
            if xy["nearest"] not in positions:
                raise ValueError(f"Missing matched station for Gardner section {mark}")
            continue
        key = "CP92-G-" + mark
        top = Decimal(log["top_cm"])
        full = normalized(top - Decimal(log["base_cm"]))
        lower = normalized(top - Decimal(log["main_base_cm"]))
        if (kind == "measurement") != (full == lower):
            raise ValueError(f"Recheck Gardner section {mark} scale")
        phases.append({
            "EvidenceID": key, "SectionID": key, "Site": log["site"],
            "Lon": xy["lon"], "Lat": xy["lat"], "Thickness": full if kind == "measurement" else "",
            "Vent Lon": phases[0]["Vent Lon"], "Vent Lat": phases[0]["Vent Lat"],
            "Kind": kind, "Limit_cm": "", "Lower_cm": lower if kind == "interval" else "",
            "Upper_cm": full if kind == "interval" else "", "Phases": log["episode"],
            "SequenceScope": "single_phase", "PhaseAttribution": "certain",
            "ThicknessCompleteness": {"measurement": "complete", "interval": "range"}[kind],
            "Reference": log["reference"],
        })
    if len({r["SectionID"] for r in phases}) != len(phases):
        raise ValueError("Reconcile repeated sections before combining dated beds")
    fields = [k for k in phases[0] if k not in {
        "SectionID", "Phases", "SequenceScope", "PhaseAttribution", "ThicknessCompleteness", "SectionCompleteness"}]
    threshold = {"measurement": "Thickness", "interval": "Lower_cm", "lower_limit": "Limit_cm"}
    for row in phases:
        # No repeated physical section. Positive subsets bound the sequence
        # from below. A ceiling on one date does not cap later or earlier fall.
        if row["Kind"] == "upper_limit":
            held.append(dict(id=row["EvidenceID"], name=row["Site"], longitude=float(row["Lon"]),
                             latitude=float(row["Lat"]), reading="occurrence_only", confidence="phase only",
                             reference=row["Reference"], inspection=f"Episode ceiling {row['Limit_cm']} cm. "
                             "No ceiling for the 1992 sequence."))
            continue
        value = row[threshold[row["Kind"]]]
        event = {k: row[k] for k in fields}
        event.update(Kind="lower_limit", Limit_cm=value, Thickness="", Lower_cm="", Upper_cm="")
        minima.append(event)

    report = INPUT / "spurr-1992-sequence-reported.csv"
    fit = INPUT / "spurr-1992-sequence-fitting.csv"
    archive = AUDIT / "archive-sites.json"
    companion = INPUT / "spurr-1992-phases.csv"
    # Individual dates and the CP5 remnant each cover only part of 1992.
    partial = {r["SectionID"] for r in phases}
    files = {report: table(minima), companion: phase_bytes(phases, partial=partial),
             archive: json_bytes(dict(schema="tephra-archive-evidence-v1", sites=held, scenarios=[]))}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / report.name
        path.write_bytes(files[report])
        fitted = fitting_bytes(path)
    case = dict(definition="Crater Peak, Mount Spurr, 1992. Preserved primary airfall across June, August "
                "and September. Partial-section minima only. No flows, reworked deposits or contour readings.",
                sha256=sha256(files[report]).hexdigest())
    files[AUDIT / "provenance.json"] = json_bytes(dict(
        cases=dict(principal=case), fitting_sha256=sha256(fitted).hexdigest(),
        vent_lonlat=[float(phases[0][f"Vent {k}"]) for k in ("Lon", "Lat")],
        rows_fitted=len(minima), distinct_fitted_coordinates=len({(r["Lon"], r["Lat"]) for r in minima}),
        reported_events=Counter(r["Kind"] for r in minima), archive_records=len(held),
        phase_events=Counter(r["Kind"] for r in phases),
        files={str(p.relative_to(ROOT / "data")): sha256(b).hexdigest() for p, b in (receipts | files).items()},
    ))
    files[fit] = fitted
    return files


def build(output=None):
    from benchmarks.spurr_1992_sensitivity import challenges

    verify_originals()
    files, rows, stations, vent = review()
    for fig in DATE:
        report, fit = filenames(fig)
        checks = challenges(fig, rows[fig], stations, vent, files[report], files[fit], output)
        files[AUDIT / geo.MONTH[fig] / "sensitivity.csv"] = table(checks)
    files.update(sequence_files(files))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare signed primary data and audit outputs.")
    parser.add_argument("--sensitivity-dir", type=Path, help="Also materialize signed alternative input tables.")
    parser.add_argument("--registry-out", type=Path, help="Write the three proposed registry entries separately.")
    args = parser.parse_args()
    files = build(args.sensitivity_dir)
    for path, data in files.items():
        if args.verify:
            if path.read_bytes() != data:
                raise SystemExit(f"Review changed bytes at {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if args.registry_out:
        args.registry_out.parent.mkdir(parents=True, exist_ok=True)
        args.registry_out.write_bytes(json_bytes([registry(fig) for fig in DATE]))
    for fig in DATE:
        receipt = json.loads(files[AUDIT / geo.MONTH[fig] / "provenance.json"])
        print(geo.MONTH[fig], receipt["rows_fitted"], receipt["fitting_sha256"])


if __name__ == "__main__":
    main()
