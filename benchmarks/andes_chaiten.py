"""Replay the Chaitén 2008 composite airfall inventory and decide each station once."""
import argparse
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import hypot

from pyproj import Geod

from benchmarks.andes_calbuco import geographic
from benchmarks.andes_chaiten_columns import check_ra06, columns, station_check, value_text
from benchmarks.andes_chaiten_figure5 import publication as figure5_files, registration
from benchmarks.andes_chaiten_registration import AUDIT, FOLDER, UTM_TO_GEO, registered_maps, registration_files
from benchmarks.european_airfall import ROOT, accept, hold, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

SLUG = "chaiten-2008"
REPORTED = ROOT / "data/inputs" / f"{SLUG}-composite-reported.csv"
FITTING = ROOT / "data/inputs" / f"{SLUG}-composite-fitting.csv"
VENT = (-72.6514, -42.8349)  # Global Volcanism Program 358041
GEOD = Geod(ellps="WGS84")
DEFINITION = ("Chaitén, May 2008 onset. Asynchronous bulk airfall as preserved at the survey dates. "
              "Chiefly 1–6 May, with variable later ash through January 2009 and selected later exposures. "
              "Argentina May–June 2008, proximal sections January 2009 and later. "
              "Includes deposits with possible reworking, especially the upper layers.")
MANIFEST = "0ee0366a6ccc28959e4b86bce32dc776a38fb4964d2f8c439fa113bf738b72d7"
EXTRA_MARTIN = {"05-05", "30-05", "07-02", "02-09", "31-17"}
NEAR_FIELD = {"07-02": "30-11", "A-09": "30-05", "A-10": "30-06"}
SOURCES = {
    "W": "Watt (2010)", "M": "Martin et al. (2009)", "M1": "Martin et al. (2009)", "M2": "Martin et al. (2009)",
    "A3": "Alfano (2011) doctoral thesis", "A11": "Alfano et al. (2011)", "A16-S1": "Alfano et al. (2016)",
    "A16-S2": "Alfano et al. (2016)", "S": "Swanson et al. (2013)",
    "P": "Pierson et al. (2013)", "D": "Durant et al. (2012)", "GB": "Simonella et al. (2015)",
    "TH": "Simonella (2013)", "TA": "Simonella et al. (2014)", "B1": "Bia et al. (2015)",
    "B2": "Bia et al. (2017)", "B3": "Bia et al. (2020)", "J": "Major et al. (2013)",
    "LA": "La Manna & Barroetaveña (2011)", "AG": "Craig et al. (2016)",
    "SOIL": "Patagonian forest profiles (v2)", "SA": "Salgado et al. (2023)", "FU": "Daga et al. (2016)",
}


def table(name):
    return read_csv(FOLDER / (name + ".csv"))


def check_sources():
    listing = (FOLDER / "SHA256SUMS").read_bytes()
    if sha256(listing).hexdigest() != MANIFEST:
        raise ValueError("Chaitén source manifest changed")
    for line in listing.decode().splitlines():
        digest, name = line.split("  ")
        if sha256((FOLDER / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Chaitén source changed: {name}")


@lru_cache(maxsize=1)
def sources():
    return {r["id"]: r["source"] for r in table("originals")}


def reference(code, locator):
    source = sources()[code]
    link = ("https://hdl.handle.net/" + source[4:] if source.startswith("hdl:") else "https://doi.org/" + source)
    return f"{SOURCES[code]}, {locator}, {link}"


def point(source):
    return source["longitude"], source["latitude"]


def dist(pair, other):
    return GEOD.inv(*map(float, (*pair, *other)))[2]


def nearest(rows, pair):
    distances = [(dist(pair, point(row)), row) for row in rows]
    distance, station = min(distances, key=lambda z: z[0])
    return station, distance


def local(key, name, xy, raw, classification, code, locator, profile="", *, flag="", linked="", mark="", position=""):
    r = record(key, name, *xy, raw, classification, reference(code, locator), profile)
    r.update(linked_record=linked, review_flag=flag, position_source=position or code, marker=mark,
             distance_from_vent_km="", bearing_from_vent_deg="")
    if all(xy):
        az, _, metres = GEOD.inv(*VENT, *map(float, xy))
        r.update(distance_from_vent_km=f"{metres / 1000:.4f}", bearing_from_vent_deg=f"{az % 360:.3f}")
    return r


def express_mm(s):
    return format(Decimal(s) / 10, "f")


def retain_argentina(row, station, mm):
    reason = "Field estimate. Convert millimetres to centimetres."
    if station.startswith(("A-", "B-")):
        reason += " Use the earlier June thickness, preserving the January resurvey separately."
    if mm == "0.05":
        row["review_flag"] = "inferred trace"
        accept(row, "upper_limit", "0.01",
               "The half-step matches the assigned <0.1 mm category in Watt pp. 164–166. "
               "Inferred ceiling, without assigning a collection surface to this station.")
        return
    if Decimal(mm) < Decimal(".5"):
        row["review_flag"] = "thin, preservation uncertain"
    if station in NEAR_FIELD:
        row["review_flag"] = "close pair"
        reason += " Different code, coordinates and thickness. Test consolidation separately."
    accept(row, "measurement", express_mm(mm), reason)


def argentina():
    primary = {}
    rows = []
    for s in table("Watt-G"):
        name, mm = s["locality"], s["thickness_mm"]
        locator = f"Appendix G p. {s['page']} {s['block']} {s['row']}"
        r = local("W-" + name, name, point(s), express_mm(mm), "May–June field register", "W", locator, mm + " mm")
        retain_argentina(r, name, mm)
        primary[name] = r
        rows.append(r)
    matches = []
    for s in table("Martin-S1-S2"):
        sample, mm, section = s["sample"], s["thickness_mm"], s["table"]
        text = f"{mm} mm"
        if s["remeasured_mm"]:
            text += f" in June 2008, {s['remeasured_mm']} mm in January 2009"
        r = local(f"M{section}-{sample}", sample, point(s), express_mm(mm), "Lake surroundings" if section == "1"
                  else "Vegetation survey", "M" + section, f"Supplementary Table {section} entry {s['position']}", text)
        if sample in primary or sample in NEAR_FIELD:
            linked = primary[NEAR_FIELD.get(sample, sample)]
            gap = dist(point(r), point(linked))
            same = Decimal(linked["source_value_cm"]) == Decimal(r["source_value_cm"])
            r["linked_record"] = linked["id"]
            matches.append(dict(martin=r["id"], comparison=linked["id"], separation_m=f"{gap:.2f}",
                                martin_mm=mm, comparison_mm=str(Decimal(linked["source_value_cm"]) * 10)))
            if sample in primary and (not same or gap > 75):
                raise ValueError(f"Recheck Martin–Watt crosswalk at {sample}")
            if sample in primary or sample == "A-10":
                if not same or gap > 75:
                    raise ValueError("Failed Martin June-amount agreement")
                hold(r, "", f"Same June thickness, centres {gap:.0f} m apart. "
                     + ("Probable resurvey, ID changed." if sample == "A-10" else "Same station ID."),
                     linked["id"])
                rows.append(r)
                continue
        if sample not in EXTRA_MARTIN and not s["remeasured_mm"]:
            raise ValueError(f"Unexpected new June locality {sample}")
        retain_argentina(r, sample, mm)
        primary[sample] = r
        rows.append(r)
    if len(primary) != 210:
        raise ValueError("Argentine field inventory changed")
    for s in table("Watt-photos"):
        xy = ("-" + s["longitude_W"], "-" + s["latitude_S"])
        station, gap = nearest(primary.values(), xy)
        r = local("WP-" + s["panel"], s["field_setting"], xy, "", "Field photograph", "W",
                  "Fig. " + s["panel"], f"Nearest register centre {station['id']} at {gap:.0f} m")
        if gap <= 75:
            r["linked_record"] = station["id"]
            hold(r, "", "Nearby register, no independent thickness or shared sample code.", station["id"])
        else:
            hold(r, "occurrence_only", "Outside rounding radius. No resolved section thickness.")
        rows.append(r)
    r = local("M-road", "Esquel roads", ("", ""), "~1", "Central Esquel", "M",
              "main text lines 103–104", "About 10 mm")
    hold(r, "", "No section position in this urban description. Surface type not specified.")
    rows.append(r)
    return rows, primary, matches


# Proximal Convolution C:X order. Twenty pairs match exactly, and distinct
# residual pairs preserve the two discrepancies discussed in the audit.
SHEET_ORDER = ("D08 CH71 F04 F05 F06 F07 F08 F09 F10 F11 F12 F13 F14 F15 F16 F18 F19 F20 "
               "F21 F23 F24 F43").split()


def utm(s):
    return float(s["easting"]), float(s["northing"])


def geodetic(s):
    return tuple(f"{z:.8f}" for z in UTM_TO_GEO.transform(*utm(s)))


def mass_register(primary, a1):
    pdf = table("Alfano-SM1.A")
    sheet = table("Alfano-SM2")
    printed = {r["sample"]: r for r in pdf if r["sample"]}
    if set(printed) != set(SHEET_ORDER) or set(printed).difference(a1) != {"F43"}:
        raise ValueError("Changed Alfano mass station set")
    confirmed = set()
    matches, records = [], []
    for i, (s, x) in enumerate(zip([printed[k] for k in SHEET_ORDER] + pdf[22:], sheet, strict=True)):
        gap = hypot(*(a - b for a, b in zip(utm(s), utm(x), strict=True)))
        marker, raw, label = "", s["mpa_printed_g_m2"], s["sample"]
        rowid = "AS-" + (label or f"distal-{s['row']}")
        sheetid = "AX-" + x["column"]
        if i < 22:
            if label in a1:
                marker = a1[label]["id"]
                candidate = point(a1[label])
            else:
                candidate = ("", "")
            if ((gap != 0 and label not in {"CH71", "F23"}) or (label == "CH71" and gap != 20)
                    or (label == "F23" and not 376 < gap < 377)):
                raise ValueError(f"Changed UTM discrepancy at {label}")
            reason = "Proximal mass per area. Preserve the printed units. Do not infer a local thickness from density."
        else:
            r, d = nearest(primary.values(), geodetic(x))
            candidate = point(r)
            label = r["site"]
            expected = Decimal(r["source_value_cm"]) * Decimal("9.97")
            if d > 6 or gap > 1 or abs(expected - Decimal(raw)) > Decimal(".005") or not r["id"].startswith("W-"):
                raise ValueError(f"Distal station or mass mismatch at {rowid}")
            confirmed.add(label)
            reason = "Watt location. Mass number matches thickness in mm times 0.997 within printed precision."
        code = f"UTM 18S {s['easting']} E {s['northing']} N"
        flag = "UTM conflict" if gap >= 1 else ""
        a = local(rowid, label, geodetic(s), "", "Mass and UTM", "A16-S1",
                  f"Online Resource 1 Table A p. {s['page']} row {s['row']}",
                  f"{code}, {raw} g/m² as headed", mark=marker, flag=flag)
        b = local(sheetid, label, geodetic(x), "", "Companion workbook", "A16-S2",
                  f"Convolution column {x['column']} rows 21–22 and 26",
                  f"UTM 18S {x['easting']} E {x['northing']} N", mark=marker, linked=rowid, flag=flag)
        hold(a, "occurrence_only" if label == "F43" else "", reason)
        hold(b, "", "Same inventory in different order. Preserve both coordinate pairs.")
        records.extend((a, b))
        matches.append(dict(station=label, paper_id=rowid, sheet_id=sheetid, pdf_vs_sheet_m=f"{gap:.2f}",
                            check_marker=marker or ("" if i < 22 else primary[label]["id"]),
                            pdf_vs_check_m=f"{dist(candidate, point(a)):.2f}" if all(candidate) else "",
                            sheet_vs_check_m=f"{dist(candidate, point(b)):.2f}" if all(candidate) else "",
                            printed_km=s["distance_km"], sheet_km=x["distance_km"],
                            from_gvp_km=a["distance_from_vent_km"], printed_g_m2=raw,
                            from_watt_mm_times_0997="" if i < 22 else str(expected)))
    if len(confirmed) != 42:
        raise ValueError("Duplicated distal mass locality")
    return records, matches


def auxiliary_map_records(markers, primary):
    """Check the composite figure against every Watt diamond and account for new circles."""
    links = {r["index"]: r for r in table("Alfano-5-links")}
    for s in markers:
        name, label, key = s["linked_station"], s["label_cm"], s["id"]
        if s["panel"] == "c" and name:
            continue
        extra = links[s["index"]]["decision"]
        flag = ("ambiguous label" if extra == "review" else
                "control extrapolation" if s["in_train_hull"] == "no" else "")
        locator = f"Fig. 5{s['panel']} path {s['index']}"
        r = local(key, name or key, point(s), label, "Composite map " + s["shape"], "A11", locator,
                  f"Number {s['label'] or 'unassigned'}. Width {s['width_m']} m, height {s['height_m']} m.",
                  flag=flag, mark=key, position=key)
        if s["panel"] == "c":
            r["reference"] += ". " + reference("A3", "Tables A3.1 and A3.2 for Fig. 5c registration")
            r["profile"] += " Calibrated on direct UTM coordinates, 51 fitted stations and 18 checks."
        if name:
            site = primary[name]
            r["linked_record"] = site["id"]
            hold(r, "", "Coordinate match to field register. Nearby number assignment is provisional. "
                 "Use the original field entry once.", site["id"])
        elif not label:
            r["review_flag"] = "unassigned symbol"
            hold(r, "unclear_thickness", "No secure numerical assignment. Marker alone gives no thickness or sign.")
        elif s["shape"] == "diamond":
            r["review_flag"] = "additional diamond"
            accept(r, "measurement", label, "Source map gives a number at an unmatched survey symbol. "
                   "Link provisional within a large symbol footprint. Test omission.")
        else:
            accept(r, "measurement", label, "Composite airfall at an additional black circle. "
                   + ("Crowded label placement, test joint reassignment." if extra == "review" else
                      "Station location estimated from registered Fig. 5."))
        yield r


# Text explicitly supplies totals at these four stations, in both traverse pairs.
TEXT_TOTAL = {"RA07": "23", "RM13": "16", "D19": "23", "F12": "26"}
TEXT_COMPONENT = {"RA06": "17", "RM13": "14"}
# Flag the original map conflicts even after recovery of the thesis tables.
FLAG_TOTAL = {"RA05", "RA06", "RA07", "RA08", "RM17"}


def sections():
    for r, source in zip(table("Alfano-2-3"), table("Alfano-bars"), strict=True):
        if not all(r[key] == source[key] for key in ("code", "panel", "column")):
            raise ValueError("A log and its station label do not match")
        station = r["code"].replace("F9", "F09")
        scale = float(source["ruler_cm"]) / (float(source["ruler_base"]) - float(source["ruler_top"]))
        cm = (float(source["base"]) - float(source["top"])) * scale
        yield station, dict(**r, station=station, log_cm=f"{cm:.4f}", stroke_cm=f"{scale * float(source['stroke_width']):.4f}")


def proximal(markers, a1):
    """Reconcile named sections, thickness totals, layers and Fig. 1 positions."""
    by_site = {s["linked_station"]: s for s in markers if s["panel"] == "c" and s["linked_station"]}
    logs = dict(sections())
    profiles = columns()
    positions = {r["station"]: r for r in table("Alfano-thesis-sites")}
    pdf = {r["sample"]: r for r in table("Alfano-SM1.A") if r["sample"]}
    workbook = dict(zip(SHEET_ORDER, table("Alfano-SM2")[:22], strict=True))
    if not set(positions) == set(profiles) == set(a1) == set(by_site):
        raise ValueError("Mismatched thesis and article station sets")
    layers = defaultdict(dict)
    for layer in table("Alfano-4"):
        layers[layer["station"]][layer["panel"]] = layer
    rows, reconciliation, chosen = [], [], {}
    decimal_check = check_ra06(profiles["RA06"])
    decimal_check.update(mapped_fig4a_cm=layers["RA06"]["a"]["label_cm"], mapped_fig5c_cm=by_site["RA06"]["label_cm"])
    if (decimal_check["revised_A_J_cm"] != decimal_check["mapped_fig5c_cm"]
            or decimal_check["revised_A_M_cm"] != decimal_check["mapped_fig4a_cm"]):
        raise ValueError("Revised RA06 layer does not recover the printed subtotals")
    for name, loc in a1.items():
        s = by_site[name]
        key = s["id"]
        station = positions[name]
        register = "U-" + name
        xy = geodetic(station)
        profile = profiles[name]
        cell = profile.cells[0]
        utm_check = station_check(station, loc, pdf.get(name), workbook.get(name))
        place = f"Table {station['table']} row {station['row']} {name}"
        reading = f"Table {cell['table']} column {cell['column']} {name}"
        where = local(register, name, xy, "", "UTM register", "A3", place,
                      f"18G {station['easting']} E {station['northing']} N", position=register, mark=loc["id"])
        raw = local("AC-" + name, name, xy, value_text(profile.literal), "Section sum", "A3",
                    f"{reading} and {place}", profile.evidence() or "Blank column", mark=key, position=register)
        total = s["label_cm"]
        link = lambda x: layers[name].get(x, {}).get("label_cm", "")
        flag = ("component exceeds composite" if name in FLAG_TOTAL else
                "text differs" if name in TEXT_TOTAL else "north label uncertain"
                if name in {f"F{i}" for i in range(22, 31)} else "")
        entries = [where, raw]
        review = local(key, name, xy, total, "Plotted total", "A11",
                       f"Fig. 5c path {s['index']}, Fig. 1 {name}", "Composite, January 2009",
                       flag=flag, mark=key, position=register)
        review["reference"] += ". " + reference("A3", place)
        entries.append(review)
        # The mark is evidence in its own right even if a direct UTM replaces it.
        location = local(loc["id"], name, point(loc), "", "Location map", "A11", "Fig. 1 " + name,
                         f"Symbol at {loc['x']}, {loc['y']} px", mark=loc["id"], position=loc["id"])
        entries.append(location)
        if name in TEXT_TOTAL:
            descriptive = local("AT-" + name, name, xy, TEXT_TOTAL[name], "Described section total", "A11",
                                "Tephra fall deposit, traverse maxima, " + name,
                                "Approximate" if name.startswith("R") else "Reported", flag=flag,
                                mark=key, position=register)
            entries.append(descriptive)
        if name in TEXT_COMPONENT:
            component = local("AJ-" + name, name, xy, TEXT_COMPONENT[name], "A–J maximum", "A11",
                              "Southeast sector, cumulative A–J, " + name, flag=flag, mark=key, position=register)
            entries.append(component)
        if name in logs:
            value = logs[name]
            log = local("AL-" + name, name, xy, f"~{float(value['log_cm']):.1f}", "Scaled section", "A11",
                        f"Fig. {value['panel']} column {value['column']} {name}",
                        f"Ruler readout {value['log_cm']} cm, one stroke {value['stroke_cm']} cm", flag=flag,
                        mark=key, position=register)
            entries.append(log)
        phases = {}
        for k, layer in layers[name].items():
            phase = {"a": "A–M", "b": "α", "c": "β"}[k]
            phases[k] = local(f"A4{k}-{layer['path_index']}", name, xy, layer["label_cm"], "Layer " + phase,
                              "A11", f"Fig. 4{k} path {layer['path_index']} {name}", mark=key, position=register)
            entries.append(phases[k])
        if profile.value[0]:
            selected = raw
            if profile.note:
                repair = "Fig. 2d, Figs. 4a and 5c" if name == "RA06" else "Fig. 4b"
                selected = local("AR-" + name, name, xy, value_text(profile.value), "Reconciled section", "A3",
                                 f"{reading} and {place}", profile.note, mark=key, position=register)
                selected["reference"] += ". " + reference("A11", repair + " " + name)
                entries.append(selected)
            kind, value, high = profile.value
            interpretation = ("Column sum. " + (profile.note or {
                "measurement": "Use the labelled layers once, including any preserved upper ash.",
                "lower_limit": "At least one layer is a minimum or an unquantified trace.",
                "interval": "A < cell constrains the positive subtotal and its upper endpoint.",
            }[kind]))
            if name == "F29":
                selected["review_flag"] = "isolated upper ash"
                interpretation = "An isolated 4.0 cm ο cell and 0.1 cm β. Test omission and the β minimum alone."
            elif name.startswith("R"):
                selected["review_flag"] = "possible upper reworking"
            elif profile.note:
                selected["review_flag"] = "reconciled α"
            accept(selected, kind, value, interpretation, high)
        elif total:
            if name not in {"F26", "F30"}:
                raise ValueError(f"Unexpected map-only reading at {name}")
            selected = review
            accept(selected, "measurement", total, "Mapped positive despite a wholly blank column. "
                   "Use the map estimate once and test omission.")
        else:
            selected = None
        accepted = selected["id"] if selected else ""
        if selected:
            chosen[name] = selected
        for r in entries:
            if r is selected:
                continue
            r["linked_record"] = accepted or ("" if r is where else register if r is raw else raw["id"])
            if r is where:
                hold(r, "", "Direct UTM. Polar columns are inconsistent. Use the coordinate pair.", accepted)
            elif r is raw:
                if not profile.literal[0]:
                    hold(r, "" if accepted else "occurrence_only",
                         "The whole thickness column is blank. No measured zero or detection limit.", accepted)
                else:
                    hold(r, "", "Preserve the printed total for a literal-table sensitivity. " + profile.note, accepted)
            elif r is location:
                hold(r, "", "Map check on the original station UTM.", accepted)
            elif r is review and not accepted:
                hold(r, "", "No secure total or measured component. See the empty thesis column.")
            elif r["source_class"].startswith("Layer") and not r["source_value_cm"]:
                hold(r, "", "Unlabelled phase symbol. No zero or upper bound inferred.", accepted)
            else:
                hold(r, "", "Competing reading or component of this locality. Keep one total or bound.", accepted)
        rows.extend(entries)
        reconciliation.append(dict(station=name, marker=key, position=register, text_total_cm=TEXT_TOTAL.get(name, ""),
                                   text_A_J_cm=TEXT_COMPONENT.get(name, ""), phase_A_M_cm=link("a"),
                                   phase_alpha_cm=link("b"), phase_beta_cm=link("c"), total_label_cm=total,
                                   **{k: logs.get(name, {}).get(k, "") for k in
                                      ("log_cm", "stroke_cm", "omega_deg", "d_km")},
                                   km_from_gvp=review["distance_from_vent_km"], degrees_from_gvp=review["bearing_from_vent_deg"],
                                   accepted_id=accepted, accepted_cm=selected["value_cm"] if selected else "",
                                   accepted_kind=selected["kind"] if selected else "",
                                   accepted_upper_cm=selected["upper_cm"] if selected else "", flag=flag,
                                   **utm_check, **profile.summary()))
    return rows, reconciliation, chosen, decimal_check


def forest_and_sections(mapped):
    """Vegetation plots, separate field exposures and remobilization controls."""
    marks = {}
    for m in mapped:
        if not m["id"].startswith("A1-"):
            for k in m["link"].split("+"):
                marks[k] = m  # the more detailed Swanson 2 follows 1
    plots = {}
    rows = []
    for s in table("Swanson-4"):
        name, year, cm = s["plot"], s["transect_year"], s["total_mean_cm"]
        m = marks[name]
        r = local(f"S-{name}-{year}", name, point(m), cm, "Forest transect", "S",
                  f"Tables 2 and 4, {name}, {year}, Fig. {m['id'][1]}",
                  f"Reported mean {cm} cm, gravel {s['gravel_mean_cm']} cm. Plot year from Table 2.",
                  mark=m["id"], position=m["id"])
        rows.append(r)
        if cm == "--":
            r["linked_record"] = plots[name]["id"]
            hold(r, "", "Revisit without a second numerical total.", plots[name]["accepted_id"])
            continue
        plots[name] = r
        if name == "TB01":
            low = Decimal(cm) - Decimal(s["gravel_mean_cm"])
            r["review_flag"] = "possible downburst"
            accept(r, "interval", low, "Retain the sandy cover, allow any fraction of the gravel to have arrived "
                   "laterally. Conditional on the cover being airfall and the section intact.", cm)
        elif name.startswith("TB"):
            accept(r, "measurement", cm, "Vertical gravel rain and overlying sand. Use full plot mean.")
        elif name in {"TF01", "TF02"}:
            r.update(linked_record="S-TF01+02", review_flag="shared symbol")
            hold(r, "", "Distinct plot without a separate position. Model the pair once.", "S-TF01+02")
        elif name.startswith("TF"):
            accept(r, "measurement", cm, "Fine fallout mean. The preserved deposit may include later minor ash.")
        elif name.startswith("FF"):
            hold(r, "unclear_thickness", "Channel and floodplain burial includes redistributed material.")
        else:
            if name == "BR01":
                r["linked_record"] = "S-cap"
            hold(r, "" if name in {"BR01", "BT02"} else "unclear_thickness",
                 "Blast and fallout are not resolved by this plot mean. No positive lower bound on airfall."
                 + (" BT01 shares this symbol." if name == "BT02" else ""))
    m = marks["TF01"]
    lo, hi = sorted(plots[k]["source_value_cm"] for k in ("TF01", "TF02"))
    pair = local("S-TF01+02", "TF01 and TF02", point(m), f"{lo}–{hi}", "Pair of plot means", "S",
                 "Table 4 TF01 and TF02, Fig. 2", "Two plots in one map symbol, sampled in 2010.",
                 mark=m["id"], position=m["id"], flag="shared symbol")
    accept(pair, "interval", lo, "Range of two plot means at one unresolved location. Test their midpoint.", hi)
    rows.append(pair)
    for s in table("sections"):
        k, code = s["code"], s["source"]
        m = marks.get(s["position"], {})
        key = code + "-" + k
        xy = point(m) if m else ("", "")
        text, unit = s["reading"], s["unit"]
        raw = text if unit == "cm" and k != "P2c" else {
            "P2b": "~100", "OP2": "≥300", "JN": "0.1–5", "JY": "0.1–0.4",
        }.get(k, "")
        r = local(key, s["location"], xy, raw, "Field section", code, s["locator"],
                  f"{text} {unit} {s['quantity']}".strip(), mark=m.get("id", ""), position=m.get("id", ""))
        if k == "cap":
            r.update(review_flag="vicinity assignment", linked_record="S-BR01-2010")
            accept(r, "lower_limit", "10", "Separate fallout cap 50 m downslope. BR01 plot transects at "
                   "30 and 60 m below the rim bracket the description. Position approximate.")
        elif k == "OP1":
            r["review_flag"] = "exceptional gravel component"
            accept(r, "lower_limit", "50", "The measured β bed alone gives a minimum. Test sensitivity to "
                   "the unusually thick section near the confluence.")
        elif k in {"OP2", "OP3", "JB", "JE", "JF"}:
            hold(r, "unclear_thickness", "PDC, alluvial or mixed deposition. No separate quantitative fall bed.")
        elif k == "OP4":
            accept(r, "lower_limit", "50", "Text exceeds 50 cm. Figure caption gives about 50 cm.")
        elif k == "OP5":
            accept(r, "measurement", "4", "Reported fallout in native forest.")
        elif k == "P2a":
            r["review_flag"] = "post-erosion"
            accept(r, "lower_limit", "53", "Preserved January 2010 section. Erosion in this basin is documented. "
                   "Do not add a regional loss estimate.")
        elif k == "P2b":
            r["review_flag"] = "ambiguous marker"
            hold(r, "unclear_thickness", "Caption does not tie the oblique view to the white mark. "
                 "Mapped crest and the stated distance southeast of the rim do not uniquely fix the section.")
        elif k == "P2c":
            hold(r, "occurrence_only", "15 cm is the pencil length. Apparent height lacks verified vertical "
                 "scale, coplanarity and a resolved basal contact.")
        elif k == "JA":
            hold(r, "unclear_thickness", "Up to 2 cm of deposit 2 above the ambiguous basal unit. No positive "
                 "lower endpoint and no ceiling on the complete fallout.")
        elif k in {"JC", "JD"}:
            lo, hi = text.split("–")
            r["review_flag"] = "basal fall before PDC"
            accept(r, "interval", lo, "Fig. 12 identifies the basal grey ash above pre-eruption ground as "
                   "deposit 2. The later diamict is separate. Test possible truncation.", hi)
        elif k in {"JN", "JW", "JY"}:
            hold(r, "", "No unique station assignment. These layers may coincide with the other rim exposures.")
        else:
            raise ValueError(k)
        rows.append(r)
    return rows


def geotagged_archive():
    seen = {}
    for s in table("Durant-2"):
        sample = s["sample"]
        xy = ("-" + s["longitude"], "-" + s["latitude"].lstrip("-"))
        r = local("D-" + sample, sample, xy, "", "Sedimentology or leachate", "D", f"Table 2 {sample}",
                  f"{s['collected']} {s['time']} as printed. Eruption {s['eruption']}. {s['distance_km']} km.")
        if abs(float(s["distance_km"]) - float(r["distance_from_vent_km"])) > 10:
            r["review_flag"] = "printed range conflict"
        if sample in {"CH0805_26", "CH0805_27"}:
            r["review_flag"] = "eruption year differs"
        if sample == "CH0805_8":
            r["review_flag"] = "Fig. 11 locality conflict"
        if xy in seen:
            r["linked_record"] = seen[xy]
            hold(r, "", "Sequential sample at a repeated coordinate. No thickness.")
        else:
            seen[xy] = r["id"]
            hold(r, "occurrence_only", "Collection of ash establishes occurrence only. "
                 "Do not translate grain size into thickness.")
        yield r
    for name, location, xy, detail in (
        ("D-Hoyo", "El Hoyo", ("-71.510", "-42.075"), "Fig. 5, 3 May, thin ash from 2 May"),
        ("D-Epuyen", "Epuyén", ("-71.350", "-42.233"), "§1.1, ash observed 2 May"),
        ("D-Esquel", "Esquel", ("-71.308", "-42.907"), "§1.1, ash observed 2 May"),
        ("D-Comodoro", "Comodoro Rivadavia", ("-67.48", "-45.87"), "§1.1, first-day ash"),
        ("D-Trelew", "Trelew", ("-65.307", "-43.249"), "§1.1, ash on 5 May"),
        ("D-Madryn", "Puerto Madryn", ("-65.049", "-42.754"), "§1.1, ash on 5 May"),
    ):
        r = local(name, location, xy, "", "Locality description", "D", detail)
        hold(r, "occurrence_only", "Town-scale occurrence. No thickness in this description.")
        yield r
    r = local("D-Bariloche", "Bariloche", ("-71.34", "-41.16"), "", "Early cloud only", "D", "§1.1, 2 May")
    hold(r, "", "No reported fallout at that time. Later ash cannot be bounded by this statement.")
    yield r
    for s in table("Shovel-provenance"):
        code, site = s["source"], s["site"]
        xy = ((geographic(s["longitude_W"], "W"), geographic(s["latitude_S"], "S"))
              if s["latitude_S"] else ("", ""))
        locator = {"GB": "Tables 1–2 and §3.1", "TH": "Tables 3.3 and 4.18, Annex I p. 212",
                   "TA": "Table 1", "B1": "§2.1 and Table 1", "B2": "§2 and Table 1"}[code]
        linked = ({"CH1": "TH-TCHA1", "CH2": "TH-TCHA2", "13": "TH-TCHA1",
                   "Chaitén": "TH-TCHA1"}.get(site, ""))
        r = local(code + "-" + site, s["locality"] or site, xy, "", "Chemical sample", code, locator,
                  f"{site} {s['date']}, {s['km']} km" + (", first 1 cm collected" if code == "GB" else ""),
                  flag="locality conflict", linked=linked)
        hold(r, "unclear_thickness" if code == "GB" else "",
             "Linked analyses carry incompatible locality descriptions. A shovel collection depth alone "
             "is not a representative bulk thickness. Keep the site histories separate.")
        yield r
    r = local("FU-FU1", "Lake Futalaufquen", (geographic("71 43", "W"), geographic("42 49", "S")), "",
              "Lacustrine core", "FU", "§§3, 4.3.1, 5.1.1", "Dispersed at 0–1 cm in core collected in 2009.")
    hold(r, "unclear_thickness", "Sample window in redistributed lake sediment. No primary blanket thickness.")
    yield r
    r = local("FU-Rivadavia", "Lake Rivadavia", ("", ""), "", "Lacustrine core", "FU", "§5.1.1")
    hold(r, "", "Ash not identified in a second short sequence. No detection threshold or surveyed point.")
    yield r


def unlocated_archive():
    for s in table("Craig-farms"):
        r = local("AG-" + s["farm"], f"{s['locality']} farm {s['farm']}", ("", ""), express_mm(s["farmer_mm"]),
                  "Farmer estimate", "AG", f"Supplement p. 6, farm {s['farm']}",
                  f"Farmer {s['farmer_mm']} mm, ‘actual’ {s['actual_mm']} mm. Range {s['distance_km']} km.")
        hold(r, "", "No farm position or bearing. §3 combines farmer estimates with published isopach "
             "values. Do not geocode to the nearest town or fit the contour-derived column.")
        yield r
    for name, page in (("Forest-profiles", 3), ("Forest-micromorphology", 1)):
        for i, s in enumerate(table(name), 1):
            ident = s.get("sample", f"micro-{i}")
            r = local("SOIL-" + ident, f"{s['site']} {s['vegetation']} {ident}", ("", ""),
                      s["ash_cm"].replace(",", "."), "Late forest soil", "SOIL",
                      f"Research data..pdf p. {page}, {ident}", f"{s['ash_cm']} cm")
            hold(r, "", "No plot position. Fifteen years of incorporation into soil. Profile and "
                 "micromorphology measurements have different sampling support.")
            yield r
    for i, s in enumerate(table("La-Manna-1"), 1):
        r = local(f"LA-{i}", "La Colisión " + s["condition"], ("", ""), s["mean_cm"].replace(",", "."),
                  "Forest fire comparison", "LA", "Table 1 p. 47",
                  f"November 2008 mean {s['mean_cm']} ± {s['se_cm']} cm (SE).")
        hold(r, "", "Pooled over forest plots after a fire. No location per result. "
             "The authors identify erosion as a plausible control.")
        yield r
    for i, s in enumerate(table("Salgado-ports"), 1):
        r = local(f"SA-{i}", s["name"], ("", ""), "", "Port inventory", "SA",
                  f"Tables 1 and 3A, {s['lake']}", f"{s['latitude_S']} S, {s['longitude_W']} W as printed.")
        hold(r, "", "Only pooled regional estimates. Several printed coordinates require checking. "
             "Do not assign a regional range once per port.")
        yield r
    for i, (place, mm) in enumerate((("Los Alerces north", "0.1–2"), ("Los Alerces south", "2–17"),
                                     ("Futaleufú dam", ">30")), 1):
        r = local(f"SA-region-{i}", place, ("", ""), "", "Regional summary", "SA",
                  "Table 3A and supplement S.1", mm + " mm")
        hold(r, "", "No individual measurement support. Dam estimate inferred from isopachs. "
             "Regional port text reports up to 15 mm, compared with the table's 17 mm.")
        yield r


def station_review(mapped, markers):
    r1, primary, argentina_checks = argentina()
    a1 = {s["link"]: s for s in mapped if s["id"].startswith("A1-")}
    mass, checks = mass_register(primary, a1)
    sections_review, comparison, selected, ratio = proximal(markers, a1)
    for r in mass:
        accepted = selected.get(r["site"]) or primary.get(r["site"])
        if accepted:
            r["accepted_id"] = accepted["id"]
            if not r["linked_record"]:
                r["linked_record"] = accepted["id"]
    rows = [*r1, *mass, *auxiliary_map_records(markers, primary), *sections_review,
            *forest_and_sections(mapped), *geotagged_archive(), *unlocated_archive()]
    ids = {r["id"] for r in rows}
    if any(r["linked_record"] and r["linked_record"] not in ids for r in rows):
        raise ValueError("Disconnected source record")
    if any(not r["decision"] for r in rows):
        raise ValueError("Missing candidate decision")
    if len(set(point(r) for r in rows if r["kind"])) != sum(bool(r["kind"]) for r in rows):
        raise ValueError("Coincident accepted site centres")
    return rows, {"argentina-matches": argentina_checks, "mass-crosswalk": checks, "proximal": comparison,
                  "ra06-local-scale": [ratio]}


def near_pairs(rows):
    """Keep every retained short baseline, even where different names look persuasive."""
    for a, b in combinations((r for r in rows if r["kind"]), 2):
        # Latitude-only lower bound for this survey, in degrees per kilometre.
        if abs(float(a["latitude"]) - float(b["latitude"])) > .01:
            continue
        distance = dist(point(a), point(b))
        if distance <= 1000:
            yield dict(first=a["id"], second=b["id"], first_name=a["site"], second_name=b["site"],
                       separation_m=f"{distance:.1f}", kind1=a["kind"], cm1=a["value_cm"], high1=a["upper_cm"],
                       kind2=b["kind"], cm2=b["value_cm"], high2=b["upper_cm"],
                       position1=a["position_source"], position2=b["position_source"])


def build():
    check_sources()
    grids = registered_maps()
    fifth = registration(grids[1])
    rows, checks = station_review(grids[1], fifth[0])
    files = publication_files(SLUG, VENT, DEFINITION, rows, REPORTED, FITTING)
    files.update(registration_files(*grids))
    files.update(figure5_files(*fifth))
    checks["near-pairs"] = list(near_pairs(rows))
    for name, review in checks.items():
        files[AUDIT / (name + ".csv")] = csv_bytes(list(review[0]), review)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Chaitén replay disagrees with {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(sha256(content).hexdigest(), path.relative_to(ROOT))


if __name__ == "__main__":
    main()
