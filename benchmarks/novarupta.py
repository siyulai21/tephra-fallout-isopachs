"""Reconstruct the primary June 1912 Novarupta airfall evidence, including all three episodes."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pyproj import Geod, Transformer

from benchmarks.european_airfall import COLUMNS, ROOT, json_bytes, read_csv
from benchmarks.phase_sources import phase_bytes, with_deposit_types
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes

SLUG = "novarupta-1912"
AUDIT = ROOT / "data/audits" / SLUG
SOURCE = ROOT / "data/sources" / SLUG
REPORTED = ROOT / "data/replay" / f"{SLUG}-airfall-reported.csv"
FITTING = REPORTED.with_name(f"{SLUG}-airfall-fitting.csv")
PHASES = ROOT / "data/inputs" / f"{SLUG}-phases.csv"
VENT = (-155.1591, 58.2654)
GEOD = Geod(ellps="WGS84")
UTM = Transformer.from_crs(32605, 4326, always_xy=True)
SCALE = 100 / (467.05670 - 404.31839)
PLATE = "6373d355920dee4503506081d282912c32839b918f00a350f92c1332d71c5928"
DEFINITION = ("Novarupta, 6–8 June 1912. Primary airfall across Episodes I–III including delayed "
              "settling. Provisional section sums, preserved soil and marine beds and historical "
              "depths. Uncertain preservation, core attribution, coastal positions and distal extent. "
              "Excludes mass flows, collapse mud and isolated ash samples of unclear cumulative scope.")
DECISIONS = {
    1: "Incomplete C. Omit upper fragment and mixed surge. Include tentative F and G.",
    2: "B3 above irregular contact. Exclude flow and reworked beds. Earlier falls unresolved.",
    3: "Starts on ignimbrite above soil. Allow basal loss.",
    4: "Only clear ash bands within clastic succession. Base unexposed.",
    5: "Subtract Package 7. Soil to cap with possible losses around flow.",
    6: "Till to cap. Read 375 as C alone.",
    7: "Soil to cap. Exclude Katmai collapse mud.",
    8: "Whole profile to soil. Printed 9.5 cm likely covers FGH only.",
    9: "Prefer Table 3a whole and polar location to scaled profile and approximate map.",
}


def polar(row):
    x, y, _ = GEOD.fwd(*VENT, float(row["degrees"]), 1000 * float(row["km"]))
    return x, y


def sexagesimal(text):
    return sum(float(z) / 60**i for i, z in enumerate(text.split(":")))


def position(row):
    if row["north"]:
        return -sexagesimal(row["west"]), sexagesimal(row["north"])
    return float(row["lon"]), float(row["lat"])


def record(key, site, xy, ref, raw, reason, *, cm="", linked="", hold="", km=""):
    lon, lat = xy
    az, _, metres = GEOD.inv(*VENT, lon, lat)
    # Round-trip geodesics can land a few nanometres on either side of zero.
    # Keep the sign of a real offset, but give a zero residual one spelling.
    residual = (round(metres / 1000 - float(km), 4) or 0.) if km else None
    return dict(id=key, site=site, latitude=f"{lat:.7f}", longitude=f"{lon:.7f}", reported_cm=raw,
                distance_km=f"{metres/1000:.4f}", bearing_deg=f"{az%360:.3f}",
                distance_residual_km=f"{residual:.4f}" if residual is not None else "",
                reference=ref, decision=reason, accepted_id=key if cm else linked,
                adopted_cm=cm, archive=hold)


def bed_cm(row):
    span = float(row["base_pt"]) - float(row["top_pt"])
    if span <= 0:
        raise ValueError("Reversed contact")
    return float(row["label_cm"].lstrip("~")) if row["label_cm"] else SCALE * span


def summed_profiles():
    beds = read_csv(SOURCE / "contacts.csv")
    profiles = []
    for site in read_csv(SOURCE / "logs.csv"):
        key = site["section"]
        units = [r for r in beds if r["section"] == key]
        cm = [0.] * 4
        cap = 0.
        for i, r in enumerate(units):
            if i and r["base_pt"] != units[i - 1]["top_pt"]:
                raise ValueError(f"Contact mismatch at section {key}")
            value = bed_cm(r)
            group = int(r["phase"])
            if not group:
                continue
            cm[group] += value
            if r["bed"] == "H":
                cap += value
        # An unobserved group stays blank, including H when inseparable from FG.
        values = (f"{x:.3f}" if x else "" for x in [*cm[1:], cap, sum(cm)])
        profiles.append(dict(zip(("section", "AB_cm", "CDE_cm", "FGH_cm", "separate_H_cm", "sum_cm"),
                                 (key, *values), strict=True)))
    if Counter(int(x["section"]) for x in beds) != dict(enumerate((12, 7, 10, 14, 10, 10, 11, 5, 4), 1)):
        raise ValueError("Review the bed inventory")
    return profiles


def profiles(sums):
    entries = read_csv(SOURCE / "stations.csv")
    table = {r["section"]: r for r in entries if r["group"] == "profile"}
    for row, values in zip(read_csv(SOURCE / "logs.csv"), sums, strict=True):
        n = int(row["section"])
        ref = f"Hildreth and Fierstein (2012) Fig. 20, section {n}"
        raw = values["sum_cm"]
        cm = f">{int(float(raw))}" if n <= 4 else str(round(float(raw)))
        if n == 9:
            row = table["9"]
            ref += " and Fierstein and Hildreth (1992) Table 3a K-688–693"
            cm = row["cm"]
        yield record(f"S{n}", row["site"], polar(row), ref, raw, DECISIONS[n], cm=cm, km=row["km"])
    for r in entries:
        n, group, val = r["section"], r["group"], r["cm"]
        ref = f"Fierstein and Hildreth (1992) Table 3a, section {n}, {r['sample']}"
        key = "S" + n
        xy = polar(r)
        if group != "profile":
            reason = f"Layer {group} only. Sampled horizon."
            if n == "76":
                reason += " Separate section number from S7 at the same rounded position. Possible overlap."
            yield record(key + group, r["site"], xy, ref, val, reason)
            continue
        if n in ("8", "9"):
            yield record("T" + n, r["site"], xy, ref, val, DECISIONS[int(n)], linked=key)
            continue
        reason = "Printed profile value. Cumulative scope provisional."
        if n == "63":
            xy = (-155.77773, 58.55593)
            reason += " Brooks Camp north bank proxy."
        if n == "66":
            xy = (-153.4305556, 59.3627778)
            reason += " GNIS 1412553 island proxy."
        if n == "82":
            reason += " K-889 at top of FGH. Check whether 26 cm covers only FGH."
        if n in ("81", "83"):
            reason += " Top sample. Check basal coverage."
        yield record(key, r["site"], xy, ref, val, reason, cm=val, km=r["km"])


def field():
    for r in read_csv(SOURCE / "field.csv"):
        xy = (float(r["longitude"]), float(r["latitude"])) if r["latitude"] else polar(r)
        factor = Decimal({"cm": "1", "in": "2.54", "ft": "30.48"}[r["unit"]])
        total = sum(Decimal(z) for z in r["value"].split("+")) * factor
        raw = format(total.normalize(), "f")
        cm = {"minimum": ">" + raw, "total": raw, "parallel": ""}[r["scope"]]
        yield record(r["id"], r["site"], xy, r["source"], raw, r["interpretation"],
                     cm=cm, linked="S8" if r["id"] == "AMA" else "", km=r["km"])


def soils():
    notes = {
        "AFOGNAK": "Malformed northing.",
        "MARKA": "One cm above series range.",
        "MISSAK": "Depression. Check for focusing.",
        "NARROW_CAPE": "UTM alternative 3.34 km away.",
        "SHARATIN": "Use UTM. Printed latitude offshore.",
        "SHUYAK": "Thin rooted shoulder. Possible losses.",
    }
    for r in read_csv(SOURCE / "soils.csv"):
        key = r["series"]
        xy = position(r)
        alt = UTM.transform(float(r["easting"]), float(r["northing"]))
        if key == "SHARATIN":
            xy = alt
        raw = str(int(r["base_cm"]) - int(r["top_cm"]))
        reason = ("Soil glass horizon. " + notes.get(key, "")).strip()
        hold = ""
        if key == "KIZHUYAK":
            hold = "attribution_uncertain"
            reason = "Floodplain accumulation. Primary fraction unknown."
        ref = f"USDA NRCS {key} series {r['revision']}, {r['pedon']}, typical pedon and remarks"
        yield record("P-" + key, key.replace("_", " ").title() + " soil", xy, ref, raw,
                     reason, cm="" if hold else raw, hold=hold)


def marine():
    # The second ash in 662 and the mixed intervals stay in the source sheet.
    marked = {"525G1", "537G2", "539G3", "640G1", "649K2", "657K1", "662K1"}
    thick = {"646K1", "647K2", "650K1", "651K1"}
    for r in read_csv(SOURCE / "shelikof.csv"):
        core = r["sample"]
        if r["mixed"] == "1" or (core == "662K1" and r["interval"] == "4"):
            continue
        ref = f"IMLGS {r['imlgs']} interval {r['interval']}"
        if r["pdf_page"]:
            ref += f", Hampton (1983) Appendix A PDF p. {r['pdf_page']}"
        depth = str(int(r["base_cm"]) - int(r["top_cm"])) if r["base_cm"] else ""
        cm = hold = ""
        if core in marked or core in thick:
            cm = depth
            reason = "Bracketed ash. Provisional 1912 marker."
            if core in thick:
                reason += " Exceeds regional summary."
            if core == "657K1":
                reason += " Exclude 76–84 mixed cap."
            if core == "662K1":
                reason += " Exclude deeper bed below 7 cm of mud."
        elif core == "656K2":
            cm = ">" + depth
            reason = "Marker continues to core base."
        else:
            hold = "attribution_uncertain"
            reason = "Uncertain marker assignment."
            if not depth:
                reason = "Surface sample. No measured ash bed."
                hold = "unclear_thickness"
            elif r["top_cm"] == "0":
                reason = "Exposed surface. Truncation or ambiguous marker top."
        yield record(core, "Shelikof region " + core, position(r), ref, depth, reason, cm=cm, hold=hold)
    for r in read_csv(SOURCE / "gulf.csv"):
        ref = f"Nayudu (1964), AVO {r['sample']} at station {r['station']}"
        if r["north"]:
            ref += ", Nayudu and Enbysk (1964) Table I"
        hold = ""
        reason = "Discrete Katmai bed. Distal correlation provisional."
        if r["id"] in {"20", "24", "25"}:
            reason = ("Bathymetric low. Possible focusing. Same core as AVO 161631." if r["id"] == "20"
                      else "Check sediment admixture against original log.")
            hold = "attribution_uncertain"
        yield record("BB" + r["id"], "Brown Bear " + r["core"], position(r), ref,
                     r["bed_cm"], reason, hold=hold, cm="" if hold else r["bed_cm"])


def observation(record, cm):
    obs = dict.fromkeys(COLUMNS, "")
    obs.update(EvidenceID=record["id"], Site=record["site"], Lon=record["longitude"],
               Lat=record["latitude"], Reference=record["reference"])
    obs["Vent Lon"], obs["Vent Lat"] = VENT
    if cm.startswith((">", "<")):
        obs.update(Kind="lower_limit" if cm[0] == ">" else "upper_limit", Limit_cm=cm[1:])
    elif "-" in cm:
        lo, hi = cm.split("-")
        obs.update(Kind="interval", Lower_cm=lo, Upper_cm=hi)
    else:
        obs.update(Kind="measurement", Thickness=cm)
    return obs


def phase(row, section, units, *, scope=None):
    if scope is None:
        scope = "phase_subset" if "+" in units else "single_phase"
    attribution = ("unknown" if units == "undifferentiated" else
                   "ambiguous" if "|" in units else "certain")
    completeness = {"measurement": "complete", "interval": "range",
                    "lower_limit": "minimum", "upper_limit": "upper_limit"}
    return dict(row, SectionID=section, Phases=units, SequenceScope=scope,
                PhaseAttribution=attribution, ThicknessCompleteness=completeness[row["Kind"]])


def plate_parts():
    """Keep disjoint fall beds. Pool across uncertain internal contacts in Fig. 20."""
    groups = {}
    for bed in read_csv(SOURCE / "contacts.csv"):
        n = int(bed["section"])
        if not int(bed["phase"]) or n == 9:  # Prefer the explicit whole at Uganik Bay.
            continue
        unit = bed["bed"].split()[0].rstrip("?")
        if n == 1 and unit in ("F1", "F2", "G"):
            unit = "F+G"
        if n == 3 and unit.startswith("B"):
            unit = "B"
        if n == 3 and unit in ("F", "G", "H"):
            unit = "F+G+H"
        if n in (5, 6, 7) and unit == "D":
            unit = "D|D+E"
        unit = {"FG": "F+G", "CD": "C+D|C+D+E", "FGH": "F+G+H"}.get(unit, unit)
        groups.setdefault((f"S{n}", unit), []).append(bed)
    for (key, unit), beds in groups.items():
        cm = f"{sum(map(bed_cm, beds)):.3f}".rstrip("0").rstrip(".")
        if (key, unit) in {("S1", "C"), ("S2", "B3"), ("S3", "A"), ("S4", "A"), ("S5", "B2")}:
            cm = ">" + cm
        labels = ", ".join(r["bed"] + (" printed " + r["label_cm"] + " cm" if r["label_cm"]
                                      else " scaled") for r in beds)
        if (key, unit) == ("S5", "B2"):
            labels += ", shaved beneath ignimbrite (Fierstein and Hildreth 1992 p. 663 Fig. 3 section 5)"
        yield key, unit, cm, labels


def phase_rows(ledger):
    sites = {r["id"]: r for r in ledger}
    fields = {r["id"]: r for r in read_csv(SOURCE / "field.csv")}
    parts = list(plate_parts())
    for key, units in (("PP25", ("C+D", "E")), ("PP45", ("C+D", "E", "F+G", "H"))):
        for unit, cm in zip(units, fields[key]["value"].split("+"), strict=True):
            parts.append((key, unit, cm, unit + (" approximate" if unit == "F+G" else "")))
    parts.append(("PP24", "E", "3-4", "p. 54, E within ~30 cm of II and III"))
    for key, unit, cm, detail in parts:
        row = observation(sites[key], cm)
        row["EvidenceID"] = key + "-" + unit.split("|")[0].replace("+", "")
        row["Reference"] += ", " + detail
        yield phase(row, key, unit)

    split = {key for key, *_ in parts}
    for item in ledger:
        key = item["id"]
        if not item["adopted_cm"] or key in split:
            continue
        row = observation(item, item["adopted_cm"])
        if key in ("S9", "PP21"):
            yield phase(row, key, "ALL", scope="cumulative_all")
        elif key == "S82":
            yield phase(row, key, "F+G+H|ALL")
        else:
            scope = "phase_subset" if key == "K192" else "undifferentiated_distal"
            yield phase(row, key, "undifferentiated", scope=scope)

    for r in read_csv(SOURCE / "stations.csv"):
        if r["group"] in ("E", "H"):
            key = "S" + r["section"]
            yield phase(observation(sites[key + r["group"]], r["cm"]), key, r["group"])

    for r in read_csv(SOURCE / "island-sections.csv"):
        key = r["section"]
        xy = float(r["longitude"]), float(r["latitude"])
        cm = r["reported"]
        if r["unit"] == "in":
            cm = str(Decimal(cm) * Decimal("2.54"))
        elif r["unit"] != "cm":
            raise ValueError(f"Check units at {key}")
        ref = f"{r['source']}, {r['reported']} {r['unit']}, {r['position']}"
        site = record(key, r["site"], xy, ref, cm, "Undivided island ash")
        yield phase(observation(site, cm), key, "undifferentiated", scope="undifferentiated_distal")

    for r in read_csv(SOURCE / "partial.csv"):
        key = r["section"]
        xy = (float(r["longitude"]), float(r["latitude"])) if r["latitude"] else polar(r)
        factor = {"m": 100, "cm": 1}[r["unit"]]
        for unit, raw in zip(r["units"].split("/"), r["reported"].split("/"), strict=True):
            cm = format((Decimal(raw.lstrip("~>")) * factor).normalize(), "f")
            if raw.startswith(">"):
                cm = ">" + cm
            prefix = "PP1791 " if key.startswith("PP") else ""
            ref = f"{prefix}{r['source']}, {raw} {r['unit']}, {r['position']}"
            site = record(key + "-" + unit, r["site"], xy, ref, cm, "Partial section")
            scope = "phase_subset" if unit == "undifferentiated" else "single_phase"
            yield phase(observation(site, cm), key, unit, scope=scope)

    for r in read_csv(SOURCE / "proximal.csv"):
        key = r["section"]
        unit = "Fall" + r["fall"]
        cm = format((Decimal(r["m"]) * 100).normalize(), "f")
        ref = (f"Houghton et al. (2004) Fig. {r['panel']}, Fall {r['fall']} ({r['m']} m), "
               f"{r['position']}, doi:10.1007/s00445-003-0297-7")
        site = record(key + "-" + unit, "Novarupta " + key, polar(r), ref, cm, "Local fall only")
        yield phase(observation(site, cm), key, "F" if unit == "Fall3" else unit)

    # Fig. 5 measures the Isthmus profile. The adjacent Kodiak-town
    # account describes a different locality and supplies no episode split.
    ref = ("Felix and Kaiser-Bernhard (vol. 38, 1984–86), pp. 72–76, 83–84, Figs. 2, 3 and 5, "
           "doi:10.5169/seals-1101577. Approximate 20 cm preserved 1912 horizon under spruce. East-shore proxy.")
    site = record("FKB-IST", "Isthmus east shore, Kalsin Bay, Kodiak", (-152.325, 57.632),
                  ref, "20", "Undivided island ash")
    yield phase(observation(site, "20"), "FKB-IST", "undifferentiated", scope="undifferentiated_distal")


def swan_profiles():
    """Read the named 1912 soil horizons, using the pit fixes where available."""
    names = {"SWAN-COVI": "Coville RAWS, Wolverine Lake",
             "SWAN-THFO": "Three Forks RAWS, Valley of Ten Thousand Smokes",
             "SWAN-NAK": "Naknek Lake SWAN, adjacent soil plot",
             "SWAN-PIKE": "Pike Lake SWAN, adjacent soil plot",
             "SWAN-HAM": "Hammersly Lake SWAN, adjacent soil plot"}
    for r in (read_csv(SOURCE / "katmai-raws.csv") + read_csv(SOURCE / "katmai-vegetation.csv")
              + read_csv(AUDIT / "pike.csv")):
        key = r["EvidenceID"]
        top, base = r["top_cm"], r["base_cm"]
        cm = format(Decimal(base) - Decimal(top), "f")
        if Decimal(cm) <= 0:
            raise ValueError(f"Check SWAN contacts at {key}")
        bed = f"{r['unit']} {top}–{base} cm"
        if "north_dm" in r:
            xy = -sexagesimal(r["west_dm"]), sexagesimal(r["north_dm"])
            state = "light gray" if key == "SWAN-COVI" else "slightly weathered"
            ref = (f"Kirchner and Clark (2026), doi:10.57830/2317166, {key[5:]} RAWS "
                   f"{r['field_date']} pp. 1–2, {bed} between {r['above']} and {r['below']}, "
                   f"{state} Novarupta ash. Preserved bed at exposed site, possible wind loss.")
        else:
            xy = float(r["longitude_NAD83"]), float(r["latitude_NAD83"])
            appendix = r["Wells2021_appendix"]
            if r["unit"] == "COa":
                cm = "<" + cm
                pages = "367–368"
                note = f"Organic matter in Novarupta {bed} caps retained ash."
            elif key == "SWAN-PIKE":
                pages = "375–376"
                note = f"Novarupta {bed} between {r['above']} and {r['below']}, very abrupt smooth contacts."
            else:
                pages = "369–370"
                note = (f"Novarupta {bed} between {r['above']} and {r['below']}, "
                        "exposed site with possible wind loss.")
            ref = (f"Wells et al. (2021), doi:10.36967/nrr-2287466, App. {appendix} and Table "
                   f"{appendix}1 pp. {pages}, {r['ABR_plot']}. {note} "
                   f"{r['SWAN_plot']} plot proxy, {r['location_reference']}.")
        site = record(key, names[key], xy, ref, cm, "Enclosed local marker")
        yield phase(observation(site, cm), key, "undifferentiated", scope="undifferentiated_distal")


def expedition_beds():
    """Keep the original local correlations separate from the regional A–H scheme."""
    for site in read_csv(AUDIT / "fenner.csv"):
        key = site["SectionID"]
        xy = float(site["Lon"]), float(site["Lat"])
        for item in site["Beds_in"].split():
            bed, inches = item.split("=")
            cm = "-".join(format((sum(map(Decimal, part.split("+"))) * Decimal("2.54")).normalize(), "f")
                          for part in inches.split("-"))
            local = bed.rstrip("?")
            units = ("FenG+FenH+FenI+FenJ+FenK" if local == "G-K" else "Fen" + local
                     if key.startswith("FEN") else "Ship-" + local)
            ref = f"{site['Reference']} Local {bed}, {inches} in. Regional correlation unresolved."
            rec = record(f"{key}-{local}", site["Site"], xy, ref, cm, "Local fall")
            yield dict(phase(observation(rec, cm), key, units), PhaseAttribution="ambiguous",
                       SectionCompleteness=site["SectionCompleteness"])
    ref = ("Hildreth and Fierstein (2012), PP1791 pp. 141–142 Fig. 106, ~1.5 m A through B2 "
           "on ice beneath explosion breccia. NW rim proxy, B1 unresolved.")
    rec = record("PP106-AB2", "Northwest rim of Katmai caldera", (-155.0018424, 58.2749346),
                 ref, "150", "Pre-breccia fall only")
    yield dict(phase(observation(rec, "150"), "PP106", "A+B2|A+B1+B2"), SectionCompleteness="partial")


def kodiak_profiles():
    """Convert each 1912 profile once, retaining the two erosion minima."""
    for pit in read_csv(AUDIT / "rieger.csv"):
        key = pit["EvidenceID"]
        depths = list(map(Decimal, pit["Contacts_in"].split("/")))
        if depths[0] != 0 or not all(b > a for a, b in zip(depths, depths[1:])):
            raise ValueError(f"Check Kodiak soil contacts at {key}")
        cm = depths[-1] * Decimal("2.54")
        if cm != Decimal(pit["Retained_cm"]):
            raise ValueError(f"Check Kodiak inch conversion at {key}")
        limited = pit["Kind"] == "lower_limit"
        value = (">" if limited else "") + format(cm.normalize(), "f")
        xy = float(pit["Lon"]), float(pit["Lat"])
        rec = record(key, pit["Site"], xy, pit["Reference"], value, pit["Location_proxy"])
        yield dict(phase(observation(rec, value), key, "undifferentiated", scope="undifferentiated_distal"),
                   SectionCompleteness="partial" if limited else "complete")


def griggs_beds():
    """Retain the inch qualifier independently of local section coverage."""
    for row in read_csv(AUDIT / "griggs.csv"):
        key = row["EvidenceID"]
        inches = row["Original_in"]
        cm = Decimal(inches.removeprefix("<")) * Decimal("2.54")
        value = ("<" if inches.startswith("<") else "") + str(cm)
        xy = float(row["Lon"]), float(row["Lat"])
        rec = record(key, row["Site"], xy, row["Reference"], value, row["Location_proxy"])
        obs = observation(rec, value)
        if any(row[k] != obs[k] for k in ("Kind", "Thickness", "Limit_cm")):
            raise ValueError(f"Check Griggs inch conversion at {key}")
        yield dict(phase(obs, key, "undifferentiated", scope="undifferentiated_distal"),
                   SectionCompleteness="complete")


def kashvik_beds():
    """Read only distinct labelled stations on the 1919 graticule."""
    for row in read_csv(AUDIT / "kashvik.csv"):
        if row["Decision"] != "use":
            continue
        key = row["EvidenceID"]
        x, y = int(row["X_px"]), int(row["Y_px"])
        xy = -155 + (x - 1210) / 1984, 58 + (3009 - .006 * x - y) / 3844
        cm = format(Decimal(row["Feet"]) * Decimal("30.48"), "f").rstrip("0").rstrip(".")
        rec = record(key, row["Site"], xy, row["Reference"], row["Feet"], row["Review"])
        obs = observation(rec, cm)
        if any(row[k] != obs[k] for k in ("Lon", "Lat", "Thickness")):
            raise ValueError(f"Check Griggs position and feet conversion at {key}")
        yield dict(phase(obs, key, "undifferentiated", scope="undifferentiated_distal"),
                   SectionCompleteness="complete")


def kodiak_road_soils():
    """Add disjoint sampled ash horizons, excluding unsampled gaps and buried soils."""
    for row in read_csv(AUDIT / "road-soils.csv"):
        key = row["SectionID"]
        inches = 0
        previous = 0
        for span in row["Depths_in"].split(" and "):
            top, base = map(int, span.split("–"))
            if not previous <= top < base:
                raise ValueError(f"Check ash horizons at {key}")
            inches += base - top
            previous = base
        cm = Decimal("2.54") * inches
        if cm != Decimal(row["Minimum_cm"]):
            raise ValueError(f"Check Kodiak minimum at {key}")
        locator = row["Source"] if key == "RW-SH" else "Table 4 " + row["Source"]
        source = (f"Rieger and Wunderlich (1960), {locator}. {row['Horizon']} at {row['Depths_in']} in only. "
                  f"Conditional preserved ash minimum. {row['Position_proxy']}.")
        obs = observation(dict(id=key, site=row["Site"], longitude=row["Lon"],
                               latitude=row["Lat"], reference=source), ">" + str(cm))
        yield dict(phase(obs, key, "undifferentiated", scope="undifferentiated_distal"),
                   SectionCompleteness="partial")


def martin_beds():
    """Convert nominal depths once per 1912 locality, without splitting the colour bands."""
    for row in read_csv(AUDIT / "martin.csv"):
        key = row["EvidenceID"]
        value = format((Decimal(row["Original_in"]) * Decimal("2.54")).normalize(), "f")
        obs = observation(dict(id=key, site=row["Site"], longitude=row["Lon"],
                               latitude=row["Lat"], reference=row["Reference"]), value)
        yield dict(phase(obs, key, "undifferentiated", scope="undifferentiated_distal"),
                   SectionCompleteness="complete")


def coastal_beds():
    """Keep the scaled English Bay bed separate from the Naknek overnight minimum."""
    for row in read_csv(AUDIT / "coastal-readings.csv"):
        key = row["EvidenceID"]
        if row["AtLeast_in"]:
            value = ">" + str(Decimal(row["AtLeast_in"]) * Decimal("2.54"))
        else:
            # Round the full optical envelope outwards to tenths of a cm.
            scale = Decimal(row["Scale_cm"]) / Decimal(row["Scale_px"])
            low = scale * (int(row["BaseMin_px"]) - int(row["TopMax_px"]))
            high = scale * (int(row["BaseMax_px"]) - int(row["TopMin_px"]))
            tenth = Decimal("0.1")
            value = f"{low.quantize(tenth, ROUND_FLOOR)}-{high.quantize(tenth, ROUND_CEILING)}"
        obs = observation(dict(id=key, site=row["Site"], longitude=row["Lon"],
                               latitude=row["Lat"], reference=row["Reference"]), value)
        yield dict(phase(obs, key, "undifferentiated", scope="undifferentiated_distal"),
                   SectionCompleteness=row["SectionCompleteness"])


def build():
    if sha256((SOURCE / "figure-20.png").read_bytes()).hexdigest() != PLATE:
        raise ValueError("Check PP1791 source plate")
    sums = summed_profiles()
    ledger = [*profiles(sums), *field(), *soils(), *marine()]
    obs = [observation(r, r["adopted_cm"]) for r in ledger if r["adopted_cm"]]
    archive = [dict(id=r["id"], name=r["site"], longitude=float(r["longitude"]),
                    latitude=float(r["latitude"]), reading=r["archive"], confidence="reviewed",
                    reference=r["reference"], inspection=r["decision"]) for r in ledger if r["archive"]]
    if (len({r["id"] for r in ledger}) != 104 or len(archive) != 14 or len(obs) != 72
            or len({(float(r["Lat"]), float(r["Lon"])) for r in obs}) != len(obs)
            or {r["accepted_id"] for r in ledger if r["accepted_id"]} != {o["EvidenceID"] for o in obs}):
        raise ValueError("Reconcile Novarupta locality inventory")
    reported = csv_bytes(COLUMNS, obs)
    parts = list(phase_rows(ledger))
    sections = {p["SectionID"] for p in parts}
    # The additional profiles, selected PP beds and MP 164 K-192 sample are subsets.
    islands = {r["section"] for r in read_csv(SOURCE / "island-sections.csv")}
    islands.add("FKB-IST")
    partial = sections - {o["EvidenceID"] for o in obs} - islands
    partial.update({"PP24", "PP25", "PP45", "K192"})
    # LAYERS.md documents both contacts. Keep the distal beds undivided.
    complete = {
        "FKB-IST",  # spruce profile
        "KN60", "KN62",  # USDA profiles to buried soil
        "SH-DM", "SH-BT", "SH-SP", "SH-SC",  # Shuyak marsh logs
        "S57", "S58", "S59", "S60", "S63", "S65",  # FH92 Table 3a, both ends sampled
        "S6", "S7", "S8",  # PP 1791 Fig. 20, till or soil through H
        "KAL", "DR43", "DR47", "DR49",  # buried ash in the field sections
        "P-AFOGNAK", "P-AKALURA", "P-IZHUT", "P-KAZAKOF", "P-KODIAK",
        "P-MARKA", "P-MISSAK", "P-NARROW_CAPE", "P-PORT_LIONS", "P-PYRAMID",
        "P-SA", "P-SHARATIN", "P-SPIRIDON", "P-TONKI",  # NRCS typical pedons
        "525G1", "537G2", "539G3", "640G1", "662K1",  # sediment above and below
    }
    # Inferred local deposits and likely subsets, as distinguished in README.
    partial.update({"S82", "P-SHUYAK", "P-YUKUK", "DR14", "646K1", "647K2", "649K2", "657K1"})
    complete.update({"S61", "S66", "S83", "S81", "S64", "S62", "FED", "ILI", "KAT",
                     "TON", "KOD", "KAF", "650K1", "651K1", "BB4", "BB5", "BB16", "BB17", "BB18"})
    phases = phase_bytes(parts, complete=complete, partial=partial)
    if (len({p["EvidenceID"] for p in parts}) != len(parts)
            or not sections.issuperset(o["EvidenceID"] for o in obs)
            or len({(p["SectionID"], p["Lon"], p["Lat"]) for p in parts}) != len(sections)):
        raise ValueError("Reconcile phase identities and positions")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / REPORTED.name
        path.write_bytes(reported)
        fitting = fitting_bytes(path)
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE.glob("*.csv"))
              if p.name not in {"katmai-raws.csv", "katmai-vegetation.csv",
                                "falling-mountain.csv", "phase-review.csv"}}
    audit = dict(cases=dict(principal=dict(definition=DEFINITION, sha256=sha256(reported).hexdigest())),
                 principal_limits=[], fitting_sha256=sha256(fitting).hexdigest(), rows_reviewed=len(ledger),
                 rows_fitted=len(obs), vent_lonlat=VENT, reported_events=Counter(o["Kind"] for o in obs),
                 sources_sha256=hashes, plate_sha256=PLATE)
    audit["phases"] = dict(sha256=sha256(phases).hexdigest(), rows=len(parts), sections=len(sections),
                           positions=len({(p["Lon"], p["Lat"]) for p in parts}),
                           scopes=Counter(p["SequenceScope"] for p in parts),
                           events=Counter(p["Kind"] for p in parts))
    # Keep the 163-row edition and its provenance reproducible. The new
    # profiles have their own source digests and both local contacts.
    historical = REPORTED.with_name(f"{SLUG}-pre-swan-phases.csv")
    swan = list(swan_profiles())
    # Apply the linked core/plate review only to the current register.
    # Earlier signed tables above retain the old coverage and attribution.
    recovered = {"646K1", "647K2", "649K2"}
    if not recovered <= partial:
        raise ValueError("Recheck Shelikof contact pairs")
    current_parts = parts + swan + list(expedition_beds()) + list(kodiak_profiles())
    current_parts.extend(griggs_beds())
    current_parts.extend(kashvik_beds())
    # PP1791 pp. 124, 155. The west gorge has a 10 m dacite fall above
    # ignimbrite. The C–H description need not refer to this same face.
    gorge = record("PP124-undifferentiated", "West gorge of Knife Creek Glacier 1",
                   GEOD.fwd(*VENT, 90, 3000)[:2],
                   "Hildreth and Fierstein (2012), PP1791 p. 124, 10 m dacite fall above ignimbrite. "
                   "Glacier 1 west margin proxy (Fig. 5). C–H in same gorge on p. 155, exact face "
                   "uncertain. Possible overlap with S78.", "1000", "Partial fall package")
    current_parts.append(dict(phase(observation(gorge, gorge["reported_cm"]), "PP124",
                                    "undifferentiated", scope="phase_subset"),
                              SectionCompleteness="partial"))
    tentative, = [r for r in current_parts if r["EvidenceID"] == "S1-FG"]
    if tentative["Phases"] != "F+G" or tentative["Reference"].count("?") != 3:
        raise ValueError("Recheck Baked Mountain tentative beds in Fig. 20")
    tentative["PhaseAttribution"] = "ambiguous"
    current_parts.extend(coastal_beds())
    current_parts.extend(kodiak_road_soils())
    current_parts.extend(martin_beds())
    # PP1791 Fig. 24. Subtract the largest E reading from the approximate
    # preserved sum. Keep the disjoint remainder pooled and the top open.
    e, = (row for row in current_parts if row["EvidenceID"] == "PP24-E")
    mageik, = (row for row in obs if row["EvidenceID"] == "PP24")
    if (mageik["Limit_cm"], e["Lower_cm"], e["Upper_cm"]) != ("30", "3", "4"):
        raise ValueError("Recheck West Mageik Lake package and E")
    floor = str(int(mageik["Limit_cm"]) - int(e["Upper_cm"]))
    current_parts.append(dict(
        e, EvidenceID="PP24-CDFG", Phases="C+D+F+G", SequenceScope="phase_subset",
        Kind="lower_limit", Limit_cm=floor, Lower_cm="", Upper_cm="", ThicknessCompleteness="minimum",
        Reference="PP1791 Fig. 24, p. 54. Conditional minimum for labelled C, D, FG from "
                  "~30 cm II–III less maximum E (4 cm). Exclude underlying R-HEPI."))
    # Use one upper Lethe exposure. Fig. 116 lacks the river tie in Fig. 117.
    lethe = record("PP117-undifferentiated", "Upper River Lethe",
                   GEOD.fwd(*VENT, 270, 5700)[:2],
                   "Hildreth and Fierstein (2012), PP1791 Fig. 117, pp. 151, 169. "
                   "~2 m of altered stratified dacite fall over sintered ignimbrite. "
                   "Upper river proxy (Fig. 5), scouring and original roof uncertain.",
                   "200", "Partial fall package")
    current_parts.append(dict(phase(observation(lethe, lethe["reported_cm"]), "PP117",
                                    "undifferentiated", scope="phase_subset"),
                              SectionCompleteness="partial"))
    reviewed = {r["EvidenceID"]: r for r in current_parts}
    for r in read_csv(SOURCE / "phase-review.csv"):
        reviewed[r["EvidenceID"]].update(r)
    # The three forks share one scale. Keep the direct Fall 3 at 97-11.
    for r in read_csv(SOURCE / "falling-mountain.csv"):
        key, unit = r["section"], r["unit"]
        xy = GEOD.fwd(*VENT, float(r["bearing"]), float(r["metres"]))[:2]
        pixels = 0
        for span in r["spans"].split("+"):
            top, bottom = map(int, span.split("-"))
            if bottom <= top:
                raise ValueError("Reversed Falling Mountain contact")
            pixels += bottom - top
        cm = str(round(200 * pixels / 218))
        if cm != r["cm"]:
            raise ValueError("Check Fig. 50 scale")
        ref = (f"Hildreth and Fierstein (2012), PP1791 Fig. 50 p. 79, {key}, "
               f"{r['fall']}. Scaled from {pixels} px at 218 px per 2 m. Exclude PDCs and cap.")
        rec = record(key + "-" + unit.replace("+", ""), "Novarupta " + key,
                     xy, ref, cm, "Partial section")
        current_parts.append(dict(phase(observation(rec, cm), key, unit), SectionCompleteness="partial"))
    # Two previously deferred Brown Bear cores have station-specific fall readings.
    # Preserve the opening ledger and remove only the corresponding archive entries.
    gulf = read_csv(SOURCE / "bed-review/gulf.csv")
    promoted = {r["EvidenceID"] for r in gulf}
    if len(gulf) != 2 or promoted != {"BB24", "BB25"} or not promoted <= {r["id"] for r in archive}:
        raise ValueError("Check the two outer Gulf core ties")
    archive = [r for r in archive if r["id"] not in promoted]
    for row in gulf:
        bed = phase(row, row["EvidenceID"], "undifferentiated", scope="undifferentiated_distal")
        current_parts.append(dict(bed, SectionCompleteness="complete"))
    current_parts = list(with_deposit_types(current_parts, SOURCE / "bed-review/deposit-types.csv"))
    current = phase_bytes(current_parts,
                          complete=complete | recovered | {r["SectionID"] for r in swan},
                          partial=partial - recovered)
    # Later occurrence reports supplement the 14 original archive entries only.
    seen = {r["id"] for r in ledger} | {r["SectionID"] for r in current_parts}
    seen.update(r["EvidenceID"] for r in current_parts)
    for row in read_csv(SOURCE / "occurrences.csv"):
        if row["id"] in seen or not all(row.values()):
            raise ValueError(f"Duplicate or incomplete Novarupta report {row['id']}")
        seen.add(row["id"])
        archive.append(dict(row, longitude=float(row["longitude"]), latitude=float(row["latitude"]),
                            reported_fallout_limit_cm=None))
    inventory = json_bytes(dict(schema="tephra-archive-evidence-v1", sites=archive, scenarios=[]))
    audit["archive_sha256"] = sha256(inventory).hexdigest()
    return {REPORTED: reported, FITTING: fitting, historical: phases, PHASES: current,
            AUDIT / "archive-sites.json": inventory,
            AUDIT / "localities.csv": csv_bytes(list(ledger[0]), ledger),
            AUDIT / "episodes.csv": csv_bytes(list(sums[0]), sums),
            AUDIT / "provenance.json": json_bytes(audit)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing derived files only")
    args = parser.parse_args()
    for path, payload in build().items():
        if args.write and not path.exists():
            path.write_bytes(payload)
        published = path.read_bytes()
        if published != payload:
            lines = zip(published.splitlines(keepends=True), payload.splitlines(keepends=True))
            line = next((i for i, (a, b) in enumerate(lines, 1) if a != b), "file length")
            raise ValueError(f"Check Novarupta evidence at {path}, first mismatch at {line}")
    print(f"Novarupta verified, 72 original sites, {len(read_csv(PHASES))} phase rows")


if __name__ == "__main__":
    main()
