"""Reconcile GSJ Fuji sections and replay three pre-Hōei primary-fall surveys."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD, publication_files
from benchmarks.pacific_fuji_context import apply_context, apply_koyama
from benchmarks.pacific_fuji_east import DIGESTS as EAST_HASHES, apply_s18
from benchmarks.pacific_fuji_miyaji import NAME as MY88, augmented
from benchmarks.pacific_fuji_ohnuma import apply_ohnuma
from benchmarks.pacific_fuji_osawa import DIGESTS as OSAWA_HASHES, EARLY, NEW, apply_osawa
from benchmarks.pacific_fuji_registration import DIGESTS as HISTORY_HASHES
from benchmarks.pacific_fuji_sources import (
    FOLDER, VENT_BOOK, centre, coordinate, crater_rims, dainichido_formula, sections,
    shirotsuka, source_hashes, summit_records, table, verify_pdf, workbook,
)
from benchmarks.pacific_fuji_trenches import SCALES, apply_trenches, scale, trench_checks, trench_points
from benchmarks.sakurajima_satsuma import csv_bytes

# T, D (used only for cross-checks), name in 702, summit facies, 732 row, 702 volume column.
CASES = {
    "fuji-s22": ("AS", "AT", "S-22", "Kng", 29, "T"),
    "fuji-s18": ("AI", "AJ", "S-18", "Msd", 34, "O"),
    "fuji-osawa": ("I", "J", "Osawa", "Syk", 48, "C"),
}
NAMES = {"Kng": "S-22", "Msd": "S-18", "Syk": "Ōsawa"}
AGE = {"Kng": "c. 300 BCE", "Msd": "c. 550 BCE", "Syk": "c. 1400 BCE"}
DESCRIPTIONS = {
    "Kng": "S-22 (Yu-2) scoria fall, including attributed summit ejecta. The correlation is disputed in the northeast and at the summit.",
    "Msd": "S-18 scoria fall, including attributed summit ejecta.",
    "Syk": "Ōsawa (A-9) scoria fall, including attributed summit ejecta. The buried vent is uncertain.",
}
# Table 1 has no names for the summit outcrops. These translations aid lookup only.
SUMMIT_NAMES = [
    "Ginmeisui", "Mishimadake", "Kengamine", "Kengamine north", "Amidagakubo",
    "Shōnaiin south", "Shōnaiin west", "Shirokusa-nagare head", "Hakusandake",
    "Shakanowariishi", "Yoshida Sengen Shrine", "Subashiri descent", "Izudake", "Aramaki",
    "Gotemba Station 9.5", "Fujiyoshida Station 8", "Fujiyoshida Station 9", "Kusushidake",
    "Dainichidake east", "Izudake east", "Komagatake south", "Ōsawa head", "Hōei crater north rim",
]
FIELD_NAMES = {
    6: "Anmoyama", 70: "Fujiyoshida", 169: "Kita-Fuji", 170: "Kita-Fuji", 171: "Kita-Fuji",
    173: "Kofuji NW", 175: "Takizawa", 176: "Shirotsuka", 177: "Hinokizuka",
    178: "NE Takahachi", 179: "Takahachi", 180: "Higashi-Usuzuka", 181: "Koshikirizuka",
    183: "Toyazuka", 187: "Nagayama", 188: "Futatsuyama", 189: "Hokusei-Okuniwa",
    190: "Kosukemaru", 191: "Nishi-Kosukemaru", 192: "Hachiyen’yama", 193: "Sawarayama",
    194: "Usuyama", 197: "Yumiizuka", 198: "NW Yumiizuka", 199: "Nishiken", 200: "Higashiken",
    201: "Maruyama", 202: "Tomine", 207: "Oshino",
}
SOURCE_DOI = "https://doi.org/10.9795/bullgsj.71.517"


def station_id(loc):
    return f"FJ702-{loc:03d}"


def registry(slug):
    _, _, _, unit, _, _ = CASES[slug]
    title = f"Mount Fuji {NAMES[unit]} eruption"
    target = {"Kng": "S-22 (Yu-2) scoria fall", "Msd": "S-18 scoria fall", "Syk": "Ōsawa scoria fall"}[unit]
    return dict(name=title, slug=slug, presentation=dict(title=title, age=AGE[unit], target=target,
                age_source=SOURCE_DOI), file=f"inputs/{slug}-gsj-fitting.csv",
                reported_file=f"inputs/{slug}-gsj-reported.csv", audit=f"audits/{slug}/provenance.json",
                audit_case="principal", archive_evidence=f"audits/{slug}/archive-sites.json")


def cm(number):
    return format(Decimal(number).normalize(), "f")


def log_reading(section, unit):
    beds = section.beds(unit) if section else []
    if not beds:
        return "", "", "", "", "", "", ""
    ids = [i for i, _ in beds]
    first, last = ids[0], ids[-1]
    if ids != list(range(first, last+1)) or [i for i, b in beds if b.get("D")] != [first]:
        raise ValueError(f"Check for multiple named events at {section.site_id} {unit}")
    entries = "+".join(cm(b["B"]) for i, b in beds)
    total = sum(Decimal(b["B"]) for i, b in beds)
    reported = beds[0][1]["D"]
    if total != Decimal(reported) and (section.site_id, unit, reported, total) != ("031101-1", "Msd", "82", 91):
        raise ValueError(f"Conflicting GSJ unit and subbeds at {section.site_id}")
    a, b = section.cells.get(first-1, {}).get("A"), section.cells[last].get("A")
    span = ""
    if a and b and re.fullmatch(r"[0-9.]+", a) and re.fullmatch(r"[0-9.]+", b):
        if abs(Decimal(b)-Decimal(a)-total) > Decimal("1e-8"):
            if (section.site_id, first, unit) != ("090913-4", 16, "Msd"):
                raise ValueError(f"Review cumulative log at {section.site_id}, row {first}")
        span = f"{float(a):.10g}–{float(b):.10g}"
    address = f"D{first}" if first == last else f"D{first}, B{first}:B{last}"
    facies = " | ".join(b.get("E", "").strip() for _, b in beds)
    samples = " | ".join(b["G"].strip() for _, b in beds if b.get("G"))
    return address, reported, entries, cm(total), span, facies, samples


class Fuji:
    def __init__(self):
        self.hashes = source_hashes()
        self.survey = table(self.hashes, "702_1")
        self.minima = table(self.hashes, "702_2")
        self.strata = table(self.hashes, "732_1")
        self.latest, self.earlier = sections(self.hashes)
        self.summit = summit_records()
        self.formulas = dainichido_formula(self.hashes)
        self.rims = crater_rims()
        self.vent = centre(self.rims[56])
        self.shirotsuka = shirotsuka(self.rims)
        self.by_code = {r["C"]: int(r["A"]) for i, r in self.survey.items() if i > 3}
        if list(self.by_code.values()) != list(range(1, 234)) or set(self.survey) != set(range(1, 237)):
            raise ValueError("Incomplete GSJ 702 register")
        if (self.survey[3]["E"], self.survey[3]["F"]) != ("N", "W"):
            raise ValueError("Review the conflicting longitude heading")
        if set(self.latest)-self.by_code.keys() != {"181113-2", "201005-1", "201028-1"}:
            raise ValueError("Review unmatched GSJ 732 stations")
        self.verify_sources()
        self.chemistry = self.sample_records()
        self.notes = read_csv(FOLDER / "field-review.csv")
        if any(r["unit"] not in NAMES for r in self.notes):
            raise ValueError("Unexpected unit in Fuji field review")

    def verify_sources(self):
        if self.rims[56][0] != self.rims[56][-1] or len(self.rims[56]) != 98:
            raise ValueError("Review closed inner rim of C036")
        craters, eruptions = workbook(self.hashes, VENT_BOOK).values()
        if craters[39]["C"] != "C036" or craters[39]["D"] != "山頂火口":
            raise ValueError("Summit crater mismatch")
        for i, number, unit in [(39, "360", "剣ヶ峰噴出物"), (42, "390", "三島岳噴出物")]:
            if (eruptions[i]["B"], eruptions[i]["C"], eruptions[i]["J"]) != (number, "C036", unit):
                raise ValueError("Check OFR 777 event attribution")
        for i, name in [(30, "高鉢駐車場火口"), (43, "浅黄塚火口"), (56, "白塚火口"), (75, "アザミ塚火口"), (78, "高鉢山火口")]:
            if (craters[i]["C"], craters[i]["D"]) != (f"C{i-3:03d}", name):
                raise ValueError("Trench proxy crater changed")
        for t, d, name, unit, index, column in CASES.values():
            if (self.survey[2][t], self.survey[3][t], self.survey[3][d]) != (name, "T (cm)", "D (cm)"):
                raise ValueError(f"Unexpected OFR 702 dimensions: {name}")
            expected = "Os" if unit == "Syk" else name
            if self.strata[index]["D"] != AGE[unit].split()[1]+" cal BC 頃":
                raise ValueError(f"Check native age for {name}")
            if self.strata[index]["G"] != expected or self.minima[2][column] != name:
                raise ValueError(f"Stratigraphic or volume key mismatch: {name}")
        # Identical sample numbers, matched horizons and bed thicknesses prove reuse at Takizawa.
        duplicate, master = self.latest["181113-2"], self.survey[178]
        for i, col, suffix in [(18, "AS", "9"), (24, "AI", "5"), (20, "AM", "8"), (22, "AK", "7")]:
            r = duplicate.cells[i]
            if not r["G"].startswith(f"05112701-{suffix}") or r["D"] != master[col]:
                raise ValueError("Takizawa section identity changed")
        if master["C"] != "5112701":
            raise ValueError("Takizawa master ID changed")

    def sample_records(self):
        """Composition is an attribution check. No chemistry sample becomes an extra thickness."""
        result = []
        for number, axes in [(3, ("E", "L", "AC", "AB")), (4, ("H", "P", "W", "X"))]:
            rows = table(self.hashes, f"702_{number}")
            if [rows[3][col] for col in axes] != ["SiO2", "K2O", "Y", "Sr"]:
                raise ValueError("Review chemical headers")
            for i, r in rows.items():
                if r.get("B") not in {"Kng", "Msd", "Syk", "S-22", "S-18", "Os", "Osawa"}:
                    continue
                result.append(dict(table=number, row=i, sample_id=r["A"], unit=r["B"],
                                   occurrence=r.get("F", "") if number == 4 else "bulk fall",
                                   loc=r.get("C", ""), latitude=r.get("D", ""), longitude=r.get("E", "") if number == 4 else "",
                                   SiO2_pct=r.get(axes[0], ""), K2O_pct=r.get(axes[1], ""),
                                   Y_ppm=r.get(axes[2], ""), Sr_ppm=r.get(axes[3], "")))
        return result

    def inventory(self, slug):
        t, d, name, unit, _, _ = CASES[slug]
        rows = []
        for key in dict.fromkeys([*self.by_code, *self.summit, *self.latest]):
            loc = self.by_code.get(key)
            native = self.survey[loc+3] if loc else {}
            log, old, summit = self.latest.get(key), self.earlier.get(key), self.summit.get(key, {})
            p = int(summit["page"]) if summit else 0
            evidence = station_id(loc) if loc else f"FJ626-{p:02d}" if p else f"FJ732-{log.locality_row:02d}"
            label, refs = FIELD_NAMES.get(loc, native.get("B", "")), []
            lon, lat = "", ""
            if loc:
                refs.append(f"GSJ OFR 702, Table 1, Loc. {loc}, {t}{loc+3}")
                lon, lat = coordinate(native["F"]), coordinate(native["E"])
            if log:
                if loc and GEOD.inv(float(lon), float(lat), float(log.longitude), float(log.latitude))[2] > 1:
                    raise ValueError(f"OFR 732 position conflict: {key}")
                lon, lat = log.longitude, log.latitude
                label = log.place.split(",")[0]
            if summit:
                refs.append(f"GSJ OFR 626, p. {p}, Sc-{unit}")
                if loc and loc not in {93, 96}:
                    if GEOD.inv(float(lon), float(lat), float(summit["longitude"]), float(summit["latitude"]))[2] > 1:
                        raise ValueError(f"OFR 626 position conflict: {key}")
                lon, lat = summit["longitude"], summit["latitude"]
                label = SUMMIT_NAMES[p-1]
                if p == 23:
                    refs.append("GSJ OFR 691, file 2, same section")
            if loc == 176:
                lon, lat = self.shirotsuka
                refs.append("Takada & Kobayashi (2007) §3.1, GSJ OFR 777 C053, GSI DEM5A peak proxy")
            if not (138 < float(lon) < 140 and 35 < float(lat) < 36):
                raise ValueError(f"Out-of-region Fuji position: {key}")
            addr, total, components, summed, span, facies, samples = log_reading(log, unit)
            previous_addr, previous, previous_beds, *_ = log_reading(old, unit)
            if log:
                refs.append(f"GSJ OFR 732, Table 2 row {log.locality_row}, Table 3 sheet {log.title}" +
                            (f" {addr}" if addr else ""))
            if old and previous:
                refs.append(f"GSJ OFR 601, sheet {old.title} {previous_addr}")
            raw = native.get(t, "")
            prior = summit.get(unit+"_unit_cm", "")
            parts = summit.get(unit+"_beds_cm", "")
            if parts:
                facies = f"Sc-{unit} | {parts} cm"
            if raw and total and raw != total and (loc, unit) not in {(125, "Msd"), (214, "Msd"), (219, "Kng")}:
                raise ValueError(f"Check mismatched {slug} thickness at {key}")
            if raw and prior and raw != prior and (loc, unit) not in {(56, "Msd"), (60, "Msd"), (92, "Msd")}:
                raise ValueError(f"Check mismatched {slug} summit thickness at {key}")
            source = "GSJ summit section" if summit else "GSJ measured section" if log else "GSJ field table"
            row = record(evidence, f"{label} ({key})", lon, lat, raw or total or prior or parts,
                         source, " / ".join(refs), facies)
            row.update(site_id=key, loc=loc or "", map_702=native.get("B", ""), observer=native.get("D", ""),
                       latitude_702=native.get("E", ""), longitude_702=native.get("F", ""),
                       thickness_702_cm=raw, mean_max_diameter_702_cm=native.get(d, ""),
                       page_626=p or "", section_626=summit.get("name", ""),
                       unit_626_cm=prior, beds_626_cm=parts,
                       site_id_601=old.site_id if old else "", unit_601_cm=previous, beds_601_cm=previous_beds,
                       sheet_732=log.title if log else "", unit_732_cm=total,
                       beds_732_cm=components, bed_sum_732_cm=summed, log_depth_732_cm=span,
                       samples_732=samples, trench="", chemical_samples="", analysis_group="")
            rows.append(row)
        return rows

    def reviewed(self, slug, history=None, *, pre_east=False):
        rows = self.inventory(slug)
        unit = CASES[slug][3]
        notes = {r["id"]: r for r in self.notes if r["unit"] == unit}
        if len(notes) != sum(r["unit"] == unit for r in self.notes):
            raise ValueError("Duplicate field-review key")
        for r in rows:
            key, raw = r["id"], r["source_value_cm"]
            note = notes.pop(key, None)
            if note:
                if raw != note["source_value_cm"]:
                    raise ValueError(f"Recheck original Fuji reading: {slug}, {key}")
                if note["source"]:
                    r["reference"] += " / "+note["source"]
                action, why, selected = (note[v] for v in ("action", "note", "selected_cm"))
                if action in {"measurement", "lower_limit", "upper_limit"} and Decimal(selected) > 0:
                    accept(r, action, selected, why)
                elif action == "duplicate" and key == "FJ732-40" and not selected:
                    hold(r, "duplicate", why, station_id(175))
                elif action in {"other_unit", "attribution_uncertain", "unclear_thickness", "occurrence_only"} and not selected:
                    hold(r, "" if action == "other_unit" else action, why)
                else:
                    raise ValueError(f"Check action for {key}")
            elif not raw:
                hold(r, "", "No unit thickness reported at this station. The blank supplies no detection threshold.")
            elif re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", raw) and Decimal(raw) > 0:
                if r["page_626"]:
                    basis = "The measured summit unit matches its individual beds. Include the assigned in-place ejecta."
                elif r["unit_732_cm"]:
                    basis = "The revised section identifies this primary bed. Its measured unit and summed beds agree."
                else:
                    basis = "The GSJ field compiler identifies a local pyroclastic fall and reports T in cm."
                accept(r, "measurement", cm(raw), basis)
            else:
                raise ValueError(f"Need closer reading of {slug} {key}: {raw}")
        if notes:
            raise ValueError(f"Unmatched Fuji field notes: {notes.keys()}")
        apply_trenches(rows, unit, self.rims)
        chemistry = self.link_chemistry(rows, unit)
        if unit == "Kng":
            field_leads(rows)
        historical = history if history is not None else {}
        augmented(rows, unit, historical)
        apply_ohnuma(rows, unit, historical)
        apply_koyama(rows, unit, historical)
        apply_context(rows, unit, historical)
        if unit == "Syk":
            apply_osawa(rows, historical, self.vent)
        if unit == "Msd" and not pre_east:
            apply_s18(rows, self.vent)
        geometry(rows, self.vent, unit)
        return rows, chemistry

    def link_chemistry(self, rows, unit):
        names = {unit, NAMES[unit] if unit != "Syk" else "Os"}
        samples = [dict(s) for s in self.chemistry if s["unit"] in names]
        lookup = {r["site_id"]: r for r in rows}
        # Samples in the neighbouring northern log are reported under the principal Kengamine locality.
        aliases = {"010825-6": "010825-6", "010825-7": "010825-6", "010826-9": "010826-9"}
        extra = {}
        for s in samples:
            sample, number = s["sample_id"], s["loc"]
            ref = f"GSJ OFR 702 Table {s['table']} row {s['row']}"
            if sample in aliases:
                row = lookup[aliases[sample]]
                basis = "OFR 626 profile sample ID"
            elif number.isdigit():
                row = rows[int(number)-1]
                basis = "OFR 702 locality number"
            elif number == "-" and s["latitude"] and s["longitude"]:
                point = coordinate(s["longitude"]), coordinate(s["latitude"])
                if point not in extra:
                    key = f"FJXRF-{s['row']:02d}"
                    name = sample.rsplit("-", 1)[0] if sample.startswith("020729-8-") else sample
                    row = dict.fromkeys(rows[0], "")
                    row.update(id=key, site=f"XRF {name}", site_id=name, source_class="GSJ sample position",
                               longitude=point[0], latitude=point[1], reference=ref)
                    if "lava" in s["occurrence"]:
                        hold(row, "", "Lava specimen. This site provides no thickness or local arrival of the fall.")
                    else:
                        hold(row, "occurrence_only", "Sample of summit ejecta. Bed contacts and thickness are missing.")
                    rows.append(row)
                    extra[point] = row
                else:
                    row = extra[point]
                    row["reference"] += f", {s['row']}"
                basis = "OFR 702 XRF sample coordinates"
            else:
                raise ValueError(f"Unresolved sample location {sample}")
            if sample == "KF10":
                row["reference"] += " / "+ref
                hold(row, "occurrence_only", "Table 3 identifies KF10 as S-18. The 39 cm at this station is S-19, independently represented by KF09. No separate S-18 contacts or thickness.")
            if sample == "Y991025-8":
                row["reference"] += " / "+ref
                hold(row, "", "The sample is aa lava, a separate facies from S-18 fallout.")
            row["chemical_samples"] = " | ".join(filter(bool, (row["chemical_samples"], sample)))
            s.update(link_id=row["id"], linked_site_id=row["site_id"], link_basis=basis)
        return samples

    def checks(self, slug):
        _, _, name, unit, i, col = CASES[slug]
        levels = []
        for j in range(4, 10):
            r = self.minima[j]
            if not r.get(col):
                continue
            area, t, volume = float(r[col]), float(r["A"]), float(self.minima[j+7][col])
            if abs(3.69*t*area/100000-volume) > 1e-8:
                raise ValueError("Legros calculation changed")
            levels.append(dict(area_cell=col+str(j), level_cm=t, area_km2=area, minimum_bulk_km3=volume))
        v = float(self.minima[17][col])
        if max(x["minimum_bulk_km3"] for x in levels) != v:
            raise ValueError("Minimum-volume aggregation changed")
        result = dict(
            unit=name, summit_code=unit, age=dict(table_732_1_row=i, label=self.strata[i]["F"],
                                                 source_date=self.strata[i]["D"]),
            vent_proxy=dict(crater="GSJ OFR 777 C036", inner_rim_record=56, centre_lonlat=self.vent,
                            outer_rim_record=59, outer_centre_lonlat=centre(self.rims[59])),
            literature_comparison=dict(reference="GSJ OFR 702 Table 2, Legros (2000)",
                                       levels=levels, largest_reported_minimum_km3=v),
            trench_proxies=trench_points(self.rims),
        )
        if unit == "Msd":
            result["dainichido_workbook_check"] = self.formulas
        if unit == "Syk":
            result["shirotsuka_proxy"] = dict(crater="GSJ OFR 777 C053", peak_lonlat=self.shirotsuka)
        return result


def field_leads(rows):
    for code, place, lon, lat, value, reason, ref in [
        ("ERI-FJ-4", "Lake Yamanaka west shore", "138.849444", "35.419444", "",
         "The uppermost fall in a crowded 0–6 m sequence is called Yu-2. The 75 m panel cannot isolate its contacts or demonstrate top recovery. Nearby younger scoria provides an alternative. Datum unspecified, published DMS provisionally read as modern.",
         "Yoshimoto et al. (2002), P24, 35°25′10″ N 138°50′58″ E"),
        ("IY26", "Lake Yamanaka trench", "", "", "73",
         "IY26, 13 km from the summit. Underlying soil dated to 1520–1380 cal BP is much younger than S-22. Do not assign the bed to Yu-2 from resemblance or merge it with Hirano.",
         "Kametani et al. (2023), §2 / Yamamoto et al. (2023), doi:10.1016/j.qsa.2023.100091"),
        ("SKGU4", "Oyama highway construction", "", "", "37",
         "The thickest of six beds (6–37 cm) has underlying soil of 2495–2353 cal BP. The source gives only a roadwork locality about 20 km from the summit. No unique exposure or coordinate, including a possible overlap with Yubunehara.",
         "Kametani et al. (2023), §2"),
    ]:
        r = dict.fromkeys(rows[0], "")
        r.update(id="FJ-"+code, site=place+" ("+code+")", site_id=code, longitude=lon, latitude=lat,
                 source_value_cm=value, reference=ref, source_class="Published eastern comparison")
        hold(r, "attribution_uncertain" if code != "SKGU4" else "unresolved_horizon", reason)
        rows.append(r)


def geometry(rows, vent, unit):
    def point(r):
        return float(r["longitude"]), float(r["latitude"])
    accepted = {r["id"]: point(r) for r in rows if r["kind"]}
    if len(set(accepted.values())) != len(accepted):
        raise ValueError("Check coincident Fuji observations")
    number = 1
    for r in rows:
        r.update(accepted_csv_line="", distance_km="", bearing_deg="", nearest_other_fitted="", separation_m="")
        if r["kind"]:
            number += 1
            r["accepted_csv_line"] = number
        if not r["longitude"]:
            continue
        xy = point(r)
        bearing, _, metres = GEOD.inv(*vent, *xy)
        distance, other = min((GEOD.inv(*xy, *p)[2], key) for key, p in accepted.items() if key != r["id"])
        r.update(distance_km=f"{metres/1000:.4f}", bearing_deg=f"{bearing%360:.3f}",
                 nearest_other_fitted=other, separation_m=f"{distance:.1f}")
        groups = []
        if metres < 2000:
            groups.append("summit")
        if unit == "Kng" and (r["loc"] in {70, 75, 169, 170, 171, 173, 175, 207} or r["id"] == "FJ732-63"):
            groups.append("northeast")
        if unit == "Msd" and (r["loc"] in {70, 75, 169, 175} or (r["loc"] == 173 and r["kind"])):
            groups.append("northeast")
        if r["trench"]:
            groups.append("southern trench survey")
        if r["page_626"] in {"Msd": (3, 9, 12, 13, 14, 15, 17, 19, 21), "Syk": (8, 10, 16, 18)}.get(unit, ()):
            groups.append("terminal unit")
        r["analysis_group"] = " | ".join(groups)


def sector_support(rows):
    """Separate the farthest local correlation from sites attaining each thickness."""
    for i, sector in enumerate(("N", "NE", "E", "SE", "S", "SW", "W", "NW")):
        selected = [r for r in rows if r["bearing_deg"] and int((float(r["bearing_deg"])+22.5)%360//45) == i
                    and (r["kind"] or r["reading"] in {"occurrence_only", "unclear_thickness"})
                    and r["id"] != "FJ702-212"]  # A lahar alone does not establish local fall.
        for level in ["arrival", "quantified", *(2**j for j in range(11))]:
            eligible = [r for r in selected if level == "arrival" or
                        (r["kind"] and (level == "quantified" or
                         (r["kind"] != "upper_limit" and float(r["value_cm"]) >= level)))]
            far = max(eligible, key=lambda r: float(r["distance_km"]), default={})
            yield dict(sector=sector, level_cm=level, count=len(eligible), farthest_id=far.get("id", ""),
                       distance_km=far.get("distance_km", ""), reading=far.get("kind") or far.get("reading", ""),
                       observed_cm=far.get("value_cm", ""), upper_cm=far.get("upper_cm", ""))


def scenarios(rows, unit, rims):
    """Freeze the perturbations from the field review alone, before looking at fits."""
    accepted = {r["id"]: r for r in rows if r["kind"]}

    def omit(label, description, *, group="", ids=(), ranges=False):
        keys = [key for key, r in accepted.items() if (group and group in r["analysis_group"])
                or (ranges and r["kind"] == "interval" and r["trench"]) or r["loc"] in ids or key in ids]
        if not keys:
            raise ValueError(f"Empty omission group: {label}")
        return label, dict(description=description, omitted=keys)

    def replace(label, description, changes, *, remove=()):
        return label, dict(description=description, omitted=list(remove), changes=changes)

    def move(label, description, vent):
        return label, dict(description=description, vent_lonlat=vent)

    def historical_value(r):
        values = [int(v) for v in r["source_value_cm"].split("–")]
        return ["interval" if len(values) == 2 else "measurement", *values]

    historical = {key: r for key, r in accepted.items() if key.startswith("MY88-")}
    recent = {station_id(115): ["lower_limit", 25.5]} if unit == "Kng" else {}
    early_lake = [key for key in accepted if key.startswith("MS86-")]
    koyama = [key for key in accepted if key.startswith("KO98-")]
    gsj_maps = {"Syk": NEW, "Msd": (station_id(173),)}.get(unit, ())
    yield replace("without-historical", "Reconstruct the GSJ and trench survey alone, before the historical sections and field maps.",
                  recent, remove=[*historical, *early_lake, *koyama, *gsj_maps])
    yield "historical-wgs84", dict(
        description="Read the historical graticules as WGS84 with identical marks and decisions. Keep all modern survey coordinates.",
        relocated={key: [r["alternate_longitude"], r["alternate_latitude"]] for key, r in historical.items()})
    yield replace("looser-repeat", "Reduce the 800 m possible-repeat screen to 400 m, retaining all other holds.",
                  {r["id"]: historical_value(r) for r in rows if r["history_group"] == "repeat" and r["historical_nearest_m"] > 400})
    wider = [key for key, r in historical.items() if r["historical_nearest_m"] <= 1200]
    if wider:
        yield omit("wider-repeat", "Expand the possible-repeat screen from 800 to 1200 m around modern survey stations.",
                   ids=wider)
    yield omit("without-summit", "Remove all observations within 2 km of the C036 centre, including unlogged field-table stations.",
               group="summit")
    yield move("outer-rim", "Use the centre of the outer C036 ring instead of the inner crater.", centre(rims[59]))
    yield omit("without-scaled-logs", "Omit the group of thicknesses read solely from calibrated 2007 trench sections.",
               ranges=True)
    if unit in {"Kng", "Msd"}:
        reconstruction = "Reconstruct the survey before adding Ohnuma-aisawa and the subsequent Koyama review."
        if unit == "Msd":
            reconstruction = "Reconstruct the survey before adding Ohnuma-aisawa and the subsequent Kōfuji review."
        yield omit("without-ohnuma", reconstruction, ids=[*early_lake, *koyama, *gsj_maps])
        north67 = next(r for r in rows if r["id"] == "KO98-67")
        yield replace("koyama-67", "Accept the historical correlation at Umagaeshi on the north flank.",
                      {"KO98-67": historical_value(north67)})
        yield omit("without-silt", "Omit silt-hosted beds at 923 and 951 together. Focusing and loss in a lake are uncertain.",
                   ids=("MS86-923", "MS86-951"))
        yield replace("chart-centres", "Represent the three separate 1986 graphic intervals by the nearest centimetre.",
                      {f"MS86-{n}": ["measurement", v] for n, v in
                       zip((951, 923, 927), (6, 12, 14) if unit == "Kng" else (7, 12, 12))})
        yield replace("historical-north", "Accept original northern and northeastern correlations in Miyaji (1988) outside the repeat screen.",
                      {r["id"]: historical_value(r) for r in rows if r["history_group"] == "north"})
        yield replace("tarobo-2014", "Use the nearby Tarobo section of Kaneko et al. (2014), samples FTA2070 and FTA2100.",
                      {station_id(71): ["measurement", 60 if unit == "Kng" else 50]})
        yield omit("without-northeast", "Remove the named northeastern correlations, including the Hirano succession.",
                   group="northeast")
    if unit == "Kng":
        yield omit("without-koyama", "Reconstruct the survey before introducing the two Koyama road profiles.",
                   ids=koyama)
        yield omit("without-lake-group", "Omit all four Ohnuma-aisawa exposures while retaining the road profiles.",
                   ids=early_lake)
        yield omit("without-77", "Remove the 275 cm inferred lower limit where the drawing ends within Yu-2.",
                   ids=["KO98-77"])
        yield omit("without-58", "Retain Loc. 147 alone among the two possible neighbouring road profiles.",
                   ids=["KO98-58"])
        yield omit("without-147", "Retain Koyama 58 alone among the two possible neighbouring road profiles.",
                   ids=[147])
        yield omit("without-58-and-147", "Remove both road-area profiles.",
                   ids=["KO98-58", 147])
        yield omit("without-road-section", "Remove 58, 77 and 147 where a younger eastern scoria could have been misidentified.",
                   ids=["KO98-58", "KO98-77", 147])
        yield replace("meguro-host", "Stress with the entire 5 cm marked host at Meguro as primary fall. The top is uncertain.",
                      {"JA96-KT23": ["measurement", 5]})
        yield replace("uesugi-east", "Use the two 1987 eastern columns at the expense of the nearby accepted sections.",
                      {r["id"]: historical_value(r) for r in rows if r["id"] in {"UE87-10", "UE87-11"}},
                      remove=["MY88-Y050", station_id(115)])
        yield replace("uesugi-north", "Test the four northern 1987 assignments, including the questioned 15 cm.",
                      {r["id"]: historical_value(r) for r in rows
                       if r["id"] in {"UE87-01", "UE87-05", "UE87-06", "UE87-07"}})
        yield replace("yoshida", "Test the questioned 31 cm below the Nakanochaya lava sequence near 04032502.",
                      {"NK07-04032501": ["measurement", 31]})
        yield "koyama-heights", dict(
            description="Translate both 1998 points by the best shift from seven independent height checks.",
            relocated={key: [accepted[key]["alternate_longitude"], accepted[key]["alternate_latitude"]] for key in koyama})
        early = next(r for r in rows if r["id"] == "MS86-953")
        yield replace("ohnuma-953", "Use the registered 1986 section at 953 in place of the nearby 8 cm mark.",
                      {"MS86-953": ["interval", *map(float, early["source_value_cm"].split("–"))]},
                      remove=["MY88-Y081"])
        yield omit("without-y053", "Remove the historical eastern 350 cm mark between the summit and the proximal flank.",
                   ids=("MY88-Y053",))
        yield replace("suginasawa-new", "Use the later 25.5 cm minimum in the pre-Koyama survey. Compare with without-koyama.",
                      recent, remove=koyama)
        yield replace("suginasawa-lower", "Use the later 25.5 cm minimum at Loc. 115 in place of Miyaji's 94 cm.", recent)
        yield replace("historical-plus", "Treat a plus followed by a number as a minimum outside the repeat screen.",
                      {r["id"]: ["lower_limit", int(r["source_value_cm"][1:])] for r in rows
                       if r["history_group"] == "plus" and r["historical_nearest_m"] > 800})
        yield replace("older-601", "Restore the older OFR 601 assignments at the five reclassified sections.",
                      {station_id(114): ["measurement", 23], station_id(120): ["measurement", 22]},
                      remove=[station_id(i) for i in (75, 109, 111)])
        yield replace("restore-kengamine", "Restore both contested Kengamine summit assignments.",
                      {station_id(56): ["measurement", 700], "FJ626-04": ["measurement", 420]})
        yield replace("restore-komagatake", "Treat the whole Komagatake clinker-bearing unit as in-place ejecta.",
                      {station_id(95): ["measurement", 160]})
        yield replace("restore-takahachiyama", "Use the disputed Takahachiyama bed as Yu-2, with the same contact rule.",
                      {"FJTK-A04": ["interval", 13, 19]})
        yield omit("without-hirano", "Omit Hirano alone, where the older bed assignment differs and the younger IY26 is a concern.",
                   ids=(75,))
        yield omit("without-mixed-edges", "Remove the two distal mixed-margin sections together.", ids=(230, 231))
        yield omit("without-disputed-trenches", "Remove questioned and revised trench identifications, including GS-FJ-33.",
                   ids=(180, 187, 188, 197, 198))
        yield replace("older-northwest-picks", "Use the older approximate 25 cm at Futatsuyama and 5 cm at Usuyama.",
                      {station_id(188): ["measurement", 25], station_id(194): ["measurement", 5]})
        yield omit("without-kita-takahachi", "Remove the Yu-2 wedge and nearby southwest ledge as a linked interpretation.",
                   ids=(179, "FJTK-A06"))
    elif unit == "Msd":
        yield omit("without-kofuji", "Reproduce the survey preceding the Fig. 31 check of the 80 cm minimum.",
                   ids=(173,))
        yield omit("without-lake-group", "Omit all four Ohnuma-aisawa exposures while retaining Kōfuji.",
                   ids=early_lake)
        yield replace("with-inno", "Interpret the second 8 cm label at Inno as a separate S-18 thickness.",
                      {station_id(143): ["measurement", 8]})
        yield omit("without-lower-guide", "Remove historical intervals that rely on the S-18 line leaving station 356.",
                   ids=("MY88-L930", "MY88-L933", "MY88-L980"))
        yield replace("suginasawa-old", "Use the earlier S-18 envelope at Miyaji 573 in place of the later 17 cm.",
                      {station_id(115): historical_value(next(r for r in rows if r["id"] == "MY88-L573"))})
        yield replace("older-601", "Restore OFR 601 S-18 assignments, including the different 11 cm bed at Loc. 109.",
                      {station_id(i): ["measurement", t] for i, t in [(75, 49), (109, 11), (111, 6), (114, 8)]})
        yield omit("without-terminal-units", "Remove terminal Msd profiles where lower contacts may be unexposed.",
                   group="terminal unit")
        yield replace("printed-dainichido", "Restore the published Dainichido value from both cached totals.",
                      {station_id(124): ["measurement", 82]})
        yield replace("earlier-jigokudani", "Use 70 cm at Jigokudani in place of the later measured 76 cm.",
                      {station_id(125): ["measurement", 70]})
        yield replace("compiler-summit", "Use 702 T assignments at Locs. 56, 60 and 92, dropping the three associated adjacent logs.",
                      {station_id(56): ["measurement", 390], station_id(60): ["measurement", 350],
                       station_id(92): ["measurement", 490]}, remove=("FJ626-04", "FJ626-18", "FJ626-19"))
        yield omit("without-revised-trenches", "Remove Suyama and Tomine where older and later labels differ.",
                   ids=(139, 202))
    elif unit == "Syk":
        yield omit("without-gsj-maps", "Return to the survey before recovering the unnumbered 72 and 16 cm stations.",
                   ids=NEW)
        yield omit("without-gsj-maps-and-o060", "Reproduce the earlier test without the unnumbered GSJ marks or the isolated 3 cm.",
                   ids=(*NEW, "MY88-O060"))
        yield omit("without-72", "Remove the unnumbered 72 near the Miyaji 65.", ids=(NEW[0],))
        yield omit("without-65", "Remove the historical 65 near the later unnumbered 72.", ids=("MY88-O038",))
        yield omit("without-16", "Omit the unnumbered 16 adjacent to Loc. 88.", ids=(NEW[1],))
        for label, description, ids in [
            ("older-map-locations", "Locate the unnumbered 72 and 16 with the separate 2014 registration.", NEW),
            ("anmoyama-charcoal", "Move Loc. 6 to the dated charcoal position near the 61 on Fig. 16.", (station_id(6),)),
        ]:
            yield label, dict(description=description, relocated={
                key: [accepted[key]["alternate_longitude"], accepted[key]["alternate_latitude"]] for key in ids})
        yield replace("earlier-sixties", "Treat both 60 cm marks lost between 2016 and 2020 as separate field sites.",
                      {key: ["measurement", 60] for key in EARLY})
        yield replace("map-labels", "Use five conflicting 2020 map labels at the corresponding numbered sites.",
                      {station_id(i): ["measurement", v] for i, v in [(35, 14), (40, 94), (49, 92), (162, 28), (166, 15)]})
        yield replace("earlier-labels", "Use the older 2014 readings at four candidate numbered sites.",
                      {station_id(i): ["measurement", v] for i, v in [(3, 56), (35, 14), (50, 93), (52, 40)]})
        yield replace("unresolved-nine", "Treat the 9 by Loc. 69 on Fig. 16 as an independent Ōsawa reading despite the S-22 coincidence.",
                      {"YA20-O019": ["measurement", 9]})
        yield omit("without-o060", "Remove the isolated 3 cm mark near thicker historical southwestern records.",
                   ids=("MY88-O060",))
        lon, lat = centre(rims[56])
        west = next(float(r["longitude"]) for r in rows if r["loc"] == 96)
        yield move("western-source", "Shift the vent horizontally halfway from C036 to the easting of the western headwall at Loc. 96. The buried source cannot be fixed exactly.",
                   (round((lon+west)/2, 9), lat))
        yield omit("without-trace-ceilings", "Remove both interpreted 2 cm ceilings from the primary trench descriptions.",
                   ids=(194, 200))
        yield replace("half-response", "Both trenches preserve at least half the original thickness at comparable packing. Double both 2 cm ceilings.",
                      {station_id(i): ["upper_limit", 4] for i in (194, 200)})
        yield omit("without-shirotsuka", "Remove Shirotsuka where the published coordinate was replaced by a DEM summit.",
                   ids=(176,))
        yield omit("without-largest-bed", "Remove the 1464 cm summit maximum at Shakanowariishi.", ids=("FJ626-10",))
        yield omit("without-revised-contacts", "Remove two older S-11 identifications above Kg and the later Nishiken assignment.",
                   ids=(178, 179, 199))
        yield omit("without-neighbouring-trenches", "Remove the Futatsuyama and Tomine trenches near independent field stations.",
                   ids=(188, 202))
        yield omit("without-anmoyama", "Remove the FJM103 locality where the dating and thickness coordinates differ.",
                   ids=(6,))
        yield replace("earlier-nishi-kosukemaru", "Use the earlier 5 cm trench reading in place of the 14 cm compilation value.",
                      {station_id(191): ["measurement", 5]})


def variations(slug, rows, rims, output):
    unit = CASES[slug][3]
    plan, files = {}, {}
    for label, spec in scenarios(rows, unit, rims):
        changes, removed = spec.get("changes", {}), spec.get("omitted", [])
        moved = spec.get("relocated", {})
        if not set(changes).isdisjoint(removed) or label in plan:
            raise ValueError("Conflicting perturbation")
        sample = []
        for original in rows:
            r = dict(original)
            key = r["id"]
            if key in moved:
                r["longitude"], r["latitude"] = moved[key]
            if key in changes:
                kind, value, *upper = changes[key]
                accept(r, kind, value, spec["description"], *upper)
                if label == "without-historical":
                    r["reference"] = r["reference"].split(" / "+MY88)[0]
                else:
                    r["reference"] += " / sensitivity "+label
            if r["kind"] and key not in removed:
                sample.append(r)
        identities = {r["id"] for r in sample}
        base = {r["id"] for r in rows if r["kind"]}
        if not (set(changes) | moved.keys()) <= identities or not set(removed) <= base or base-identities != set(removed):
            raise ValueError(f"Check station identity in {label}")
        if len({(r["longitude"], r["latitude"]) for r in sample}) != len(sample):
            raise ValueError(f"Coincident positions in {label}")
        vent = spec.get("vent_lonlat", centre(rims[56]))
        directory = output/"variants"/slug
        report = directory/f"{label}-reported.csv"
        fit = directory/f"{label}-fitting.csv"
        data = publication_files(slug, vent, spec["description"], sample, report, fit, source_dir=FOLDER)
        files[report], files[fit] = data[report], data[fit]
        plan[label] = dict(**spec, n=len(sample), reported_sha256=sha256(data[report]).hexdigest(),
                           fitting_sha256=sha256(data[fit]).hexdigest())
    return files, plan


def build(slug, *, survey=None, proposal_dir=None):
    f = survey or Fuji()
    history = {}
    rows, chemistry = f.reviewed(slug, history)
    unit = CASES[slug][3]
    location = ROOT/"data"
    audit = location/"audits"/slug
    prop = registry(slug)
    files = publication_files(slug, f.vent, DESCRIPTIONS[unit], rows, location/prop["reported_file"],
                              location/prop["file"], source_dir=FOLDER)
    files[audit/"source-checks.json"] = json_bytes(f.checks(slug))
    for name, items in [
        *history.items(),
        ("chemistry.csv", chemistry), ("sector-support.csv", list(sector_support(rows))),
        ("section-controls.csv", [scale(k) for k in SCALES]),
        ("section-readings.csv", [r for r in trench_checks() if r["label"] in
                                  {"Kng": ["Yu-2"], "Msd": ["S-18"], "Syk": ["Os"]}[unit]]),
    ]:
        files[audit/name] = csv_bytes(list(items[0]), items)
    variants, plan = variations(slug, rows, f.rims, proposal_dir or ROOT/"results/pacific")
    files[audit/"sensitivity-plan.json"] = json_bytes(plan)
    meta = json.loads(files[audit/"provenance.json"])
    if meta["source_sha256"] != f.hashes:
        raise ValueError("Unrecorded source member")
    meta["historical_sources_sha256"] = HISTORY_HASHES
    if unit == "Msd":
        meta["eastern_sources_sha256"] = EAST_HASHES
    meta["audit_files_sha256"] = {p.name: sha256(content).hexdigest() for p, content in files.items()
                                  if p.parent == audit and p.name != "provenance.json"}
    if unit == "Syk":
        meta["osawa_sources_sha256"] = OSAWA_HASHES
        meta["principal_limits"] = [dict(evidence_id=r["id"], interpreted_upper_cm=float(r["value_cm"]),
                                         derivation=r["decision"]) for r in rows if r["kind"] == "upper_limit"]
    files[audit/"provenance.json"] = json_bytes(meta)
    if proposal_dir is not None:
        files.update(variants)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-pdf", action="store_true", help="Check summit transcription using Poppler pdftotext.")
    parser.add_argument("--proposal-dir", type=Path, help="Also write registry proposals and sensitivity inputs.")
    args = parser.parse_args()
    if set(args.cases)-CASES.keys():
        parser.error("Unknown Fuji case")
    selected = args.cases or list(CASES)
    f = Fuji()
    if args.verify_pdf:
        verify_pdf()
    files = {}
    for slug in selected:
        files.update(build(slug, survey=f, proposal_dir=args.proposal_dir))
    if args.proposal_dir is not None:
        files[args.proposal_dir/"registry.json"] = json_bytes([registry(slug) for slug in selected])
    for path, content in files.items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay differs at {path}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)


if __name__ == "__main__":
    main()
