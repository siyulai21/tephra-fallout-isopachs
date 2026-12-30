"""Replay the Fuji Speedway correction and the separate Hōei phase register."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Geod, Transformer

from benchmarks import pacific_hoei_nihon as nihon
from benchmarks.european_airfall import ROOT, accept, json_bytes, read_csv
from benchmarks.fuji_airfall import FOLDER, SLUG, TARGET, VENT, build as original_edition, sector_support, survey
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.phase_sources import DATA, index, phase_bytes, phase_row, with_model_origin
from benchmarks.sakurajima_satsuma import csv_bytes


def lake_positions():
    """Register Endo Fig. 2 and Lamair Fig. 1b separately to the GSI shoreline."""
    # Pixel centres relative to the NW corner of the zoom-14 lake mask.
    shore = np.array([0+60j, 60, 415+117j, 551+42j, 547+8j, 594+108j, 515+210j,
                      148+205j, 284+295j, 520+73j])
    ll = Transformer.from_crs(3857, 4326, always_xy=True)

    def register(pixels, point):
        z = np.array(pixels)
        centred = z - z.mean()
        scale = np.vdot(centred, shore - shore.mean()) / np.vdot(centred, centred)
        q = shore.mean() + scale * (point - z.mean())
        x, y = np.array([3714870.5 + q.real, 1655235.5 + q.imag]) / 2**22 - .5
        metres = 2 * np.pi * 6378137
        return ll.transform(x * metres, -y * metres)

    mapped = register([159+200j, 261+89j, 780+292j, 1023+182j, 1017+113j, 1093+279j,
                       958+453j, 382+446j, 582+602j, 958+242j], 569+437j)
    # QuakeRecNankai Annex II, p. 132. Both casts are within registration uncertainty.
    casts = [(138 + 52/60 + x/3600, 35 + 24/60 + y/3600)
             for x, y in [(17.32, 48.36), (21.02, 50.27)]]
    offsets = [round(Geod(ellps="WGS84").inv(*mapped, *cast)[2]) for cast in casts]
    if offsets != [193, 90]:
        raise ValueError("Revisit the station 5 map and paired casts")
    return {
        "YM": register([144+83j, 170+56j, 348+109j, 417+71j, 416+53j, 438+101j,
                        400+150j, 214+158j, 281+199j, 394+86j], 296+112j),
        "YAM14-05": casts[1],
        # Yamamoto et al. Fig. 1b ticks and ring centre. The trench has printed DMS.
        "YA-1": (138.88 + (865 - 981.83) / 24225, 35.42 - (1700 - 1742.17) / 24225),
        "MF20-01": (138 + 52/60 + .93/3600, 35 + 24/60 + 8.09/3600),
    }


def miyaji_packages(opening, vent):
    """Use Fig. 4A station numerals, with the original panel links to Fig. 4B."""
    review = DATA / "audits/fuji-hoei-revision"
    marks = index(read_csv(review / "miyaji-review/marks.csv"), "mark")
    positions = index(read_csv(review / "station-registration/positions.csv"), "mark")
    for row in opening:
        key = row["EvidenceID"]
        if not key.startswith("MY84-B"):
            continue
        basal = marks[key.removeprefix("MY84-")]
        total = basal["total_mark"]
        if not total:
            continue
        # One plotted locality on two panels of the same survey. Do not
        # transfer depths to the later KML or combine neighbouring marks.
        if (positions[total]["paired_panel"] != basal["mark"]
                or basal["basal_cm"] != row["Thickness"]
                or basal["preserved_cm"] != marks[total]["printed"]):
            raise ValueError(f"Reconcile the Miyaji panel pair at {key}")
        remainder = Decimal(basal["preserved_cm"]) - Decimal(row["Thickness"])
        yield phase_row(f"{key}-later", key, row["Site"], row["Lon"], row["Lat"], vent,
                        "post_A", str(remainder),
                        f'Miyaji (1984), Fig. 4A {total} ({basal["preserved_cm"]} cm preserved) '
                        f'less Fig. 4B {basal["mark"]} ({row["Thickness"]} cm Ho-Ia)',
                        scope="phase_subset", attribution="unknown")

    # Other plotted sections without a separate basal reading. Hold
    # A006, A101 and A102 for possible duplication with the later survey.
    for mark in ("A014", "A044", "A049", "A050", "A051", "A052", "A103"):
        point, site = marks[mark], positions[mark]
        if (site["paired_panel"] or point["printed"] != site["reading"]
                or point["printed"] != point["earlier_transcript_cm"]):
            raise ValueError(f"Reconcile Miyaji preserved thickness at {mark}")
        key = f"MY84-{mark}"
        yield phase_row(key, key, f"Miyaji {mark}", site["longitude"], site["latitude"],
                        vent, "Ho", point["printed"],
                        f'Miyaji (1984), p. 21, Fig. 4A {mark} at original pixel '
                        f'({point["x_px"]}, {point["y_px"]}), preserved Ho, '
                        f'also Miyaji (1988), Fig. 5 {point["reprint"]}',
                        scope="phase_subset", attribution="unknown")


def phase_records(opening):
    """Keep the published vent for all rows. Never supplement a section with an adjacent pit."""
    vent = tuple(f"{v:.9f}" for v in VENT)
    audit = DATA / "audits/fuji-hoei-revision"
    labels = "ABCDEFGHIJKLMNOPQ"
    basal = index(opening, "EvidenceID")
    reference = {(int(r["loc_id"]), r["unit"]): r for r in read_csv(audit / "nihon-review/units.csv")
                 if len(r["unit"]) == 1}
    marks = {(int(r["loc_id"]), r["phase"]): r
             for r in read_csv(audit / "magill-review/phase-marks.csv")}
    for site in survey():
        n = site["loc_id"]
        section = f"HO-{n:03d}"
        location = (section, site["site"], site["longitude"], site["latitude"], vent)
        for unit in labels:
            key = f"HO-{unit}-{n:03d}"
            attr = "certain"
            mark = marks.get((n, unit))
            raw = site.get(unit, "").removesuffix("kg/m^2")
            if (n, unit) in reference:
                table = reference[n, unit]
                if not table["table_cm"]:
                    continue
                cm = f'{float(table["table_cm"]):g}'
                ref = (f'Miyaji et al. (Nihon, 2011), p. 232 Table 2, {table["station"]} '
                       f'{unit}, top-down rows {table["ordinal_rows"]}')
            elif unit == "A" and key in basal:
                cm, ref = basal[key]["Thickness"], basal[key]["Reference"]
            elif raw and raw[0].isdigit() and Decimal(raw) > 0:
                cm = raw
                ref = f"Miyaji et al. (2011), Supplement 2, {unit} loc-id={n}, numeral as cm"
                if mark and mark["cm_from_axis"] and abs(float(cm) - float(mark["cm_from_axis"])) > (
                        .5 + float(mark["half_tick_cm"])):
                    attr = "ambiguous"
                    ref += f', conflicts with Magill et al. (2015) ESM {mark["supplement"]} #{mark["ordinal"]}'
                if n >= 124:
                    attr = "ambiguous"
                    ref += ", also plotted as whole deposit by Magill et al. (2015) Fig. 6"
            elif (mark and mark["grid_candidates"] == str(n) and mark["cm_from_axis"]
                  and unit not in ("A", "F") and not raw.startswith(("(III:", "(IV:"))):
                cm = f'{float(mark["cm_from_axis"]):.1f}'
                ref = (f'Magill et al. (2015), ESM {mark["supplement"]}, {unit} #{mark["ordinal"]}, '
                       f'measured tick {mark["measured_x"]} at 1000 kg/m³, inferred loc-id={n}')
            else:
                continue
            if n in (40, 60):
                attr = "ambiguous"
                ref += ", reassignment at Makuiwa in Baba et al. (2022) §8.2"
                if unit == "A":
                    unit = "A|B"
            yield phase_row(key, *location, unit, cm, ref, attribution=attr)

        if n == 72:
            # Magill et al. (2015), p. 4 explicitly nest A within one
            # campus total. Retain the remainder once without a B–Q split.
            opening_cm = Decimal(basal["HO-A-072"]["Thickness"])
            if opening_cm != Decimal("0.2"):
                raise ValueError("Recheck the 2 mm A bed within 20 mm at Hongō")
            yield phase_row("HO-072-later", *location, "post_A", str(2 - opening_cm),
                            "Magill et al. (2015), p. 4, Hongō, approximate 20 mm total less 2 mm A",
                            scope="phase_subset", attribution="unknown")

        # A Roman package replaces every occupied label, including any internal plot marks.
        for group, units in (("III", "GHIJKLM"), ("IV", "NOPQ")):
            tag = site[units[0]].removesuffix("kg/m^2")
            if tag.startswith(f"({group}:"):
                if any(site[u] != site[units[0]] for u in units if u != "J"):
                    raise ValueError(f"Check Ho-{group} extent at {n}")
                yield phase_row(f"{section}-{group}", *location, "+".join(units), tag.split(":")[1][:-1],
                                f"Miyaji et al. (2011), Supplement 2, loc-id={n} {tag} once",
                                scope="phase_subset")

    logs = read_csv(audit / "gsj-review/observations.csv")
    basal_sheets = set()
    revision = read_csv(DATA / "replay/fuji-1707-ho-ia-revision-reported.csv")
    for row in revision:
        key = row["EvidenceID"]
        if key.startswith(("MY84-", "GS732-")):
            yield phase_row(key, key, row["Site"], row["Lon"], row["Lat"], vent,
                            "A", row["Thickness"], row["Reference"])
        if key.startswith("GS732-"):
            sheet = key[6:]
            basal_sheets.add(sheet)
            beds = [r for r in logs if r["book"] == "732_3" and r["site_id"] == sheet]
            location = key, row["Site"], row["Lon"], row["Lat"], vent
            ref = f"GSJ OFR 732, workbook 3, sheet {sheet}, "
            if sheet == "011203-1":
                for r, units in zip(beds[:-1], ("NOPQ", "GHIJKLM", "CDEF"), strict=True):
                    yield phase_row(f'{key}-{units}', *location, "+".join(units), r["bed_cm"],
                                    ref + f'B{r["row"]} {r["named_unit"]}', scope="phase_subset")
                continue
            if sheet in {"020804-1", "031029-2", "031029-3", "031030-4", "031101-1"}:
                # OFR 732 measures distinct beds within Ho. Use worksheet row
                # numbers for local units without an established A–Q tie.
                upper, basal = beds[:-1], beds[-1]
                if (basal["bed_cm"] != row["Thickness"]
                        or sum(int(b["bed_cm"]) for b in beds) != int(beds[0]["unit_cm"])):
                    raise ValueError(f"Review the preserved Hōei total at {sheet}")
                pumice = None
                if sheet in {"031029-2", "031029-3", "031030-4"}:
                    pumice = upper.pop()
                    if "暗色安山岩軽石" not in pumice["facies"]:
                        raise ValueError(f"Check the banded pumice at {sheet}")
                depth = 0
                for bed in upper:
                    depth += int(bed["bed_cm"])
                    if depth != int(bed["cumulative_cm"]) or "スコリア" not in bed["facies"]:
                        raise ValueError(f'Check {sheet} B{bed["row"]} against the field log')
                if pumice:
                    # Stratigraphic position suggests Ho-Ib (B), but the
                    # worksheet names only Ho and the colour tie is uncertain.
                    increment = int(pumice["cumulative_cm"]) - depth
                    options = {}
                    source = f'B{pumice["row"]} banded andesitic pumice'
                    if sheet == "031029-2":
                        # A7 minus A6 implies 25 cm, while B7 and D5 imply 15.
                        options = dict(kind="interval", upper=str(increment))
                        source += ", alternative depth A7 minus A6"
                    elif increment != int(pumice["bed_cm"]):
                        raise ValueError(f"Check the pumice depth at {sheet}")
                    yield phase_row(f"{key}-pumice", *location, "B", pumice["bed_cm"], ref + source,
                                    attribution="ambiguous", **options)
                for bed in reversed(upper):
                    n = bed["row"]
                    yield phase_row(f"{key}-row{n}", *location, f"Ho_row{n}", bed["bed_cm"],
                                    ref + f"B{n} thickness, E{n} facies", scope="phase_subset", attribution="unknown")
                continue
            # The other logs distinguish the overlying package, without secure A–Q ties.
            if sheet == "090913-2":
                thickness, source = 330, "B5 with Yamamoto et al. (2020) Fig. 8, black scoria"
            else:
                assert beds[-1]["bed_cm"] == row["Thickness"]
                thickness = sum(int(r["bed_cm"]) for r in beds[:-1])
                source = f'B5:B{beds[-2]["row"]}, above basal pumice'
            assert thickness + int(row["Thickness"]) == int(beds[0]["unit_cm"])
            yield phase_row(f"{key}-later", *location, "post_A", str(thickness), ref + source,
                            scope="phase_subset", attribution="unknown")
    # OFR 732 also logs fallout without a separable white opening bed.
    # Keep the Tarōbō and FJ338 identity conflicts in the review ledger.
    for site in read_csv(audit / "gsj-review/sites.csv"):
        sheet, depth = site["site_id"], site["surviving_hoei_cm"]
        if not depth or sheet in basal_sheets or sheet in {"011130-1", "031031-4"}:
            continue
        key = f"GS732-{sheet}"
        location = key, f'{sheet} {site["locality"]}', site["longitude"], site["latitude"], vent
        ref = f'GSJ OFR 732, register row {site["station_row"]}, workbook 3, sheet {sheet}, '
        if sheet in {"011202-1", "011202-2"}:
            beds = [r for r in logs if r["book"] == "732_3" and r["site_id"] == sheet]
            if sum(int(b["bed_cm"]) for b in beds) != int(depth):
                raise ValueError(f"Check Ho-I through Ho-IV against the section total at {sheet}")
            for bed, units in zip(reversed(beds), ("AB", "CDEF", "GHIJKLM", "NOPQ"), strict=True):
                yield phase_row(f"{key}-{units}", *location, "+".join(units), bed["bed_cm"],
                                ref + f'B{bed["row"]} {bed["named_unit"]}', scope="phase_subset")
        elif site["category"] == "pale grey":
            # One matrix-free, light grey pumice fall on soil. Miyaji
            # (2011, p. 221) allows both A and B, with a gradational boundary.
            bed, = (r for r in logs if r["book"] == "732_3" and r["site_id"] == sheet)
            if bed["facies"] != "明灰色軽石粗粒火山礫．淘汰良，基質欠く．" or bed["bed_cm"] != depth:
                raise ValueError(f"Review the basal pumice correlation at {sheet}")
            yield phase_row(key, *location, "A|B|A+B", depth, ref + 'D5 preserved Ho',
                            scope="phase_subset", attribution="ambiguous")
        else:
            # D spans the preserved Ho unit even when several facies lack individual depths.
            yield phase_row(key, *location, "Ho", depth, ref + f'D{site["first_row"]} preserved Ho',
                            scope="phase_subset", attribution="unknown")
    midono = index(read_csv(audit / "midono-1986/identity.csv"), "key")["NK86-fit"]
    yield phase_row("NK86-HS", "NK86", "Midono", midono["longitude"], midono["latitude"],
                    vent, "ALL", "270", "Nakamura et al. (1986), p. 255, 17 units, approximate Fig. 1 position",
                    scope="cumulative_all")
    trench = index(read_csv(audit / "yubune-2019/positions.csv"), "key")["TR17"]
    yield phase_row("TR17-V", "TR17", "Yubune Castle", trench["longitude"], trench["latitude"],
                    vent, "A+B", "8", "Katsumata et al. (2019), Figs. 18–19, north wall V, ~8 cm preserved Ho-I",
                    scope="phase_subset")
    yield from miyaji_packages(revision, vent)
    positions = lake_positions()
    for row in read_csv(DATA / "audits" / SLUG / "yamanaka.csv"):
        section = row["section"]
        lon, lat = positions[section]
        yield phase_row(f'{section}-{row["layer"]}', section, row["site"], f"{lon:.6f}", f"{lat:.6f}",
                        vent, row["phases"], row["cm"], row["reference"], kind=row["kind"],
                        scope="phase_subset", attribution="certain" if section == "YM" else "unknown")


def hoei_sections():
    """Use measurements that constrain the eruption but cannot isolate opening unit A."""
    vent = tuple(f"{v:.9f}" for v in VENT)
    review = DATA / "audits/fuji-hoei-revision"
    for log in read_csv(review / "tsuya-1955/survey.csv"):
        n = int(log["number"])
        # Skip crater ejecta, x/y, the 2 vs 20 cm conflict, possible
        # repeat at Ômika and entries supported only by historical accounts.
        if n in {1, 2, 9, 13, 16} or log["field_location"] != "fraction":
            continue
        key = log["id"]
        site = log["locality"] or f"Tsuya locality {n}"
        members = [m for m in ("acidic", "basaltic") if log[m + "_status"] == "reported"]
        if not members or (len(members) == 2) != bool(log["both_components_cm"]):
            raise ValueError(f"Reconcile Table II at {key}")
        for member in members:
            bed = phase_row(f"{key}-{member}", key, site, log["longitude"], log["latitude"],
                            vent, f"TS_{member}", log[member + "_cm"],
                            f'Tsuya (1955), {log["locator"]}, no. {n}, {member} layer, '
                            'Fig. 4 map position, doi:10.15083/0000034019. '
                            'Eruption order pp. 356, 360, 365. '
                            + ("Opening pumice, uncertain A/B contact." if member == "acidic" else
                               "Main scoria, uncertain B contribution and later units."),
                            scope="phase_subset", attribution="ambiguous")
            yield dict(bed, SectionCompleteness="complete" if len(members) == 2 else "partial")

    trench = review / "southern-trenches"
    positions = index(read_csv(trench / "positions.csv"), "card")
    for row in read_csv(trench / "graphic-depths.csv"):
        # One vertical traverse per section, not both illustrations of GS-FJ-10.
        pair = row["station"], row["image"]
        if pair not in {("B07", "TK07-17"), ("B09", "TK07-B")}:
            continue
        mark = positions[row["station"]]
        edge = row["station"] == "B07"
        detail = "Fig. 17, surviving Ho beside channel" if edge else "Fig. 3, Ho beneath topsoil"
        key = "TK07-" + mark["station"]
        bed = phase_row(key, key, mark["site"] + " " + mark["station"],
                        mark["longitude"], mark["latitude"], vent, "Ho", row["graphic_low_cm"],
                        f'Takada & Kobayashi (2007), §{mark["section"]}, {detail}, '
                        'graphic contact interval, Fig. 1 position, doi:10.9795/bullgsj.57.329',
                        upper=row["graphic_high_cm"], kind="interval",
                        scope="phase_subset", attribution="unknown")
        yield dict(bed, SectionCompleteness="partial" if edge else "complete")


def review_ho_packages(current):
    """Use the order of the facies in OFR 732, independently of local preservation."""
    logs = read_csv(DATA / "audits/fuji-hoei-revision/gsj-review/observations.csv")
    for key, bed in current.items():
        if not key.startswith("GS732-") or bed["Phases"] != "Ho":
            continue
        record = [r for r in logs if r["book"] == "732_3" and r["site_id"] == key[6:]]
        if not record or record[0]["unit_cm"] != bed["Thickness"]:
            raise ValueError(f"Check the preserved Ho depth at {key}")
        # The seven pumiceous bases and two coarse pumice bases appear
        # within E5. At 200329-2 the worksheet runs downsection to E7.
        facies = [r["facies"] for r in record]
        if ((len(facies) == 1 and "スコリア" in facies[0]
             and ("基底は軽石質" in facies[0] or "基底部は軽石粗粒火山礫" in facies[0]))
                or facies == ["成層，暗灰色，緻密スコリア", "暗灰色緻密スコリア＞石質岩片", "白色軽石火山礫"]):
            # The composite likely spans the opening and subsequent
            # activity. Neither the B contact nor the terminal unit is fixed.
            bed["PhaseAttribution"] = "ambiguous"


def build():
    """Apply the section measurement once, retaining the original placemark and edition."""
    original = original_edition()
    ledger = ROOT / "data/audits" / SLUG / "localities.csv"
    rows = list(csv.DictReader(io.StringIO(original[ledger].decode("utf-8-sig"))))
    panels = nihon.load()
    _, lon, lat, _ = panels["station_ll"]["28"]
    matched = [r for r in rows if (float(r["longitude"]), float(r["latitude"])) == (lon, lat)]
    if len(matched) != 1 or (matched[0]["id"], matched[0]["site"], matched[0]["kml_label"]) != (
            "HO-A-028", "SPEED", "4kg/m^2"):
        raise ValueError("Reconcile Fuji Speedway with the Unit A placemarks")
    table = nihon.SOURCE / "rows.csv"
    basal = [(r["ordinal"], r["cm"]) for r in read_csv(table) if r["loc_id"] == "28" and r["phase"] == "A"]
    if basal != [("31", "3.5")]:
        raise ValueError("Recheck the basal unit in Nihon Table 2")
    site = matched[0].copy()
    site["reference"] += " / Miyaji et al. (Nihon, 2011), p. 220, section 2, Fig. 1 F, Table 2 p. 232"
    accept(site, "measurement", basal[0][1], "Use the centimetres tabulated for A in the same section. "
           "Keep the rounded KML label for provenance. Exclude the overlying 1 cm of B.")
    revised = [site if r is matched[0] else r for r in rows]
    base = ROOT / "data/replay" / f"{SLUG}-unit-a-speedway"
    audit = ROOT / "data/audits" / SLUG / "speedway"
    files = publication_files(f"{SLUG}/speedway", VENT, TARGET, revised, Path(f"{base}-reported.csv"),
                              Path(f"{base}-fitting.csv"), source_dir=FOLDER)
    for name in ("archive-sites.json", "coverage.csv"):
        if files.pop(audit / name) != original[audit.parent / name]:
            raise ValueError(f"Speedway correction changed the survey footprint: {name}")
    support = sector_support(revised)
    files[audit / "sector-support.csv"] = csv_bytes(list(support[0]), support)
    receipt = json.loads(files[audit / "provenance.json"])
    receipt["section_sha256"] = {str(p.relative_to(ROOT)): nihon.FILES[p]
                                 for p in (table, nihon.SOURCE / "panels.json")}
    receipt["article_sha256"] = panels["sha256"]
    source = io.StringIO(files[Path(f"{base}-reported.csv")].decode("utf-8-sig"))
    records = list(phase_records(list(csv.DictReader(source))))
    # Selected Ho-Ia maps, trench V, and Midono erosion (Miyaji 2011 Fig. 4).
    # MK-2, Miyaji et al. (1985), Fig. 2 shows scoria above the recorded pumice.
    # The Fig. 4A marks include all preserved fallout. Miyaji (1984), p. 20
    # warns of erosion but does not identify which sections lost their tops.
    paired = {r["SectionID"] for r in records if r["Phases"] == "post_A"}
    partial = {"TR17", "HO-020", "HO-060"} | {
        r["SectionID"] for r in records if r["SectionID"].startswith("MY84-")
        and r["Phases"] == "A" and r["SectionID"] not in paired}
    # Only count a documented omission if the entire positive group was left out.
    groups = DATA / "audits/fuji-hoei-revision/grouped-labels/groups.csv"
    for g in read_csv(groups):
        key = f'HO-{int(g["loc_id"]):03d}'
        present = {u for r in records if r["SectionID"] == key for u in r["Phases"].split("+")}
        if g["kind"] == "alphabet" and present and present.isdisjoint(g["files"]):
            partial.add(key)
    # Gimisawa has all four packages between soils. Takigahara has flood cover.
    # Yamamoto et al. (2023), Fig. 2 brackets YA-T29 in silt and IY28a+b in soil.
    complete = {"HO-006", "HO-028", "HO-072", "YM", "GS732-011202-2", "YA-1", "MF20-01"}
    # Infer intact local stacks from basal A through the late group or the
    # GSJ and Miyaji bulk logs. Retain omissions and conflicting assignments.
    for key in {r["SectionID"] for r in records} - complete - partial:
        beds = [r for r in records if r["SectionID"] == key]
        if any(r["Phases"] == "ALL" or r["Kind"] == "lower_limit" for r in beds):
            continue
        units = {u for r in beds for u in r["Phases"].split("+")}
        span = "A" in units and bool(units.intersection("NOPQ")) and key != "HO-019"
        bulk = key.startswith(("MY84-", "GS732-")) and all("|" not in u for u in units)
        (complete if span or bulk else partial).add(key)
    phases = phase_bytes(records, complete=complete, partial=partial)
    # Preserve the receipt for the pre-Tsuya register and check uniqueness
    # across both editions when assembling the current table.
    receipt["phases_sha256"] = sha256(phases).hexdigest()
    files[DATA / "replay" / f"{SLUG}-pre-tsuya-phases.csv"] = phases
    # The Pharmacy locator changes both complementary beds, never the
    # pre-Tsuya evidence or the total. Tatsumichi is a separate minimum.
    current = index([*records, *hoei_sections()], "EvidenceID")
    for entry in read_csv(DATA / "audits/fuji-1707/excavations.csv"):
        key = entry["EvidenceID"]
        if entry["Decision"] == "replace":
            prior = current[key]
            if (prior["SectionID"] != entry["SectionID"] or prior["SectionID"] != "HO-072"
                    or Decimal(prior["Thickness"]) != Decimal(entry["Thickness"])):
                raise ValueError(f"Check the Hongō interval at {key}")
        elif entry["Decision"] != "add" or key in current:
            raise ValueError(f"Check excavation identity at {key}")
        current[key] = {k: entry[k] for k in entry if k not in {
            "Decision", "Original_position", "Source_url", "Qualifier"}}
    review_ho_packages(current)
    files[DATA / "inputs" / f"{SLUG}-phases.csv"] = phase_bytes(
        with_model_origin(SLUG, current.values()), complete=complete, partial=partial)
    logs = DATA / "audits/fuji-hoei-revision/gsj-review"
    for p in (groups, logs / "observations.csv", logs / "sites.csv",
              logs.parent / "miyaji-review/marks.csv", logs.parent / "station-registration/positions.csv"):
        receipt["section_sha256"][str(p.relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    receipt["section_sha256"]["data/audits/fuji-1707/yamanaka.csv"] = sha256(
        (audit.parent / "yamanaka.csv").read_bytes()).hexdigest()
    files[audit / "provenance.json"] = json_bytes(receipt)
    return files


def compare(control, corrected):
    """Compare volume quantiles at common draw counts after the release stopping rules diverged."""
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.models.wrapped_angular.integrate import joint_volumes
    from src.empirical_isopach.models.wrapped_angular.report import engine_sha256
    from src.empirical_isopach.visualization.deposit_field import open_field

    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["speedway_cm", "input_sha256", "draws_per_population", "lower95_km3",
                     "median_km3", "upper95_km3", "upper95_first_km3", "upper95_second_km3"])
    for suffix, folder in (("", control), ("-speedway", corrected)):
        path = ROOT / "data/replay" / f"{SLUG}-unit-a{suffix}-fitting.csv"
        data, meta = audited_data(path)
        view, _ = open_field(folder, meta)
        report = json.loads((folder / "report.json").read_text())
        if (report["engine_sha256"] != engine_sha256() or report["protocol"] != "wrapped-angular-dilution-v3"
                or report.get("numerical_backend") != "reference"):
            raise ValueError("Refit both editions with the same reference engine")
        site, = [r for r in read_csv(path) if r["EvidenceID"] == "HO-A-028"]
        result = joint_volumes(view.deposit, data, meta["vent_lonlat"][1], counts=(4096, 16384))
        if not result["passed"]:
            raise ValueError("Check integration and both draw populations")
        for step in result["refinement"]:
            output.writerow([site["Thickness"], meta["input_sha256"], step["regional_draws_per_population"],
                             *step["quantiles_km3"], *(q[-1] for q in step["population_quantiles_km3"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("CONTROL", "CORRECTED"),
                      help="Write matched draw diagnostics to stdout for two fitted packets")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        raise SystemExit(0)
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Speedway edition differs: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
