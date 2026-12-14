"""Separate white pumice, older undivided Ho-I, and whole Hōei logs in GSJ data."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_sources import FOLDER, coordinate, sections, source_hashes, table
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, literal, records
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, kml_ll, require

SOURCE = BASE/"gsj-logs"
OUTPUT = REVIEW/"gsj-review"
DIGESTS = {
    SOURCE/"locations-2011.csv": "ee33d8d4459effc381328697b91e0edcca62348e0595dad649f0b286eab345ca",
    SOURCE/"sections.csv": "38e5bdaa0f323e71436df70a03f9b5826b8322a5cc8a93706465c3ec273fa48c",
    SOURCE/"basal-review.csv": "fe92d770deb075d0ad34526cfd2fe11399e66d8ecf54da0c0b2a6af33e6f476f",
}
REFERENCES = [REVIEW/"magill-review/whole-sequence.csv", REVIEW/"miyaji-review/marks.csv"]
RX = re.compile(r"宝永|\bHo\b|1707|S[-‐]25|Hoei")


def selected(section):
    """Keep all occurrences, including tephra mixed into soil."""
    return [(i, r) for i, r in section.cells.items() if i >= section.first
            and any(RX.search(v) for v in r.values())]


def load():
    for path, expected in DIGESTS.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Review {path.name}")
    notes = read_csv(SOURCE/"basal-review.csv")
    charts = read_csv(SOURCE/"sections.csv")
    notes_by_id = {r["site_id"]: r for r in notes}
    require(len(notes_by_id) == len(notes) == 33 and len(charts) == 7, "Changed profile inventory")
    return notes_by_id, charts


def values(n, sheet_id, addresses):
    with ZipFile(FOLDER/f"gsj_openfile_{n}.xlsx") as book:
        page = ET.fromstring(book.read(f"xl/worksheets/sheet{sheet_id}.xml"))
    output = {}
    for mark in addresses:
        c = page.find(f'.//{{*}}c[@r="{mark}"]')
        output[mark] = (c.findtext("{*}v", ""), c.findtext("{*}f", ""))
    return output


def check_cumulative():
    rows = []
    for n, sheet_id, j in (("732_3", 28, 5), ("601", 17, 6)):
        wanted = {
            f"A{j}": ("105", f"B{j}"),
            f"A{j+1}": ("155", f"A{j}+B{j+1}"),
            f"A{j+2}": ("180", ""),
            f"A{j+3}": ("190", f"A{j+2}+B{j+3}"),
            f"B{j+2}": ("15", ""),
            f"B{j+3}": ("10", ""),
            f"D{j}": ("180", f"B{j}+B{j+2}+B{j+3}+B{j+1}"),
        }
        got = values(n, sheet_id, wanted)
        require(wanted == got, "Review Kamitakatsuka thicknesses")
        for mark, (v, formula) in got.items():
            rows.append(dict(book=n, site_id="031029-2", xml=f"xl/worksheets/sheet{sheet_id}.xml",
                             cell=mark, value=v, formula=formula))
    return rows


def series(h):
    """Test all nonempty addendum cells. A Ho column heading can denote holmium."""
    data = {n: table(h, n) for n in ["702_1", "702_2", "702_3", "702_4", "732_1", "732_2"]}
    mentions = [(n, i, col, v) for n, t in data.items() for i, row in t.items()
                for col, v in row.items() if RX.search(v)]
    require(mentions == [
        ("702_2", 2, "AH", "Hoei"), ("702_3", 3, "AQ", "Ho"), ("702_3", 112, "AQ", "Ho"),
        ("732_1", 3, "B", "宝永噴出物"), ("732_1", 3, "C", "Hoei"),
        ("732_1", 3, "D", "AD 1707"), ("732_1", 3, "E", "宝永降下火砕物（S-25)"),
        ("732_1", 3, "F", "Hoei (S-25)"), ("732_1", 3, "G", "Ho"),
    ], "New Hōei source")
    require(len(data["702_1"]) == 236 and len(data["732_2"]) == 63, "Changed register")
    for i in (3, 112):
        require([data["702_3"][i][k] for k in ("AP", "AQ", "AR")] == ["Dy", "Ho", "Er"],
                "Check chemical fields")
    return data, [dict(book=b, row=i, column=c, entry=v) for b, i, c, v in mentions]


def contours(t):
    rows = []
    formulas = values("702_2", 1, [f"AH{i}" for i in (*range(5, 10), *range(12, 20))])
    for i in range(5, 10):
        cm, area = int(t[i]["A"]), float(t[i]["AH"])
        minimum = 3.69*area*cm/100000
        require(math.isclose(minimum, float(t[i+7]["AH"]), rel_tol=1e-12), "Legros estimate changed")
        rows.append(dict(book="702_2", area_cell=f"AH{i}", contour_cm=cm, area_km2=area,
                         area_formula=formulas[f"AH{i}"][1], volume_cell=f"AH{i+7}",
                         volume_formula=formulas[f"AH{i+7}"][1],
                         minimum_bulk_km3=t[i+7]["AH"], recomputed_km3=round(minimum, 12)))
    v = max(float(r["minimum_bulk_km3"]) for r in rows)
    for i, target in enumerate([v, v/2.5, v*1e12], 17):
        require(math.isclose(float(t[i]["AH"]), target, rel_tol=1e-12), "Summary units changed")
    return rows


def bed_rows(book, site, item):
    for i, cells in selected(item):
        require(not set(cells)-set("ABCDEF"), f"Inspect analytical columns at {site}")
        is_unit = bool(RX.search(cells.get("C", "")))
        yield dict(book=book, site_id=site, code=item.site_id, worksheet=item.title,
                   row=i, unit_record=is_unit, cumulative_cm=cells.get("A", ""),
                   bed_cm=cells.get("B", ""), named_unit=cells.get("C", ""),
                   unit_cm=cells.get("D", ""), facies=cells.get("E", ""),
                   maximum_clast_cm=cells.get("F", ""))


def number(x):
    return int(x) if x else 0


def one_section(sec, beds, note):
    first, last = (beds[j]["row"] for j in (0, -1))
    require([r["row"] for r in beds] == list(range(first, last+1)), "Repeated separated beds")
    category, use = note["category"], note["working_use"]
    require(all(b["unit_record"] == (use != "soil") for b in beds), "Check unit and host")
    source = note["locator"]
    i = int(source[1:])
    require(i in range(first, last+1) and note["indicator"] in sec.cells[i].get("E", ""),
            f"Facies changed at {sec.site_id}")
    require(first == last or first == sec.first or sec.site_id in {"011202-1", "011202-2"},
            "Check overburden separately")
    base = number(sec.cells[first-1].get("A")) if first > sec.first else 0
    cursor = base
    anomalies = []
    for row in beds:
        if (row["bed_cm"], row["cumulative_cm"]) == ("", ""):
            require(sec.site_id == "200329-2" and row["row"] in (6, 7), "Review buried subunit")
            continue
        delta = int(row["cumulative_cm"])-cursor-number(row["bed_cm"])
        if delta:
            anomalies.append((row["row"], delta))
        cursor = int(row["cumulative_cm"])
    depth = sum(number(b["bed_cm"]) for b in beds)
    require(anomalies == ([(7, 10)] if sec.site_id == "031029-2" else []), "Review depth offsets")
    require(depth == int(beds[0]["unit_cm"]) and all(not b["unit_cm"] for b in beds[1:]),
            "Review sums of beds")
    candidate = note["alternative_cm"]
    if source[0] == "B":
        require(i == last and not candidate, "Review position of basal bed")
        candidate = sec.cells[i]["B"]
    require(not candidate or 0 < int(candidate) <= depth, "Review lower component")
    return dict(first_row=first, last_row=last, overburden_cm=base,
                depth_increment_cm=cursor-base, bed_sum_cm=depth,
                surviving_hoei_cm="" if use == "soil" else depth,
                underlying=sec.cells.get(last+1, {}).get("C", ""),
                category=category, locator=source, trial_cm=candidate, working_use=use,
                description=note["description"])


def profiles(modern, older, notes):
    all_beds, result = [], []
    seen = set()
    for site, sec in modern.items():
        beds = list(bed_rows("732_3", site, sec))
        info = dict(site_id=site, station_row=sec.locality_row, worksheet=sec.title,
                    locality=sec.place, longitude=sec.longitude, latitude=sec.latitude,
                    older_code="", older_worksheet="", older_first="", older_last="")
        all_beds.extend(beds)
        if site in older:
            prev = older[site]
            old = list(bed_rows("601", site, prev))
            all_beds.extend(old)
            info.update(older_code=prev.site_id, older_worksheet=prev.title)
            if old:
                info.update(older_first=old[0]["row"], older_last=old[-1]["row"])
            for b, a in zip(beds, old, strict=True):
                for key in ("cumulative_cm", "bed_cm", "unit_cm"):
                    require(b[key] == a[key], f"Review repeated {site} {key}")
        if beds:
            info.update(one_section(sec, beds, notes[site]))
            seen.add(site)
        else:
            info.update(working_use="unlisted")
        result.append(info)
    require(set(notes) == seen, "GSJ log coverage changed")
    fields = list(next(r for r in result if r["working_use"] != "unlisted"))
    result = [{k: r.get(k, "") for k in fields} for r in result]
    return result, all_beds


def chart_checks(charts, sites, station):
    result = []
    for mark in charts:
        site, year = mark["site_id"], int(mark["year"])
        r = sites[site]
        if year == 2020:
            no = int(mark["station"].split()[-1])
            entry = station[no+3]
            require(entry["A"] == str(no) and entry["C"] == site and
                    (coordinate(entry["F"]), coordinate(entry["E"])) == (r["longitude"], r["latitude"]),
                    f"Station mismatch at {site}")
        px = (float(mark["lower_tick_y"])-float(mark["upper_tick_y"]))
        cm = 100*(float(mark["upper_tick_m"])-float(mark["lower_tick_m"]))
        white = cm*(float(mark["white_base_y"])-float(mark["white_top_y"]))/px
        column = cm*(float(mark["white_base_y"])-float(mark["top_y"]))/px
        delta = int(r["surviving_hoei_cm"])-int(mark["black_text_cm"]) if mark["black_text_cm"] else ""
        if delta:
            require(delta == int(r["trial_cm"]), f"Review above-white thickness at {site}")
        if r["trial_cm"]:
            require(abs(white-int(r["trial_cm"])) < 2, f"Review chart scale at {site}")
        result.append(dict(year=year, figure=mark["figure"], page=mark["page"], site_id=site,
                           pixels_per_m=round(100*px/cm, 3), white_graphic_cm=round(white, 3),
                           exposed_graphic_cm=round(column, 3), white_bed_cm=r["trial_cm"] if
                           r["locator"].startswith("B") else "", black_text_cm=mark["black_text_cm"],
                           logged_total_cm=r["surviving_hoei_cm"], difference_cm=delta,
                           white_clast_cm=mark["white_max_cm"], black_clast_cm=mark["black_max_cm"]))
    return result


def dms(raw):
    deg, t = raw.split(".")
    require(len(t) == 4 and max(int(t[:2]), int(t[2:])) < 60, "Use DD.MMSS")
    return int(deg) + int(t[:2])/60 + int(t[2:])/3600


def early_locations(sites):
    """Table A3 encodes DD.MMSS. Check places without requiring identical coordinates."""
    for r in read_csv(SOURCE/"locations-2011.csv"):
        lon, lat = (dms(r[k+"_ddmmss"]) for k in ["longitude", "latitude"])
        profile = sites[r["nearby_id"]]
        offset = GEOD.inv(lon, lat, *kml_ll(profile))[2]
        require((offset < 110) == (r["loc"] != "6"), "Check named 2011 alternative")
        yield dict(loc=r["loc"], place=r["place"], longitude=round(lon, 7), latitude=round(lat, 7),
                   nearby_id=r["nearby_id"], gsj_lon=profile["longitude"], gsj_lat=profile["latitude"],
                   separation_m=round(offset, 2), hoei_fig4=r["hoei_fig4"], interpretation=r["interpretation"])


def closest(sites):
    raw = records()
    measured = {int(r["loc_id"]): r["measured_axis_cm"]
                for r in read_csv(REFERENCES[0]) if r["loc_id"]}
    local = {r["mark"]: r for r in read_csv(REFERENCES[1]) if r["mark"].startswith("B")}
    require(len(raw) == 96 and len(local) == 75, "Hōei survey coverage changed")
    for site, info in sites.items():
        if info["working_use"] == "unlisted":
            continue
        for survey, values_by_id in (("KML", raw), ("Fig4B", local)):
            nearest = sorted((GEOD.inv(*kml_ll(info), *kml_ll(entry))[2], key)
                             for key, entry in values_by_id.items())
            for rank, (metres, key) in enumerate(nearest, 1):
                if rank > 3 and metres > 1000:
                    break
                kml = survey == "KML"
                ref = values_by_id[key]
                yield dict(site_id=site, trial_cm=info["trial_cm"], log_hoei_cm=info["surviving_hoei_cm"],
                           survey=survey, rank=rank, offset_m=round(metres, 2), key=key,
                           station=ref.get("site", ""), raw_a=literal(ref, "A") if kml else ref["printed"],
                           raw_b=literal(ref, "B") if kml else "",
                           sequence_cm=measured.get(key, "") if kml else ref["preserved_cm"])


def build():
    notes, charts = load()
    h = source_hashes()
    modern, older = sections(h)
    evidence, mentions = series(h)
    profiles_list, beds = profiles(modern, older, notes)
    sites = {r["site_id"]: r for r in profiles_list}
    mapped = chart_checks(charts, sites, evidence["702_1"])
    minimum = contours(evidence["702_2"])
    data = {
        "sites.csv": profiles_list, "observations.csv": beds, "section-scales.csv": mapped,
        "kamitakatsuka-check.csv": check_cumulative(), "other-tables.csv": mentions,
        "whole-volume.csv": minimum, "neighbours.csv": list(closest(sites)),
        "location-checks.csv": list(early_locations(sites)),
    }
    files = {OUTPUT/name: as_csv(rows) for name, rows in data.items()}
    literature = json.loads((FOLDER/"upstream.json").read_text())["literature"]
    info = dict(
        source_sha256={path.name: checksum for path, checksum in DIGESTS.items()},
        profile_sha256={k: v for k, v in h.items() if k.startswith("gsj_openfile_") and k.endswith(".xlsx")},
        other_surveys_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in REFERENCES} | {KMZ: SOURCES[KMZ]},
        chart_papers={y: literature[f"Yamamoto et al. ({y})"] for y in (2011, 2020)},
        working_uses=Counter(r["working_use"] for r in profiles_list),
        records_by_book=Counter(r["book"] for r in beds),
        chemistry_rows=0, gsj702_surface="Whole Hōei, Legros (2000)",
        gsj702_units={"bulk_km3": "AH17", "dre_km3": "AH18", "kg": "AH19"},
        gsj702_summary={k: evidence["702_2"][i]["AH"] for i, k in enumerate(["bulk_km3", "dre_km3", "kg"], 17)},
        tables_sha256={p.name: sha256(content).hexdigest() for p, content in files.items()})
    files[OUTPUT/"provenance.json"] = json_bytes(info)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
