"""Sensitivity of recorded Mazama sections to the chosen eruption window.

The outputs are diagnostic calculations on published evidence. No fitting rows
are generated. A printed minimum only bounds the corresponding component.
"""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import io
import json
from math import cos, radians, sin
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

from pyproj import Geod

from . import phase_sources as inventory
from .andes_reclus_patice import rows as sheet_rows

ROOT = inventory.ROOT
STUDY = ROOT / "comparisons/phase-fields/mazama"
REPORTED = ROOT / "data/inputs/mazama-young-sections-reported.csv"
APPENDIX = inventory.MAZAMA / "young1990-appendix1.csv"
MARKERS = inventory.MAZAMA / "young-marker-review/section-register.csv"
FITTING = ROOT / "data/inputs/mazama-young-sections-fitting.csv"
SOURCE = ROOT / "data/sources/mazama"
B20 = SOURCE / "buckland2020-esm1.xlsx"
B24 = SOURCE / "buckland2024-s1.xlsx"
COLUMNS = ("basal_ash", "lower_pumice", "divider_ash", "upper_pumice")
LEVELS = (10, 25, 50)
NUMERIC = ("positive", "minimum")
JOINED = ("joined", "joined_min")
GEOD = Geod(ellps="WGS84")
ORIGIN = (-122.1, 42.95)
GROUPS = ("NNE", "ESE", "other")


def verify_inputs():
    for line in (STUDY / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ")
        source = ROOT / path
        # Only the article is linked. The calculations still require its S1 workbook.
        if source == SOURCE / "buckland2024.pdf":
            manifest = json.loads((SOURCE / "source-manifest.json").read_text(encoding="utf-8"))
            if not any(row["file"] == source.name and not row["bundled"] and row["url"]
                       and row["sha256"] == digest for row in manifest):
                raise ValueError(f"Missing source receipt for {path}")
            if not source.exists():
                continue
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check source edition of {path}")


def number(token):
    if inventory.cell(token) not in NUMERIC + JOINED:
        raise ValueError(f"Not a positive thickness: {token!r}")
    return Decimal(token.removeprefix("J ").removesuffix(" +"))


def show(value):
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def subtotal(tokens):
    """Sum disjoint, separately measured positive beds. No imputation."""
    codes = tuple(map(inventory.cell, tokens))
    if any(k not in NUMERIC for k in codes):
        return "unavailable", ""
    return ("minimum" if "minimum" in codes else "plain"), show(sum(map(number, tokens)))


def increase(tokens, level):
    """Can the additional beds amount to at least level percent of U?"""
    *extra, upper = tokens
    if subtotal(tokens)[0] == "unavailable":
        return ""
    enough = 100*sum(map(number, extra)) >= level*number(upper)
    if enough and inventory.cell(upper) == "positive":
        return "yes"
    if not enough and all(inventory.cell(t) == "positive" for t in extra):
        return "no"
    return "unknown"


def combine(values):
    basal, lower, divider, upper = values
    pair = (lower, upper)
    codes = tuple(map(inventory.cell, pair))
    if any(c in JOINED for c in codes):
        if len(set(pair) - {""}) != 1:
            raise ValueError("Inconsistent joined entry")
        one = lower or upper
        kind, total = inventory.cell(one), show(number(one))
    else:
        kind, total = subtotal(pair)
    four_kind, four = subtotal(values)
    return dict(pumices=kind, pumices_cm=total,
                **{f"extra_ge_{n}pct": increase(pair, n) for n in LEVELS},
                four_beds=four_kind, four_beds_cm=four)


def read_sections(reported):
    """Reconcile the archived transcription to the inventory and release keys."""
    checked = list(inventory.young(reported))
    if checked != inventory.rows(inventory.OUT / "young.csv"):
        raise ValueError("Reconcile the existing inventory first")
    model = inventory.index(inventory.rows(FITTING), "EvidenceID")
    if len(model) != 304 or model.keys() != inventory.index(reported, "EvidenceID").keys():
        raise ValueError("Different Mazama edition")
    for row in reported:
        fit = model[row["EvidenceID"]]
        if row["Kind"] == "lower_limit" and (
            fit["Kind"] != "measurement" or
            not Decimal(fit["Thickness"]) == Decimal(row["Limit_cm"]) == Decimal(fit["Reported_lower_limit_cm"])
        ):
            raise ValueError(f"Check lower limit at {row['EvidenceID']}")
    readings = {}
    for row in inventory.rows(APPENDIX):
        key = f"Y1990-A{int(row['site']):03d}"
        unit = row["appendix_table"]
        if (key, unit) in readings:
            raise ValueError(f"Repeated section {key}, table {unit}")
        readings[key, unit] = row
    for item in checked:
        key = item["section"]
        b, c = (readings.get((key, t), {}) for t in "BC")
        values = tuple(table.get(name+"_th_cm", "") for name, table in zip(COLUMNS, (b, b, b, c)))
        if [item[k] for k in COLUMNS] != list(map(inventory.cell, values)):
            raise ValueError(f"Inconsistent field symbols for {key}")
        row = dict(section=key, direct=item["direct"], related=item["related"],
                   lower_page=b.get("pdf_page", ""), upper_page=c.get("pdf_page", ""),
                   **{name: item[name] for name in COLUMNS}, **combine(values))
        yield row, values


def phase_rows(reported):
    """Preserve Young's wider stratigraphic window separately from the climactic fit."""
    vent, = {(r["Vent Lon"], r["Vent Lat"]) for r in reported if r["Vent Lon"]}
    markers = inventory.index(inventory.rows(MARKERS), "evidence_id")
    for section, tokens in read_sections(reported):
        key = section["section"]
        if section["related"]:  # 047, 103 and 128 may repeat the Buckland pits
            continue
        marker = markers[key]
        site = f"Young Appendix 1 section {marker['site']}"
        joined = {v for v in tokens if v.startswith("J ")}
        if joined and (len(joined) != 1 or tokens[3] not in joined or tokens[1] not in joined | {""}):
            raise ValueError(f"Check joined pumices at {key}")
        for bed, token in zip(("BAB", "LPU", "DAB", "UPU"), tokens, strict=True):
            code = inventory.cell(token)
            if code in ("trace", "zero", "blank") or (bed == "LPU" and joined):
                continue
            part, page = ("1c", section["upper_page"]) if bed == "UPU" else ("1b", section["lower_page"])
            if code.startswith("joined"):
                bed = "LPU+UPU"
            kind = {"below": "upper_limit", "minimum": "lower_limit", "joined_min": "lower_limit"}
            yield inventory.phase_row(
                f"{key}-{bed.replace('+', '-')}", key, site, marker["longitude"], marker["latitude"],
                vent, bed, token.strip("J< +"),
                f"Young (1990) Appendix {part} PDF p. {page}, site {marker['site']}, Th {token} cm, key p. 299",
                kind=kind.get(code, "measurement"), scope="phase_subset" if "+" in bed else "single_phase")

    # These are named components of particular sections. Their cross-site correlation
    # is a separate question. In particular, two ranges in one wall are not a point.
    components = {
        "B2020-046": [
            ("LPU", 12, None, "Buckland et al. (2024) S1 MZ18065, NLPU"),
            ("UPU", 44, None, "Buckland et al. (2024) S1 MZ18061"),
            ("CIA", 7.6, None, "Buckland et al. (2020) Fig. 3a, disputed fine ash cap, see CONTACTS.md")],
        "B2024-UKR": [("UPU", 35, 40, "Buckland et al. (2024) S1 MZ18088, excludes 20 cm slope cover")],
        "R1982-KOOT-776": [
            ("BCV1", 1.5, 2, "Cochran & Leonhardy in Roll (1982) ch. 2, A-776 BCV1"),
            ("BCV2", 0.5, 1, "Cochran & Leonhardy in Roll (1982) ch. 2, A-776 BCV2")],
    }
    # The joint reader can treat a lone "undifferentiated" as a total even
    # with subset scope. Keep local names on the near-field packages.
    partial = {"B2020-026": "upland_fall", "B2020-033": "upland_fall", "B2020-038": "upland_fall",
               "S2023-CONNLEY2": "LU4",
               "B2020-021": "C1", "B2020-103": "C1", "B2020-072": "lower_ash",
               "C2014-SEC5": "residual_pumice", "B2023-GOLD": "coarse_tephra",
               "SW1995-GLB": "pumiceous_tephra", "J2025-NTL": "coarse_tephra",
               "SC2020-RS16": "discrete_base"}
    for row in reported:
        key = row["EvidenceID"]
        if key.startswith("Y1990-A"):
            continue
        if key in components:
            for bed, cm, high, ref in components[key]:
                yield inventory.phase_row(
                    f"{key}-{bed}", key, row["Site"], row["Lon"], row["Lat"], vent, bed, cm, ref,
                    kind="interval" if high else "measurement", upper=high,
                    attribution={"CIA": "ambiguous", "BCV1": "unknown", "BCV2": "unknown"}.get(bed, "certain"))
            continue
        ref = f"{row['Reference']} [reported {key}]"
        if key == "Y1990-C-NEW":
            # Only this member of the three-site description has a usable
            # location and no conflict with another pit in the register.
            location = (key, row["Site"], row["Lon"], row["Lat"], vent)
            yield inventory.phase_row(
                key+"-fall", *location, "local_pumice", 30,
                "Young (1990) p. 130, shared medial range beneath ash, Newberry caldera proxy",
                kind="interval", upper=40, scope="phase_subset", attribution="unknown")
            yield inventory.phase_row(
                key+"-sand", *location, "lower_sand", 7,
                "Young (1990) pp. 94, 131, dark sand below cap, possible mixed airborne sources",
                scope="phase_subset", attribution="unknown")
            yield inventory.reported_bed(row, vent, ref + " pp. 94, 130–132, vitric cap", "CIA")
        elif key == "C2014-WIL":
            yield inventory.reported_bed(row, vent, ref + " local lower subunit within Young UPU", "UPU")
        elif key.startswith(("W2015-RM-", "W1993-CC-")) or key in partial:
            local = "basal_ash" if key.startswith("W1993") else "graded_pumice"
            yield inventory.reported_bed(row, vent, ref, partial.get(key, local), attribution="unknown")
        else:
            yield inventory.reported_bed(row, vent, ref)

    # One B hole per drill site. Site 1034's paragraph misidentifies the core.
    for hole, north, west, core, top, base, table in (
            ("1033B", 35.439, 30.200, "5H-6", 52, 54, 5),
            ("1034B", 38.000, 30.000, "7H-1", 3, 5, 6)):
        key = f"169S-{hole}"
        yield inventory.phase_row(
            key, key, f"Saanich Inlet ODP Hole {hole}", f"{-123-west/60:.6f}", f"{48+north/60:.6f}",
            vent, "undifferentiated", base-top,
            f"Shipboard Scientific Party (1998) ODP 169S ch. 2, pp. 11–12, Table {table}, {core} {top}–{base} cm",
            scope="undifferentiated_distal", attribution="unknown")
    yield inventory.phase_row(
        "V2023-T1", "V2023-T1", "Twin Lakes maars fault trench t1", "-121.760138", "43.707660",
        vent, "local_ABC", 70, "Vadman (2023) pp. 20–21, Fig. 6, 0.7–0.8 m including pedogenic A",
        kind="interval", upper=80, scope="phase_subset", attribution="unknown")


def summarize(sections):
    for label, key in (("two", "pumices"), ("four", "four_beds")):
        for selection in ("direct_plain", "direct_with_minima", "linked_plain"):
            eligible = []
            for row, raw in sections:
                if selection == "linked_plain":
                    if not row["related"] or row["direct"] != "omitted":
                        continue
                elif row["direct"] != "lower_limit":
                    continue
                if row[key] == "plain" or (row[key] == "minimum" and selection == "direct_with_minima"):
                    eligible.append(raw[1::2] if label == "two" else raw)
            if not eligible:
                continue
            result = dict(beds=label, selection=selection, count=len(eligible))
            for n in LEVELS:
                status = [increase(v, n) for v in eligible]
                result[f"ge_{n}pct_min"] = status.count("yes")
                result[f"ge_{n}pct_max"] = len(status)-status.count("no")
            # Ratios and differences are descriptive for plain readings alone.
            additions = [sum(map(number, v[:-1])) for v in eligible]
            ratios = [100*Fraction(d)/Fraction(number(v[-1])) for d, v in zip(additions, eligible)]
            for unit, data in (("cm", additions), ("pct", ratios)):
                for stat in (min, median, max):
                    result[f"extra_{stat.__name__}_{unit}"] = (
                        "" if selection == "direct_with_minima" else show(stat(data)))
            yield result


def same_walls(sections):
    """Use a common denominator to isolate the increment from the two ashes."""
    for row, values in sections:
        if row["direct"] != "lower_limit" or row["four_beds"] != "plain":
            continue
        b, l, d, u = map(number, values)
        result = dict(section=row["section"])
        for label, added in (("lower", l), ("ashes", b+d), ("all_three", l+b+d)):
            result[label+"_cm"] = show(added)
            result[label+"_pct"] = show(100*Fraction(added)/Fraction(u))
        yield result


def classify(bearing):
    offset = (bearing+22.5) % 360
    return GROUPS[0 if offset < 90 else 1 if offset < 180 else 2]


def boundary_km(bearing, distance_km):
    """Distance to the closest sector ray in the local equidistant plane."""
    def gap(edge):
        delta = radians(bearing-edge)
        return distance_km*(abs(sin(delta)) if cos(delta) > 0 else 1)
    return min(map(gap, (-22.5, 67.5, 157.5)))


def locate(marker, prefix=""):
    lon, lat = (float(marker[prefix+k]) for k in ("longitude", "latitude"))
    azimuth, _, metres = GEOD.inv(*ORIGIN, lon, lat)
    return azimuth % 360, metres/1000


def directional(sections):
    origins = json.loads((inventory.MAZAMA/"young1990-georeferencing.json").read_text())
    if tuple(origins["alternate_origin_lon_lat"]["catalogue_vent"]) != ORIGIN:
        raise ValueError("Unexpected reference point")
    markers = inventory.index(inventory.rows(MARKERS), "evidence_id")
    for row, values in sections:
        if row["direct"] != "lower_limit" or row["pumices"] not in ("plain", "minimum"):
            continue
        mark = markers[row["section"]]
        az, distance = locate(mark)
        other, _ = locate(mark, "upper_kirk_anchor_")
        radius = float(mark["alternate_registration_max_displacement_km"])
        gap = boundary_km(az, distance)
        secure = gap > radius
        pct = 100*Fraction(number(values[1]))/Fraction(number(values[-1]))
        out = dict(section=row["section"], status=row["pumices"], bearing_deg=f"{az:.3f}",
                   distance_km=f"{distance:.3f}", baseline=classify(az), anchor=classify(other),
                   boundary_km=f"{gap:.3f}", shift_km=f"{radius:.3f}",
                   interior=classify(az) if secure else "edge",
                   extra_pct=show(pct) if row["pumices"] == "plain" else "",
                   extra_ge_25pct=row["extra_ge_25pct"])
        yield out, values[1::2]


def groups(sites):
    for method in ("baseline", "anchor", "interior"):
        for group in GROUPS + ("edge",):
            members = [(r, v) for r, v in sites if r[method] == group]
            if not members:
                continue
            plain = [(number(l), number(u)) for r, (l, u) in members if r["status"] == "plain"]
            status = [r["extra_ge_25pct"] for r, _ in members]
            yield dict(method=method, group=group, plain=len(plain),
                       plain_ge_25pct=sum(4*l >= u for l, u in plain),
                       median_extra_cm=show(median(l for l, _ in plain)) if plain else "",
                       median_extra_pct=show(median(100*Fraction(l)/Fraction(u)
                                                    for l, u in plain)) if plain else "",
                       including_minima=len(members), ge_25pct_min=status.count("yes"),
                       ge_25pct_max=len(members)-status.count("no"))


def matches(sites):
    """Nearest radius in the opposite group. Retain non-matches and reused partners."""
    eligible = [(row, v) for row, v in sites
                if row["status"] == "plain" and row["interior"] in ("NNE", "ESE")]
    for row, (l, u) in eligible:
        distance = Fraction(row["distance_km"])

        def key(site):
            partner = site[0]
            r = Fraction(partner["distance_km"])
            # Minimizing this ratio also minimizes absolute log distance.
            return max(r/distance, distance/r), partner["section"]

        other = min((s for s in eligible if s[0]["interior"] != row["interior"]), key=key)
        ratio, partner = key(other)
        lp, up = other[1]
        difference = 100*(Fraction(number(l))/Fraction(number(u))-Fraction(number(lp))/Fraction(number(up)))
        if row["interior"] == "NNE":
            difference = -difference
        yield dict(query_group=row["interior"], query=row["section"], partner=partner,
                   radius_ratio=show(ratio), within_10pct=int(ratio <= Fraction(11, 10)),
                   ese_minus_nne_pp=show(difference))


def field_check(reported):
    """Inspect cell identities and support without moving material between walls."""
    with ZipFile(B20) as book:
        old = dict(sheet_rows(book, "Sheet1"))
    with ZipFile(B24) as book:
        new = dict(sheet_rows(book, "Table S1 - Sample information"))
    obs = inventory.index(reported, "EvidenceID")
    for n, fragment, limit in ((33, "first is 1mm, second is 2cm", 2),
                               (58, "56cm of Mazama fall with 8cm", 44),
                               (84, "lower 4.9cm", 4.9), (115, "primary ashfall (1cm)", 1)):
        source = old[n]
        target = obs[f"B2020-{int(source['A']):03d}"]
        if (target["Site"] != source["B"] or fragment not in source["O"]
                or target["Kind"] != "lower_limit" or float(target["Limit_cm"]) != limit):
            raise ValueError(f"Check 2020 Sheet1 row {n}")
    for n, field_id, wording in ((5, "061", "44cm of UPU"), (8, "064", "divider ash"),
                                 (9, "065", "12cm of lower pumice"),
                                 (12, "086", "augered base"), (13, "087", "augered base"),
                                 (14, "088", "35-40cm of UPU")):
        sample = new[n]
        target = obs["B2020-046" if n < 12 else "B2024-UKR"]
        if (sample["D"] != "MZ18"+field_id or wording not in sample["G"]
                or sample["F"] != target["Site"]
                or float(sample["B"]) != float(target["Lat"])
                or float(sample["C"]) != float(target["Lon"])):
            raise ValueError(f"Check 2024 Table S1 row {n}")
    if (float(obs["B2024-UKR"]["Limit_cm"]) != 35 or
            obs["B2024-UKR"]["Kind"] != "lower_limit" or "20cm of reworked" not in new[14]["G"]):
        raise ValueError("Upper Kirk Road support changed")
    mb = old[58]
    if (float(mb["D"]) != float(new[5]["B"]) or float(mb["E"]) != float(new[5]["C"])
            or int(mb["G"]) != 64):
        raise ValueError("Check the historical Mount Bachelor tie")
    return obs, new


def links(sections, reported):
    obs, new = field_check(reported)
    marks = inventory.index(inventory.rows(MARKERS), "evidence_id")
    for row, (_, l, _, u) in sections:
        if not row["related"]:
            continue
        target = obs[row["related"]]
        mark = marks[row["section"]]
        out = dict(section=row["section"], linked=row["related"])
        for name, prefix in (("registered", ""), ("anchor", "upper_kirk_anchor_")):
            position = (float(mark[prefix+"longitude"]), float(mark[prefix+"latitude"]))
            _, _, metres = GEOD.inv(*position, float(target["Lon"]), float(target["Lat"]))
            out[name+"_km"] = f"{metres/1000:.3f}"
        # The later UKR records measure U but do not give an independent L thickness.
        mb = row["related"] == "B2020-046"
        ulo, uhi = map(Decimal, re.match(r"(\d+)-(\d+)cm", new[14]["G"]).groups())
        if mb:
            ulo = uhi = Decimal(new[5]["G"].split("cm")[0])
        out["later_minus_young_U_min_cm"] = show(ulo-number(u))
        out["later_minus_young_U_max_cm"] = show(uhi-number(u))
        out["later_minus_young_L_cm"] = show(Decimal(new[9]["G"].split("cm")[0])-number(l)) if mb else ""
        yield out


def bulk_fraction(high, endmember, yield_ratio):
    """Two pure sources, zero high markers in the Plinian source.

    yield_ratio is recovered, counted grains per unit volume of deposited
    co-ignimbrite ash divided by the corresponding Plinian quantity.
    """
    if not 0 <= high <= endmember <= 1 or endmember == 0 or yield_ratio <= 0:
        raise ValueError("Check measured proportion, control and relative grain yield")
    return high/(high+yield_ratio*(endmember-high))


def mixing():
    # Young (1990), pp. 128 and 302–303. Summaries concern the same evidence.
    # Never input the inferred share to the thickness ledger.
    for label, observed in (("Vowell", 30), ("Bugaboo", 28), ("Calgary", 20), ("Glacier_Park", 24),
                            ("body", 21), ("appendix", 25), ("equal_panels", Fraction(102, 4))):
        for control in (35, 40):
            row = dict(summary=label, assumed_high_endmember_pct=control)
            for name, factor in (("half", Fraction(1, 2)), ("equal", 1), ("double", 2)):
                value = bulk_fraction(Fraction(observed, 100), Fraction(control, 100), factor)
                row[f"conditional_pct_yield_{name}"] = show(100*value)
            yield row


def save(name, rows, destination):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8")
    if destination is None:
        if (STUDY / name).read_bytes() != payload:
            raise ValueError(f"Different diagnostic result in {name}")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / name).write_bytes(payload)
    print(name, len(rows))


def run(destination=None):
    verify_inputs()
    reported = inventory.rows(REPORTED)
    if destination is None:
        companion = inventory.DATA / "inputs/mazama-phases.csv"
        if inventory.phase_bytes(list(phase_rows(reported))) != companion.read_bytes():
            raise ValueError("Reconcile the Mazama field register")
    sections = list(read_sections(reported))
    save("sections.csv", [row for row, _ in sections], destination)
    save("sensitivity.csv", list(summarize(sections)), destination)
    save("same-walls.csv", list(same_walls(sections)), destination)
    sites = list(directional(sections))
    save("directions.csv", [row for row, _ in sites], destination)
    save("groups.csv", list(groups(sites)), destination)
    save("matches.csv", list(matches(sites)), destination)
    save("links.csv", list(links(sections, reported)), destination)
    save("mixing.csv", list(mixing()), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", action="store_true")
    run(parser.parse_args().output)
