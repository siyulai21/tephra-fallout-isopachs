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
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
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
    sections = list(read_sections(reported))
    save("sections.csv", [row for row, _ in sections], destination)
    save("sensitivity.csv", list(summarize(sections)), destination)
    sites = list(directional(sections))
    save("directions.csv", [row for row, _ in sites], destination)
    save("groups.csv", list(groups(sites)), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", action="store_true")
    run(parser.parse_args().output)
