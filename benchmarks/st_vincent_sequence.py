"""Audit possible totals for the 2021 St Vincent tephra sequence.

Keep the original arithmetic checks separate from the registered decisions.
Replay the adopted totals and early-unit minima without fitting a field.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import st_vincent_airfall as early, st_vincent_evidence as field, st_vincent_panels as maps
from benchmarks.european_airfall import COLUMNS
from benchmarks.phase_sources import index, phase_bytes, phase_row
from benchmarks.st_vincent_sources import (
    AUDIT, ROOT, SLUG, SRC, csv_rows, json_bytes, manifest, upstream,
)
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.fitting import fitting_bytes


DEST = AUDIT / "sequence"
PANELS = "abcde"
# Subsequent joint review of both editions. These guards apply to the
# supplementary crosswalk only. Preserve the historical transcript unchanged.
REVIEW_HOLD = {"S18": "be", "S19": "e", "S56": "be"}
SOURCES = (SRC / "cole-figure10.csv", SRC / "constantinescu-s1.csv", AUDIT / "panel-matches.csv",
           AUDIT / "registration.csv", AUDIT / "survey-overlap.csv", AUDIT / "section-comparison.csv",
           AUDIT / "u1/localities.csv", AUDIT / "u2/localities.csv")
IMAGES = {
    "esp21-pearl.pdf": (437244, 221921, "9473d3a84d2628873ca863652ba9ff627af3f31edbf2e532002e3b32ba43c612"),
    "seq21-uea.pdf": (726789, 802268, "a54433a5fd69dfce6b0834d884d6e6b808f15eac2ca30a331742a1650aaf90ec"),
}


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_photos(cache, fetch=False):
    # Locators into the original PDFs. Neither photograph enters the repository.
    data = upstream(cache, {"map"}, fetch=fetch)
    for name, (start, size, expected) in IMAGES.items():
        raw = data[name][start:start+size]
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Different photo bytes in {name}")
        if name == "esp21-pearl.pdf":
            check_ticks(raw)


def group_labels(marks):
    """Retain every candidate, including the seven extras in panels d and e."""
    groups = defaultdict(dict)
    for row in marks:
        name = re.fullmatch(r"C10([abcde])-(S\d\d|X[A-J]|CP|NC)", row["mark"])
        if not name:
            raise ValueError(f"Unexpected mark {row['mark']}")
        letter, tag = name.groups()
        if letter in groups[tag]:
            raise ValueError(f"Duplicate mark {row['mark']}")
        groups[tag][letter] = row
    for tag, group in groups.items():
        expected = "de" if tag.startswith("X") and tag >= "XD" else PANELS
        if sorted(group) != list(expected) or len({r["possible_S1"] for r in group.values()}) != 1:
            raise ValueError(f"Mismatched panels for {tag}")
    return groups


def number(row, tentative=False):
    """A printed zero is a numeral for the arithmetic check only."""
    if row is None or row["status"] not in (("clear", "tentative") if tentative else ("clear",)):
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\??", row["reread_mm"])
    if not match or ("?" in row["reread_mm"] and row["status"] == "clear"):
        raise ValueError(f"Invalid numerical reading {row}")
    return Decimal(match.group(1))


def closure(group, tentative=False, owner=None, omitted=""):
    """Return arithmetic diagnostics, never invent zeros for missing labels.

    A single ambiguous d label '2' sits between S1-8 and S1-28. Allocate it
    to at most one candidate and only in an explicit tentative check.
    """
    if owner not in (None, "S08", "S28"):
        raise ValueError("Unrecognized owner for the shared 2")
    tag = group["e"]["mark"][5:]
    values = {k: number(group.get(k), tentative) for k in PANELS}
    for k in omitted:
        values[k] = None
    if tag in {"S08", "S28"} and tag != owner:
        values["d"] = None
    components = [v for k, v in values.items() if k != "e" and v is not None]
    total = values["e"]
    delta = None if total is None or not components else total - sum(components)
    complete = len(components) == 4 and total is not None
    # A deliberately permissive thought experiment: allow ±0.5 mm per
    # printed label, even for a decimal or zero. No measurement error model.
    margin = Decimal(len(components)+1)/2
    return dict(labels="".join(k for k, v in values.items() if v is not None),
                unresolved_zero="".join(k for k, v in values.items() if v == 0),
                complete=complete,
                e_minus_read_mm="" if delta is None else str(delta),
                excess_beyond_rounding=delta is not None and delta < -margin,
                deficit_beyond_rounding=complete and delta > margin)


def map_rows(groups, placements, checks):
    """Keep the map tie, matched geometry and numeral identification separate."""
    max_error = {}
    for letter in PANELS:
        max_error[letter] = max(Decimal(r["offset_m"]) for r in checks
                                if r["figure"] == "C10"+letter and r["role"] == "check")
    result = []
    for tag, group in groups.items():
        e = group["e"]
        anchor = placements[e["mark"]]
        flags = {}
        for k, r in group.items():
            m = placements[r["mark"]]
            if (m["map_mm"], m["possible_S1"]) != (r["reread_mm"], r["possible_S1"]):
                raise ValueError(f"Conflicting source and placement rows for {r['mark']}")
            if not tag.startswith("S"):
                continue
            gap = Decimal(m["next_m"])-Decimal(m["nearest_m"])
            # If a target moved up to that panel's largest held-out residual,
            # each distance could change by that amount. Not a confidence set.
            flags[k] = (m["nearest_S1"] == r["possible_S1"] and gap > 2*max_error[k])
        omit = REVIEW_HOLD.get(tag, "")
        strict, broad = closure(group, omitted=omit), closure(group, tentative=True, omitted=omit)
        row = dict(group=tag, possible_S1=e["possible_S1"], e_map_E_m=anchor["map_E_m"],
                   e_map_N_m=anchor["map_N_m"], e_offset_m=anchor["paired_distance_m"],
                   e_nearest=anchor["nearest_S1"], e_second_m=anchor["next_m"],
                   e_in_hull=anchor["within_control_hull"], held_panels=omit,
                   stable_nearest_panels="".join(k for k in PANELS if flags.get(k)))
        for k in PANELS:
            row[k+"_mm"] = group.get(k, {}).get("reread_mm", "")
            row[k+"_status"] = group.get(k, {}).get("status", "no candidate")
        for label, case in (("clear", strict), ("inclusive", broad)):
            row.update({f"{label}_{k}": v for k, v in case.items()})
        result.append(row)
    return result


def summaries(rows):
    summary = dict(e_status=dict(Counter(r["e_status"] for r in rows)),
                   e_clear_stable=[r["group"] for r in rows
                                   if "e" in r["stable_nearest_panels"] and r["e_status"] == "clear"])
    for mode in ("clear", "inclusive"):
        full = [r for r in rows if r[mode+"_complete"]]
        def groups(items):
            return [r["group"] for r in items]
        summary[mode] = {
            "complete": groups(full),
            "complete_all_positive": groups(r for r in full if not r[mode+"_unresolved_zero"]),
            "equal": groups(r for r in full if Decimal(r[mode+"_e_minus_read_mm"]) == 0),
            "excess_beyond_rounding": groups(r for r in full if r[mode+"_excess_beyond_rounding"]),
            "deficit_beyond_rounding": groups(r for r in full if r[mode+"_deficit_beyond_rounding"]),
            "incomplete_excess_beyond_rounding": groups(
                r for r in rows if not r[mode+"_complete"] and r[mode+"_excess_beyond_rounding"]),
        }
    return summary


def as_mm(cm):
    return Decimal(cm)*10 if cm not in ("", "-", "N/A") and Decimal(cm) > 0 else None


def station_rows(groups, overlap, drawings):
    """Index every S1 record, including co-located candidates and unplaced sites."""
    tags, context = {}, defaultdict(list)
    for tag, group in groups.items():
        for num in group["e"]["possible_S1"].split("+"):
            if not num:
                continue
            if num in tags:
                raise ValueError(f"Repeated possible station {num}")
            tags[num] = tag
    for r in drawings:
        context[r["possible_S1"]].append(r["section"])
        if r["other_S1"]:
            context[r["other_S1"]].append(r["section"]+"?")
    context["49"].append("Constantinescu-Fig2?")
    for r in overlap:
        # Retain near comparisons including the cluster at Jacob's Well,
        # independent of whether an alias entered the early-unit crosswalk.
        for who, distance in (("nearest_S1", "separation_m"), ("next_S1", "next_m")):
            if r[who] and Decimal(r[distance]) <= 100:
                context[r[who]].append(("Frey-" if r["work"] == "Frey S1" else "") + r["id"])
    sites = []
    for unit in ("u1", "u2"):
        source = records(AUDIT/unit/"localities.csv")
        sites.append({r["sample"]: r for r in source if re.fullmatch(r"\d+\**", r["sample"])})
    rows = []
    for i, s in enumerate(records(SRC/"constantinescu-s1.csv"), 1):
        key = str(i)
        sample = s["sample"]
        first, second = (src[sample] for src in sites)
        if key != sample.rstrip("*") or any(
            (s["E_m"], s["N_m"]) != (r["E_m"], r["N_m"]) for r in (first, second)
        ):
            raise ValueError("Early ledger and S1 coordinates differ")
        tag = tags.get(key, "")
        e = groups[tag]["e"] if tag else None
        single = tag.startswith("S")
        total = number(e, tentative=True) if single and "e" not in REVIEW_HOLD.get(tag, "") else None
        row = dict(sample=sample, E_m=s["E_m"], N_m=s["N_m"], PEST_km=first["distance_km"],
                   table_U1_cm=s["U1_cm"], table_U2_cm=s["U2_cm"],
                   U1_type=first["source_class"], U2_type=second["source_class"],
                   kept_U1_cm=first["value_cm"], kept_U2_cm=second["value_cm"],
                   map_group=tag, e_status=e["status"] if e else "no assigned mark",
                   e_held="e" in REVIEW_HOLD.get(tag, ""),
                   e_single_mm=e["reread_mm"] if single else "",
                   nearby_context=" ".join(context[key]))
        for mode, cm in (("table", (s["U1_cm"], s["U2_cm"])), ("kept", (first["value_cm"], second["value_cm"]))):
            a, b = map(as_mm, cm)
            row[mode+"_e_minus_both_mm"] = "" if None in (a, b, total) else str(total-a-b)
        rows.append(row)
    if len(rows) != 79:
        raise ValueError("Expected 79 S1 records")
    return rows


def shared_label(groups):
    """The 2 in panel d can occur at either candidate or at neither."""
    subset = {k: groups[k] for k in ("S08", "S28")}
    if any(number(g["d"], True) != 2 or g["d"]["status"] != "tentative" for g in subset.values()):
        raise ValueError("Revisit the d-panel ambiguity")
    return {owner or "unassigned": {s: closure(g, True, owner) for s, g in subset.items()}
            for owner in (None, "S08", "S28")}


def exchanges(groups):
    """Enumerate both readings at touching station pairs without reusing a label."""
    rows = []
    for left, right in (("S07", "S27"), ("S11", "S16"), ("S23", "S24")):
        a, b = groups[left], groups[right]
        varying = [k for k in PANELS if number(a[k], True) != number(b[k], True)]
        for mask in product((False, True), repeat=len(varying)):
            swapped = "".join(k for k, take in zip(varying, mask, strict=True) if take)
            row = dict(left=left, right=right, swap_panels=swapped or "none")
            for key, main, other in (("left", a, b), ("right", b, a)):
                mixed = {k: (other if k in swapped else main)[k] for k in PANELS}
                result = closure(mixed, tentative=True)
                row[key+"_letters"] = result["labels"]
                row[key+"_e_minus_read_mm"] = result["e_minus_read_mm"]
                row[key+"_rounding_conflict"] = result["excess_beyond_rounding"] or result["deficit_beyond_rounding"]
            rows.append(row)
    return rows


def site_totals(overlap, groups):
    """Collapse multiple subsamples and distinguish units from deposits."""
    totals = defaultdict(list)
    units = defaultdict(list)
    for r in overlap:
        if r["work"] == "Frey S1" and as_mm(r["reported_total_cm"]) is not None:
            totals[r["site"]].append(r)
        if r["work"] == "Horwell Table 1" and r["reported_unit_mm"]:
            if r["site"] != "Richmond Vale Academy" or r["collected"] != "2021-04-26":
                raise ValueError("Unexpected Horwell unit depth")
            units[r["phase"]].append(r)
    result = {}
    for name, rows in totals.items():
        # A common total can be attached to many specimens at one site.
        identity = {(r["longitude"], r["latitude"], r["reported_total_cm"], r["nearest_S1"]) for r in rows}
        if len(identity) != 1:
            raise ValueError(f"Discordant Frey data at {name}")
        (lon, lat, total_cm, near), = identity
        m = groups.get(f"S{int(near):02d}", {}).get("e")
        result[name] = dict(samples=[r["sample"] for r in rows],
                            phases=sorted({r["phase"] for r in rows}),
                            lon=lon, lat=lat, total_mm=str(as_mm(total_cm)),
                            nearest_S1=near, e_single_mm=m["reread_mm"] if m else "")
    phases = {}
    for phase, rows in sorted(units.items()):
        values = {r["reported_unit_mm"] for r in rows}
        if len(values) != 1:
            raise ValueError("Inconsistent reported thickness within one phase")
        value, = values
        phases[phase] = dict(samples=[r["sample"] for r in rows], unit_mm=value)
    return dict(frey_totals=result, richmond_table=dict(phases=phases,
                subtotal_mm=str(sum(Decimal(x["unit_mm"]) for x in phases.values()))))


# Approximate visual anchors near the visible right-hand metric graduations
# and left-hand inch graduations of Constantinescu Fig 2. Exclude the foot.
TAPE = {"mm": (609, range(-34, -3), [593, 527, 461, 395, 327, 258, 190, 121, 51]),
        "inch": (527, range(3, 39), [554, 388, 215, 40])}


def check_ticks(jpeg):
    """Compare visual picks to dark lines at the two scale edges."""
    from io import BytesIO
    from PIL import Image

    with Image.open(BytesIO(jpeg)) as im:
        if im.size != (1424, 801):
            raise ValueError("Unexpected scale photograph dimensions")
        light = im.convert("L")
    for origin, dx, anchors in TAPE.values():
        def score(y):
            x = round(origin + .061*(720-y))
            return sum(light.getpixel((x+i, y)) for i in dx)
        for y in anchors:
            if abs(y-min(range(y-5, y+6), key=score)) > 1:
                raise ValueError("Reinspect the tape graduations")


def calibration(d, y, projective):
    """Fit y = (a + b*d) / (1 + c*d) along the tape."""
    design = np.column_stack((np.ones_like(d), d, -d*y))
    if projective:
        a, b, c = np.linalg.lstsq(design, y, rcond=None)[0]
    else:
        a, b = np.linalg.lstsq(design[:, :2], y, rcond=None)[0]
        c = 0.
    if b >= a*c or 1.+c*110. <= 0.:
        raise ValueError("Invalid tape geometry")
    return lambda t: (a+b*t)/(1.+c*t), lambda p: (p-a)/(b-c*p)


def tape():
    """Visual scale check with two choices of upper contact and camera geometry."""
    d = np.arange(20., 101., 10.)
    y = np.array(TAPE["mm"][2])
    inches = np.arange(1., 5.)
    y2 = np.array(TAPE["inch"][2])
    base, surface, below = [700, 715], [39, 56], [76, 89]
    result = dict(metric_mm=d.astype(int).tolist(), y_metric_px=y.tolist(), inches=inches.astype(int).tolist(),
                  y_inch_px=y2.tolist(), base_px=base, surface_px=surface, below_blanket_px=below)
    for key in ("affine", "projective"):
        curve = key == "projective"
        estimate, inverse = calibration(d, y, curve)
        errors = []
        for i, value in enumerate(d):
            omit, _ = calibration(np.delete(d, i), np.delete(y, i), curve)
            errors.append(abs(omit(value)-y[i]))
        def thick(bounds):
            values = [inverse(top)-inverse(bottom) for top in bounds for bottom in base]
            return [round(float(v), 1) for v in (min(values), max(values))]
        result[key] = dict(max_residual_px=round(float(max(abs(estimate(d)-y))), 2),
                           max_delete_one_px=round(float(max(errors)), 2),
                           max_inches_px=round(float(max(abs(estimate(inches*25.4)-y2))), 2),
                           foot_y_px=round(float(estimate(0)), 1),
                           including_blanket_mm=thick(surface), excluding_blanket_mm=thick(below))
    return result


def build():
    marks = records(SRC/"cole-figure10.csv")
    groups = group_labels(marks)
    placements = {r["mark"]: r for r in records(AUDIT/"panel-matches.csv")}
    mapped = map_rows(groups, placements, records(AUDIT/"registration.csv"))
    overlap = records(AUDIT/"survey-overlap.csv")
    sites = station_rows(groups, overlap, records(AUDIT/"section-comparison.csv"))
    stats = dict(input_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in SOURCES},
                 n_marks=len(marks), n_groups=len(mapped), n_stations=len(sites), arithmetic=summaries(mapped),
                 shared_2_mm=shared_label(groups), context=site_totals(overlap, groups),
                 scale_check=tape())
    return {"panels.csv": csv_rows(mapped), "stations.csv": csv_rows(sites),
            "exchanges.csv": csv_rows(exchanges(groups)), "checks.json": json_bytes(stats)}


# Freeze the selections in AIRFALL.md independently of the adopted CSVs.
MAP_TOTALS = {1, 2, 5, 6, 8, 9, 20, 21, 25, 28, 31, 33, 35, 38, 40, 41, 49, 51, 55, 68}
CAPTIONS = {37: ("3e", "3.8", "C2-37"), 62: ("3c", "30", "C2-602")}
FREY = {11: ("row 12", ["12"]), 15: ("rows 7, 8, 13 and 18", ["7", "8", "13", "18"])}


def principal_rows(ledger):
    """Check every adoption, including unused components, then rebuild the reported rows."""
    stations = records(DEST / "stations.csv")
    groups = group_labels(records(SRC / "cole-figure10.csv"))
    overlap = records(AUDIT / "survey-overlap.csv")
    xa = next(r for r in records(AUDIT / "panel-matches.csv") if r["mark"] == "C10e-XA")
    if xa["possible_S1"] or xa["within_control_hull"] != "yes" or float(xa["nearest_m"]) <= 1000:
        raise ValueError("Revisit the distinct western station XA")
    # XA uses the panel-e register at its published 0.1 m resolution.
    stations.append(dict(sample="", map_group="XA", e_single_mm=xa["map_mm"],
                         E_m=xa["map_E_m"], N_m=xa["map_N_m"], kept_U1_cm="", kept_U2_cm=""))
    vent = [f"{v:.9f}" for v in field.ORIGIN]
    results = []
    for s, row in zip(stations, ledger, strict=True):
        sample, tag = s["sample"], s["map_group"]
        i = int(sample.rstrip("*")) if sample else None
        key = f"SVG-{i:02d}" if i else "SVG-XA"
        name = early.site(i) if i else "Western inland mark · XA"
        lon, lat = (f"{x:.8f}" for x in maps.LL.transform(float(s["E_m"]), float(s["N_m"])))
        held = i in field.PAIRS or i in (73, 78, 79)
        if i in field.PAIRS and row["decision"] != f"Possible repeat of {field.PAIRS[i]}.":
            raise ValueError(f"Wrong possible repeat at {key}")
        parts = {}
        for unit in ("U1", "U2"):
            raw = s.get(f"table_{unit}_cm", "")
            cm = raw if not held and as_mm(raw) is not None else ""
            if i == 28 and unit == "U1":
                cm = str(number(groups[tag]["a"]) / 10)
            if s[f"kept_{unit}_cm"] != cm:
                raise ValueError(f"Different early component at {key} {unit}")
            if cm:
                parts[unit] = Decimal(cm)
        subtotal = sum(parts.values(), Decimal(0))
        kind = "measurement"
        if i in MAP_TOTALS or i is None:
            mark = groups[tag]["e"]
            mm = number(mark, tentative=i in (2, 49, None))
            if mm is None or mark["possible_S1"] != (str(i) if i else ""):
                raise ValueError(f"Unresolved map total at {key}")
            value = mm / 10
            ref = f"Cole et al., Fig. 10e, C10e-{tag}, {mm} mm, doi:10.1144/SP539-2022-292"
        elif i in CAPTIONS:
            panel, cm, section = CAPTIONS[i]
            if section not in s["nearby_context"].split():
                raise ValueError(f"Missing section tie at {key}")
            value = Decimal(cm)
            ref = f"Cole et al., Fig. {panel} caption, {cm} cm, doi:10.1144/SP539-2022-292"
        elif i in FREY:
            label, ids = FREY[i]
            linked = [r for r in overlap if r["work"] == "Frey S1" and r["nearest_S1"] == str(i)]
            if [r["id"] for r in linked] != ids or {r["site"] for r in linked} != {early.NAMES[i]}:
                raise ValueError(f"Different Frey locality at {key}")
            value, = {Decimal(r["reported_total_cm"]) for r in linked}
            ref = f"Frey et al., Table S1, {label}, doi:10.6084/m9.figshare.23179831.v1"
        else:
            kind, value = ("held", None) if held else ("lower_limit", subtotal)
            units = "U1 and U2" if held else "+".join(parts)
            ref = f"Constantinescu et al., Table S1, sample {sample}, {units}, doi:10.6084/m9.figshare.23507363.v1"
        depth = "" if held else format(value.normalize(), "f")
        copied = ("sample", "kept_U1_cm", "kept_U2_cm", "map_group", "e_single_mm")
        expected = dict(id=key, site=name, longitude=lon, latitude=lat, reference=ref,
                        kind=kind, value_cm=depth, **{k: s[k] for k in copied})
        if not row["decision"] or any(row[k] != v for k, v in expected.items()):
            raise ValueError(f"Different sequence decision at {key}")
        if not held:
            if value <= 0 or value < subtotal:
                raise ValueError(f"Impossible total at {key}")
            measured = kind == "measurement"
            values = [key, name, lon, lat, depth if measured else "", *vent, kind,
                      "" if measured else depth, "", "", ref]
            results.append(dict(zip(COLUMNS, values, strict=True)))
    return results


def phase_records(ledger):
    """Resolve the component survey once, without resampling the overlapping total."""
    vent = tuple(f"{v:.9f}" for v in field.ORIGIN)
    early_rows = {k: index(records(AUDIT / k.lower() / "localities.csv"), "id")
                  for k in ("U1", "U2")}
    panels = index(records(DEST / "panels.csv"), "group")
    groups = group_labels(records(SRC / "cole-figure10.csv"))
    # Explicit ties after reading the sections, label conflicts and registration errors.
    late = {2, 3, 5, 6, 9, 10, 12, 13, 14, 15, 20, 21, 28, 30, 33, 35, 38, 51}
    for row in ledger:
        section = row["id"]
        position = (section, row["site"], row["longitude"], row["latitude"], vent)
        if section == "SVG-XA":
            yield phase_row(section, *position, "undifferentiated", row["value_cm"],
                            row["reference"] + ", tentative", scope="phase_subset", attribution="unknown")
            continue
        sample = int(row["sample"].rstrip("*"))
        for unit, source in early_rows.items():
            cm = row[f"kept_{unit}_cm"]
            if cm:
                key = early.evidence_id(unit, sample)
                original = source[key]
                if ((cm, row["longitude"], row["latitude"]) !=
                        (original["value_cm"], original["longitude"], original["latitude"])):
                    raise ValueError(f"Reconcile early reading at {key}")
                yield phase_row(key, *position, unit, cm, original["reference"])
        if sample not in late:
            continue
        tag = row["map_group"]
        for letter, unit in (("c", "U3"), ("d", "U4_7")):
            mark = groups[tag][letter]
            mm = number(mark)
            if not mm:
                continue
            if (mark["possible_S1"] != str(sample) or letter not in panels[tag]["stable_nearest_panels"]
                    or letter in panels[tag]["held_panels"]):
                raise ValueError(f"Check the plotted station for {mark['mark']}")
            ref = (f"{early.COLE}, Fig. 10{letter} {mark['mark']}, {mm} mm at S1 {sample}"
                   + (" (combined U4–7)" if letter == "d" else ""))
            yield phase_row(mark["mark"], *position, unit, str(mm / 10), ref,
                            scope="phase_subset" if letter == "d" else "single_phase")

    # A rolling 24 hours intersects parts of several units. Locality proxies only.
    for place, lon, lat, landmark, mm, high in (
        ("Colonaire", "-61.11783", "13.23763", "Colonarie Police Station", 1, None),
        ("Rabacca", "-61.11724", "13.30099", "Rabacca Bridge", 10, 15),
    ):
        key = f"SRC-0410-{place}"
        literal = f"{mm}–{high}" if high else f"<{mm}"
        ref = (f"UWI-SRC, La Soufrière Eruption Scientific Update, 10 April 2021, "
               f"18:00 AST, item 5, {literal} mm in preceding 24 h. {landmark} proxy")
        yield phase_row(key, key, f"{place} · locality proxy", lon, lat, vent, "Apr09_10_24h",
                        str(mm / 10), ref, scope="phase_subset", attribution="unknown",
                        kind="interval" if high else "upper_limit", upper=str(high / 10) if high else None)


def verify_principal(write=False):
    """Replay the public extracts, registered source and fitting files, and signed evidence."""
    for name, content in (field.build() | maps.build()).items():
        if (AUDIT / name).read_bytes() != content:
            raise ValueError(f"Different source comparison: {name}")
    case, = [r for r in datasets() if r["slug"] == SLUG]
    reported = ROOT / "data" / case["reported_file"]
    ledger = records(AUDIT / "localities.csv")
    rows = principal_rows(ledger)
    # Cole Fig. 10e verifies these co-logged stacks, including U1 + U2 at S1 55.
    whole = {f"SVG-{n:02d}" for n in (6, 9, 21, 33, 38, 51, 55, 68)}
    partial = {r["EvidenceID"] for r in rows if r["Kind"] == "lower_limit"}
    beds = list(phase_records(ledger))
    partial.update(r["SectionID"] for r in beds if r["Phases"] == "Apr09_10_24h")
    # Measured components fall short of the independent survey total.
    partial.update(f"SVG-{n:02d}" for n in (1, 2, 5, 8, 11, 15, 20, 25, 28, 31, 35, 37, 40, 41, 49, 62))
    partial.add("SVG-XA")
    phases = phase_bytes(beds, complete=whole, partial=partial)
    phase_path = ROOT / "data" / case["phases_file"]
    if write:
        phase_path.write_bytes(phases)
    elif phase_path.read_bytes() != phases:
        raise ValueError("Different St Vincent phase register")
    if reported.read_bytes() != csv_rows(rows) or case["path"].read_bytes() != fitting_bytes(reported):
        raise ValueError("Different registered St Vincent sequence observations")
    inventory = json.loads((ROOT / "data" / case["archive_evidence"]).read_bytes())["sites"]
    archive = json.loads((AUDIT / "u2/archive-sites.json").read_bytes())["sites"]
    remaining = [r for r in archive if r["id"] not in ("SVG-U2-69", "SVG-U2-XA")]
    for item, old in zip(inventory, remaining, strict=True):
        old["id"] = old["id"].replace("SVG-U2-", "SVG-")
        if old["id"] == "SVG-73":
            old["reference"] = old["reference"].replace("U2,", "U1 and U2,")
            old["inspection"] = ("Reported U1 2.5 cm and U2 10 cm. No corresponding station in Fig. 1 "
                                 "or Cole Fig. 2. Possible ties to other stations would duplicate evidence.")
        if old != item:
            raise ValueError(f"Different archived evidence at {old['id']}")
    receipt = json.loads((ROOT / "data" / case["audit"]).read_bytes())
    names = ("localities.csv", "archive-sites.json", "sequence/stations.csv", "sequence/panels.csv")
    expected = dict(rows_reviewed=len(ledger), rows_fitted=len(rows), archive_records=len(inventory),
                    distinct_fitted_coordinates=len({(r["Lon"], r["Lat"]) for r in rows}),
                    reported_events=Counter(r["Kind"] for r in rows),
                    vent_lonlat=[round(v, 9) for v in field.ORIGIN],
                    fitting_sha256=sha256(case["path"].read_bytes()).hexdigest(),
                    phases_sha256=sha256(phases).hexdigest(),
                    audit_sha256={p: sha256((AUDIT / p).read_bytes()).hexdigest() for p in names},
                    source_sha256={r["file"]: r["sha256"] for r in manifest()
                                   if r["file"] in ("esp21.docx", "petro-tab.xlsx", "seq21-uea.pdf")})
    if (any(receipt[k] != v for k, v in expected.items()) or
            receipt["cases"][case["audit_case"]]["sha256"] != sha256(reported.read_bytes()).hexdigest()):
        raise ValueError("Different St Vincent sequence receipt")


def run(folder=DEST, write=False):
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    for name, content in build().items():
        path = folder / name
        if write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError(f"Different sequence evidence: {name}")
    if folder == DEST:
        verify_principal(write=write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--cache", type=Path, help="Existing cache of original PDFs outside the repository")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch and not args.cache:
        parser.error("Provide an external --cache with --fetch")
    if args.cache:
        verify_photos(args.cache, args.fetch)
    run(write=args.write)
    print("Checked map totals, station comparisons, photographic scale and registered sequence inputs")
