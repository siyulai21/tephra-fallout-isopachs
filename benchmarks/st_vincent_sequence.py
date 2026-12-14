"""Audit possible totals for the 2021 St Vincent tephra sequence.

This is an evidence crosswalk. No map or partial sum enters any fit. The
arithmetic tests condition on possible ties and preserve unresolved zeros.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

import numpy as np

from benchmarks.st_vincent_sources import (
    AUDIT, ROOT, SRC, csv_rows, json_bytes, upstream,
)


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


def run(folder=DEST, write=False):
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    for name, content in build().items():
        path = folder / name
        if write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError(f"Different sequence evidence: {name}")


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
    print("Checked map totals, station comparisons and photographic scale")
