"""Audit Tambora accounts and replay the phase observations from the field registers."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256

import numpy as np

from .phase_sources import index, phase_bytes, phase_row
from .tambora_archive import AUDIT, ROOT, SOURCE, VENT, digest, encode, rows, verify_inputs

COMPANION = ROOT / "data/inputs/tambora-phases.csv"
SC = "Sigurdsson & Carey (1989), doi:10.1007/BF01073515"
KCS = "Kandlbauer et al. (2013), doi:10.1007/s00445-013-0708-3, Table 1"


def plate_offsets(symbols, labels):
    """Test the labelled stations on the common F3 grid without fitting their own ties."""
    stations = index(symbols, "station")
    base = np.array([(r["F3_x"], r["F3_y"]) for r in symbols], dtype=float)
    offsets = {sid: dict.fromkeys(("offset_F1_px", "offset_F2_px", "offset_F4_px"), "")
               for sid in stations}
    for unit in ("F1", "F2", "F4"):
        x, y = unit + "_x", unit + "_y"
        # The Gambah triangle and obscured dots supply no alignment controls.
        clear = [i for i, r in enumerate(symbols) if r[x] and r[y] and r["station"] != "SC24"]
        for i, (sid, r) in enumerate(stations.items()):
            if (sid, unit) not in labels:
                continue
            controls = [j for j in clear if j != i]
            xy = np.array([(symbols[j][x], symbols[j][y], 1) for j in controls], dtype=float)
            transform = np.linalg.lstsq(xy, base[controls], rcond=None)[0]
            label = labels[sid, unit]
            point = (r[x], r[y]) if r[x] else (label["second_x"], label["second_y"])
            projected = np.array([*point, 1], dtype=float) @ transform
            distances = np.linalg.norm(base - projected, axis=1)
            # One 4 px symbol radius around the adopted mark. Reject competing marks.
            if distances[i] >= 4 or np.count_nonzero(distances < 4) != 1:
                raise ValueError(f"Recheck cross-plate station {sid} {unit}")
            dx, dy = projected - base[i]
            offsets[sid]["offset_" + unit + "_px"] = f"{dx:.2f} {dy:.2f}"
    return offsets


def plate_beds(locations):
    """Retain each printed fall once within its registered survey station."""
    labels = {}
    for r in rows(SOURCE / "phase-labels.csv"):
        station, unit = r["station"], r["unit"]
        if (station, unit) in labels or r["scale"] != ("mm" if unit in ("F1", "F3") else "cm"):
            raise ValueError(f"Check label and scale at {station} {unit}")
        labels[station, unit] = r
    offsets = plate_offsets(rows(SOURCE / "phase-symbols.csv"), labels)
    for station in rows(AUDIT / "sequence/phase-register.csv"):
        if not offsets.pop(station["id"]).items() <= station.items():
            raise ValueError(f"Check plate offsets at {station['id']}")
    if offsets:
        raise ValueError("Missing station in the plate register")
    for sid, loc in locations.items():
        if not sid.startswith("SC"):
            continue
        place = loc["site"], loc["longitude"], loc["latitude"], VENT
        if sid == "SC24":
            # Gambah, Fig. 2. Whole centimetres on the 60 cm scale. F3 repeats Fig. 8.
            contacts = (1041, 973, 826, 766, 400)
            for i, (base, top) in enumerate(zip(contacts, contacts[1:]), 1):
                cm = round((base - top) * 60 / (1043 - 207))
                ref = f"{SC}, Fig. 2 Gambah, F{i}, approximate log reading"
                if i == 3:
                    label = labels.pop((sid, "F3"))
                    if cm != Decimal(label["raw"]) / 10:
                        raise ValueError("Reconcile Gambah log with F3 plate")
                    ref += ". Fig. 8 shows 40 mm."
                yield phase_row(f"{sid}-F{i}", sid, *place, f"F{i}", cm, ref)
            continue
        for unit in ("F1", "F2", "F3", "F4"):
            label = labels.pop((sid, unit), None)
            if not label or label["raw"] == "0":
                continue
            raw, scale = label["raw"], label["scale"]
            cm = Decimal(raw.removeprefix("<")) / (10 if scale == "mm" else 1)
            key = f"{sid}-{unit}"
            ref = f"{SC}, Fig. {label['figure']}, {sid} {raw} {scale}"
            if label["alternatives"]:
                ref += f". Alternate dot(s) {label['alternatives']}."
            if key == "SC13-F4":
                ref += " Possible duplicate of Calabai, Table 3, 0–20 cm."
            yield phase_row(key, sid, *place, unit, cm, ref,
                            kind="upper_limit" if raw.startswith("<") else "measurement")
        if sid == "SC01":
            yield phase_row("SC01-F5", sid, *place, "F5", 20,
                            f"{SC}, p. 259, Tables 1–2, 3 + 17 cm. {KCS}, TB-145/144.")
    if labels:
        raise ValueError(f"Unreconciled map labels {list(labels)}")


def phase_observations():
    locations = index(rows(AUDIT / "sequence/localities.csv"), "id")
    beds = list(plate_beds(locations))
    for sid, loc in locations.items():
        if sid.startswith("SC") or sid == "GULLY":
            continue
        place = loc["site"], loc["longitude"], loc["latitude"], VENT
        if sid == "SWS2":
            # Wavy Ap base over C1–C4. Shared internal contacts rule out adding four ranges.
            beds.append(phase_row(sid, sid, *place, "F1+F2+F3+F4", 57 - 27,
                                  loc["reference"] + ". " + loc["decision"] + " Correlation by facies.",
                                  scope="phase_subset", kind="interval", upper=57 - 22,
                                  attribution="ambiguous"))
        elif sid.startswith("SU-"):
            units = "F1+F2+F3+F4" + ("+SU_F5" if sid == "SU-1B" else "")
            beds.append(phase_row(sid, sid, *place, units, loc["cm"], loc["reference"] + ". " + loc["decision"],
                                  scope="phase_subset", kind=loc["kind"]))
        else:
            beds.append(phase_row(sid, sid, *place, "undifferentiated", loc["cm"],
                                  loc["reference"] + ". " + loc["decision"], kind=loc["kind"],
                                  upper=loc["upper_cm"] or None, scope="undifferentiated_distal",
                                  attribution="unknown"))
    gully = locations["GULLY"]
    for row in rows(AUDIT / "trenches/beds.csv"):
        if row["section"] == "Gully":
            sid, site, unit = "GULLY", gully["site"], row["unit"].replace("-", "")
            cm = (Decimal(row["base_m"]) - Decimal(row["top_m"])) * 100
            ref = gully["reference"] + f", {row['top_m']}–{row['base_m']} m. Village proxy."
        elif row["section"] == "T7S1":
            sid, site, unit = "T7S1", "Tambora excavation T7S1", "T7S1_" + row["unit"]
            cm = row["reported_cm"]
            ref = ("Haribuana in Geria (2015), pp. 82, 86–93, Fig. 5.3, local bed " + row["unit"]
                   + ". Village proxy. Possible ponding. Do not pool with Gully.")
        else:
            raise ValueError(f"Unknown trench {row['section']}")
        beds.append(phase_row(f"{sid}-{row['unit']}", sid, site, gully["longitude"], gully["latitude"],
                              VENT, unit, cm, ref, attribution="ambiguous" if sid == "T7S1" else "certain"))
    # Independent reading near a named village. The historical mixed shore depth is unusable.
    village = next(r for r in rows(SOURCE / "KS2014-T1.csv") if r["location"] == "Sanggar")
    beds.append(phase_row("SANG-F6", "SANG-F6", "Near Sanggar", village["longitude"], village["latitude"],
                          VENT, "F6", 1, f"{SC}, p. 260, pumice above S-1. Kandlbauer & Sparks (2014), "
                          "Table 1 village proxy only. Section tie unknown."))
    for sid, lon, lat, cm, note in (
        ("TB141/142", "117.67", "-8.42", "20.5", "F4 and F5 samples, shared thickness. Possible SC10 overlap."),
        ("TB-080", "117.67", "-8.19", 11, "Distance conflict. Possible overlap on Moyo."),
        ("TB-093", "117.58", "-8.15", 15, "Shoreline uncertainty. Possible overlap on Moyo."),
        ("TB-108", "117.42", "-8.13", 13, "Shoreline uncertainty. Possible SC03 overlap."),
    ):
        pair = sid == "TB141/142"
        beds.append(phase_row(sid, sid, sid, lon, lat, VENT, "F4+F5" if pair else "undifferentiated", cm,
                              f"{KCS}, {sid}. Conditional land thickness. {note}",
                              scope="phase_subset" if pair else "undifferentiated_distal",
                              attribution="ambiguous" if pair else "unknown"))
    # Named falls in these sources cover only selected parts of the sequence.
    selected = {r["SectionID"] for r in beds if r["Phases"] != "undifferentiated"}
    selected.update({"MD98-2160", "GeoB10065-7"})
    local = {r["SectionID"] for r in beds if r["Kind"] != "lower_limit"} - selected
    return phase_bytes(beds, complete=local, partial=selected)


def checks():
    verify_inputs()
    for file, expected in (
        (SOURCE / "source-register.csv", "cc50c54f2ed0e5f90ed6b6f0301a198b78b5b11133be31b3f8c4ba37fd5af473"),
        (SOURCE / "historical.csv", "8f969b67ab207603746b8a3ee7b27d7569a9851f57294c5608943930f75a0d17"),
        (AUDIT / "decisions.csv", "fb45fe69a9609193597cd13c1d452666b9a6296fb5403e7fa1f2554d4be8acc3"),
    ):
        if digest(file) != expected:
            raise ValueError(f"Review changed historical evidence: {file.name}")
    return screen(rows(SOURCE / "historical.csv"), rows(AUDIT / "decisions.csv"))


def screen(records, decisions):
    sites = [r["location"] for r in rows(SOURCE / "KS2014-T1.csv")][1:]
    index = {r["source"]: r for r in rows(SOURCE / "source-register.csv")}
    if [r["location"] for r in decisions] != sites or len(set(sites)) != 37:
        raise ValueError("One review per Table 1 locality in printed order is required")
    by_key = {r["id"]: r for r in records}
    if len(by_key) != len(records) or list(by_key) != [f"H{i:02d}" for i in range(1, 43)]:
        raise ValueError("Unexpected reading identifiers")
    picked = {}
    for d in decisions:
        ref = d["primary_reading"]
        valid = {
            "point_lead": {"depth", "approximate"},
            "range_lead": {"range"},
            "upper_lead": {"relative_upper"},
        }
        if bool(ref) != (d["treatment"] in valid) or not d["rationale"]:
            raise ValueError("Missing decision rationale or reference")
        if ref:
            r = by_key.get(ref)
            if (
                not r
                or r["location"] != d["location"]
                or r["unit"] != "in"
                or r["form"] not in valid[d["treatment"]]
            ):
                raise ValueError("Mismatched candidate record")
            picked[ref] = d["treatment"]
    if Counter(picked.values()) != Counter(point_lead=6, range_lead=1, upper_lead=1):
        raise ValueError("Review change to the provisional candidate set")
    result = []
    for r in records:
        if (
            r["location"] not in sites + ["Moressa", "Unlocated shore"]
            or not r["locator"]
            or index[r["source"]]["medium"] not in {"PDF", "JPEG"}
            or not r["qualification"]
        ):
            raise ValueError("Unidentified account or unreviewed locator")
        if bool(r["first"]) != bool(r["unit"]) or bool(r["second"]) != (r["form"] == "range"):
            raise ValueError("Missing historical quantity")
        if r["form"] in {"non_detection", "sound", "occurrence", "comparison"} and r["unit"]:
            raise ValueError("Unsupported numerical amount")
        if r["first"] and not Decimal(r["first"]) > 0:
            raise ValueError("Expected a positive quantity")
        if r["second"] and Decimal(r["second"]) <= Decimal(r["first"]):
            raise ValueError("Reversed or empty range")

        def cm(s):
            return str(Decimal("2.54") * Decimal(s)) if s and r["unit"] == "in" else ""

        mass = ""
        if r["id"] == "H25":
            # grains -> kg over a tabletop, dimensions in English inches
            mass = format(
                Decimal(r["first"]) * Decimal("0.00006479891") / (62 * 56 * Decimal("0.0254") ** 2), ".9f"
            )
        result.append(
            dict(
                id=r["id"],
                location=r["location"],
                source=r["source"],
                form=r["form"],
                nominal_first_cm=cm(r["first"]),
                nominal_second_cm=cm(r["second"]),
                partial_kg_m2=mass,
                candidate=picked.get(r["id"], ""),
            )
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    content = encode(checks())
    dest = AUDIT / "conversions.csv"
    if args.write:
        dest.write_bytes(content)
    if dest.read_bytes() != content:
        raise ValueError("Stale historical conversions")
    phases = phase_observations()
    if args.write:
        COMPANION.write_bytes(phases)
    if COMPANION.read_bytes() != phases:
        raise ValueError("Stale Tambora phase observations")
    print("37 locality decisions, 42 accounts and 8 conditional leads checked", sha256(content).hexdigest())


if __name__ == "__main__":
    main()
