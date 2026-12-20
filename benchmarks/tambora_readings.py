"""Audit the Tambora page index, preserving chronology, dependence and unplaced evidence."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256

from .tambora_archive import AUDIT, SOURCE, digest, encode, rows, verify_inputs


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



SEQUENCE = AUDIT / "sequence"
SC = "Sigurdsson & Carey (1989), doi:10.1007/BF01073515"
KCS = "Kandlbauer et al. (2013), Table 1, doi:10.1007/s00445-013-0708-3"


def register(cone=False, all_controls=False):
    """Return the map transform and residuals, with check points excluded by default."""
    import numpy as np
    from .tambora_archive import GEOD

    table = rows(SEQUENCE / ("cone-controls.csv" if cone else "controls.csv"))
    xy = np.array([(float(r["x"]), float(r["y"])) for r in table])
    ll = np.array([(float(r["longitude"]), float(r["latitude"])) for r in table])
    use = np.array([r["use"] == "fit" for r in table])
    fit = use | all_controls
    if cone:
        xy = (xy[:, 0] + 1j * xy[:, 1])[:, None]
        ll = ll[:, 0] - 1j * ll[:, 1]
    matrix = np.column_stack((xy, np.ones(len(table))))
    coef = np.linalg.lstsq(matrix[fit], ll[fit], rcond=None)[0]

    def project(x, y):
        if cone:
            z = coef[0] * complex(x, y) + coef[1]
            return z.real, -z.imag
        return np.array([x - 220, y - 1990, 1]) @ coef

    errors = []
    for r in table:
        x, y = float(r["x"]), float(r["y"])
        ll = project(x, y) if cone else project(x + 220, y + 1990)
        metres = GEOD.inv(*ll, float(r["longitude"]), float(r["latitude"]))[2]
        errors.append(dict(map="cone" if cone else "coast", feature=r["feature"], use=r["use"],
                           lon=f"{ll[0]:.6f}", lat=f"{ll[1]:.6f}", metres=f"{metres:.1f}"))
    return project, errors


def phase_sums(pick="station", drop_f1=False):
    symbols = {r["station"]: {} for r in rows(SOURCE / "phase-symbols.csv")}
    labels = rows(SOURCE / "phase-labels.csv")
    if len(symbols) != 62 or Counter(r["unit"] for r in labels) != dict(F1=22, F2=28, F3=35, F4=37):
        raise ValueError("Incomplete figure inventory")
    for r in labels:
        phase = r["unit"]
        slot = symbols[r[pick]]
        if phase in slot or (r["figure"], r["scale"]) != {
            "F1": ("3", "mm"), "F2": ("6", "cm"), "F3": ("8", "mm"), "F4": ("9", "cm")
        }[phase]:
            raise ValueError(f"Check dot identity and units: {r}")
        if drop_f1 and phase == "F1":
            continue
        v = r["raw"]
        slot[phase] = v if v == "<1" else Decimal(v) / (10 if r["scale"] == "mm" else 1)
    return {key: (terms, sum(v for v in terms.values() if v != "<1")) for key, terms in symbols.items()}


def sequence():
    """One constraint per exposure group. Return decisions, archive and control checks."""
    from .tambora_marine import SITES
    from .tambora_origins import LAND

    ledger, archive = [], []

    def keep(key, name, ll, cm, reference, rationale, kind="lower_limit", upper="", phases=None):
        if not Decimal(str(cm)) > 0:
            raise ValueError(f"No positive thickness at {key}")
        ledger.append(dict(id=key, site=name, longitude=f"{float(ll[0]):.6f}", latitude=f"{float(ll[1]):.6f}",
                           kind=kind, cm=str(cm), upper_cm=upper, map_terms_cm=" ".join(
                               f"{k}={v}" if v != "<1" else "F1<0.1" for k, v in (phases or {}).items()),
                           reference=reference, decision=rationale))

    def omit(key, name, ll, ref, reason, reading="unclear_thickness"):
        archive.append(dict(id=key, name=name, longitude=round(float(ll[0]), 7), latitude=round(float(ll[1]), 7),
                            reading=reading, confidence="screened separately", reference=ref, inspection=reason))

    coast, errors = register()
    cone, checks = register(True)
    sums = phase_sums()
    for r in rows(SOURCE / "phase-symbols.csv"):
        key = r["station"]
        ll = coast(float(r["F3_x"]), float(r["F3_y"]))
        phases, cm = sums[key]
        ref = f"{SC}, Figs. 3, 6, 8, 9 · {key}"
        decision = "Sum numbered falls only. Missing components, erosion and unresolved F5 possible."
        if key == "SC01":
            ll = LAND["TB-144/145"][:2]
            cm += 3 + 17
            ref += f", Tables 1–2 and p. 259. {KCS}, TB-144/145"
            decision = "Named reference. Add both F5 beds once. No F1 depth."
        elif key == "SC24":
            # Soil to first surge on the measured 60 cm bar, rounded to whole cm.
            cm = round(60 * (1041 - 400) / (1043 - 207))
            ref += ", Fig. 2"
            decision = "Gambah triangle. Replace the F3 label by F1–4 from the reference section."
        if cm:
            keep(key, f"{key} · {r['area']}", ll, cm, ref, decision, phases=phases)
        else:
            omit(key, f"{key} · unlabelled symbol", ll, ref, "No station numeral tied to this dot.")
    for key, name, x, y, cm in (("1A", "Oi Bura", 220, 199, 65), ("1B", "Km 17", 250, 250, 60),
                                ("3", "Calabai", 133, 387, 43)):
        ll = cone(x, y)
        decision = "F1–4 below first current. Map star position."
        if key == "1B":
            ll = (117.83625, -8.193972)
            decision = "Includes local F5. Km 17 proxy from Haribuana (2013), p. 131, elevation conflict with star."
        keep(f"SU-{key}", name, ll, cm, f"Suhendro et al. (2021), Figs. 1B, 3, Loc. {key}, "
             "doi:10.1007/s00445-021-01484-x", decision)
    beds = rows(AUDIT / "trenches/beds.csv")
    gully = sum(Decimal(r["base_m"]) - Decimal(r["top_m"]) for r in beds if r["section"] == "Gully")
    keep("GULLY", "Museum Gully", (117.85, -8.17), gully * 100,
         "Abrams & Sigurdsson (2007), Fig. 5, p. 356, doi:10.1016/j.jvolgeores.2006.11.008",
         "Line 1 F1–4. Village proxy. T7S1 24 cm alternative at this locality.")
    towns = {r["location"]: (r["longitude"], r["latitude"]) for r in rows(SOURCE / "KS2014-T1.csv")}
    accounts = {r["id"]: r for r in rows(SOURCE / "historical.csv")}
    for r in rows(AUDIT / "conversions.csv"):
        if r["candidate"] not in ("range_lead", "point_lead"):
            continue
        key, name = r["id"], r["location"]
        a = accounts[key]
        ref = f"{a['source']}, p. {a['locator']}, {key} · {a['as_named']}"
        if key == "H20":
            ref += ". Java Government Gazette 169, 20 May 1815, PDF 3"
        upper = r["nominal_second_cm"]
        keep(key, name, towns[name], r["nominal_first_cm"], ref, a["qualification"],
             "interval" if upper else "measurement", upper)
    keep("GR", "Gresik", towns["Gresik"], f"{1.625 * 2.54 / 12:.8f}",
         "N1816, pp. 6–7, Grissie. Raffles (1830), pp. 242–243",
         "Partial accumulation through 3 pm. Assume 12 lines per inch. Supersedes H17.")
    for key, (x, south, cm, _) in SITES.items():
        keep(key, key, (x, -float(south)), cm, f"{KCS}, {key}",
             "Published ash interval. Core linkage and lateral delivery uncertain.", "measurement")
    keep("MD98-2160", "Makassar Strait", (117 + 29.20 / 60, -5 - 12.07 / 60), 2,
         "Newton et al. (2006), §§5–7, MD9821-60, doi:10.1029/2006GL027234",
         "Bed at 15 cm. Age assumed. Top loss and stretching.", "measurement")
    keep("GeoB10065-7", "Eastern Lombok Basin", (118.89350, -9.22367), 40 - 37,
         "Southon et al. (2013), pp. 1165–68, doi:10.1017/S0033822200048074, doi:10.1594/PANGAEA.823588",
         "Assigned 37–40 cm interval within glass ooze. Older ash below.", "measurement")

    accepted = {r["site"] for r in ledger}
    for i, r in enumerate(rows(AUDIT / "decisions.csv"), 1):
        name = r["location"]
        if name in accepted or name.isdigit():
            continue
        omit(f"KS-{i:02}", name, towns[name], f"Kandlbauer & Sparks (2014), Table 1, {name}, decisions.csv",
             r["rationale"], "occurrence_only" if r["treatment"] == "occurrence" else "unclear_thickness")
    for r in rows(AUDIT / "snellius.csv"):
        key = r["station"]
        prefix = "wire" if r["position_used"] == "wire" else "start"
        omit("SN-" + key, f"Snellius {key}", (r[prefix + "_lon"], r[prefix + "_lat"]),
             f"Snellius station {key}, log p. {r['log_page']}, sediment pp. {r['pages']}",
             f"{r['evidence']} {r['reported_ash_cm']} cm. {r['qualification']}" if r["reported_ash_cm"]
             else r["qualification"], "attribution_uncertain")
    for (key, ll), cm in zip(LAND.items(), (20.5, 11, 15, 13)):
        omit(key, key, ll, KCS, f"{cm} cm. Unresolved overlap with mapped sections. See land audit.",
             "unresolved_horizon")
    return ledger, archive, errors + checks


def rebuild(write=False):
    import json
    from src.empirical_isopach.core.fitting import fitting_bytes

    def save(path, content):
        if write:
            path.write_bytes(content)
        if path.read_bytes() != content:
            raise ValueError(f"Stale Tambora edition: {path.name}")

    def dump(obj):
        return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()

    ledger, archive, errors = sequence()
    ids = {r["id"] for r in ledger + archive}
    if len(ids) != len(ledger) + len(archive) or len(ledger) != 68:
        raise ValueError("Check new, lost or duplicated stations")
    save(SEQUENCE / "localities.csv", encode(ledger))
    save(SEQUENCE / "residuals.csv", encode(errors))
    save(SEQUENCE / "archive-sites.json", dump(dict(schema="tephra-archive-evidence-v1", sites=archive, scenarios=[])))
    out = []
    for r in ledger:
        kind, v = r["kind"], r["cm"]
        out.append({"EvidenceID": r["id"], "Site": r["site"], "Lon": r["longitude"], "Lat": r["latitude"],
                    "Thickness": v if kind == "measurement" else "", "Vent Lon": "118", "Vent Lat": "-8.25",
                    "Kind": kind, "Limit_cm": v if kind == "lower_limit" else "",
                    "Lower_cm": v if kind == "interval" else "", "Upper_cm": r["upper_cm"], "Reference": r["reference"]})
    inputs = AUDIT.parents[1] / "inputs"
    report = inputs / "tambora-1815-reported.csv"
    fit = inputs / "tambora-1815-fitting.csv"
    save(report, encode(out))
    save(fit, fitting_bytes(report))
    files = (SOURCE / "phase-symbols.csv", SOURCE / "phase-labels.csv", SEQUENCE / "controls.csv",
             SEQUENCE / "cone-controls.csv", AUDIT / "trenches/beds.csv", AUDIT / "snellius.csv",
             SEQUENCE / "archive-sites.json", SEQUENCE / "localities.csv")
    save(SEQUENCE / "provenance.json", dump(dict(
        cases={"principal": dict(sha256=digest(report), definition="Preserved Tambora fallout sequence including F1")},
        fitting_sha256=digest(fit), files={f.relative_to(AUDIT.parents[1]).as_posix(): digest(f) for f in files})))
    print("Tambora sequence", Counter(r["kind"] for r in ledger), len(archive), "archive positions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--sequence", action="store_true")
    args = p.parse_args()
    content = encode(checks())
    dest = AUDIT / "conversions.csv"
    if args.write:
        dest.write_bytes(content)
    if dest.read_bytes() != content:
        raise ValueError("Stale historical conversions")
    if args.sequence:
        rebuild(args.write)
    print("37 locality decisions, 42 accounts and 8 conditional leads checked", sha256(content).hexdigest())


if __name__ == "__main__":
    main()
