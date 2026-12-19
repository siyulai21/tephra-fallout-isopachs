"""Reconstruct the primary June 1912 Novarupta airfall evidence, including all three episodes."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pyproj import Geod, Transformer

from benchmarks.european_airfall import COLUMNS, ROOT, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes

SLUG = "novarupta-1912"
AUDIT = ROOT / "data/audits" / SLUG
SOURCE = ROOT / "data/sources" / SLUG
REPORTED = ROOT / "data/inputs" / f"{SLUG}-airfall-reported.csv"
FITTING = REPORTED.with_name(f"{SLUG}-airfall-fitting.csv")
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
            span = float(r["base_pt"]) - float(r["top_pt"])
            if span <= 0:
                raise ValueError("Reversed contact")
            group = int(r["phase"])
            if not group:
                continue
            value = float(r["label_cm"].lstrip("~")) if r["label_cm"] else SCALE * span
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
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / REPORTED.name
        path.write_bytes(reported)
        fitting = fitting_bytes(path)
    inventory = json_bytes(dict(schema="tephra-archive-evidence-v1", sites=archive, scenarios=[]))
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE.glob("*.csv"))}
    audit = dict(cases=dict(principal=dict(definition=DEFINITION, sha256=sha256(reported).hexdigest())),
                 principal_limits=[], fitting_sha256=sha256(fitting).hexdigest(), rows_reviewed=len(ledger),
                 rows_fitted=len(obs), vent_lonlat=VENT, reported_events=Counter(o["Kind"] for o in obs),
                 sources_sha256=hashes, plate_sha256=PLATE, archive_sha256=sha256(inventory).hexdigest())
    return {REPORTED: reported, FITTING: fitting, AUDIT / "archive-sites.json": inventory,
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
    print("Novarupta verified, 104 ledger entries, 72 accepted sites")


if __name__ == "__main__":
    main()
