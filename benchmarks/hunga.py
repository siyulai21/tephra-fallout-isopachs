"""Replay the 15 January Hunga land and marine evidence decisions."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pyproj import Geod

from benchmarks.european_airfall import COLUMNS, ROOT, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes, sheet
from src.empirical_isopach.core.fitting import fitting_bytes

SLUG = "hunga-2022"
AUDIT = ROOT / "data/audits" / SLUG
SOURCE = ROOT / "data/sources" / SLUG / "land.csv"
CORES = SOURCE.with_name("cores.csv")
BASE = ROOT / "data/inputs" / f"{SLUG}-airfall"
REPORTED = BASE.with_name(BASE.name + "-reported.csv")
FITTING = BASE.with_name(BASE.name + "-fitting.csv")
DOCUMENT = "17c7be236b688f4248a9dd699eeb0c4d6ec5e8e364140e5377af4bc3982adb66"
FIELDS = ("row", "sample", "island", "date", "latitude", "longitude", "km", "bearing",
          "total_cm", "mass_flag", "reflectance")
GEOD = Geod(ellps="WGS84")
VENT = (-175.3841, -20.5532)
DEFINITION = ("Hunga Tonga–Hunga Haʻapai, 15 January 2022, cumulative primary plume fall. "
              "Kelly et al. (2024) preserved island thicknesses with conditional bounds and "
              "Chaknova et al. (2025) TM-6 Unit 4 as a provisional western proxy. "
              "Earlier activity, current deposits and unresolved traces excluded. "
              "No near-vent or distal depth control.")
REPEATS = {14: 15, 16: 17, 19: 18, 29: 28, 30: 28, 31: 28, 58: 57, 71: 70, 73: 72}
HOLDS = {
    6: ("unclear_thickness", "Patchy dusting on roofs. Numerical approximation to negligible ash."),
    7: ("unclear_thickness", "Swept pile on grass. Pre-sweep depth unclear."),
    10: ("occurrence_only", "Ash sample without thickness."),
    13: ("occurrence_only", "Sample at TGS. Only a mapped thickness elsewhere."),
}
REVISIONS = {
    15: ("2.5-2.7", "Sheltered two-layer section. Span field total and comment."),
    17: ("1.5-2", "Span wet container and concrete pad."),
    44: ("<1.5", "Overthickening. Conditional ceiling under net addition."),
    61: (">2", "Explicit 2 cm plus. Minimum."),
    63: (">2.8", "Likely washing. Use field total as retained minimum. Top 1.5 alone is partial."),
    66: (">4", "Ash over tsunami sand. Smaller stated total as minimum after possible scour."),
    72: ("3-4", "Envelope of neighbouring samples in a palm shelter at one position."),
}
NOTES = {
    14: "Coarse 1.8 in notes with possible wash. Prefer indoor HT15.",
    28: "Four totals of 2 including concrete pad. Count once.",
    32: "Sand separated for weighing. Use field total.",
    65: "Undisturbed total despite basal sampling.",
    69: "Tank covered later. Exposure duration uncertain.",
    70: "Same protected boat position and depth.",
    74: "Below roof gap. Potential redistribution.",
}


def extract(path):
    table = dict(sheet(path, 1, expected_sha256=DOCUMENT))
    if table[5]["I"] != "Total Field Thickness (cm)" or max(table) != 76:
        raise ValueError("Check Hunga_Deposits extent and units")
    rows = []
    for n in range(6, 77):
        row = table[n]
        values = [row[c].strip() for c in "ABCDEGHILR"]
        for i in (3, 4, 5, 6, 7):
            if values[i] != "nd":
                values[i] = format(float(values[i]), ".15g")
        rows.append(dict(zip(FIELDS, [n, *values], strict=True)))
    return csv_bytes(FIELDS, rows)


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


def record(key, site, lon, lat, ref, raw, reason, *, cm="", linked="", hold="", km=""):
    az, _, metres = GEOD.inv(*VENT, float(lon), float(lat))
    return dict(id=key, site=site, latitude=lat, longitude=lon, reported_cm=raw,
                distance_km=f"{metres/1000:.4f}", bearing_deg=f"{az%360:.3f}",
                distance_residual_km=f"{metres/1000-float(km):.4f}" if km else "",
                reference=ref, decision=reason, accepted_id=key if cm else linked,
                adopted_cm=cm, archive=hold)


def survey(rows):
    if [r["row"] for r in rows] != list(map(str, range(6, 77))):
        raise ValueError("Reconcile all land rows")
    for row in rows:
        n = int(row["row"])
        raw = row["total_cm"]
        sample = row["sample"] if n != 6 else "Neiafu"
        site = f"{sample}, {row['island']}"
        ref = f"Kelly et al. (2024), Supplemental Table 1, row {n}"
        cm = linked = hold = ""
        if n in HOLDS:
            hold, reason = HOLDS[n]
        elif n in REPEATS:
            other = rows[REPEATS[n]-6]
            if any(row[k] != other[k] for k in ("latitude", "longitude")):
                raise ValueError("Repeat coordinates changed")
            linked = other["sample"]
            reason = "Shared position. Represented once."
        else:
            reason = ("After rain. Use preserved total." if n in (8, 9, 11, 12)
                      else "Use field total.")
            cm, reason = REVISIONS.get(n, (raw, reason))
        yield record(sample, site, row["longitude"], row["latitude"], ref, raw,
                     NOTES.get(n, reason), cm=cm, linked=linked, hold=hold, km=row["km"])


def offshore():
    yield record("TM-6", "Tahi Moana, Unit 4", "-176.1825", "-20.682181",
                 "Chaknova et al. (2025), Table 1, Fig. 6 and sections 3.2.1 and 4.2.2",
                 "1 ± 0.5 and 1–2", "Provisional plume cap. Span both descriptions.", cm="0.5-2", km="84")
    for r in read_csv(CORES):
        lat, lon = r["clare_lat"], r["clare_lon"]
        if (abs(float(r["latitude"])-float(lat)) > .000051
                or abs(float(r["longitude"])-float(lon)) > .00051):
            raise ValueError("TAN2206 position disagreement")
        ref = (f"Seabrook et al. (2023), Table S1, {r['core']}, Clare et al. (2023), "
               "Table S2, Nash et al. (2026), Fig. S5")
        reason = ("Possible mixed cap. " if r["facies_1c"] == "yes" else "No clear separate cap. ")
        yield record("TAN-" + r["core"].replace("/", "-"), "TAN2206 " + r["core"],
                     lon, lat, ref, r["cap_cm"], reason + r["comment"],
                     hold="attribution_uncertain")


def build(rows):
    ledger = [*survey(rows), *offshore()]
    obs = [observation(r, r["adopted_cm"]) for r in ledger if r["adopted_cm"]]
    archive = [dict(id=r["id"], name=r["site"], longitude=float(r["longitude"]),
                    latitude=float(r["latitude"]), reading=r["archive"], confidence="reviewed",
                    reference=r["reference"], inspection=r["decision"]) for r in ledger if r["archive"]]
    if (len({r["id"] for r in ledger}) != 84 or len(archive) != 16 or len(obs) != 59
            or len({(float(r["Lat"]), float(r["Lon"])) for r in obs}) != len(obs)
            or {r["accepted_id"] for r in ledger if r["accepted_id"]} != {o["EvidenceID"] for o in obs}):
        raise ValueError("Reconcile Hunga locality inventory")
    reported = csv_bytes(COLUMNS, obs)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / REPORTED.name
        path.write_bytes(reported)
        fitting = fitting_bytes(path)
    inventory = json_bytes(dict(schema="tephra-archive-evidence-v1", sites=archive, scenarios=[]))
    audit = dict(cases=dict(principal=dict(definition=DEFINITION, sha256=sha256(reported).hexdigest())),
                 principal_limits=[dict(evidence_id="HT76", interpreted_upper_cm=1.5,
                                        interpretation=REVISIONS[44][1])],
                 fitting_sha256=sha256(fitting).hexdigest(), rows_reviewed=len(ledger),
                 rows_fitted=len(obs), vent_lonlat=VENT, reported_events=Counter(o["Kind"] for o in obs),
                 supplement_sha256=DOCUMENT, land_sha256=sha256(csv_bytes(FIELDS, rows)).hexdigest(),
                 cores_sha256=sha256(CORES.read_bytes()).hexdigest(),
                 archive_sha256=sha256(inventory).hexdigest())
    return {REPORTED: reported, FITTING: fitting, AUDIT / "archive-sites.json": inventory,
            AUDIT / "localities.csv": csv_bytes(list(ledger[0]), ledger),
            AUDIT / "provenance.json": json_bytes(audit)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document", type=Path, help="Compare the original Kelly workbook")
    parser.add_argument("--write", action="store_true", help="Create missing derived files only")
    args = parser.parse_args()
    if args.document and extract(args.document) != SOURCE.read_bytes():
        raise ValueError("Source transcription differs from Supplemental Table 1")
    for path, payload in build(read_csv(SOURCE)).items():
        if args.write and not path.exists():
            path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError(f"Check Hunga evidence at {path}")
    print("Hunga verified, 71 land rows and 13 core records, 59 accepted sites")


if __name__ == "__main__":
    main()
