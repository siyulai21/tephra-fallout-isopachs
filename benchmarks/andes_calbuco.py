"""Replay the Calbuco two-pulse thickness audit from fixed local sources."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from itertools import combinations
from math import isclose
from pathlib import Path
import re
from zipfile import ZipFile

from pyproj import Geod

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

SLUG = "calbuco-2015"
FOLDER = SOURCE / SLUG
AUDIT = ROOT / "data/audits" / SLUG
INPUT = ROOT / "data/inputs" / f"{SLUG}-two-pulses-observations.csv"
MANIFEST = "bc3746f38d62c63eea2153769897549844db1c49ca9590151d8b8c8b29aadc20"
VENT = (-72.618, -41.330)
GEOD = Geod(ellps="WGS84")
DEFINITION = ("Calbuco, 22–23 April 2015. Bulk primary airfall from the first two pulses combined. "
              "Some later surveys cannot separate minor ash after 23 April.")
MINGARI = "Mingari et al. (2023), https://doi.org/10.5281/zenodo.7259531"
VAN = "Van Eaton et al. (2016), https://doi.org/10.1002/2016GL068076"
RECK = "Reckziegel et al. (2016), https://doi.org/10.1016/j.jvolgeores.2016.04.033"
ROMERO = "Romero et al. (2016), https://doi.org/10.1016/j.jvolgeores.2016.02.027"
MCNAMARA = "McNamara et al. (2019), https://doi.org/10.1007/s00445-019-1270-4"
SALGADO = "Salgado et al. (2023), https://doi.org/10.30909/vol.06.02.173200"
HAYES = "Hayes et al. (2019), https://doi.org/10.1186/s13617-019-0087-3"
# c3 through c24, in printed order. Verify independently by position and thickness.
RECURRING = (8, 12, 16, 17, 18, 19, 20, 21, 25, 26, 27, 28, 32, 33, 34, 35, 36, 38, 39, 40, 41, 45)
CROSSWALK = {f"c{i}": f"C{n}" for i, n in enumerate(RECURRING, 3)}
ZERO = {"V-Chile_n.a.10", "V-Chile_n.a.11", "V-LB230415-1", "V-Chile_n.a.14", "R-C17"}
FLAGGED = {"V-Cz.18", "V-CAL002"}
TRACE = {"RT2-c2", "R-C8", "R-C18", "R-C20", "R-C21", "R-C23", "R-C26", "R-C27", "R-C42"}
LAKE = {"M-LQ02", "M-LQ03", "M-LPT01", "M-LPT05", "M-LPT06", "M-TLS03"}


def check_sources():
    listing = (FOLDER / "SHA256SUMS").read_bytes()
    if sha256(listing).hexdigest() != MANIFEST:
        raise ValueError("Calbuco source manifest changed")
    for line in listing.decode().splitlines():
        digest, name = line.split("  ")
        if sha256((FOLDER / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Calbuco source changed: {name}")


def geographic(raw, hemisphere):
    """S/W degree + decimal minute or DMS coordinates, with one sign change."""
    parts = [Decimal(x) for x in raw.split()]
    if (hemisphere not in {"S", "W"} or len(parts) not in (2, 3) or not 0 <= parts[0] < 180
            or any(not 0 <= x < 60 for x in parts[1:])):
        raise ValueError(f"Unusable coordinate {raw} {hemisphere}")
    return f"{-sum(x / 60**i for i, x in enumerate(parts)):.9f}"


def local(key, name, lon, lat, cm, classification, reference, profile, *, linked="", flag=""):
    row = record(key, name, lon, lat, cm, classification, reference, profile)
    row.update(linked_record=linked, review_flag=flag)
    return row


def distance(a, b):
    return GEOD.inv(float(a["longitude"]), float(a["latitude"]),
                    float(b["longitude"]), float(b["latitude"]))[2]


def archived_feeds():
    """Read only the raw sheets. Use the third, derived file to test lineage."""
    with ZipFile(FOLDER / "calbuco2015.zip") as archive:
        def table(filename):
            raw = archive.read("calbuco2015-master/POST_DATA/" + filename)
            return list(csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline="")))

        model = archive.read("calbuco2015-master/calbuco.inp").decode()
        vent = tuple(float(re.search(rf"\b{x}_VENT\s*=\s*(-[\d.]+)", model)[1]) for x in ("LON", "LAT"))
        if vent != VENT:
            raise ValueError("Calbuco source vent changed")
        van, reck, derived = map(table, ("grl54177.csv", "reckziegel.csv", "deposit.csv"))
    if (len(van), len(reck), len(derived)) != (163, 45, 208):
        raise ValueError("Calbuco archive inventory changed")
    for i, (s, d) in enumerate(zip(van + reck, derived, strict=True)):
        lo, hi = Decimal(s["thickness_min"]), Decimal(s["thickness_max"])
        if (not 0 <= lo <= hi or (lo == 0 and hi != 0)
                or any(Decimal(d[k]) != Decimal(s[k]) for k in ("latitude", "longitude"))
                or d["dataset"] != ("assimila" if i < len(van) else "valida")
                or not isclose(float(d["thickness"]), float((lo + hi) / 2), rel_tol=1e-13)):
            raise ValueError(f"Unreconciled archive row {i + 2}")
    return van, reck


def table_matches(reck, t2):
    """Join the print and archived station lists before deciding what to use."""
    matches = {}
    for s in t2:
        # Table 2 reverses the headings. Table 1 T13 and c2 give the same pair.
        lat, lon = Decimal(s["Longitude"]), Decimal(s["Latitude"])
        if not (-42 < lat < -36 and -74 < lon < -67):
            raise ValueError("Recheck Table 2 sign and coordinate order")
        candidates = [a for a in reck if all(
            abs(Decimal(a[k]) - v) <= Decimal("0.0001") for k, v in (("longitude", lon), ("latitude", lat))
        )]
        if candidates:
            a, = candidates
            if not Decimal(a["thickness_min"]) == Decimal(a["thickness_max"]) == Decimal(s["Measured Thickness (cm)"]):
                raise ValueError("Recheck matched Reckziegel amounts")
            matches[s["Points"]] = a["label"]
    if matches != CROSSWALK or [r["Points"] for r in t2] != [f"c{i}" for i in range(1, 25)]:
        raise ValueError("Reckziegel station matches changed")
    return matches


def trace(row):
    if row["id"] in {"R-C23", "R-C42"}:
        row["review_flag"] = "possible-trace"
        route = ("No Table 2 match. The same 45-row archive repeats 22 Romero-attributed stations. "
                 "A trace code here is plausible but unconfirmed.")
    else:
        row["review_flag"] = "trace"
        route = "Reckziegel §6.1 attributes this Table 2 survey to Romero."
    hold(row, "occurrence_only", f"{route} Romero §4.1 assigns 0.1 mm to trace ash. "
         "Neither a measured thickness nor a numerical recognition limit is secure for this site.")


def feed_decision(row, lo, hi):
    key = row["id"]
    if key in ZERO:
        if Decimal(lo) != 0:
            raise ValueError("Expected the source zero")
        row["review_flag"] = "zero"
        hold(row, "unclear_thickness", "Zero in feed. Site inspection and effective detection limit unresolved. "
             "The assimilation error convention does not establish a field threshold.")
    elif key in TRACE:
        if Decimal(lo) != Decimal("0.01"):
            raise ValueError("Revisit trace coding")
        trace(row)
    elif key in FLAGGED:
        row["review_flag"] = "compiler-ambiguity"
        hold(row, "unclear_thickness", "Mingari clustering.py lines 48–50 name this entry as ambiguous. "
             "The archived derived table still carries 1 cm. Resolve the original field qualifier before use.")
    elif key in {"R-C22", "V-CAL026"}:
        target = "R-C11" if key == "R-C22" else "R-C41"
        row["linked_record"] = target
        row["review_flag"] = "duplicate" if key == "R-C22" else "possible-repeat"
        reason = ("Same feed, coordinates and amount. Keep the first label." if key == "R-C22" else
                  "Within 8.1 m of C41 / c23 with identical reported depth. Treat as a possible repeat of the "
                  "same locality and horizon. Check two separate readings in sensitivity.")
        hold(row, "", reason, target)
    elif Decimal(lo) < Decimal(hi):
        accept(row, "interval", lo, "One published local range in cm. Preserve both endpoints.", hi)
    elif key == "V-Cz.9":
        row["review_flag"] = "regional-minimum"
        accept(row, "measurement", lo, "Both archive endpoints equal 3. Van Eaton §2 and Hayes Table 3 "
               "report at least 3 in the wider Junín area without a station key. Preserve that caveat separately.")
    else:
        if key in {"V-Cz.19", "V-Cz.n.a.1"}:
            row["review_flag"] = "other-thin"
        accept(row, "measurement", lo, "Positive local bulk thickness. Minimum and maximum coincide in the feed.")


def field_rows():
    van, reck = archived_feeds()
    t2 = read_csv(FOLDER / "Reckziegel-T2.csv")
    matches = table_matches(reck, t2)
    by_label = {label: code for code, label in matches.items()}
    rows = []
    for prefix, source, filename in (("V-", van, "grl54177.csv"), ("R-", reck, "reckziegel.csv")):
        for i, s in enumerate(source, 2):
            site = s["label"]
            lo, hi = s["thickness_min"], s["thickness_max"]  # opposite column order across the feeds
            kind = "Van Eaton field compilation" if prefix == "V-" else "Reckziegel September 2020 compilation"
            ref = f"{MINGARI}, POST_DATA/{filename} row {i} ({site})."
            if prefix == "V-":
                ref += f" {VAN}, §2."
            elif site in by_label:
                ref += f" {RECK}, Table 2 {by_label[site]}."
            row = local(prefix + site, site, s["longitude"], s["latitude"], lo if lo == hi else f"{lo}–{hi}",
                        kind, ref, f"thickness_min={lo}, thickness_max={hi} cm")
            feed_decision(row, lo, hi)
            rows.append(row)
    by_id = {r["id"]: r for r in rows}
    for s in t2:
        site, cm = s["Points"], s["Measured Thickness (cm)"]
        ref = f"{RECK}, Table 2 {site}, measured column. Survey attributed to {ROMERO} in §6.1."
        row = local("RT2-" + site, site + " (Table 2)", s["Latitude"], s["Longitude"], cm, "Printed deposit thickness",
                    ref, "Reversed longitude and latitude headings corrected using Table 1 T13 and 22 archive pairs.")
        if site in matches:
            original = by_id["R-" + matches[site]]
            row["linked_record"] = original["id"]
            row["review_flag"] = "republication"
            hold(row, "", f"Same amount and station at {distance(row, original):.1f} m separation. "
                 "Retain the archive entry and its decision once.", original["accepted_id"])
        elif site == "c2":
            trace(row)
        else:
            accept(row, "measurement", cm, "Explicit measured entry absent from the 45-row archive. "
                   "Site-scale fallout under §4. The modeled column is excluded.")
        rows.append(row)
        by_id[row["id"]] = row
    for s in read_csv(FOLDER / "Reckziegel-T1.csv"):
        site = s["Name"]
        row = local("R-" + site, site, s["Lon"], s["Lat"], "", "Grain-size sample",
                    f"{RECK}, Table 1 {site}.", f"Date {s['Date']} (month/day/year). Weight fractions by grain size.")
        link = {"T1": "R-C2", "T2": "R-C5", "T13": "RT2-c2"}.get(site)
        if link:
            other = by_id[link]
            if distance(row, other) > 12:
                raise ValueError("Recheck grain sample match")
            row["linked_record"] = link
            hold(row, "", "Grain-size sample at the same or adjacent station. No separate depth or sample-area "
                 "constraint. Retain the nearby station decision.", other["accepted_id"])
        else:
            hold(row, "occurrence_only", "Particle size fractions supply neither a bed thickness nor a recovery "
                 "area. Sampling date may predate the end of the fall.")
        rows.append(row)
    return rows


def mcnamara_rows():
    for s in read_csv(FOLDER / "McNamara-T1.csv"):
        name = s["Sample"]
        cm = s["Thickness (cm)"]
        coords = geographic(s["W"], "W"), geographic(s["S"], "S")
        core = name.startswith(("LQ", "TLS", "LPT"))
        profile = f"{s['S']} S, {s['W']} W (degrees and decimal minutes). "
        if core:
            profile += "March 2017 gravity core. Direct thickness before subsampling."
        elif name == "EN02":
            profile += "March 2017 shallow pit."
        else:
            profile += "Land section, Segura / Castruccio field survey."
        row = local("M-" + name, name, *coords, cm, "Gravity core" if core else "Land section",
                    f"{MCNAMARA}, Table 1 {name}, Results and Discussion.", profile)
        if name == "EN02":
            row["review_flag"] = "location-conflict"
            row["longitude"] = row["latitude"] = ""  # retain disputed pair in the profile only
            hold(row, "", "Reported pair is over 2 km from the paired cores. The text puts them 200 m WNW. "
                 "The position relative to KAL-12 also conflicts. Preserve the full-sequence pit depth pending location.")
        elif name in {"LPT07", "LPT08"}:
            row["review_flag"] = "inlet"
            hold(row, "unclear_thickness", "Inlet core contains fluvially transported ash, organic matter and mud. "
                 "No interval retains the primary stratigraphy. Disturbance precludes a secure floor or ceiling "
                 "on the original fallout.")
        elif name in {"LPT01", "LPT05", "LPT06"}:
            row["review_flag"] = "mud"
            accept(row, "measurement", cm, "Distinct contacts. Authors identify primary sedimentation and "
                   "recover grading after accounting for mud. Use observed bulk bed, with an omission check.")
        elif core:
            accept(row, "measurement", cm, "Distinct uppermost primary bed with land-like grading. "
                   "Use the thickness column once per core, independent of subsample spacing.")
        else:
            accept(row, "measurement", cm, "Reported land fallout thickness. "
                   "Subsample increments are not an alternative full section.")
        yield row

    for name, cm, reason in (
        ("KAL-26", "30", "Distance ~5.5 km and no bearing. The plotted offset looks appreciably larger. "
         "No Table 1 position. Seek the original KAL register."),
        ("EN01", "", "Additional land marker without a Table 1 entry or separate written thickness."),
    ):
        row = local("M-" + name, name, "", "", cm, "Land section", f"{MCNAMARA}, Figure 1 and Tephra on land.",
                    "Location unresolved", flag="unlocated")
        hold(row, "", reason)
        yield row


def port_rows():
    for s in read_csv(FOLDER / "Salgado-ports.csv"):
        name, key = s["site"], s["id"]
        text = s["tephra_mm"]
        amounts = [format(Decimal(t) / 10, "f") for t in text.lstrip("~").split("–") if t]
        cm = ("~" if text.startswith("~") else "") + "–".join(amounts)
        lon = geographic(s["longitude_W"], "W") if s["longitude_W"] else ""
        lat = geographic(s["latitude_S"], "S") if s["latitude_S"] else ""
        profile = s["location_qualifier"]
        if lon:
            profile += f". {s['latitude_S']} S, {s['longitude_W']} W (DMS)"
        if text:
            profile += f". {text} mm"
        ref = f"{SALGADO}, Tables 1 and 3C row {s['Table_3C_row']}, §2. {s['extra_locator']}".strip()
        row = local("S-" + key, name, lon, lat, cm, "Port field survey", ref, profile)
        if key == "VLA":
            hold(row, "", "One pooled depth for multiple ports. No unique landing or point support.")
        elif key in {"MLF", "PMV"}:
            row["linked_record"] = "S-VLA"
            hold(row, "unclear_thickness", "Individual port listed at Villa La Angostura. Table 3C pools "
                 "reports across ports, with no port-specific assignment or threshold.")
        elif len(amounts) == 2:
            accept(row, "interval", amounts[0], "Range measured around this particular port. "
                   "Keep both ends, in cm. Table 1 locates the port, not individual subsites.", amounts[1])
        else:
            row["review_flag"] = "approximate"
            accept(row, "measurement", amounts[0], "Approximate port-scale primary ash depth in Table 3C. "
                   "Divide mm by 10. The coordinate identifies the landing, not a surveyed sample peg.")
        yield row


def romero_rows():
    """Account for the original locality list without treating isopachs as data."""
    sections = {r["site"]: r for r in read_csv(FOLDER / "Romero-sections.csv")}
    sites = [f"CB{n:02d}" for n in (*range(1, 46), 47, 50)]
    sites += [f"DF{n:02d}" for n in (1, 2, *range(4, 14))] + ["DF09-1"]
    sites += [f"KAL{n}" for n in range(17, 22)]
    photos = {"CB03": "B, Collón Cura (code differs in §4.2)", "CB17": "C, Ruta 40",
              "CB20": "D, Paso Samoré", "CB22": "E, Pucón", "CB24": "F, Riñinahue",
              "CB42": "G, Ralún", "CB30": "H, Bariloche", "CB41": "I, Concepción", "CB44": "J, Neuquén"}
    for site in sites:
        panel = "A and B" if site in {"CB42", "CB45", "CB47"} else ("A" if site.startswith("CB") else "B")
        ref = f"{ROMERO}, Figure 1{panel}, {site}."
        profile = f"Figure 2{photos[site]}. " if site in photos else ""
        cm = ""
        reason = ("Figure 1 marker. Possible overlap with the Reckziegel survey. No secure site-specific "
                  "thickness and position pair or archival ID crosswalk.")
        if site in sections:
            s = sections.pop(site)
            reason = s["comment"] + " Keep pending station register and overlap check."
            if s["T2_sample"]:
                ref += " Table 2 " + s["T2_sample"] + "."
                profile += f"Layers {s['T2_layers']}, {s['T2_distance_km']} km. "
                cm = " + ".join(s["T2_components_cm"].split())
                if s["F3_total_cm"] and sum(map(Decimal, s["T2_components_cm"].split())) != Decimal(s["F3_total_cm"]):
                    raise ValueError(f"Revisit layer totals at {site}")
            if s["F3_total_cm"]:
                profile += f"Figure 3 total {s['F3_total_cm']} cm, {s['F3_distance_km']} km. "
                cm = cm or s["F3_total_cm"]
            if s["field_text_cm"]:
                profile += f"Text {s['field_text_cm']} cm."
        row = local("RO-" + site, site, "", "", cm, "Romero survey", ref,
                    profile.strip() or "Field station", flag="no-station-key")
        if site == "DF07":
            # Use the survey's own published angular origin for its own polar location.
            origin = float(geographic("72 37", "W")), float(geographic("41 20", "S"))
            lon, lat, _ = GEOD.fwd(*origin, float(s["text_azimuth_deg"]), 1000 * float(s["text_distance_km"]))
            if s["field_text_cm"] != cm:
                raise ValueError("Resolve DF07 text and total")
            row.update(longitude=f"{lon:.9f}", latitude=f"{lat:.9f}", review_flag="polar",
                       profile=row["profile"] + " From 41°20′ S, 72°37′ W at 62°, 13 km.",
                       reference=ref + " §§1, 4.1 (crosswind) and 5.1.")
            accept(row, "measurement", cm, "Written total in crosswind description, corroborated by Figure 3. "
                   "Earlier wording assigns that value to A alone but the log includes A, B, B1, C and D. "
                   "Use once as full sequence. Position approximate from written azimuth and range.")
        else:
            hold(row, "", reason)
        yield row
    if sections or len(sites) != 65:
        raise ValueError("Unreconciled Romero inventory")
    row = local("RO-KAL22", "KAL22", "", "", "", "Unresolved section alias", f"{ROMERO}, Figure 3 inset.",
                "Separate label outside the Figure 1 inventory.", flag="possible-repeat")
    hold(row, "", "Inset at southeast end of transect. The corresponding section is labelled CB42. "
         "No separate amount attributable to KAL22.")
    yield row


def community_rows():
    for i, s in enumerate(read_csv(FOLDER / "Hayes-T3.csv"), 1):
        profile = (f"Minimum {s['min_cm']} cm, {s['min_source']}, {s['min_date']}. "
                   f"Maximum {s['max_cm']} cm, {s['max_source']}, {s['max_date']}.")
        row = local(f"H-{i}", s["Location"], "", "", "", "Community summary",
                    f"{HAYES}, Table 3 with footnotes, row {i}.", profile)
        hold(row, "", "Extrema from existing surveys, not endpoints at one station. "
             "No station ID for transferring a collection date or bound.")
        yield row


def near_pairs(rows):
    """Audit proximity. It is not itself a duplicate classification rule."""
    points = [r for r in rows if r["longitude"] and r["latitude"]]
    for a, b in combinations(points, 2):
        metres = distance(a, b)
        if metres > 150:
            continue
        if a["accepted_id"] and a["accepted_id"] == b["accepted_id"]:
            review = "linked to one observation"
        elif a["id"] == b["linked_record"] or b["id"] == a["linked_record"]:
            review = "linked, no quantitative observation"
        elif not (a["kind"] and b["kind"]):
            review = "at most one quantitative record in pair"
        elif a["id"] in LAKE and b["id"] in LAKE:
            review = "identified separate cores"
        else:
            review = "distinct field records, test grouped omission"
        yield {"first_id": a["id"], "second_id": b["id"], "distance_m": f"{metres:.1f}",
               "first_cm": a["source_value_cm"], "second_cm": b["source_value_cm"], "review": review}


def localities():
    check_sources()
    rows = [*field_rows(), *mcnamara_rows(), *port_rows(), *romero_rows(), *community_rows()]
    keys = {r["id"] for r in rows}
    for r in rows:
        if not r["reference"] or not r["decision"] or (r["linked_record"] and r["linked_record"] not in keys):
            raise ValueError(f"Incomplete record {r['id']}")
        if r["longitude"] or r["latitude"] or r["kind"]:
            if not (-74 < float(r["longitude"]) < -67 and -42 < float(r["latitude"]) < -36):
                raise ValueError(f"Revisit position of {r['id']}")
    accepted = [r for r in rows if r["kind"]]
    positions = {(Decimal(r["longitude"]), Decimal(r["latitude"])) for r in accepted}
    if len(keys) != 335 or len(positions) != len(accepted):
        raise ValueError("Duplicate observation or incomplete inventory")
    return rows


def build():
    rows = localities()
    files = publication_files(SLUG, VENT, DEFINITION, rows, INPUT, INPUT)
    pairs = list(near_pairs(rows))
    files[AUDIT / "near-pairs.csv"] = csv_bytes(list(pairs[0]), pairs)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Calbuco replay disagrees with {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(sha256(content).hexdigest(), path.relative_to(ROOT))


if __name__ == "__main__":
    main()
