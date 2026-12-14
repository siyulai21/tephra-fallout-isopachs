"""Build the Chaitén survey with one preserved lake-bed observation.

This edition is append-only relative to coastal (329 thickness reports).
Archive positions are unweighted places to check, including sites with
ambiguous section drawings and geochemical records without local amounts.
"""
import argparse
from hashlib import sha256
import json

from benchmarks import andes_chaiten_west as coastal
from benchmarks.andes_chaiten import AUDIT, FOLDER, GEOD, ROOT, SLUG, VENT, dist, nearest, point
from benchmarks.andes_chaiten_west import digest
from benchmarks.european_airfall import accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

SOURCE = FOLDER/"teo"
SEARCH = FOLDER/"search"
OUT = AUDIT/"teo"
REPORTED = coastal.REPORTED.with_name(f"{SLUG}-teo-reported.csv")
FITTING = coastal.FITTING.with_name(f"{SLUG}-teo-fitting.csv")
KEY = "LT-LTT-1"
MANIFEST = "ee680a589aacbd782e1b6882ed062e30aa682af94f5b0ca422c58761c25e2bd0"
PREVIOUS = {
    **coastal.PREVIOUS,
    coastal.REPORTED: "aaabd866a4f8fb9b389f046aa4467ae7d87f18ecab20f550a592e9ec5df5e407",
    coastal.FITTING: "bb125a01929f738f46022eeedba6a1afcdc004fba259e064268e65a690a88927",
    coastal.OUT/"additions.csv": "86fb20f331ade1c7572b1124834ff428f8f97ec77359326170a764da18c696a3",
    coastal.OUT/"provenance.json": "107eac0ed433496821627d4b439242558704df031e90ac7f4b7486e95f49e2ec",
    SEARCH/"ruggieri.csv": "a3e9987907753ca7ab0cc3c6d10f450092c3d77d42b3e322cf55bb2bf63c5bbb",
    SEARCH/"originals.csv": "0b9a91601a90c2e2ad3cf30c90f9182f00387b7f0096285ffaf825d0c08f175b",
}
DEFINITION = (coastal.DEFINITION + " Lago Teo includes a 3 cm lake bed attributed to 2008, "
              "possibly affected by penetration into mud, focusing, redistribution and compaction.")
DR = "Moreno et al. (2015), GSA Data Repository 2015031, https://doi.org/10.1130/2015031"
PAPER = "Alloway et al. (2017), https://doi.org/10.1016/j.quascirev.2017.05.011"


def check_evidence():
    coastal.check_evidence()
    for p, expected in PREVIOUS.items():
        if digest(p) != expected:
            raise ValueError(f"Prior evidence changed at {p.name}")
    manifest = SOURCE/"SHA256SUMS"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed Teo source manifest")
    listed = set()
    for entry in manifest.read_text().splitlines():
        expected, name = entry.split("  ")
        if digest(SOURCE/name) != expected:
            raise ValueError(f"Changed Teo evidence {name}")
        listed.add(name)
    if listed != {p.name for p in SOURCE.iterdir() if p.is_file() and p.suffix != ".md" and p != manifest}:
        raise ValueError("Unlisted Teo input")


def position(z):
    """Read southern and western positive magnitudes, preserving mixed notation."""
    fmt = z.get("notation", "dms")
    if not fmt or not z["latitude_S"]:
        return "", ""

    def magnitude(raw):
        text = raw.replace(",", ".")
        if fmt == "decimal":
            return float(text.replace(" ", ""))
        if fmt == "unseparated":
            return float(text[:2]+"."+text[2:])
        values = list(map(float, text.split()))
        if len(values) != {"dm": 2, "dms": 3}[fmt] or any(not 0 <= x < 60 for x in values[1:]):
            raise ValueError(f"Unrecognized position {raw}")
        return sum(value/60**i for i, value in enumerate(values))

    return tuple(f"{-magnitude(z[c]):.9f}" for c in ("longitude_W", "latitude_S"))


def candidate(key, label, z, classification, source, profile, origin, marker, raw="", flag=""):
    xy = position(z)
    row = record(key, label, *xy, raw, classification, source, profile)
    row.update(linked_record="", review_flag=flag, position_source="", marker=marker,
               distance_from_vent_km="", bearing_from_vent_deg="")
    if xy[0]:
        a, _, metres = GEOD.inv(*VENT, *map(float, xy))
        row.update(position_source=origin, distance_from_vent_km=f"{metres/1000:.4f}",
                   bearing_from_vent_deg=f"{a % 360:.3f}")
    return row


def sections():
    for z in read_csv(SOURCE/"sections.csv"):
        key = z["id"]
        if key == KEY:
            if (z["top_cm"], z["base_cm"], z["thickness_cm"]) != ("6", "9", "3"):
                raise ValueError("Review LTT-1 depths and thickness")
            reference = DR + ", Table DR1 p. 14 LTT-1 (6–9 cm), location Fig. DR5 p. 13"
            row = candidate(key, z["name"], z, "Preserved lake bed", reference,
                            "LTT-1 at 6–9 cm. Two overlapping cores. Surface age implies ca. 2011, visit date unresolved.",
                            "LT Fig. DR5", "LTT-1", z["thickness_cm"],
                            "lake retention, core penetration, graphic disagreement, event completeness")
            accept(row, "measurement", z["thickness_cm"],
                   "One tabulated bed assigned to 2008. Age corrections agree arithmetically. "
                   "Glass supports the correlation but samples only part of the eruptive diversity. "
                   "Run the graphical 2 cm and no-lake alternatives.")
            yield row
            continue
        reference = PAPER + ", " + z["source"]
        if key == "LT-P2":
            reference += " and Fig. 5B. Compare " + DR + ", Fig. DR5"
        profile = z["unit"] + (f" at route km {z['chainage_km']}" if z["chainage_km"] else "")
        row = candidate(key, z["name"], z, "Section or lake core", reference, profile, z["source"], z["unit"])
        if key == "LT-P2":
            row.update(review_flag="scattered cover, duplicated coordinates, graphic only")
            hold(row, "unclear_thickness", "2008 material explicitly scattered at the surface. "
                 "Graphic span near 9–10 cm. Coordinates repeat at Pumalín-7 and lie near AC-RM09.")
        elif key == "LT-S11":
            row.update(review_flag="broken scale")
            hold(row, "unclear_thickness", "2008 assignment at top. Broken vertical axis. "
                 "The 2.75 m+ refers to the section. No secure scale for the cap.")
        elif key == "LT-Pinto":
            hold(row, "occurrence_only", "Table 2 and Fig. 10 assign the top bed to 2008. "
                 "No readable contact pair for it in Fig. 2. Probe date does not date the coring.")
        elif key == "LT-CG":
            row.update(review_flag="different unit numbering, uncertain section position")
            hold(row, "", "Fig. 5A labels 2008 material at the campground. No measured thickness or secure "
                 "coordinate. The Campo Grande symbol in DR Fig. 1 concerns Michinmahuida beds.")
        elif key == "LT-P7":
            row.update(review_flag="duplicated coordinates")
            hold(row, "", "Printed coordinates repeat Pumalín-2 at a different road distance. "
                 "No positive 2008 identification here in Fig. 4.")
        elif key in ("LT-pSC-N", "LT-pSC-S", "LT-sPR"):
            hold(row, "", "Sections included for pre-2008 horizons. No inferred zero from omission.")
        else:
            raise ValueError(f"Unknown section {key}")
        yield row


def chemistry():
    for z in read_csv(SEARCH/"ruggieri.csv"):
        key = z["id"]
        description = (f"{z['date']}, {z['collection_surface']}, pristine {z['pristine_printed']}, "
                       f"{z['km_printed']} km as printed")
        row = candidate("RB-"+key, key, z, "Ash sample",
                        "Ruggieri et al. (2012), Table 1, https://doi.org/10.1016/j.scitotenv.2012.03.011",
                        description, "RB Table 1", key)
        if abs(float(z["km_WGS84"])-float(row["distance_from_vent_km"])) > .0006:
            raise ValueError("Revisit Ruggieri distances")
        if key == "CHA-2R":
            row.update(review_flag="distance conflict, rain")
            hold(row, "", "Printed 60 km conflicts with the coordinates at 13.3 km. Rain-exposed sample.")
        else:
            hold(row, "occurrence_only", "Ash recovered here, no quantitative local thickness. " + z["comment"] + ".")
        yield row
    for z in read_csv(SOURCE/"cid-fig1.csv"):
        key = z["station"]
        row = candidate("CA-"+key, "Station "+key, z, "Ash sample",
                        "Cid-Agüero et al. (2017), Fig. 1A, https://doi.org/10.4067/S0718-686X2017000100005",
                        "11–13 May 2008, duplicate collections of pristine ash", "CA Fig. 1A", key,
                        flag="direction conflict" + (", distance conflict" if key == "7" else ""))
        reason = ("Ash composition only. Map and coordinates put these stations east of Chaitén. "
                  "The prose says western.")
        if key == "7":
            reason += " Beyond the stated 200 km."
        hold(row, "occurrence_only", reason)
        yield row

def groups(previous):
    """A spatial match links neither sample identity nor eruption phase."""
    series = [r for r in previous if r["id"].startswith("D-CH0805_")]
    counts = {r["group"]: r for r in read_csv(OUT/"assay-counts.csv")}
    for z in read_csv(SOURCE/"reference-samples.csv"):
        group = z["id"]
        date = z["sampling_date"] or "date unassigned"
        profile = f"{date}, {z['sample_series']}, {counts[group]['n']} analyses, {z['n_printed']} printed"
        row = candidate("QD-"+group, z["locality"], z, "Glass reference group",
                        f"{PAPER}, https://doi.org/10.17632/ykz2xssxyt.1 SI Table 1, {z['sample_series']}",
                        profile, "QD SI Table 1", z["sample_series"])
        if group == "Q08":
            row.update(review_flag="assay count disagreement")
        if group == "Q04":
            row.update(review_flag="missing decimal separator", position_source="QD SI Table 1, scenario only")
            hold(row, "", "Unseparated coordinate digits. Decimal insertion hypothetical. "
                 "No corroborating position in the CH0805 series within 1 m.")
            if nearest(series, point(row))[1] < 1:
                raise ValueError("Revisit El Celta")
        elif not row["longitude"]:
            hold(row, "", "No position in SI Table 1. Preserve the chemical group separately.")
        else:
            xy = point(row)
            if group == "Q01":
                row.update(review_flag="Bariloche latitude conflict")
                xy = xy[0], float(xy[1])+2
            same = [r["id"] for r in series if dist(xy, point(r)) < 1]
            if not same:
                raise ValueError(f"Missing spatial counterpart for {group}")
            row.update(linked_record=" ".join(same))
            note = ("Substituting 41°S for 43°S places Bariloche-1 here. Literal position retained as reported. "
                    if group == "Q01" else "")
            hold(row, "", note+"Within 1 m of an existing CH0805 position. Dates and IDs can differ. "
                 "No extra spatial constraint or inferred sample identity.")
        yield row


def distances(extra, rows):
    fitted = [z for z in rows if z["kind"]]
    probes = [z for z in rows if z["reading"] and not z["accepted_id"] and z["longitude"]]
    for z in extra:
        if not z["longitude"]:
            continue
        f, fd = nearest(fitted, point(z))
        p, pd = nearest(probes, point(z))
        yield dict(id=z["id"], closest_fitted=f["id"], fitted_distance_m=f"{fd:.3f}",
                   closest_probe=p["id"], probe_distance_m=f"{pd:.3f}",
                   linked_series=z["linked_record"], review_flag=z["review_flag"])


def registration():
    """Quantify map offsets. Do not use this map to create new stations."""
    data = {r["name"]: (float(r["x_pt"]), float(r["y_pt"])) for r in read_csv(SOURCE/"map-reference.csv")}
    known = {z["name"]: position(z) for z in read_csv(SOURCE/"sections.csv")}
    x0, y0 = data["72°45′W"][0], data["43°S"][1]
    metres = 10_000/(data["10 km"][0]-data["0 km"][0])
    for key, name in (("Lago Teo", "Lago Teo"), ("Pum-2", "Pumalín-2"),
                      ("Pum-4", ""), ("Campo Grande", "")):
        x, y = data[key]
        east, north = (x-x0)*metres, (y0-y)*metres
        lon, lat = known[name] if name else ("", "")
        dx = dy = gap = ""
        if name:
            import math
            a, _, d = GEOD.inv(-72.75, -43, float(lon), float(lat))
            dx0, dy0 = east-d*math.sin(math.radians(a)), north-d*math.cos(math.radians(a))
            dx, dy, gap = f"{dx0:.1f}", f"{dy0:.1f}", f"{math.hypot(dx0, dy0):.1f}"
        yield dict(symbol=key, map_east_m=f"{east:.1f}", map_north_m=f"{north:.1f}",
                   longitude=lon, latitude=lat, error_east_m=dx, error_north_m=dy, error_m=gap)


def build():
    check_evidence()
    previous = read_csv(AUDIT/"localities.csv")+read_csv(coastal.OUT/"additions.csv")
    extra = [*sections(), *chemistry(), *groups(previous)]
    rows = previous+extra
    if len({z["id"] for z in rows}) != len(rows) or [z["id"] for z in extra if z["kind"]] != [KEY]:
        raise ValueError("Station IDs or accepted evidence changed")
    files = publication_files(f"{SLUG}/teo", VENT, DEFINITION, rows, REPORTED, FITTING, source_dir=SOURCE)
    for old, new in ((coastal.REPORTED, REPORTED), (coastal.FITTING, FITTING)):
        if not files[new].startswith(old.read_bytes()):
            raise ValueError(f"Coastal edition changed at {old}")
    if files.pop(OUT/"localities.csv") != csv_bytes(list(rows[0]), rows):
        raise ValueError("Different ledger")
    probes = json.loads(files[OUT/"archive-sites.json"])["sites"]
    before = json.loads((AUDIT/"archive-sites.json").read_bytes())["sites"]
    if probes[:len(before)] != before or len(probes) != len(before)+13:
        raise ValueError("Recheck spatial evidence")
    for label, items in (("additions", extra), ("nearest", list(distances(extra, previous))),
                         ("map-check", list(registration()))):
        files[OUT/f"{label}.csv"] = csv_bytes(list(items[0]), items)
    receipt = json.loads(files[OUT/"provenance.json"])
    receipt.update(previous_edition_sha256={p.relative_to(ROOT/"data").as_posix(): v for p, v in PREVIOUS.items()},
                   previous_rows_reviewed=len(previous), additional_rows_reviewed=len(extra),
                   additions_sha256=sha256(files[OUT/"additions.csv"]).hexdigest(),
                   archive_sha256=sha256(files[OUT/"archive-sites.json"]).hexdigest(),
                   assay_counts_sha256=digest(OUT/"assay-counts.csv"))
    if receipt["rows_fitted"] != 330 or receipt["distinct_fitted_coordinates"] != 330:
        raise ValueError("Lake survey shape changed")
    files[OUT/"provenance.json"] = json_bytes(receipt)
    return files


def run(verify=True):
    files = build()
    for p, data in files.items():
        if verify:
            if p.read_bytes() != data:
                raise ValueError(f"Changed lake edition at {p}")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    for p, data in run(parser.parse_args().verify).items():
        print(sha256(data).hexdigest(), p.relative_to(ROOT))
