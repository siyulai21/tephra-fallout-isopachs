"""Replay the May 18 Mount St. Helens field survey and the later resurvey crosswalk."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256

from pyproj import Geod, Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes, sheet

SLUG = "mount-st-helens-1980"
STEM = SLUG + "-durant-2009"
FOLDER = SOURCE / SLUG
AUDIT = ROOT / "data/audits" / SLUG
FIELD = "MSH80_location-thickness.txt"
FIELD_HASH = "81acc2e032413d66bc38c8e90bf4b766cf91598646feb010f13dd36a946a5256"
BOOK_HASH = "54e848d5316156552419310b719cbaf370269815b18cc0eb92652995abbc3c03"
CHEM_HASH = "d00b79cb227661992689944ee3ef150dbf9ce332605987a6cefcbc57713a704b"
DEFINITION = ("Mount St. Helens, 18 May 1980. Airborne fallout from the blast cloud, sustained "
              "column and co-ignimbrite plumes as recorded in the 1980 deposit survey.")
GEOD = Geod(ellps="WGS84")
TRANSECTS = {
    "ASW": "Sarna-Wojcicki, Burnt Peak to Greenhorn Buttes, June",
    "RBW": "Waitt, Tower Rock and Packwood profiles, May",
    "DZ20": "Dzurisin, Swauk Prairie to Kusshi Creek, 20 May",
    "DZ21": "Dzurisin, Sims Corner to Glade, 21 May",
    "WH": "Hays, Rock Island Dam and Ephrata profiles, summer",
    "JD": "Davis, Tucannon to Louie Creek, 21–22 May",
    "SW": "Wood, White Bird to Libby, 21 May",
    "TB": "Bateridge, Rose Crossing to Butte South, 19–21 May",
    "CAREY": "Carey series",
    "MORTON": "Named western locality",
    "MOSSYROCK": "Named western locality",
    "ZERO": "Peripheral controls of uncertain origin",
}


# Preserve the printed group for source joins. These sites have no confirmed
# link to the collection window or correction for the numbered traverse.
UNASSIGNED = {
    "WH_UNKNOWN": "Unassigned Montana site",
    "JD_UNKNOWN3": "Spokane area, observer and collection date unresolved",
    "JD_UNKNOWN4": "Spokane area, observer and collection date unresolved",
    "TBUNKNOWN": "Near Butte, traverse membership and collection date unresolved",
}


def checked(name, checksum):
    path = FOLDER / name
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Source bytes changed for {path}")
    return path


def decide(row, source, group):
    """Apply the MM column before considering the separately rounded load columns."""
    name, mm = source[0], source[6]
    if group == "ZERO":
        hold(row, "", "Cutler Table A.1 marks USGS*. Field provenance and inspection are "
             "unresolved. This map control supplies neither a measured zero nor a bound.")
    elif not mm:
        hold(row, "unclear_thickness", "The ASW row lists density alone. No bed measurement, "
             "loading, interval or recovery threshold supports a thickness constraint.")
    elif Decimal(mm) == 0:
        hold(row, "unresolved_horizon", "Zero in the 1980 transect and Cutler Table A.1. "
             "The log gives neither an inspection protocol nor a site detection scale. "
             "Adjacent positive measurements cannot establish an upper limit here.")
    else:
        reason = "Local 18 May thickness from the IAVCEI station file, MM column."
        if name in ("JD1", "JD21"):
            reason += (" The two loading columns round to zero. The original positive MM "
                       "entry takes precedence over the zero in Cutler Table A.1.")
        elif name in ("JD_UNKNOWN3", "JD_UNKNOWN4"):
            reason += (" USGS Professional Paper 1250, Fig. 336 credits Paul Weis near Spokane "
                       "without a station key. The JD prefix does not establish the observer, "
                       "date or a correction for compaction after rain.")
        elif name == "TBUNKNOWN":
            reason += (" The Butte location is consistent with the stated route endpoint. "
                       "The gap from TB34 and lack of a station key leave the date and use "
                       "of the Missoula loading conversion unresolved.")
        elif group == "TB":
            if name == "TB1":
                reason += (" Missoula 3.2 mm reference, consistent with the mean of three "
                           "uncompacted thicknesses reported in USGS OFR 80-1078.")
            else:
                reason += (" Missoula traverse. USGS OFR 80-1078 describes estimating local "
                           "thickness from collected loading calibrated at Missoula. "
                           "Treat as a published equivalent with uncertain bulk density.")
        elif name == "JD11":
            reason += (" The 70 mm maximum on the Davis profile has 44.4 and 26.7 mm "
                       "neighbors. The secondary maximum is documented by Durant et al.")
        elif name == "DZ20_2_DZ20_1":
            reason += " The two labels share one published location and thickness."
        elif group == "RBW":
            reason += " Distinct Waitt positions share a series label. Line identifies the site."
        elif group == "ASW":
            reason += (" June field reading assigned to May 18 by the compilation. "
                       "Exposure and separation from later falls remain uncertain.")
        elif group == "JD":
            reason += (" Davis sampled partly after rain had compacted the ash. "
                       "No local correction is available.")
        elif name == "WH_UNKNOWN":
            reason += (" Source label is retained. The Montana location falls outside the "
                       "published Hays transects. Observer and collection date unresolved.")
        elif group == "WH":
            reason += " Summer observation. Sample-specific exposure time is unresolved."
        elif group == "CAREY":
            reason += " The Carey entries are in mm despite the blank loading fields."
        elif name in ("MORTON", "MOSSYROCK"):
            reason += (" Ayris et al. (2015) describe proximal blast-cloud fallout in the "
                       "Mossyrock area. Town-scale location and sampling time are uncertain.")
        accept(row, "measurement", row["source_value_cm"], reason)


def survey():
    with checked(FIELD, FIELD_HASH).open(encoding="ascii", newline="") as stream:
        table = list(csv.reader(stream, delimiter="\t"))
    if table[3] != ["Sample ID", "UTM", "E", "N", "LAT", "LONG", "MM", "G/CM3", "KG/M2", "KG/M2"]:
        raise ValueError("Unexpected IAVCEI field columns")
    if table[4][0] != "MSH" or any(table[4][6:]):
        raise ValueError("Expected a vent reference in line 5")
    vent = (float(table[4][5]), float(table[4][4]))
    transforms = {str(z): Transformer.from_crs(32600 + z, 4326, always_xy=True) for z in (10, 11, 12)}
    rows = []
    for number, source in enumerate(table[5:], 6):
        if not any(source):
            continue
        label, zone, east, north, lat, lon, mm, density, variable, fixed = source + [""] * (10 - len(source))
        group = next(key for key in TRANSECTS if label.startswith(key))
        site = f"RBW-{number:03}" if group == "RBW" else label
        cm = format(Decimal(mm) / 10, "f") if mm else ""
        profile = UNASSIGNED.get(label, TRANSECTS[group])
        row = record(f"MSH-{site}", site, lon, lat, cm, group,
                     f"IAVCEI {FIELD} line {number}, {label}, column MM. Durant et al. (2009), §3.1.",
                     profile)
        xy = transforms[zone].transform(float(east), float(north))
        error = GEOD.inv(*xy, float(lon), float(lat))[2]
        if error > 10 or (fixed and abs(Decimal(mm) * Decimal("0.45") - Decimal(fixed)) > Decimal("0.05")):
            raise ValueError(f"Coordinate or unit cross-check failed for {site}")
        row.update(source_line=number, source_label=label, source_mm=mm, utm_zone=zone,
                   easting=east, northing=north, utm_discrepancy_m=f"{error:.3f}",
                   density_g_cm3=density, variable_kg_m2=variable, fixed_kg_m2=fixed)
        decide(row, source, group)
        rows.append(row)
    if (len(rows), len({(r["longitude"], r["latitude"]) for r in rows}),
            Counter(r["kind"] for r in rows)) != (235, 235, {"measurement": 180, "": 55}):
        raise ValueError("Check the survey inventory")
    return vent, rows


def resurvey(rows):
    """Compare both positive and null later observations with the 1980 survey."""
    aliases = {"DZ20_U02": "DZ20_UNKNOWN2", "JD_U02": "JD_UNKNOWN2"}
    workbook = sheet(FOLDER / "Cutler-thickness.xlsx", 1, expected_sha256=BOOK_HASH)
    if next(workbook)[1] != dict(zip("ABCDEFG", ["Site", "Collector", "Year", "N", "E", "T (mm)", "SE"])):
        raise ValueError("Unexpected Cutler sheet columns")
    out = []
    for number, c in workbook:
        site, team, year, lat, lon, mm, se = (c[k] for k in "ABCDEFG")

        def distance(r):
            return GEOD.inv(float(lon), float(lat), float(r["longitude"]), float(r["latitude"]))[2]

        nearest = min(rows, key=distance)
        metres = distance(nearest)
        link = ""
        if year == "1980":
            if metres > 0.1 or nearest["source_label"] != aliases.get(site, site):
                raise ValueError(f"Unreconciled 1980 location {site}")
            link = nearest["id"]
            decision = "Repeat of the 1980 zero. See the linked station decision."
            if nearest["kind"]:
                decision = f"Conflicts with the positive {nearest['source_mm']} mm field entry. Retain the field value."
        elif Decimal(mm) == 0:
            decision = ("No preserved layer recorded. Recovery and recognition after 38 years "
                        "are unknown at this site. No numerical bound on the 1980 deposit.")
        else:
            decision = ("Preserved layer measured decades later. Different sampling date and "
                        "preservation filter, no second 1980 deposit observation.")
        out.append(dict(sheet_row=number, site=site, collector=team, year=year, latitude=lat,
                        longitude=lon, thickness_mm=mm, se_mm=se, same_record_id=link,
                        nearest_1980_id=nearest["id"], separation_m=f"{metres:.3f}",
                        nearest_1980_mm=nearest["source_mm"], decision=decision))
    if len(out) != 141 or sum(bool(r["same_record_id"]) for r in out) != 55:
        raise ValueError("Incomplete resurvey inventory")
    return out


def build():
    vent, rows = survey()
    data = ROOT / "data/inputs"
    files = publication_files(SLUG, vent, DEFINITION, rows, data / f"{STEM}-reported.csv",
                              data / f"{STEM}-fitting.csv")
    comparison = resurvey(rows)
    files[AUDIT / "cutler-review.csv"] = csv_bytes(list(comparison[0]), comparison)
    samples = read_csv(checked("Cutler-geochemistry.csv", CHEM_HASH))
    unique = {tuple(v for k, v in r.items() if k != "Legend") for r in samples}
    if len(samples) != 427 or len(unique) != 227:
        raise ValueError("Check repeated legend groups in Cutler geochemistry")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, content in build().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay disagrees with {path}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
