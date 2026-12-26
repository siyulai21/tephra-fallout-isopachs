"""Generate source alternatives and geometry checks for Hōei before comparing fields."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.european_airfall import COLUMNS, ROOT, csv_bytes, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_sensitivity import effective
from benchmarks.pacific_hoei_candidate import (
    AUDIT, FIT, OLD_VENT, RELEASE, REPORT, by, file_hashes, keyed, ll, log, mark, station, table,
)
from benchmarks.pacific_hoei_miyaji import REVIEW, require
from src.empirical_isopach.core.observations import read_observations

OUT = REVIEW/"opening-study"
WORK = ROOT/"results/pacific/hoei/opening"
SOURCES = {
    AUDIT/"receipt.json": "493ca08209612891e2fad0b90b2a4be11bbddf5b5bae51c329be979e67a859eb",
    REVIEW/"makuiwa-assignment/receipt.json": "21d9651d130c42d7c1e34205eaf15b84747e393dea6b5acda8844221f8ed9cc7",
}
BROAD = tuple(log(k) for k in ("011203-1", "020804-1", "090913-2"))
FOREST = (station(61), station(62))
DIRECT_DARK = tuple(log(k) for k in ("031029-2", "031029-3", "031030-4"))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inputs():
    file_hashes()
    for p, h in SOURCES.items():
        require(digest(p) == h, f"Changed source receipt {p}")
    for k, h in json.loads((AUDIT/"receipt.json").read_bytes())["outputs"].items():
        require(digest(ROOT/k) == h, f"Changed candidate {k}")
    require(digest(REPORT) == digest(FIT), "Input convention")
    return by(read_csv(AUDIT/"localities.csv"), "id"), keyed("baba-2022/symbols", "symbol")


def B(n):
    return mark(f"B{n:03d}")


def R(n):
    return mark(f"R{n:03d}")


def evidence(ledger):
    """Return rows in ledger order. The new MK5 record exists only in explicit trials."""
    rows = {}
    for k, r in ledger.items():
        value = r["value_cm"] or r["source_value_cm"]
        if not value or not r["longitude"] or value in {"+", "0"}:
            continue
        rows[k] = dict(EvidenceID=k, Site=r["site"], Lon=r["longitude"], Lat=r["latitude"],
                       Thickness=value, Kind="measurement", Limit_cm="", Lower_cm="", Upper_cm="",
                       Reference=r["reference"])
    place = keyed("makuiwa/registration", "place")["MK5"]
    depth = [s for s in table("makuiwa/profiles") if s["place"] == "MK5" and s["horizon"] == "Ho-Ia"]
    require(len(depth) == 1 and 5*round(float(depth[0]["read_cm"])/5) == 50, "MK-5 profile")
    rows["MK85-MK5"] = dict(EvidenceID="MK85-MK5", Site="MK5", Lon=place["longitude"],
                            Lat=place["latitude"], Thickness="50", Kind="measurement", Limit_cm="",
                            Lower_cm="", Upper_cm="", Reference="Miyaji et al. (1985), Fig. 2, graphic trial")
    for key, limit in ((log("011202-1"), 4), (log("011202-2"), 2), (log("200329-2"), 78),
                       ("YB19-TR17", 9), ("NK86-fit", 14)):
        r = ledger[key]
        require(r["reading"] == "unclear_thickness" and key not in rows, "Composite evidence")
        if key.startswith("GS"):
            require(r["containing_bed_cm"] == str(limit), "GSJ host")
        rows[key] = dict(EvidenceID=key, Site=r["site"], Lon=r["longitude"], Lat=r["latitude"],
                         Thickness="", Kind="upper_limit", Limit_cm=str(limit), Lower_cm="", Upper_cm="",
                         Reference=r["reference"]+" / conditional ceiling on preserved A")
    return rows


def specifications(ledger, symbols):
    """Change individual assignments or declared groups, always relative to the 98-site candidate."""
    sites = {k: r for k, r in ledger.items() if r["kind"]}
    kml = [k for k in sites if k.startswith("HO-")]
    local = [k for k in sites if k.startswith("MY84-B")]
    regional = [k for k in sites if k.startswith("MY84-R")]
    gsj = [k for k in sites if k.startswith("GS732")]
    origin = ll(symbols["opening"])
    layers = by(read_csv(ROOT/"data/audits/fuji-1707/layer-table.csv"), "loc_id")
    split = [station(k) for k, t in layers.items() if station(k) in kml
             and t["B"].removesuffix("kg/m^2") not in ("+", "0", "")]
    require(len(split) == 34 and all(float(layers[str(int(k[-3:]))]["B"].removesuffix("kg/m^2")) > 0
                                     for k in split), "Paired A and B survey")
    proximal = {k for k, r in sites.items() if GEOD.inv(*origin, *ll(r))[2] <= 4000}
    exact = list(BROAD+FOREST)
    menu = {}

    def plan(name, note, *, omit=(), add=(), value=None, position=None, vent=origin, family="scope"):
        require(name not in menu, "Duplicate label")
        require(len(omit) == len(set(omit)) and set(omit) <= set(sites), f"Invalid deletion {name}")
        require(len(add) == len(set(add)) and not (set(add) & set(sites)), f"Invalid addition {name}")
        retained = (set(sites)-set(omit)) | set(add)
        require((set(value or {}) | set(position or {})) <= retained, f"Invalid replacement {name}")
        menu[name] = dict(family=family, reason=note, vent_lonlat=list(vent), omit=sorted(omit),
                          add=sorted(add), value_cm=value or {}, position_lonlat=position or {})
    plan("core", "Exclude MK-3 and MK-1 and the three broader white-bed identifications.", omit=exact)
    plan("candidate", "The full 98-site source candidate.")
    plan("split-only", "Require positive explicit A and B values, or a distinct white and dark pumice pair.",
         omit=set(sites)-set(split)-set(DIRECT_DARK))
    plan("proximal-split", "In the 4 km sector around the opening require a positive explicit A and B split.",
         omit=proximal-set(split))
    plan("outside-four", "Remove the 4 km terrain affected by large impacts in the 2011 description.",
         omit=proximal)
    plan("without-broad", "Omit all three GSJ identifications requiring a broader interpretation.", omit=BROAD)
    plan("revised-kml", "Only the retained 2011 records with the new depth, coordinate and origin choices.",
         omit=set(sites)-set(kml))
    plan("without-gsj", "Omit all additional GSJ readings.", omit=gsj)
    plan("without-map", "Omit all additional 1984 dots.", omit=local+regional)
    plan("without-local", "Omit the additional local 1984 dots.", omit=local)
    plan("without-regional", "Omit the additional regional 1984 dots.", omit=regional)
    plan("core-without-gsj", "Remove additional GSJ logs from the 93-site alternative.", omit=gsj+list(FOREST))
    plan("core-without-map", "Remove the 1984 map additions from the 93-site alternative.",
         omit=local+regional+exact)
    plan("revised-at-original", "Retained 2011 records at the release vent.", omit=set(sites)-set(kml),
         vent=OLD_VENT)
    for name, vent in [("release", OLD_VENT), ("release-at-opening", origin)]:
        plan(name, "Same 69 depths and site positions as the original release.",
             omit=set(sites)-set(kml), add=(station(40), station(60)), vent=vent,
             value={station(28): "4"}, position={station(72): [ledger[station(72)]["original_lon"],
                                                             ledger[station(72)]["original_lat"]]})
    # Retain the exact published evidence table and citations in these two controls.
    positions = keyed("station-registration/positions", "mark")
    marks = keyed("miyaji-review/marks", "mark")
    relief = next(p for p in table("opening-relief/symbols") if p["geometry"] == "similarity"
                  and p["region"] == "all" and p["symbol"] == "opening")
    for name, vent in (("original", OLD_VENT), ("crater-ii", ll(symbols["II"])),
                       ("crater-iii", ll(symbols["III"])), ("glo30", ll(relief))):
        plan("origin-"+name, "Change only the vent point. Keep all station coordinates fixed.",
             vent=vent, family="origin")
    for setting in ("original", "block", "all"):
        xy = {k: [positions[k[5:]][setting+"_lon"], positions[k[5:]][setting+"_lat"]] for k in local}
        plan("position-"+setting, "Shared Fig. 4B registration treatment.", position=xy, family="registration")
    xy = {k: [marks[k[5:]]["modern_lon"], marks[k[5:]]["modern_lat"]] for k in regional}
    plan("regional-modern", "Interpret the regional graticule as modern longitude and latitude.",
         position=xy, family="registration")
    plan("regional-77", "Assign the regional measurement R013 to the later presence-only KML location.",
         position={R(13): list(ll(ledger[station(77)]))}, family="registration")
    plan("hong-kml", "Reinstate KML coordinates for the 2 mm Hongō layer.",
         position=menu["release"]["position_lonlat"], family="registration")
    plan("hong-literal", "Use the KML numeral 0.02 cm at the candidate Hongō position.",
         value={station(72): "0.02"}, family="reading")
    plan("speed-round", "Use 4 cm in place of 3.5 cm.", value={station(28): "4"}, family="reading")
    plan("b033-digit", "Test the competing 16 cm interpretation at B033.", value={B(33): "16"}, family="reading")
    plan("b075-digit", "Replace the later 1 by the uncertain alternative 2 at B075.",
         omit=[station(42)], add=[B(75)], value={B(75): "2"}, family="reading")
    for name, key in (("hong", station(72)), ("ichihara", station(76)), ("speed", station(28)),
                      ("maximum", station(2)), ("dnd", station(6)), ("tarobo-1", station(54)),
                      ("b036", B(36)), ("b033", B(33)), ("b053", B(53)), ("b059", B(59)),
                      ("b043", B(43)), ("otainai", station(83)), ("fj537", station(69))):
        plan("omit-"+name, "Influence of one reading or uncertain assignment.", omit=[key], family="influence")
    for k in regional:
        plan("omit-"+k[5:].lower(), "Influence of one regional dot.", omit=[k], family="influence")
    plan("omit-distal-pair", "Remove both quantified sites beyond 100 km.",
         omit=[station(72), station(76)], family="influence")
    plan("omit-local-near", "Drop all local map additions within 750 m of any accepted KML point.",
         omit=[k for k in local if min(GEOD.inv(*ll(sites[k]), *ll(sites[j]))[2] for j in kml) <= 750],
         family="alias")
    for k in (1, 31, 33, 89, 90):
        plan("omit-site-"+str(k), "Stress one member of a close KML pair.", omit=[station(k)], family="alias")
    for retained, other in ((10, 9), (25, 28), (32, 41), (74, 76), (103, 102)):
        plan(f"swap-b{retained:03d}", "Exchange which dot is represented by the later KML observation.",
             omit=[B(retained)], add=[B(other)], family="alias")
        plan(f"omit-b{retained:03d}", "Suppress the extra observation in the disputed map pair.",
             omit=[B(retained)], family="alias")
    for n, old in ((9, 10), (13, 12)):
        plan(f"swap-r{n:03d}", "Exchange the two regional marks as the additional observation.",
             omit=[R(n)], add=[R(old)], family="alias")
    plan("regional-74", "Substitute 1984 R014 for 74 near Tobiyatsu.", omit=[station(74)],
         add=[R(14)], family="alias")
    plan("regional-r014-depth", "Use 2 cm at the later 74 position.",
         value={station(74): "2"}, family="reading")
    for n, k in ((34, 39), (42, 15), (44, 6), (47, 88), (61, 89), (71, 51)):
        plan(f"earlier-b{n:03d}", "Replace a competing KML reading with the mapped observation.",
             omit=[station(k)], add=[B(n)], family="alias")
    plan("earlier-b037", "Let B037 represent 33 instead of 31, adopting the earlier measurement there.",
         omit=[station(33)], add=[B(37)], family="alias")
    plan("distinct-dots", "Treat weak same-number links as separate exposures.",
         add=[B(n) for n in (24, 35, 51, 101)], family="alias")
    plan("distinct-clusters", "Treat all six disputed local unequal pairs as distinct exposures.",
         add=[B(n) for n in (34, 42, 44, 47, 61, 71)], family="alias")
    plan("separate-b044", "Treat B044 as another outcrop near Dainichidō.",
         add=[B(44)], family="alias")
    plan("separate-b061", "Keep the nearby 10 cm record as a distinct exposure.",
         add=[B(61)], family="alias")

    for k, name in ((61, "mk3"), (62, "mk1")):
        plan("omit-"+name, "Possible correlation with the revised proximal B unit.",
             omit=[station(k)], family="makuiwa")
    plan("omit-makuiwa", "Drop MK-1 and MK-3 as well as the three omitted disputed localities.",
         omit=FOREST, family="makuiwa")
    for k, name in ((40, "mk4"), (60, "mk2")):
        plan("restore-"+name, "Earlier attribution of a named locality to A.",
             add=[station(k)], family="makuiwa")
    for cm in (7, 70):
        plan("mk4-"+str(cm), "Treat a different part of MK-4 as the measured basal deposit.",
             add=[station(40)], value={station(40): str(cm)}, family="makuiwa")
    plan("mk4-position", "Restore 60 cm at the earlier B060 position.", add=[B(60)], family="makuiwa")
    plan("mk2-position", "Restore the 50 cm mark at the earlier B067 position as an unnamed exposure.",
         add=[B(67)], family="makuiwa")
    for k, name in ((62, "mk1"), (61, "mk3")):
        plan("b067-at-"+name, "Test the earlier 50 cm mark as the same locality, retaining later position.",
             value={station(k): "50"}, family="makuiwa")
        plan("b067-for-"+name, "Replace the named KML measurement by B067 at its own position.",
             omit=[station(k)], add=[B(67)], family="makuiwa")
    plan("restore-mk5", "Use the 1985 graphic 49.2 cm rounded to 50 at MK-5.",
         add=["MK85-MK5"], family="makuiwa")
    for cm in (45, 65):
        plan("b065-"+str(cm), "Treat the damaged map mark as a distinct primary reading at its corrected position.",
             add=[B(65)], value={B(65): str(cm)}, family="makuiwa")
    position = {B(65): [positions["B065"]["original_lon"], positions["B065"]["original_lat"]]}
    plan("b065-graticule", "Use the raw historical graticule position as a distinct pit.",
         add=[B(65)], position=position, family="makuiwa")
    plan("b065-and-mk5", "Allow independent raw-graticule 45 and MK-5 graphic 50 cm measurements.",
         add=[B(65), "MK85-MK5"], position=position, family="makuiwa")
    plan("restore-named-pair", "Restore both disputed positive KML labels interpreted as A.",
         add=[station(40), station(60)], family="makuiwa")
    plan("restore-three", "Restore the previous A attribution at all three named forest localities.",
         add=[station(40), station(60), "MK85-MK5"], family="makuiwa")
    plan("restore-map-three", "Use all three 1984 marks as distinct observations and retain MK-1 and MK-3.",
         add=[B(60), B(65), B(67)], family="makuiwa")
    for name, add in (("b055", [B(55)]), ("b057", [B(57)]), ("gsj", [log("011130-1")]),
                      ("both", [B(55), B(57)])):
        plan("tarobo-"+name, "Replace TRB02 with another reading or both 1984 exposures.",
             omit=[station(2)], add=add, family="tarobo")
    plan("tarobo-extra", "Separate B057 from the cut represented by TRB02.",
         add=[B(57)], family="tarobo")
    plan("tarobo-gsj-extra", "Allow a distinct GSJ cut.",
         add=[log("011130-1")], family="tarobo")
    zero = [B(n) for n in (62, 70, 105)]
    for key in zero:
        plan("positive-"+key[5:].lower(), "Use the 1984 positive despite a probable later zero label.",
             add=[key], family="phase conflict")
    plan("positive-three", "Use the three conflicting earlier positives at map locations.",
         add=zero, family="phase conflict")
    plan("positive-at-kml", "Use the three earlier positives at the corresponding later zero positions.",
         add=zero, position={k: list(ll(ledger[ledger[k]["compare"]])) for k in zero}, family="phase conflict")
    for k in gsj:
        plan("omit-"+k.lower(), "One fewer GSJ observation, testing location or phase identity.",
             omit=[k], family="gsj")
    plan("gsj-2011-section", "Use the 2011 section-scale estimate of 12 cm at Umagaeshi.",
         value={log("090913-2"): "12"}, family="gsj")
    plan("gsj-2020-section", "Use the 2020 section-scale estimate of 9 cm at Umagaeshi.",
         value={log("090913-2"): "9"}, family="gsj")
    plan("gsj-pale", "Assume three unconfirmed pale beds are all A.",
         add=[log(k) for k in ("020418-3", "020804-2", "020804-5")], family="gsj")
    plan("gsj-parenthesis", "Interpret the parenthesis as 6 cm of A.",
         add=[log("201005-1")], family="gsj")
    plan("gsj-graphic", "Allow a 7 cm graphic A instead of nearby FJ338.",
         omit=[station(39)], add=[log("031031-4")], family="gsj")
    plan("gsj-graphic-extra", "Allow a 7 cm graphic A at a distinct location.",
         add=[log("031031-4")], family="gsj")
    for name, keys in (("mixed", [log("011202-1"), log("011202-2")]),
                       ("whole", [log("200329-2")]), ("yubune", ["YB19-TR17"]), ("midono", ["NK86-fit"])):
        plan("ceiling-"+name, "Treat preserved A as upper-censored at the local composite. Uncalibrated stress.",
             add=keys, family="ceiling")
    return menu


def render(scenarios, ledger, symbols):
    options = evidence(ledger)
    original = read_csv(RELEASE)
    accepted = {k for k, v in ledger.items() if v["kind"]}
    blobs = {}
    for name, spec in scenarios.items():
        active = (accepted-set(spec["omit"])) | set(spec["add"])
        require(active <= options.keys(), f"Unknown station in {name}")
        rows = []
        for k, src in options.items():
            if k not in active:
                continue
            row = src.copy()
            if k in spec["value_cm"]:
                require(row["Kind"] == "measurement", "Conflicting bound")
                row["Thickness"] = str(spec["value_cm"][k])
                row["Reference"] += " / alternate reading "+name
            if k in spec["position_lonlat"]:
                row["Lon"], row["Lat"] = spec["position_lonlat"][k]
                row["Reference"] += " / alternate position "+name
            row["Vent Lon"], row["Vent Lat"] = [f"{v:.9f}" for v in spec["vent_lonlat"]]
            rows.append(row)
        require(len({(float(r["Lon"]), float(r["Lat"])) for r in rows}) == len(rows), f"Duplicate at {name}")
        if name in {"release", "release-at-opening"}:
            require([r["EvidenceID"] for r in rows] == [r["EvidenceID"] for r in original], "Release order")
            for r, ref in zip(rows, original, strict=True):
                require(all(str(r[f]) == ref[f] for f in ["Lon", "Lat", "Thickness", "Kind"]), "Release values")
                r["Reference"] = ref["Reference"]
        blobs[name] = csv_bytes(COLUMNS, rows)
    require(blobs["release"] == RELEASE.read_bytes() and blobs["candidate"] == FIT.read_bytes(),
            "Not the expected principal versions")
    digests = [sha256(blob).hexdigest() for blob in blobs.values()]
    require(len(set(digests)) == len(blobs), "Duplicate scenarios")
    return blobs


def geometry(name, spec, data, meta, ids):
    lon, lat = spec["vent_lonlat"]
    require(np.allclose([lon, lat], meta["vent_lonlat"], rtol=0, atol=1e-9), f"Origin in {name}")
    x, y = data.xy.T
    headings = np.degrees(np.arctan2(x, y)) % 360
    radius = np.hypot(x, y)
    order = np.argsort(radius)
    sector = ((headings+22.5)//45).astype(int) % 8
    gaps = np.diff(np.sort(headings), append=headings.min()+360)
    return dict(scenario=name, family=spec["family"], n=len(x), upper=int(data.censored.sum()),
                mode=effective(data, meta), nearest=ids[data.row_ids[order[0]]],
                nearest_km=round(float(radius.min()), 4), inside_4km=int(np.sum(radius <= 4)),
                inside_10km=int(np.sum(radius <= 10)), beyond_50km=int(np.sum(radius > 50)),
                farthest=ids[data.row_ids[order[-1]]], farthest_km=round(float(radius.max()), 4),
                largest_gap_deg=round(float(gaps.max()), 3),
                **{s: int(np.sum(sector == i)) for i, s in enumerate(("N", "NE", "E", "SE", "S", "SW", "W", "NW"))})


def build():
    ledger, symbols = inputs()
    specs = specifications(ledger, symbols)
    blobs = render(specs, ledger, symbols)
    checks = []
    with TemporaryDirectory() as tmp:
        p = Path(tmp)/"survey.csv"
        for name, spec in specs.items():
            p.write_bytes(blobs[name])
            d, m = read_observations(p)
            ids = {i: r["EvidenceID"] for i, r in enumerate(read_csv(p), 2)}
            row = geometry(name, spec, d, m, ids)
            spec.update(n=row["n"], mode=row["mode"], fitting_sha256=m["input_sha256"])
            checks.append(row)
    plans = {OUT/"alternatives.json": json_bytes(specs),
             OUT/"support.csv": csv_bytes(list(checks[0]), checks)}
    return plans, blobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--work", type=Path, help="Write experimental CSVs under this scratch directory")
    args = p.parse_args()
    plans, blobs = build()
    for path, data in plans.items():
        if args.verify:
            require(path.read_bytes() == data, f"Review {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        for name, data in blobs.items():
            (args.work/(name+".csv")).write_bytes(data)
    print(f"{len(blobs)} Hōei input alternatives, no fitted fields.")


if __name__ == "__main__":
    main()
