"""Replay the Layer C re-audit from the frozen visual survey and field transcriptions."""
import csv
import gzip
import math
import re
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np

from .pinatubo import GEOD, csv_bytes, json_bytes, minutes, run

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/sources/pinatubo-1991"
AUDIT = ROOT / "data/audits/Pinatubo-1991"
REV = AUDIT / "reaudit"
OLD = ROOT / "data/eruptions/Pinatubo_1991_layer_C.csv"
INPUT = OLD.with_name("Pinatubo_1991_layer_C_reviewed.csv")


# Qualify the current ledger only. Preserve the original readings and fit.
BOX_REVIEW = {
    "WW-17923-1": (
        "Core 4. Published 2.1 cm, but zero recovery in both shipboard box rows. "
        "Specimen identity and recovery unresolved. Retain conditionally."
    ),
    "WW-17953-2": (
        "Core 5. Published 0.8 cm with petrographic evidence. Recovery unspecified in the "
        "box register, 34 cm in digital event metadata. The radiograph names the station "
        "without a clear cast number. One shared surface description."
    ),
    "WW-17953-3": (
        "Core 6. Separate 0.8 cm at a different position with petrographic evidence. "
        "62 cm recovered. Station surface may refer to this cast. Do not count patches twice."
    ),
    "WW-17954-1": (
        "Core 7. Positive patches below 0.1 cm despite a dash on the shipboard form. "
        "Interpreting the local upper limit as original fallout requires retention."
    ),
    "WW-17958-1": (
        "Core 10. Ash study and station list give 11°37.1′ N, box register 11°37.3′ N. "
        "Retain the thickness and position together from the ash study."
    ),
}
AIRFIELD_REVIEW = (
    "One shared 0.5–1 cm report for 15–16 June. Facility position only. The upper endpoint "
    "bounds climactic fallout conditionally on retention and additive accumulation. "
    "Independent errors and dry measurement surfaces are unconfirmed."
)


def giant_box_events():
    """Registered GKG events only. Keep repeats and the original event order."""
    with gzip.open(SRC / "context/so95-events.html.gz", "rt") as stream:
        records = re.findall(r"<tr[^>]*>(.*?)</tr>", stream.read(), re.S)
    events, names = {}, set()
    for tr in records:
        row = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(row) > 3 and row[3] == "GKG":
            if len(row) < 9 or row[0] in names or not re.fullmatch(r"GIK[0-9]{5}-[0-9]+", row[0]):
                raise ValueError("Check SO95 box register")
            events.setdefault(row[0][3:8], []).append(row)
            names.add(row[0])
    return events


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def degrees(dms):
    degree, minute, second = map(float, dms.split())
    return degree + minute / 60 + second / 3600


def farm_position(x, y):
    # Longitude ticks (top and bottom), latitude ticks (left and right).
    lons = 120 + (1.5 + np.arange(8)*5.5)/60
    top = [50,120,190,260,330,400,470,540]
    bottom = [44.5,114.5,184.5,255,325,395.5,466,536]
    lats = 15 + (19.5 - np.arange(5)*5.5)/60
    left, right = [80,155,230,306,381], [87,162,237,312,388]
    lonfit = np.linalg.lstsq([(v,a,1) for vs,a in [(top,33),(bottom,441)] for v in vs],np.tile(lons,2),rcond=None)[0]
    latfit = np.linalg.lstsq([(a,v,1) for vs,a in [(left,23),(right,577)] for v in vs],np.tile(lats,2),rcond=None)[0]
    xy = [float(x), float(y), 1]
    return np.dot(xy,lonfit), np.dot(xy,latfit)


def profile_check():
    """Test proportional drawing against Table 2. Keep it outside the fitted input."""
    from PIL import Image

    # Centre x on the 105 dpi plate, oxygenated thickness in cm (leaf 78).
    controls = {"17949": (509, 9), "17951": (276, 6.5), "17952": (351, 11), "17962": (550, 3)}
    with Image.open(REV / "figures/so95-sections.png") as image:
        gray = np.asarray(image.convert("L"))
    results = {}
    for r in read(REV / "so95-surface.csv"):
        if not r["profile_top_y"]:
            continue
        st = r["station"]
        x, depth = controls[st]
        length = float(r["core_cm_max"])
        top, mixed, base = (int(r[k]) for k in ("profile_top_y", "base_of_mixed_y", "column_base_y"))
        # First broad dark run after the top rule. Exclude the contact
        # below the wavy section. The end is the first row after the run.
        dark = (gray[top:mixed, x - 18 : x + 18] < 150).sum(axis=1) >= 22
        edges = np.flatnonzero(np.diff(np.r_[False, dark, False])).reshape(-1, 2)
        bands = [(int(i) + top, int(j) + top) for i, j in edges if j - i >= 3 and i > 0]
        if not bands or not 0 < depth < length:
            raise ValueError(f"Check redox control for {st}")
        start, end = bands[0]
        scale = length / (base - top)
        # Sensitivity only. Anchor the drawing at (start, depth) before
        # interpolating to the bottom, with the same outward pick allowance.
        anchored = depth + (length - depth) * (mixed - start + 4) / (base - start)
        results[st] = dict(
            band_y=(start, end),
            redox_cm=depth,
            band_cm=((start - top) * scale, (end - top) * scale),
            redox_pick_max_cm=(start - top + 4) * scale,
            anchored_cm=anchored,
        )
    return results


def _hess_positions(group, events):
    """Check named SO132 stations and proposed SO140B links, never pick by distance."""
    stations = {s.replace("SO-132-", "SO132_") for s in group["stations"].split("|")
                if s.startswith("SO-132-")}
    if group["linked"].startswith("W04-SO-140-"):
        stations.add("SO140B_" + str(int(group["linked"].split("-")[-1])))
    if not stations:
        return "", ""

    # Half of 0.1 arcmin plus half of 0.00001 degree, in arcminutes.
    # Compare in decimal to include a tie at the boundary.
    x, y = group["lon_deg_min_e"], group["lat_deg_min_n"]
    lon, lat = minutes(x), minutes(y)
    def compatible(original, logged):
        deg, m = original.split("°")
        delta = (Decimal(logged) - Decimal(deg)) * 60 - Decimal(m)
        return abs(delta) <= Decimal("0.0503")

    offsets, matches = [], []
    for station in sorted(stations):
        casts = sorted(events[station], key=lambda row: row["event"])
        for cast in casts:
            a, b = cast["longitude"], cast["latitude"]
            metres = GEOD.inv(lon, lat, float(a), float(b))[2]
            offsets.append(f"{cast['event']}={metres:.0f}")
            if compatible(x, a) and compatible(y, b):
                matches.append(cast["event"])
    return "|".join(offsets), "|".join(matches) or "none"


def build():
    assert sha256(OLD.read_bytes()).hexdigest() == "2899fd9e79d88f81065dc87e50da41e0673b525bf370b6788a8f72d4ad14f5ce"
    rows = {r["EvidenceID"]: dict(r,Lower_cm="",Upper_cm="") for r in read(OLD)}
    changes = []
    baseline = list(rows.values())[0]
    def put(key, kind, low, high, cite, rationale, *, name=None, xy=None):
        if key not in rows:
            lon,lat = xy
            rows[key] = dict.fromkeys(baseline,"")
            rows[key].update(EvidenceID=key,Site=name,Lon=f"{lon:.6f}",Lat=f"{lat:.6f}",
                             **{k:baseline[k] for k in ["Vent Lon","Vent Lat"]})
        row=rows[key]
        previous = row["Kind"]+" "+(row["Thickness"] or row["Limit_cm"])
        row.update(Kind=kind,Thickness="",Limit_cm="",Lower_cm="",Upper_cm="")
        if kind=="interval":
            row.update(Lower_cm=low,Upper_cm=high)
        elif kind=="measurement":
            row["Thickness"]=low
        else:
            row["Limit_cm"]=low if kind=="lower_limit" else high
        changes.append(dict(evidence_id=key,site=row["Site"],longitude=row["Lon"],latitude=row["Lat"],
                            prior=previous.strip(),kind=kind,point_or_bound_cm=row["Thickness"] or row["Limit_cm"],
                            lower_cm=row["Lower_cm"],upper_cm=row["Upper_cm"],source=cite,interpretation=rationale))

    events = {}
    for cast in read(SRC/"pangaea-coring-events.csv"):
        station = (cast["alias"] or cast["event"]).rsplit("-", 1)[0]
        events.setdefault(station, []).append(cast)
    hess_log=[]
    for r in read(SRC/"hess-table-1.csv"):
        key = "H01-"+r["site"].zfill(2)
        raw = r["thickness_mm"]
        linked = r["linked"] or key
        offsets, matches = _hess_positions(r, events)
        if key == "H01-05":
            r["qualification"] = "Nearby SO140B-25 casts fall outside combined rounding of the printed coordinates."
        if re.fullmatch(r"\d+–\d+",raw) and linked in rows and (
            key in rows or linked.startswith("W04-")):
            lo,hi=(int(v)/10 for v in raw.split("–"))
            if rows[linked]["Thickness"]:
                assert lo <= float(rows[linked]["Thickness"]) <= hi
            note = "Observed replicate span at this station. Named cruise casts and any direct bulk reading count once."
            decision="replicate interval"
            if linked.startswith("W04-SO-140-"):
                decision = "interval pooled across nearby stations on different cruises"
                note = ("Project grouping across cruises. The later reading falls within the earlier "
                        "range. Use that range once at the later station, assuming local comparability. "
                        + r["qualification"])
            put(linked,"interval",lo,hi,"Hess Table 1 "+key+" "+r["stations"],note)
        elif key in rows or r["linked"]:
            decision="retained direct or phase-qualified reading; see historical selection and marine review"
        else:
            decision="questionable or missing thickness; parentheses give no direction of error"
        if r["site"]=="15":
            decision="table dash; see nearby Wetzel 247 and its direct nondetection evidence"
        hess_log.append(dict(**r,principal_evidence_id=linked if linked in rows else "",decision=decision,
                             event_separation_m=offsets,within_printed_rounding=matches))
    put("WW-17922-1","interval",1.9,2.0,"SO95 surface Table 1; Wiesner & Wang Table 1",
        "Two published readings of the same early box-core bed. Exclude pooled, offset Hess revisits.")
    # The two early nearshore cores resolve a coarse basal component even if
    # some of the fine cap belongs to a later phase (SO114 report, sec. 3.4).
    for core, total, maximum in [("17920",6.0,6.5),("17921",6.2,6.2)]:
        put("WW-"+core+"-1","interval",round(total-3.5,1),maximum,
            "Wiesner & Wang Table 1 and Fig. 2; SÜDMEER sec. 3.4; SO95 surface Table 1; Hess groups 1–2",
            "The early cores each have an approximately 1 cm fine cap. Conservatively allow the full 3.5 cm upper-unit maximum reported for the same nearshore latitude band to be non-target. Original basal coarse airfall supplies the lower endpoint. Upper endpoint includes the full early bed and the verified range at 17920; uncertain later reworked 17921 measurements are excluded.")
        hess_log[0 if core=="17920" else 1]["decision"]="same early station; see the phase-qualified principal interval"
    for r in read(AUDIT/"survey-coverage/david-schematic.csv"):
        put("D96-"+r["site"],"lower_limit",float(r["coarse_unit_cm"]),None,"David et al. Table 1 and Fig. 3",
            "Retained coarse June 15 pumice only. Assume in-place fallout without local addition. Approximate survey position; nearby surveys may share local conditions.",
            name=r["site"]+" pumice section",xy=(float(r["approximate_lon"]),float(r["approximate_lat"])))
    pits=read(REV/"quimbo-pits.csv")
    for group in ["P1","P2","P3","P4"]:
        members=[r for r in pits if r["group"]==group]
        min_cm=min(int(r["coarse_base_cm"])-int(r["coarse_top_cm"]) for r in members)
        a=members[0]
        put("Q20-"+group,"lower_limit",min_cm,None,"Quimbo Tables 3.3, A3.1 and A4.1; Fig. 3.3",
            "Smallest retained coarse pumice thickness among nearby pits, conditional on the identified June 15 pumice remaining in place. Fine ash, topsoil and transported material are excluded. Pit a supplies the representative GPS location.",
            name=a["reported_land_use"]+" "+group,xy=(degrees(a["longitude_dms"]), degrees(a["latitude_dms"])))
    for r in read(REV/"quimbo-farms.csv"):
        if r["decision"]=="upper":
            put("Q20-"+r["site"],"upper_limit",None,int(r["interview_cm"].strip("<")),
                "Quimbo Table 6.1 col. 6 and Fig. 6.1",
                "Retrospective all-phase loading on an ash-classified farm. Conditional ceiling assumes recall includes the full local bed without underestimation. Column 8 is a published isopach.",
                name=r["barangay"]+" "+r["site"],xy=farm_position(r["printed_figure_x"],r["printed_figure_y"]))
    put("WW-SCS-C","measurement",0.8,None,"Wiesner & Wang Table 1, trap SCS-C; Wiesner et al. (1995)",
        "One conditional bulk equivalent. The reported 9 kg/m² gives 0.81 cm at grain density "
        "2.34 g/cm³ and solid fraction 0.475. Assumes representative capture and packing. "
        "Shallow rotation failure, deep carryover and recovery loss prevent an independent "
        "mass check from the cup records. Nearby cores agree numerically.",
        name="SCS-C sediment-trap mooring",xy=(115+6.4/60,14+36.1/60))
    probes={r["station"]:r for r in read(AUDIT/"survey-coverage/wiesner-2004-station-probes.csv")}
    for station,kind,lo,hi,locator,why in [
        ("24","lower_limit",1.,None,"Fig. 7A","Approximate sharp-based surviving bed, assuming local mixing removed material from the bed without importing additional ash."),
        ("33","measurement",2.,None,"Fig. 5B","Author's reconstructed original thickness. Same-station earlier survey marks a measured bed. Neither the mixed-window depth nor a second independent reading is fitted."),
        ("47","measurement",1.5,None,"Fig. 7C and province III discussion","No visible bed but radiography identifies completely mixed ash originally estimated at 1.5 cm. Use the author's approximate original thickness. The survey nondetection and province-specific conditional 2 cm ceiling are linked checks on this single station.")]:
        r=probes["SO132_"+station]
        put("W09-"+station,kind,lo,hi,"Wetzel (2009) "+locator,why,name="SO132-"+station,
            xy=(float(r["longitude"]),float(r["latitude"])))
    core = hess_log[10]
    assert core["stations"] == "SO-114-4"
    locator = next(r for r in read(AUDIT/"full-evidence.csv") if r["evidence_id"] == "H01-11")
    put("W08-404", "measurement", 5., None, "Wetzel (2008), Figs. 2 and 5B; Hess Table 1 group 11",
        "Author's reconstruction of the original Pinatubo ash completely mixed by large Scolicia. The 0–8 cm X-ray window is not the bed. Hess parenthesizes the disturbed 5.5–6 cm thickness at this station; keep it as a field check. The reconstructed point assumes the original bed is correctly identified.",
        name="SO114-4 (Wetzel 404)", xy=(float(locator["longitude"]), float(locator["latitude"])))
    core.update(principal_evidence_id="W08-404", decision="Wetzel Fig. 5B resolves original thickness at the same station; questioned Hess repeat retained for comparison.")
    events = giant_box_events()
    for r in read(REV/"so95-surface.csv"):
        if not r["profile_top_y"]:
            continue
        event,=events[r["station"]]
        top,clay,base=(int(r[k]) for k in ["profile_top_y","base_of_mixed_y","column_base_y"])
        # Outward edge allowance of two pixels at each contact on the 105 dpi rendering.
        cap=math.ceil(float(r["core_cm_max"])*(clay+2-(top-2))/((base-2)-(top-2)))
        put("SO95-"+r["station"],"upper_limit",None,cap,"Sarnthein et al. spade-box register, surface Table 1 and section 3.4 Figs. 1–2",
            "Clear overlying water and smooth surface above a drawn homogeneous unit. This weak inventory ceiling assumes proportional drawing, a pre-event substrate and retention of all local ash in the upper package at comparable packing. No calibrated visibility threshold.",
            name=event[0],xy=(float(event[7]),float(event[6])))
    # Preserve the confirmed land survey digitizations exactly as supplied.
    for old in read(OLD):
        if old["EvidenceID"].startswith(("P7-", "P2-", "K-")):
            assert all(rows[old["EvidenceID"]][key] == value for key, value in old.items())

    prior = {r["evidence_id"]: r for r in read(AUDIT/"full-evidence.csv")}
    revised = {r["evidence_id"]: r for r in changes}
    ledger = []
    for key, row in rows.items():
        earlier = prior.get(key, {})
        change = revised.get(key, {})
        assert change or earlier.get("accepted_csv_row"), key
        ledger.append(dict(**row, event_date="1991-06-15", unit="climactic Layer C",
                           source=change.get("source") or earlier["source"],
                           earlier_source_record=earlier.get("source_record", ""),
                           earlier_published_reading=earlier.get("published_reading", ""),
                           earlier_units=earlier.get("units",""),
                           field_decision=change.get("interpretation") or earlier["decision"],
                           earlier_position_basis=earlier.get("position_evidence", ""),
                           source_locator="source-notes.md" if change else "../"+earlier["verification"]))
        if key in BOX_REVIEW:
            ledger[-1].update(field_decision=BOX_REVIEW[key], source_locator="source-notes.md")
        if key in {"AIR-RPLL", "AIR-RPLS"}:
            ledger[-1]["field_decision"] = AIRFIELD_REVIEW
    accepted = list(rows.values())
    table = csv_bytes(accepted[0], accepted)
    kinds=Counter(r["Kind"] for r in rows.values())
    assert len({(r["Lon"],r["Lat"]) for r in rows.values()})==len(rows)
    audit=dict(cases={"principal":dict(file=INPUT.relative_to(ROOT).as_posix(),sha256=sha256(table).hexdigest(),
                  definition="June 15 climactic Layer C and its correlated marine fallout, including co-ignimbrite ash, in bulk centimetres.",counts=kinds)},
               source_inputs_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                    for p in (OLD, AUDIT/"full-evidence.csv", SRC/"hess-table-1.csv", SRC/"context/so95-events.html.gz",
                              SRC/"pangaea-coring-events.csv",
                              AUDIT/"survey-coverage/david-schematic.csv", AUDIT/"survey-coverage/wiesner-2004-station-probes.csv",
                              SRC/"wiesner-wang-table-1.csv", AUDIT/"survey-coverage/wiesner-1996-open-symbols.csv",
                              REV/"quimbo-pits.csv", REV/"quimbo-farms.csv", REV/"so95-surface.csv", REV/"source-manifest.csv",
                              REV/"figures/so95-sections.png")},
               preceding_sha256=sha256(OLD.read_bytes()).hexdigest(),
               principal_limits=[dict(evidence_id=r["evidence_id"],interpreted_upper_cm=r["point_or_bound_cm"]) for r in changes if r["kind"]=="upper_limit"])
    return {
        INPUT: table,
        REV / "localities.csv": csv_bytes(ledger[0], ledger),
        REV / "principal-decisions.csv": csv_bytes(changes[0], changes),
        REV / "hess-decisions.csv": csv_bytes(hess_log[0], hess_log),
        REV / "provenance.json": json_bytes(audit),
    }


if __name__ == "__main__":
    run(build, __doc__)
