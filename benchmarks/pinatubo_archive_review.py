"""Join station logs to archival map probes without duplicating a likelihood row."""

import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .pinatubo import csv_bytes, json_bytes, run
from .pinatubo_offshore import AUDIT, INPUT, REV, SRC, giant_box_events, read


def _distances(points, sites):
    """Great-circle distances in km on the same sphere for both catalogues."""
    lon, lat = np.radians(points).T[:, :, None]
    x, y = np.radians(sites).T
    z = np.sin((lat - y) / 2) ** 2 + np.cos(lat) * np.cos(y) * np.sin((lon - x) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(z, 0, 1)))


def _one_omission(points, sites):
    """Necessary error per location if all but one of each list can be aligned.

    A common isometry preserves every distance between matched marks. Each
    distance can change by at most twice the position error. For a proposed
    pair, compare their two sorted lists of distances, including self. After
    deleting one neighbour on either side the kth entry lies between the old
    kth and (k+1)st. A gap between these intervals therefore rules out a pair
    if it exceeds twice the error. Passing cannot identify a counterpart.
    """
    u = np.sort(_distances(points, points))[:, None, :]
    v = np.sort(_distances(sites, sites))[None, :, :]
    gaps = np.maximum(u[..., :-1] - v[..., 1:], v[..., :-1] - u[..., 1:])
    return np.maximum(0.0, gaps.max(axis=2)) / 2


def _capacity(cost, km):
    match = maximum_bipartite_matching(csr_matrix(cost <= km), perm_type="column")
    return int(np.count_nonzero(match >= 0))


def _required(cost, count):
    if not 1 <= count <= min(cost.shape) or not np.isfinite(cost).all():
        raise ValueError("Invalid matching request")
    values = np.unique(cost)
    low, high = -1, len(values) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if _capacity(cost, values[mid]) >= count:
            high = mid
        else:
            low = mid
    return float(values[high])


def survey_check():
    """Test the 1996 open marks against the residual SO95 register. No new joins."""
    events = {v[0]: v for casts in giant_box_events().values() for v in casts}
    labelled = {"GIK" + r["station"] for r in read(SRC / "wiesner-wang-table-1.csv") if r["core"]}
    marks = read(AUDIT / "survey-coverage/wiesner-1996-open-symbols.csv")
    mark_ids = [r["figure_id"] for r in marks]
    if (
        (len(events), len(labelled), len(marks)) != (47, 10, 37)
        or not labelled <= events.keys()
        or len(set(mark_ids)) != len(marks)
    ):
        raise ValueError("SO95 survey inventory changed")
    remaining = sorted(set(events) - labelled)
    pts = np.array([[float(r["map_lon"]), float(r["map_lat"])] for r in marks])
    sites = np.array([[float(events[k][7]), float(events[k][6])] for k in remaining])
    station = remaining.index("GIK17943-1")
    mark = mark_ids.index("WW-open-16")
    if not np.isfinite(pts).all() or not np.isfinite(sites).all():
        raise ValueError("Missing SO95 coordinate")
    if tuple(sites[station]) != (117.55333, 18.95):
        raise ValueError("Recheck the degree discrepancy at 17943")
    result = {}
    for role, offset in (("register", 0), ("western", -4)):
        test = sites.copy()
        test[station, 0] += offset
        direct = _distances(pts, test)
        gaps = _one_omission(pts, test)
        # Nine southern marks compete for eight boxes. A complete assignment
        # must connect at least one southern mark to a northern box.
        south = pts[:, 1] < 12
        north = test[:, 1] >= 12
        result[role] = dict(
            southern_marks=int(south.sum()),
            southern_boxes=int((~north).sum()),
            shortest_crossing_km=float(direct[south][:, north].min()),
            within_15=_capacity(direct, 15),
            within_41=_capacity(direct, 41),
            required_36_km=_required(direct, 36),
            required_37_km=_required(direct, 37),
            nearest_16_km=float(direct[mark].min()),
            nearest_16=remaining[direct[mark].argmin()],
            lower_bound_36_km=_required(gaps, 36),
            possible_pairs_at_50=_capacity(gaps, 50),
        )
    return result


def _review_surface_links(review):
    """Revise interpretations in the ledger while preserving historical query inputs."""
    notes = {
        "SO95-17921": "4 cm is the depth of ash below the surface.",
        "SO95-17943": (
            "Disputed position. Longitude is the historical query at 117.55333 E. "
            "The detailed cruise maps, transit, depth and corrected 2005 plate favour "
            "a location near 113.55333 E at the same latitude. Exact fix unknown."
        ),
        "SO95-17954": "46 cm recovery in the register versus 40 cm in digital event metadata.",
        "SO95-17958": "11°37.1′ N in the station list and ash study versus 37.3′ in the box table.",
        "SO95-17963": "Shipboard -1 was a net haul and -2 a box. The digital surface edition uses -1.",
        "SO95-17965": "2 June in the cruise register versus 1 June in the digital edition.",
        "WW-open-16": "Its nearest remaining registered box changes if 17943 moves west. No secure link.",
        "W04-probe-14": "The 1998 SO132_22 cast lies about 0.20 km from WW-17923-1. Keep visits separate.",
    }
    for record in review:
        key = record["id"]
        if key.startswith("SO95-") and record["reading"] == "inspected_no_bed":
            record["reading"] = "ash_column_dash"
        if key in {"SO95-17953-2", "SO95-17953-3"}:
            record["reading"] = "unresolved_surface_link"
            record["decision"] = (
                "One unsuffixed 17953 surface record shared between two candidate casts. "
                "Digital metadata point to -2, box geometry to -3. "
                "Use only the separate targeted readings for thickness."
            )
        if key in notes:
            record["decision"] += " " + notes[key]


def inventory():
    parent = json.loads((AUDIT/"archive-probes.json").read_text())
    rows = {r["EvidenceID"]:r for r in read(INPUT)}
    old_marks = read(AUDIT/"survey-coverage/wiesner-1996-open-symbols.csv")
    marks = {r["figure_id"]:r for r in old_marks}
    events = giant_box_events()
    review = []
    for site in parent["sites"]:
        site["original_id"] = site["id"]
        marker = marks.get(site["id"])
        if marker:
            nearby=marker["nearby_box_core_events_within_15_km"]
            site["inspection"] += " Nearby registered casts (possible matches only): "+(nearby or "none within 15 km")+"."
        elif site["name"] in {"SO132_24","SO132_33","SO132_47"}:
            key="W09-"+site["name"].split("_")[1]
            site["id"]=key
            site["in_principal_as"]={"W09-24":"interpreted_lower_limit","W09-33":"interpreted_measurement","W09-47":"interpreted_measurement"}[key]
            site["inspection"]+=" Wetzel's named X-ray section resolves the primary ash. See principal-decisions.csv."
            if key=="W09-47":
                site["reading"]="dispersed_no_continuous_bed"
        review.append(dict(id=site["id"],original_id=site["original_id"],site=site["name"],reading=site["reading"],lon=site["longitude"],lat=site["latitude"],reference=site["reference"],decision=site["inspection"]))
    core = rows["W08-404"]
    observed = dict(id=core["EvidenceID"], name=core["Site"], archive="marine box core",
                    latitude=float(core["Lat"]), longitude=float(core["Lon"]), reading="dispersed_no_continuous_bed",
                    confidence="secure", reported_fallout_limit_cm=None, in_principal_as="interpreted_measurement",
                    reference="Wetzel (2008), Figs. 2 and 5B; Hess Table 1 group 11",
                    inspection="Original 5 cm ash completely mixed by Scolicia; reconstructed point. Separate from the 0–8 cm X-ray window.")
    parent["sites"].append(observed)
    review.append(dict(id=observed["id"], original_id="H01-11", site=core["Site"], reading=observed["reading"],
                       lon=core["Lon"], lat=core["Lat"], reference=observed["reference"], decision=observed["inspection"]))
    for row in read(REV/"so95-surface.csv"):
        st=row["station"]
        key="SO95-"+st
        casts=events.get(st,[])
        selected=[v for v in casts if "WW-"+v[0][3:] in rows]
        if len(casts)>1 and not selected:
            # Where several casts exist and no original quantitative match identifies one,
            # retain the group and use its first registered deployment as a locator.
            selected=casts[:1]
        for event in selected or casts[:1]:
            ident=key if len(selected)<2 else key+"-"+event[0].split("-")[-1]
            status,note="inspected_no_bed","Dash in the inspected ash column."
            if row["ash"]!="dash":
                status,note="occurrence_only","Shipboard reading: "+row["ash"]+". Check the focused tephra analysis for the fitted value."
            elif "WW-"+event[0][3:] in rows:
                status,note="occurrence_only","Shipboard dash conflicts with targeted ash study's positive observation; retain the focused primary reading."
            note+=" Water: "+row["water"]+". Surface: "+row["surface"]+"."
            s=dict(id=ident,name=event[0],archive="marine box core",latitude=float(event[6]),longitude=float(event[7]),
                   reading=status,confidence="secure",reported_fallout_limit_cm=None,reference="Sarnthein et al. 1994, sec. 3.4, surface Table 1; PANGAEA SO95 "+event[0],inspection=note)
            if key in rows:
                s["in_principal_as"]="interpreted_upper_limit"
                s["inspection"]+=" An independently logged underlying homogeneous unit supports a conditional inventory ceiling."
            elif status=="inspected_no_bed":
                s["inspection"]+=" No secure local retention calibration for original fallout."
            parent["sites"].append(s)
            review.append(dict(id=ident,original_id="",site=s["name"],reading=status,lon=s["longitude"],lat=s["latitude"],reference=s["reference"],decision=s["inspection"]))
        if not casts:
            review.append(dict(id=key,original_id="",site="GIK"+st,reading=row["ash"],lon="",lat="",reference="SO95 surface Table 1",decision="No unique position in the archived box-corer register. Retain the shipboard entry."))
    # Link the additional X-ray sections to any existing survey station. Two
    # named SO114 casts have a usable Hess location but no earlier survey query.
    illustrated=read(REV/"wetzel-2008-sections.csv")
    by_station={s["name"]:s for s in parent["sites"]}
    prior={r["evidence_id"]:r for r in read(AUDIT/"full-evidence.csv")}
    for record in illustrated:
        station=record["cruise_station"]
        source="Wetzel (2008), Fig. "+record["figure"]
        if station in by_station:
            matched=by_station[station]
            matched["inspection"] += " "+source+". "+record["field_decision"]
            next(r for r in review if r["id"]==matched["id"])["decision"]=matched["inspection"]
        elif record["site"] in {"402", "408"}:
            locator=prior[{"402":"H01-09","408":"H01-12"}[record["site"]]]
            site=dict(id="W08-"+record["site"], name=station, archive="marine box core",
                      latitude=float(locator["latitude"]), longitude=float(locator["longitude"]),
                      reading="occurrence_only", confidence="secure", reported_fallout_limit_cm=None,
                      reference=source+"; Hess Table 1", inspection=record["field_decision"])
            parent["sites"].append(site)
            review.append(dict(id=site["id"], original_id=locator["evidence_id"], site=station,
                               reading=site["reading"], lon=site["longitude"], lat=site["latitude"],
                               reference=site["reference"], decision=site["inspection"]))
    _review_surface_links(review)
    return {
        REV / "archive-probes.json": json_bytes(parent),
        REV / "marine-site-decisions.csv": csv_bytes(review[0], review),
    }


if __name__ == "__main__":
    run(inventory, __doc__)
