"""Apply the second field review while retaining the first edition verbatim."""
from copy import deepcopy

from pyproj import Geod

from benchmarks.european_airfall import CASES, CI, LST, SOURCE, SOURCES, read_csv, record, sheet

GEOD = Geod(ellps="WGS84")
SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def position(row):
    return float(row["longitude"]), float(row["latitude"])


def decode_rows(slug, rows, directory, *, allow_unlocated=False):
    original = {r["id"]: deepcopy(r) for r in rows}
    current = {r["id"]: r for r in rows}
    if slug == LST:
        for n, cells in sheet(SOURCE/LST/"LSTbase.xlsx", 2, expected_sha256=SOURCES[LST]["LSTbase.xlsx"]):
            row = current.get(f"LST-{n:03d}")
            if row is not None:
                row.update(catalogue_depth_cm=cells.get("L", ""), geochemistry=cells.get("Q", ""),
                           catalogue_latitude=cells.get("D", ""), catalogue_longitude=cells.get("E", ""))
    seen = set()
    for p in read_csv(directory / "field-records.csv"):
        k = p["id"]
        if k in seen:
            raise ValueError(k)
        seen.add(k)
        if k not in current:
            located = bool(p["latitude"]) and bool(p["longitude"])
            unlocated = allow_unlocated and not (p["kind"] or p["latitude"] or p["longitude"])
            if not p["site"] or not (located or unlocated):
                raise ValueError(f"Incomplete site or coordinates: {k}")
            current[k] = record(k, p["site"], p["longitude"], p["latitude"], "", "", "")
            rows.append(current[k])
        row = current[k]
        for field in ("site", "latitude", "longitude", "source_value_cm", "source_class"):
            if p[field]:
                row[field] = p[field]
        for field in ("review_group", "kind", "value_cm", "upper_cm", "decision", "reading", "accepted_id"):
            row[field] = p[field]
        row["reference"] = " | ".join(filter(None, [row["reference"], p["reference"]]))

    vent = tuple(map(float, CASES[slug][2]))
    stations = [(x["id"], position(x)) for x in rows if x["kind"]]
    for row in rows:
        key = row["id"]
        old = original.get(key, {})
        group = row.setdefault("review_group", "anonymous S2" if row["site"] == key[3:] and
                               row["kind"] and key.startswith("S2-") else "inherited")
        row.update(prior_kind=old.get("kind", ""), prior_value_cm=old.get("value_cm", ""),
                   prior_upper_cm=old.get("upper_cm", ""), prior_source_value=old.get("source_value_cm", ""),
                   prior_latitude=old.get("latitude", ""), prior_longitude=old.get("longitude", ""),
                   target_age_ka="39.85" if slug == CI else "13.006")
        row["status"] = ("new" if not old else "promoted" if not old["kind"] and row["kind"] else
                         "retired" if old["kind"] and not row["kind"] else "revisited" if key in seen else "carried")
        row["basis"] = ("catalogue or prior audit" if group == "inherited" else
                        "compiler only" if group == "anonymous S2" else
                        "conditional transfer" if group.startswith("conditional") or key in ("SP16-P1", "SP16-P2") else
                        "section map" if group=="PPF" else "see local assessment")
        row["half_retention_upper_cm"] = (format(2 * float(row["value_cm"]), "g")
                                          if group == "conditional ceiling" else "")
        for col in ("vent_km", "bearing_deg", "sector", "shift_km", "nearest_other_fit", "nearest_km"):
            row[col] = ""
        if row["latitude"]:
            loc = position(row)
            az, _, d = GEOD.inv(*vent, *loc)
            row.update(vent_km=round(d/1000, 2), bearing_deg=round(az % 360, 2),
                       sector=SECTORS[round(az/45) % 8])
            if old.get("latitude"):
                row["shift_km"] = round(GEOD.inv(*loc, *position(old))[2]/1000, 3)
            dist, sid = min((GEOD.inv(*loc, *xy)[2], sid) for sid,xy in stations if sid != key)
            row.update(nearest_other_fit=sid, nearest_km=round(dist/1000, 2))
    return rows


def coverage(slug, rows):
    """Farthest accepted evidence by sector under data deletions. No model predictions."""
    groups = ["conditional ceiling", "local variability"]
    groups += ["PPF", "POS513", "Engwell marine", "Black Sea", "anonymous S2", "proximal subtraction"] if slug == CI else ["Hahn & Opp"]
    result = []
    for drop in ["", *groups, "all minima"]:
        for sector in SECTORS:
            sites = [r for r in rows if r["kind"] and r["sector"] == sector and
                     r["review_group"] != drop and
                     not (drop == "Black Sea" and r["id"] == "M72-24-GC3") and
                     not (drop=="proximal subtraction" and r["id"] in ("SP16-P1","SP16-P2")) and not (drop=="all minima" and r["kind"]=="lower_limit")]
            positive = [r for r in sites if r["kind"] != "upper_limit"]
            outer = max(positive, key=lambda r:r["vent_km"], default={})
            result.append(dict(omitted=drop or "none", sector=sector, observations=len(sites),
                               upper_only=len(sites)-len(positive), outer_positive_id=outer.get("id",""),
                               outer_positive_km=outer.get("vent_km","")))
    return result
