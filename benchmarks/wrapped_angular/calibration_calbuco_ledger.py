"""Identify individual Calbuco stations by ID and independently by WGS84 position."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal

from pyproj import Geod

from .calibration_calbuco_readings import (
    Reading, alternatives, companion, compare, era, flags, proposal, reading,
)
from .calibration_calbuco_sources import Legacy, Row, index, require

GEOD = Geod(ellps="WGS84")
MATCH_M = 1.0
LIMITS = {
    "Cz.9": ">3", "Cz.17": "<1", "Cz.18": "<1", "Cz.19": "<0.01",
    "Cz.n.a.1": "<0.01", "Cz.n.a.2": ">1", "CAL002": "<1", "CAL022": "<0.05",
    "CAL039": ">1.5", "CAL044": ">1",
}
AMBIGUOUS = {"CAL028": ">0.1-0.3", "CAL029": ">0.1-0.4", "CAL030": ">0.1-0.5"}
ZEROS = {"Chile_n.a.10", "Chile_n.a.11", "Chile_n.a.14", "LB230415-1"}


def xy(row: Row, x="longitude", y="latitude"):
    lon, lat = float(row[x]), float(row[y])
    require(-75 < lon < -65 and -45 < lat < -30, "Coordinate domain or axis order")
    return lon, lat


def nearest(source: dict[str, Row], point: tuple[float, float]) -> list[tuple[float, str]]:
    return sorted((GEOD.inv(*point, *xy(s, "C", "B"))[2], name) for name, s in source.items())


def locate(source: dict[str, Row], point: tuple[float, float], name: str, *, map_row=False):
    """Never use reported amount, date or legacy fit to select the nearest site."""
    (d1, site), (d2, alternate) = nearest(source, point)[:2]
    normalized = name.removeprefix("AA-") if map_row else name
    if d1 > MATCH_M:
        require(map_row and normalized not in source, "ID without matching location")
        relation = "unmatched"
    else:
        require(d2 > MATCH_M, "Nonunique location")
        if normalized == site:
            relation = "prefix" if name != site else "name"
        else:
            require(map_row and name == "AA-0" and site == "Chile_n.a.14", "Mismatched ID")
            relation = "position_only"
    return dict(link=relation, nearest=site, nearest_m=f"{d1:.5f}",
                second=alternate, second_m=f"{d2:.5f}")


def location_rows(source: dict[str, Row], maps: list[Row], grains: list[Row]):
    grain = index(grains, "A")
    matches, out = {}, []
    for m in maps:
        name = m["A"]
        link = locate(source, xy(m, "C", "B"), name, map_row=True)
        site = link["nearest"] if link["link"] != "unmatched" else ""
        f, unit = companion(m)
        if site:
            require(site not in matches, "Duplicate companion")
            matches[site] = m
            s3 = reading(source[site]["D"])
            d, e = compare(m["D"], s3), compare(m["E"], s3)
            text = f.kind if f.kind in ("blank", "mixed", "comment", "dash") else (
                "same" if f == s3 else "different")
        else:
            require(not m["D"] and not m["E"] and f.kind in ("blank", "comment"),
                    "Unreviewed extra thickness")
            d = e = text = ""
        out.append(dict(
            map_row=m["row"], map_id=name, map_lat=m["B"], map_lon=m["C"],
            coord_source="DMS_cached" if name.startswith("EJ-") else "literal",
            d_original_mm=m["D"], e_preserved_mm=m["E"], f_wording=m["F"],
            f_unit=unit, **f.raw("f"), remarks=m["M"], grain_row=grain.get(name, {}).get("row", ""),
            **link, evidence_id="V-" + site if site else "", d_vs_s3=d, e_vs_s3=e, f_vs_s3=text))
    require(len(matches) == 116 and sum(bool(x["grain_row"]) for x in out) == 61, "Map coverage")
    require({x["map_id"] for x in out if x["d_vs_s3"] == "different"} == {"CAL112"}
            and {x["map_id"] for x in out if x["e_vs_s3"] == "different"} == {"CAL093"}
            and {x["map_id"] for x in out if x["f_vs_s3"] == "different"} ==
            {"CAL093", *(f"CAL{i:03d}" for i in range(73, 80))}, "Unexpected map comparison")
    return out, matches


def feed_comparison(s: Reading, f: Row) -> str:
    lo, hi = Decimal(f["thickness_min"]), Decimal(f["thickness_max"])
    if lo != s.first or hi != (s.first if s.second is None else s.second):
        require(f["label"] == "CAL052" and s == reading("0.1") and
                (lo, hi) == (Decimal("0.1"), Decimal("0.2")), "Unexpected numeric change")
        return "extra_maximum"
    if s.kind == "signed_range":
        return "signed_range_lost"
    if s.kind in ("upper", "lower"):
        return "inequality_lost"
    return "same"


def legacy_check(key: str, f: Row, old: Row, active: Row):
    require(old["site"] == f["label"] and
            all(old[k] == f[k] for k in ("longitude", "latitude")) and
            key == "V-" + f["label"] and bool(old["kind"]) == bool(active), "Prior identity")
    if not active:
        require(f["label"] in ZEROS | {"Cz.18", "CAL002", "CAL026"}, "Prior omission")
        return
    point = f["thickness_min"] == f["thickness_max"]
    require(active["Lon"] == f["longitude"] and active["Lat"] == f["latitude"] and
            active["Site"] == f["label"] and old["accepted_id"] == key and
            active["Kind"] == old["kind"] == ("measurement" if point else "interval") and
            not active["Limit_cm"] and old["value_cm"] == f["thickness_min"] and
            active["Thickness"] == (f["thickness_min"] if point else "") and
            active["Lower_cm"] == ("" if point else f["thickness_min"]) and
            active["Upper_cm"] == old["upper_cm"] == ("" if point else f["thickness_max"]),
            "Prior quantitative record")


def station_rows(s3: list[Row], maps: list[Row], grains: list[Row], old: Legacy):
    source = index(s3, "A")
    feed = index(old.feed, "label")
    local = index(old.localities, "id")
    active = index(old.accepted, "EvidenceID")
    require(source.keys() == feed.keys() and
            {x for x in local if x.startswith("V-")} == {"V-" + s for s in source},
            "Station roster")
    map_rows, matches = location_rows(source, maps, grains)
    gs = index(grains, "A")
    stations, choices, options = [], [], []
    for name, s in source.items():
        f = feed[name]
        key = "V-" + name
        ledger, accepted = local[key], active.get(key, {})
        legacy_check(key, f, ledger, accepted)
        match = locate(source, xy(f), f["label"])
        measure = reading(s["D"])
        status = feed_comparison(measure, f)
        dep = old.deposit[int(f["row"]) - 2]
        m = matches.get(name, {})
        notes = flags(m or None)
        gs_row = gs.get(m.get("A", ""), {})
        dates = era(s["E"])
        stations.append(dict(
            evidence_id=key, s3_row=s["row"], site_raw=s["A"], s3_lat=s["B"], s3_lon=s["C"],
            s3_cm=s["D"], measurement_date=s["E"], date_group=dates,
            **measure.raw("s3"), feed_row=f["row"], label=f["label"],
            feed_lat=f["latitude"], feed_lon=f["longitude"], feed_min_cm=f["thickness_min"],
            feed_max_cm=f["thickness_max"], feed_vs_s3=status, **match,
            deposit_row=dep["row"], deposit_cm=dep["thickness"], legacy_row=ledger["row"],
            input_row=accepted.get("row", ""), prior_kind=ledger["kind"],
            prior_probe=ledger["reading"], prior_link=ledger["linked_record"],
            prior_flag=ledger["review_flag"], map_row=m.get("row", ""),
            grain_row=gs_row.get("row", ""), flags="|".join(notes)))
        choices.append(dict(
            evidence_id=key, s3_row=s["row"], feed_row=f["row"], map_row=m.get("row", ""),
            prior_kind=ledger["kind"], s3_cm=s["D"], **proposal(name, measure, notes),
            flags="|".join(notes)))
        options.extend(alternatives(name, measure, m or None))

    def readings(kinds):
        return {r["label"]: r["s3_cm"] for r in stations if r["s3_kind"] in kinds}

    require(readings(("lower", "upper")) == LIMITS and readings(("signed_range",)) == AMBIGUOUS
            and set(readings(("zero",))) == ZEROS, "Source sign or zero roster")
    require(Counter(x["candidate_kind"] for x in choices) ==
            {"measurement": 75, "upper": 6, "lower": 4, "interval": 49, "omit": 29},
            "Candidate size")
    require(Counter(x["EvidenceID"].startswith("V-") for x in old.accepted) ==
            {True: 156, False: 49}, "Prior size")
    return {"stations.csv": stations, "companion.csv": map_rows,
            "decisions.csv": choices, "alternatives.csv": options}
