"""Keep derived decisions and locators. Raw spreadsheets and row text stay external."""
from __future__ import annotations

from collections import Counter
from math import log

from .calibration_calbuco_ledger import AMBIGUOUS, LIMITS, feed_comparison, legacy_check, xy
from .calibration_calbuco_positions import groups, meters, support
from .calibration_calbuco_readings import proposal, reading
from .calibration_calbuco_sources import Legacy, Row, index, require

# An explicit allow-list applies also to --output. No full column of workbook
# positions, dates, free text or response strings is included in the release.
STATION = ("evidence_id", "s3_row", "date_group", "s3_kind", "feed_row", "feed_vs_s3",
           "deposit_row", "legacy_row", "input_row", "prior_kind", "prior_probe", "prior_link",
           "prior_flag", "map_row", "grain_row", "flags")
COMPANION = ("map_row", "map_id", "coord_source", "f_unit", "f_kind", "grain_row", "link",
             "evidence_id", "d_vs_s3", "e_vs_s3", "f_vs_s3")
DECISION = ("evidence_id", "s3_row", "feed_row", "map_row", "prior_kind", "candidate_kind",
            "point_cm", "lower_cm", "upper_cm", "omit_reason", "flags")
EXTRA = ("target_id", "map_row", "grain_row", "evidence")
OPPOSITE = ("upper_id", "lower_id", "upper_cm", "lower_cm", "distance_km", "ratio_floor",
            "log_per_km")


def select(row: Row, keep: tuple[str, ...]) -> Row:
    return {k: row[k] for k in keep}


def release(tables: dict[str, list[Row]], selection: dict):
    """The geographic diagnostics retain only public v1 coordinates as targets."""
    accepted = {r["target_id"]: r for r in tables["support.csv"] if r["group"] == "prior"}
    arc = selection["prior"]["largest_gap"]
    additions = []
    for r in tables["map-only.csv"]:
        pos = accepted[r["target_id"]]
        angle = (float(pos["bearing_deg"]) - float(arc["start_deg"])) % 360
        extent = float(pos["radius_km"]) - float(pos["outer_km"])
        require(min(angle, 360 - angle, abs(angle - float(arc["size_deg"]))) > 0.001
                and abs(extent) > 0.001, "Map-only boundary needs closer inspection")
        additions.append({**select(r, EXTRA), "prior_hull": pos["hull"],
                          "prior_gap": int(angle < float(arc["size_deg"])),
                          "beyond_prior": int(extent > 0)})
    return {
        "stations.csv": [select(r, STATION) for r in tables["stations.csv"]],
        "companion.csv": [select(r, COMPANION) for r in tables["companion.csv"]],
        "decisions.csv": [select(r, DECISION) for r in tables["decisions.csv"]],
        "alternatives.csv": tables["alternatives.csv"], "map-only.csv": additions,
        "support.csv": [r for r in tables["support.csv"] if r["target_id"].startswith("V-")],
        "close.csv": tables["close.csv"],
        "opposites.csv": [select(r, OPPOSITE) for r in tables["opposites.csv"]],
    }


def public_choices(stations: list[Row], old: Legacy):
    """Check the numerical decisions from v1 endpoints and the reported annotation codes."""
    feed = index(old.feed, "label")
    ledger = index(old.localities, "id")
    active = index(old.accepted, "EvidenceID")
    require(set(index(stations, "evidence_id")) == {"V-" + k for k in feed} and
            {int(r["s3_row"]) for r in stations} == set(range(4, 167)), "S3 locators")
    result = []
    for station in stations:
        key = station["evidence_id"]
        label = key.removeprefix("V-")
        f, l, a = feed[label], ledger[key], active.get(key, {})
        legacy_check(key, f, l, a)
        require(f["row"] == station["feed_row"] == station["deposit_row"] and
                station["legacy_row"] == l["row"] and station["input_row"] == a.get("row", "") and
                station["prior_kind"] == l["kind"] and station["prior_link"] == l["linked_record"],
                "Prior station mismatch")
        left, right = f["thickness_min"], f["thickness_max"]
        amount = left if left == right or label == "CAL052" else left + "-" + right
        if label in AMBIGUOUS or label in LIMITS:
            amount = ">" + amount if label in AMBIGUOUS else LIMITS[label][0] + amount
        measure = reading(amount)
        require(measure.kind == station["s3_kind"] and
                feed_comparison(measure, f) == station["feed_vs_s3"], "Derived status")
        notes = station["flags"].split("|") if station["flags"] else []
        result.append(dict(evidence_id=key, s3_row=station["s3_row"], feed_row=f["row"],
                           map_row=station["map_row"], prior_kind=station["prior_kind"],
                           **proposal(label, measure, notes), flags=station["flags"]))
    return result


def verify_public(tables: dict[str, list[Row]], old: Legacy):
    choices = public_choices(tables["stations.csv"], old)
    require(choices == tables["decisions.csv"], "Sensitivity differs")
    companion = tables["companion.csv"]
    require({int(r["map_row"]) for r in companion} == set(range(2, 149)) and
            Counter(r["link"] for r in companion) ==
            {"name": 95, "prefix": 20, "position_only": 1, "unmatched": 31},
            "Location matches")
    link = index([x for x in companion if x["evidence_id"]], "evidence_id")
    for station in tables["stations.csv"]:
        m = link.get(station["evidence_id"], {})
        require(all(m.get(k, "") == station[k] for k in ("map_row", "grain_row")),
                "Inconsistent companion locator")
    require({x["target_id"] for x in tables["map-only.csv"]} ==
            {"Map-" + r["map_id"] for r in companion if not r["evidence_id"]}, "Extra locations")
    # All map support targets retained in support.csv are known v1 public positions.
    positions = {"V-" + row["label"]: xy(row) for row in old.feed}
    pools = groups(old, choices)
    calculated = [r for name, group in pools.items() for r in support(positions, group, name)]
    require([{k: str(v) for k, v in x.items()} for x in calculated] == tables["support.csv"],
            "Position coverage")
    # Locations outside the released coordinates can be checked only to the extent
    # implied by the match tolerance. Exact distances require the local workbooks.
    prior = {(r["first_id"], r["second_id"]): r for r in old.close}
    pts = {r["id"]: xy(r) for r in old.localities if r["longitude"] and r["latitude"]}
    before = {(x["first_id"], x["second_id"]): x for x in tables["close.csv"] if x["prior_row"]}
    require(before.keys() == prior.keys(), "Prior pair roster")
    for pair, row in before.items():
        d = meters(*(pts[k] for k in pair))
        charge = sum(k.startswith("V-") for k in pair)
        require(f"{d:.5f}" == row["old_m"] and f"{d:.1f}" == prior[pair]["distance_m"] and
                abs(float(row["workbook_m"]) - d) <= charge + 1e-5, "Pair movement")
    for r in tables["opposites.csv"]:
        a, b = r["upper_id"], r["lower_id"]
        l = LIMITS[b.removeprefix("V-")]
        u = LIMITS[a.removeprefix("V-")]
        require(l.startswith(">") and u.startswith("<"), "Reversed bound")
        factor = float(l[1:]) / float(u[1:])
        d = float(r["distance_km"])
        require(factor == float(r["ratio_floor"]) and
                abs(d * 1000 - meters(pts[a], pts[b])) <= 2.001 and
                abs(log(factor) / d - float(r["log_per_km"])) <= 1.e-7, "Sign contrast")
