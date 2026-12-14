"""Screen a pinned BOOM analysis table for follow-up in original field studies.

Read the user's local copy only. Publish aggregates, never a substitute
row-level catalogue. No event reassignment, contour or fit is computed.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha1, sha256
import io
from itertools import combinations
import json
from pathlib import Path
import re

from pyproj import Geod

from benchmarks.sakurajima_satsuma import csv_bytes

OUT = Path(__file__).resolve().parents[1]/"data/audits/andes-boom"
REVISION = "6971f2dc2d5cf945006a06a680e35bda24564218"
DIGEST = "2122dfd29c9aad78f7e71a5f68a85373de9c28af243dd282d5cf80305e8c1dd0"
GIT_BLOB = "62bc31c3b6c6c0dcf2eec43525344e84539ef22d"
GEOD = Geod(ellps="WGS84")
LEADS = {"R1", "Lepué", "Neltume", "A1", "MB1", "MB2", "Ho", "H1", "H2", "Vcha-2008",
         "Calbuco 2015", "Hudson1991", "Enco", "Huilo", "Pirehueico"}
NUMBER = r"(?:0|[1-9]\d*)(?:\.\d+)?"


def reading(value):
    """Preserve presence, bounds and ranges. Reject unrecognized or nonpositive numbers."""
    token = value.strip()
    if token in ("", "cryptotephra"):
        return (token or "blank",)
    m = re.fullmatch(f"([~>]?)({NUMBER})(?:-({NUMBER}))?", token)
    if not m:
        raise ValueError(f"Unsupported token {value!r}")
    prefix, first, second = m.groups()
    v = Decimal(first)
    if v <= 0:
        raise ValueError("Inspect zero separately")
    if second:
        if prefix or Decimal(second) <= v:
            raise ValueError("Inspect range")
        return "range", v, Decimal(second)
    return {"": "number", "~": "approximate", ">": "lower_bound"}[prefix], v


def records(path):
    b = path.read_bytes()
    if sha256(b).hexdigest() != DIGEST or sha1(f"blob {len(b)}\x00".encode()+b).hexdigest() != GIT_BLOB:
        raise ValueError("Wrong BOOM edition")
    table = csv.DictReader(io.StringIO(b.decode("utf-8-sig"), newline=""))
    if len(set(table.fieldnames)) != 98:
        raise ValueError("Column names changed")
    for i, row in enumerate(table, 2):
        if None in row or None in row.values():
            raise ValueError("Ragged row")
        key = row["Volcano"], row["Event"]
        if not all(key):
            raise ValueError("Unidentified event class")
        lon, lat = (Decimal(row[k]) for k in ("Longitude", "Latitude"))
        if not (-90 < lon < -30 and -90 < lat < -20):
            raise ValueError(f"Inspect coordinates on row {i}")
        value = reading(row["DepositThickness_cm"])
        marker = "Position_Issue" in row["Flag"]
        if marker and value[0] not in ("blank", "cryptotephra") and (
                "a position equal to the volcanic center was given" not in row["FlagDescription"]):
            raise ValueError("Inspect new position flag convention")
        yield dict(index=i, event=key, pos=(lon, lat), authors=row["Authors"], source=row["DOI"],
                   kind=row["TypeOfSection"], code=row["Flag"], value=value,
                   sample=row["SampleID"], location=row["Location"], period=row["HistoricalAge"],
                   observation=row["SampleObservationID"], section=row["SectionID"],
                   token=row["DepositThickness_cm"])


def quantity(row):
    return row["value"][0] not in ("blank", "cryptotephra")


def position_candidate(row):
    """A location without the explicit placeholder flag can still be incorrect."""
    return quantity(row) and "Position_Issue" not in row["code"]


def half(v):
    """Half-unit of the last displayed place. Does not establish true rounding practice."""
    return Decimal(5).scaleb(v.as_tuple().exponent-1)


def positions(group):
    gaps = Counter()
    by_place = defaultdict(list)
    for r in group:
        by_place[r["pos"]].append(r)
    spans = {p: tuple(max(half(r["pos"][d]) for r in rows) for d in (0, 1))
             for p, rows in by_place.items()}
    for u, v in combinations(spans, 2):
        metres = GEOD.inv(*map(float, u+v))[2]
        for radius in [10, 250, 1000]:
            gaps[f"pairs_le_{radius}m"] += int(metres <= radius)
        gaps["pairs_touching_round_boxes"] += int(
            all(abs(u[k]-v[k]) <= spans[u][k]+spans[v][k] for k in (0, 1)))
    return dict(points=len(by_place),
                points_repeated=sum(len(a) > 1 for a in by_place.values()),
                points_multi_reference=sum(len({r["source"] for r in a}) > 1 for a in by_place.values()),
                points_multi_value=sum(len({r["value"] for r in a}) > 1 for a in by_place.values()),
                points_coarse=sum(max(dx, dy) >= Decimal(".005") for dx, dy in spans.values()),
                pairs_touching_round_boxes=gaps["pairs_touching_round_boxes"],
                **{f"pairs_le_{radius}m": gaps[f"pairs_le_{radius}m"] for radius in (10, 250, 1000)})


def coverage(origin, group):
    places = {r["pos"] for r in group}
    result = dict(largest_gap_deg="", min_km="", max_km="")
    if not origin or not places:
        return result
    azimuth, distance = [], []
    for pt in places:
        az, _, d = GEOD.inv(*origin, *map(float, pt))
        if d > 0:
            azimuth.append(az % 360)
        distance.append(d/1000)
    result.update(min_km=round(min(distance), 3), max_km=round(max(distance), 3))
    if azimuth:
        azimuth.sort()
        result["largest_gap_deg"] = round(max(y-x for x, y in zip(azimuth, azimuth[1:]+[azimuth[0]+360])), 2)
    return result


def summarize(event, rows, origins):
    measured = [r for r in rows if quantity(r)]
    positioned = [r for r in rows if position_candidate(r)]
    rock = [r for r in positioned if r["kind"] == "Outcrop"]
    counts = Counter(r["value"][0] for r in rows)
    return dict(volcano=event[0], event=event[1], rows=len(rows), blank=counts["blank"],
                cryptotephra=counts["cryptotephra"], quantitative=len(measured),
                quantitative_flagged=sum(bool(r["code"]) for r in measured),
                references=len({r["source"] for r in measured}),
                position_flagged=len(measured)-len(positioned),
                points_before_flags=len({r["pos"] for r in measured}),
                **positions(positioned),
                outcrop_points=len({r["pos"] for r in rock}),
                **coverage(origins.get(event[0]), positioned))


def origins():
    with (OUT/"origins.csv").open(encoding="utf-8", newline="") as f:
        return {a["Volcano"]: (float(a["lon"]), float(a["lat"])) for a in csv.DictReader(f)}


def source_groups(measured):
    """Literal citation groups are leads. Distinct identifiers can still share one core/sample."""
    by_reference = defaultdict(list)
    for r in measured:
        if r["event"][1] in LEADS:
            by_reference[r["event"], r["authors"], r["source"]].append(r)
    for (event, authors, link), group in sorted(by_reference.items()):
        located = [r for r in group if position_candidate(r)]
        n = len({r["pos"] for r in located})
        yield dict(volcano=event[0], event=event[1], citation=authors, reference=link,
                   quantitative=len(group), position_flagged=len(group)-len(located), points=n,
                   outcrop_points=len({r["pos"] for r in located if r["kind"] == "Outcrop"}),
                   flagged=sum(bool(r["code"]) for r in group))


def catalogue(rows):
    measured = [r for r in rows if quantity(r)]
    classified = [r for r in measured if r["event"][1] != "Unknown"]
    by_event = defaultdict(list)
    for r in rows:
        by_event[r["event"]].append(r)
    source_points = {(r["event"], *r["pos"]) for r in classified if position_candidate(r)}
    before = {(r["event"], *r["pos"]) for r in classified}
    unknown_points = {(r["event"], *r["pos"]) for r in measured if r["event"][1] == "Unknown"}
    lookup = origins()
    events = [summarize(k, v, lookup) for k, v in by_event.items()
              if k[1] != "Unknown" and (any(quantity(x) for x in v) or k[1] in LEADS)]
    events.sort(key=lambda x: (-x["points"], x["volcano"], x["event"]))
    signatures = list(source_groups(measured))
    summary = dict(commit=REVISION, sha256=DIGEST, git_blob=GIT_BLOB, rows=len(rows),
                   volcano_names=len({v[0] for v in by_event}), event_strings=len({v[1] for v in by_event}),
                   volcano_event_keys=len(by_event), classes=dict(Counter(r["value"][0] for r in rows)),
                   leading_space=sum(r["token"].lstrip() != r["token"] for r in rows),
                   quantitative=len(measured), section_types=dict(Counter(r["kind"] or "blank" for r in measured)),
                   labelled_event_rows=len(classified), unknown_event_rows=len(measured)-len(classified),
                   event_coordinates=len(source_points), raw_event_coordinates=len(before),
                   position_flagged=sum(not position_candidate(r) for r in measured),
                   unknown_event_coordinates=len(unknown_points),
                   labelled_event_keys=len({r["event"] for r in classified}),
                   unknown_source_named_event=sum(r["event"][0] == "Unknown" for r in classified),
                   distinct_references=len({r["source"] for r in measured}),
                   explicit_flag=sum(bool(r["code"]) for r in measured),
                   flagged_event_rows=sum("EventName" in r["code"] for r in measured))
    return summary, events, signatures


def generate(path, write=False):
    summary, events, signatures = catalogue(list(records(path)))
    tables = {"events.csv": csv_bytes(list(events[0]), events),
              "references.csv": csv_bytes(list(signatures[0]), signatures)}
    summary["outputs"] = {k: sha256(v).hexdigest() for k, v in tables.items()}
    summary["origin_sha256"] = sha256((OUT/"origins.csv").read_bytes()).hexdigest()
    tables["overview.json"] = (json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True)+"\n").encode()
    for name, body in tables.items():
        dst = OUT/name
        if write:
            dst.write_bytes(body)
        elif dst.read_bytes() != body:
            raise ValueError(f"Source replay changed {dst}")


def verify():
    """Check identities and printed aggregate arithmetic when the third-party CSV is absent."""
    x = json.loads((OUT/"overview.json").read_text())
    if (x["commit"], x["sha256"], x["git_blob"]) != (REVISION, DIGEST, GIT_BLOB):
        raise ValueError("BOOM identity changed")
    files = {"origins.csv": x["origin_sha256"], **x["outputs"]}
    for k, v in files.items():
        if sha256((OUT/k).read_bytes()).hexdigest() != v:
            raise ValueError(f"Output mismatch in {k}")
    with (OUT/"events.csv").open(encoding="utf-8", newline="") as f:
        events = list(csv.DictReader(f))
    if sum(x["classes"].values()) != x["rows"]:
        raise ValueError("Thickness classes do not close")
    if sum(x["section_types"].values()) != x["quantitative"]:
        raise ValueError("Section counts do not close")
    keys = set()
    for row in events:
        key = row["volcano"], row["event"]
        if key in keys or key[1] == "Unknown":
            raise ValueError("Repeated or pooled event")
        keys.add(key)
        if sum(int(row[k]) for k in ("quantitative", "blank", "cryptotephra")) != int(row["rows"]):
            raise ValueError("Event total does not close")
        if not 0 <= int(row["outcrop_points"]) <= int(row["points"]) <= int(row["quantitative"]):
            raise ValueError("Event location count inconsistent")
    if (sum(int(r["quantitative"]) for r in events) != x["labelled_event_rows"]
            or sum(int(r["points"]) for r in events) != x["event_coordinates"]
            or sum(int(r["points_before_flags"]) for r in events) != x["raw_event_coordinates"]
            or sum(int(r["position_flagged"]) for r in events) != x["position_flagged"]
            or sum(int(r["quantitative"]) > 0 for r in events) != x["labelled_event_keys"]
            or x["labelled_event_rows"]+x["unknown_event_rows"] != x["quantitative"]):
        raise ValueError("Events and overview disagree")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local BOOMDataset.csv from the pinned revision")
    parser.add_argument("--write", action="store_true", help="Rebuild the aggregate release")
    args = parser.parse_args()
    if args.source:
        generate(args.source, args.write)
    elif args.write:
        parser.error("--write needs --source")
    results = verify()
    print(results["rows"], "rows,", results["quantitative"], "quantitative labels,",
          results["event_coordinates"], "labelled event-coordinate pairs")
