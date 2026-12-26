"""Identify the supplied Tambora observations and audit the original Snellius stations.

Run python -m benchmarks.tambora_archive --verify in the repository root.
External scans are optional. No network or private collection is required.
"""

import argparse
import csv
from datetime import date
from decimal import Decimal
from hashlib import sha256
import io
from pathlib import Path

from pyproj import Geod

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/tambora-1815"
AUDIT = ROOT / "data/audits/tambora-1815"
INPUT = ROOT / "data/replay/tambora-supplied-observations.csv"
ARCHIVE = ROOT / "data/eruptions/Tambora_tephra.csv"
OLD = "76a07a260bdc4b6430b5c0034075a3be91f7c7f762f6d1f46d985fc9ae7883cf"
HASHES = {
    "KS2014-T1.csv": "4a0a0cb05bc1193f39c79c8e897eaaa646f36941cda020ae14a119c387d4f10a",
    "snellius-positions.csv": "f1c27b7683ea5212ccb5196817e4f68be4e598c3993e1c2a894071e03dfa41f2",
    "snellius-sediments.csv": "7bc7cc8c3cab80b0c2060e13db9614012f886940532e294bda568fefb8967494",
}
DIFFERENCES = {
    "167": ("Lat", "-7.2", "-7.82"),
    "T84-27": ("Lon", "118.8", "117.8"),
    "Ternate": ("Thickness", "0.01", "0"),
}
VENT = (118.0, -8.25)
GEOD = Geod(ellps="WGS84")
WIRE = ("167", "172", "173", "180")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    if not records or any(None in r or None in r.values() for r in records):
        raise ValueError(f"Empty or malformed source: {path.name}")
    return records


def encode(records):
    buffer = io.StringIO(newline="")
    w = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    for r in records:
        if r.keys() != records[0].keys():
            raise ValueError("Different fields in output records")
        w.writerow(r)
    return buffer.getvalue().encode()


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs(source=SOURCE, external=None):
    for path, h in ((INPUT, OLD), (ARCHIVE, OLD), *((source / f, h) for f, h in HASHES.items())):
        if digest(path) != h:
            raise ValueError(f"Unexpected Tambora source bytes: {path.name}")
    inventory = rows(source / "source-register.csv")
    if len({r["source"] for r in inventory}) != len(inventory):
        raise ValueError("Duplicate source code")
    for r in inventory:
        key = r["source"]
        if r["stored"]:
            path = source / r["stored"]
        elif external is not None and (external / key).is_file():
            path = external / key
        else:
            continue
        if path.stat().st_size != int(r["bytes"]) or digest(path) != r["sha256"]:
            raise ValueError(f"Invalid external or stored source: {key}")
        if not r["stored"]:
            print("Checked external source", key)


def elapsed(start, clock):
    """Minutes since the station began. The log prints 24:00 once."""

    def minutes(text):
        hh, mm = map(int, text.split(":"))
        if not (0 <= hh < 24 and 0 <= mm < 60 or (hh, mm) == (24, 0)):
            raise ValueError(f"Invalid station time: {text}")
        return 60 * hh + mm

    diff = minutes(clock) - minutes(start)
    return diff + 1440 if diff < 0 else diff


def dd(row, part):
    """East and south, respecting the printed degree/minute split."""

    def value(direction):
        deg = int(row[f"{part}_deg_{direction}"])
        minute = float(row[f"{part}_min_{direction}"])
        if not 0 <= minute < 60 or deg < 0:
            raise ValueError("Invalid Snellius degrees or minutes")
        return deg + minute / 60

    return value("E"), -value("S")


def position(row):
    date.fromisoformat(row["start_date"])
    start = dd(row, "begin")
    category = row["position_type"]
    if category == "anchor_mean_21_to_24_depth_approx":
        if row["station"] != "317a" or any(row[k] for k in ("start_time", "end_time", "wire_time")):
            raise ValueError("Unexpected multiday anchorage")
        return start, None, None, None, None
    if category not in {"single", "track"}:
        raise ValueError("Unexpected position evidence")
    duration = elapsed(row["start_time"], row["end_time"])
    offset = elapsed(row["start_time"], row["wire_time"])
    if not 0 < duration < 1440 or offset > duration:
        raise ValueError("Wire time outside station interval")
    if category == "single":
        if any(v for k, v in row.items() if k.startswith("end_") and k != "end_time"):
            raise ValueError("Second position for a single fix")
        return start, None, None, duration, offset
    end = dd(row, "end")
    wire = tuple(a + (b - a) * offset / duration for a, b in zip(start, end, strict=True))
    return start, end, wire, duration, offset


def km(a, b):
    return GEOD.inv(*a, *b)[2] * 0.001


def site(row):
    return float(row["longitude"]), float(row["latitude"])


def degrees(value):
    return f"{value:.8f}" if value is not None else ""


def dist(value):
    return f"{value:.5f}" if value is not None else ""


def station_table(catalogue, log, sediments):
    """A sample, a deposit and the water column are different quantities."""
    if len(log) != 23 or len(sediments) != 23:
        raise ValueError("Expected 23 Snellius ash occurrences")
    sediments_by_id = {r["station"]: r for r in sediments}
    if len(sediments_by_id) != 23 or set(sediments_by_id) != {r["station"] for r in log}:
        raise ValueError("Snellius station join failed")
    old = {r["location"]: r for r in catalogue if r["reference"] == "N1943"}
    if set(old) != set(WIRE) | {"170"}:
        raise ValueError("Changed 2014 station set")
    records = []
    for entry in log:
        key = entry["station"]
        s = sediments_by_id[key]
        start, end, wire, minutes, offset = position(entry)
        chosen = wire or start
        source_position = site(old[key]) if key in old else None
        if key in old and key != "170" and old[key]["compiled_cm"] != s["reported_ash_cm"]:
            raise ValueError("Nonmatching equivalent")
        if bool(s["sampled_cm"]) == bool(s["amount"]):
            raise ValueError("Ambiguous sediment recovery")
        if s["basis_cm"] and not s["ash_fraction"]:
            raise ValueError("Incomplete ash-fraction calculation")
        if s["ash_fraction"] and not s["basis_cm"] and (key != "170" or s["amount"] != "large"):
            raise ValueError("Unknown basis for ash fraction")
        computed = ""
        if s["basis_cm"]:
            if s["evidence"] != "equivalent" or s["sampled_cm"] != s["basis_cm"]:
                raise ValueError("No usable sample basis for the mixture")
            value = Decimal(s["basis_cm"]) * Decimal(s["ash_fraction"])
            if abs(value - Decimal(s["reported_ash_cm"])) > Decimal(".5"):
                raise ValueError("Stratigraphic equivalent outside published rounding")
            computed = f"{value:.2f}"
        if bool(s["reported_ash_cm"]) != (s["evidence"] in {"bed", "equivalent"}):
            raise ValueError("Thickness must have bed or equivalent evidence")
        a, _, d = GEOD.inv(*VENT, *chosen)
        records.append(
            dict(
                station=key,
                log_page=entry["page"],
                date=entry["start_date"],
                fix=entry["position_type"],
                station_minutes=minutes,
                wire_after_start_min=offset,
                start_lon=degrees(start[0]),
                start_lat=degrees(start[1]),
                end_lon=degrees(end[0]) if end else "",
                end_lat=degrees(end[1]) if end else "",
                wire_lon=degrees(wire[0]) if wire else "",
                wire_lat=degrees(wire[1]) if wire else "",
                track_km=dist(km(start, end)) if end else "",
                position_used="wire" if wire else "anchor" if key == "317a" else "single",
                vent_km=dist(d / 1000),
                bearing_deg=f"{a % 360:.3f}",
                compiled_lon=old[key]["longitude"] if key in old else "",
                compiled_lat=old[key]["latitude"] if key in old else "",
                compiled_to_start_km=dist(km(source_position, start)) if source_position else "",
                compiled_to_end_km=dist(km(source_position, end)) if source_position and end else "",
                compiled_to_wire_km=dist(km(source_position, wire)) if source_position and wire else "",
                station_depth_m=entry["depth_m"],
                sediment_table_depth_m=s["seabed_m"],
                recovered_cm=s["sampled_cm"],
                recovered_description=s["amount"],
                calculated_equivalent_cm=computed,
                reported_ash_cm=s["reported_ash_cm"],
                evidence=s["evidence"],
                recovery=s["recovery"],
                pages=s["printed_pages"],
                qualification=s["qualification"],
            )
        )
    return records


def support(r):
    """Classify provenance for the audit, without deciding which edition to fit."""
    name = r["location"]
    if name == "Tambora":
        return "vent"
    if name in {"G6.5", "T84-27", "T84-42", "T84-37"}:
        return "later_marine_compilation"
    if name == "Ternate":
        return "non_detection_unquantified"
    if name in {"Brunei", "Bengkulu", "Banda Island"}:
        return "assigned_dust_proxy"
    if name == "Jakarta":
        return "knife_back_proxy"
    if name == "Foot of Tambora":
        return "foot_position_unresolved"
    if name in WIRE:
        return "incomplete_equivalent" if name in {"172", "173"} else "marine_equivalent"
    if name == "Gresik":
        return "upper_limit"
    if name == "Banjuwangi":
        return "range"
    if r["reported"].endswith(" ft"):
        return "later_foot_report"
    if r["reported"].endswith(" in"):
        return "inch_report"
    return "unquantified"


def crosswalk(catalogue, supplied):
    if len(catalogue) != 38 or len({r["location"] for r in catalogue}) != 38 or site(catalogue[0]) != VENT:
        raise ValueError("Expected the 37 Table 1 localities and vent")
    if len(supplied) != 28 or tuple(float(supplied[0][k]) for k in ("Vent Lon", "Vent Lat")) != VENT:
        raise ValueError("Changed supplied Tambora file")
    if [i for i, r in enumerate(supplied, 2) if r["Pseudo"]] == [28, 29] and all(
        r["Pseudo"] == "Yes" for r in supplied[-2:]
    ):
        used = iter(enumerate(supplied[:-2], 2))
    else:
        raise ValueError("Expected the last two supplied positions to be pseudo-observations")
    output = []
    discrepancies = {}
    if sum(bool(r["compiled_cm"]) for r in catalogue) != 26:
        raise ValueError("Expected 26 numeric entries, including Ternate")
    for index, r in enumerate(catalogue, 1):
        name = r["location"]
        if r["compiled_cm"]:
            number, w = next(used)
        else:
            number, w = "", dict(Lon="", Lat="", Thickness="")
        differences = []
        if number:
            for k, column in (("Lon", "longitude"), ("Lat", "latitude"), ("Thickness", "compiled_cm")):
                if Decimal(w[k]) != Decimal(r[column]):
                    differences.append((k, w[k], r[column]))
            if differences:
                if len(differences) != 1:
                    raise ValueError(f"Multiple differences for {name}")
                discrepancies[name] = differences[0]
        output.append(
            dict(
                ordinal=index,
                location=name,
                support=support(r),
                supplied_line=number,
                supplied_lon=w["Lon"],
                supplied_lat=w["Lat"],
                supplied_cm=w["Thickness"],
                compiled_lon=r["longitude"],
                compiled_lat=r["latitude"],
                compiled_cm=r["compiled_cm"],
                reported=r["reported"],
                difference=differences[0][0] if differences else "",
                offset_km=dist(km(site(r), (float(w["Lon"]), float(w["Lat"])))) if number else "",
                printed_distance_bearing=r["distance_bearing"],
                geodesic_km=dist(km(VENT, site(r))),
                reference=r["reference"],
            )
        )
    if discrepancies != DIFFERENCES:
        raise ValueError("Unexpected differences between supplied rows and compilation")
    for i, w in enumerate(supplied[-2:], 28):
        record = dict.fromkeys(output[0], "")
        record.update(
            supplied_line=i,
            supplied_lon=w["Lon"],
            supplied_lat=w["Lat"],
            supplied_cm=w["Thickness"],
            support="excluded_pseudo",
        )
        output.append(record)
    return output


def build():
    catalogue = rows(SOURCE / "KS2014-T1.csv")
    return {
        "supplied-crosswalk.csv": crosswalk(catalogue, rows(INPUT)),
        "snellius.csv": station_table(
            catalogue, rows(SOURCE / "snellius-positions.csv"), rows(SOURCE / "snellius-sediments.csv")
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--external", type=Path, help="Optionally check available scans named by source code")
    args = parser.parse_args()
    verify_inputs(external=args.external)
    for name, table in build().items():
        path = AUDIT / name
        content = encode(table)
        if args.verify:
            if content != path.read_bytes():
                raise ValueError(f"Stale Tambora recovery table: {name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
        print(name, len(table), sha256(content).hexdigest())


if __name__ == "__main__":
    main()
