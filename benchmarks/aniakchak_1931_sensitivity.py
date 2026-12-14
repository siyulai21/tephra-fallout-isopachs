"""Signed pre-fit Aniakchak T1 field challenges. No forecast or model selection."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks import aniakchak_1931 as field
from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.aniakchak_1931_sources import CHECKS
from benchmarks.european_airfall import COLUMNS, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes


def cases():
    yield "principal", "baseline", "Reviewed T1 register.", {}
    yield "omit-62", "first", "Exclude the 0–2 cm local range represented by a mapped minimum of 1 cm.", dict(omit={"62"})
    yield "complete", "first", "Exclude all six incomplete readings fitted numerically at minima.", dict(omit=field.MINIMA)
    yield "omit-45", "first", "Omit the thickest T1 over inferred snow or ice.", dict(omit={"45"})
    yield "omit-ash", "first", "Omit the basal ash-only T1 correlations.", dict(omit=field.ASH_ONLY)
    yield "omit-repairs", "first", "Omit the one degree repair and both lost-coordinate repairs.", dict(omit={"47", "52", "66"})
    yield "gvp", "first", "Use the general Smithsonian caldera location, a deliberately displaced origin.", dict(origin="gvp")
    yield "avo", "first", "Use the AVO reference point reproduced in RDF 2025–2.", dict(origin="avo")
    yield "rim", "first", "Use the midpoint of the Fig. 11 Main Crater outline bounds.", dict(origin="rim")
    yield "short-ray", "second", "Use only the discordant short ray to site 16.", dict(origin="short-ray")
    yield "basin", "second", "Use the 550 m connected floor centroid in 3DEP.", dict(origin="basin")
    yield "omit-64", "second", "Omit the thick section with the strongest elevation conflict.", dict(omit={"64"})
    yield "omit-contacts", "second", "Omit plain map labels where the basal contact is undocumented.", dict(omit={"39", "44"})
    yield "admit-15", "second", "Test layer 15A as T1 following Fig. 16 despite conflicting Figs. 10–11.", dict(admit={"15"})
    yield "ticks", "second", "Recover lost coordinates from the Fig. 10 ticks alone.", dict(ticks={"52", "66"})
    yield "map-labels", "second", "Use seven single mapped statistics instead of the seven positive intervals.", dict(map=field.INTERVALS)
    yield "all-nad27", "second", "Transform all fitted sites and the vent as if the thesis were NAD27.", dict(datum=True)


def origin(vent, key):
    if key == "principal":
        return vent["accepted_lonlat"]
    if key in ("avo", "gvp"):
        return vent[key+"_volcano_lonlat"]
    if key == "rim":
        r, = [r for r in vent["rim_checks"] if r["figure"] == "11"]
        return r["extent_center"]
    if key == "short-ray":
        r, = [r for r in vent["rays"] if r["site"] == "16"]
        return r["inverse_lonlat"]
    if key == "basin":
        r, = [r for r in read_csv(CHECKS/"crater-basin.csv") if r["level_m"] == "550" and r["neighbors"] == "4"]
        if r["status"] != "enclosed":
            raise ValueError("Basin contour is open")
        return geo.raw(r)
    raise ValueError(key)


def scenario(rows, marks, points, vent, delta):
    if len(delta) > 1:
        raise ValueError("Each challenge changes a single field choice")
    source = origin(vent, delta.get("origin", "principal"))
    if delta.get("datum"):
        source = geo.modern(source)
    records = []
    changes = set()
    for r in rows:
        k = r["id"].removeprefix("N03-")
        kind, value, upper = r["kind"], r["value_cm"], r["upper_cm"]
        x, y = r["longitude"], r["latitude"]
        ref = r["reference"]
        if k in delta.get("admit", set()):
            if kind or k != "15":
                raise ValueError("Review additional T1 admission")
            kind, value, upper = "interval", "10", "12"
            ref += ". Alternate 15A assignment from Table 2 and Fig. 16."
            changes.add(k)
        if not kind:
            continue
        if k in delta.get("omit", set()):
            changes.add(k)
            continue
        if k in delta.get("map", set()):
            if kind != "interval":
                raise ValueError(k)
            kind, value, upper = "measurement", marks["10"][k]["label"], ""
            ref += ". Alternate single map value."
            changes.add(k)
        if k in delta.get("ticks", set()):
            lon, lat = geo.plates()["10"].point(marks["10"][k])
            x = f"{lon:.8f}"
            if k == "66":
                y = f"{lat:.8f}"
            ref = ref.split(". Fig. 10 field registration")[0] + ". Alternate Fig. 10 graticule repair."
            changes.add(k)
        if delta.get("datum"):
            x, y = (f"{v:.8f}" for v in geo.modern(points[k]))
            ref += ". Alternate NAD27 interpretation."
            changes.add(k)
        records.append(dict(EvidenceID=r["id"], Site=r["site"], Lon=x, Lat=y,
                            **{"Vent Lon": f"{source[0]:.9f}", "Vent Lat": f"{source[1]:.9f}"},
                            Kind=kind, Thickness=value if kind == "measurement" else "",
                            Limit_cm=value if kind in ("lower_limit", "upper_limit") else "",
                            Lower_cm=value if kind == "interval" else "", Upper_cm=upper, Reference=ref))
    if delta.get("origin"):
        changes.add("vent")
    elif delta.get("datum"):
        changes.add("vent")
    elif delta and changes != next(iter(delta.values())):
        raise ValueError("Unknown or unreviewed challenge target")
    return records, sorted(changes)


def challenges(rows, marks, points, vent, files, output=None):
    seen = set()
    with TemporaryDirectory() as temp:
        path = Path(temp)/"register.csv"
        for name, tier, reason, changes in cases():
            records, edited = scenario(rows, marks, points, vent, changes)
            reported = csv_bytes(COLUMNS, records)
            path.write_bytes(reported)
            fitting = fitting_bytes(path)
            if name == "principal" and (reported != files[field.REPORTED] or fitting != files[field.FITTING]):
                raise ValueError("Principal and challenge baseline differ")
            numeric = tuple(tuple(r[k] for k in COLUMNS if k != "Reference") for r in records)
            if numeric in seen:
                raise ValueError(f"Redundant numerical inputs at {name}")
            seen.add(numeric)
            if output is not None:
                folder = Path(output)
                folder.mkdir(parents=True, exist_ok=True)
                (folder/f"{name}-reported.csv").write_bytes(reported)
                (folder/f"{name}-fitting.csv").write_bytes(fitting)
            kinds = Counter(r["Kind"] for r in records)
            yield dict(scenario=name, priority=tier, reason=reason, changed=" ".join(edited),
                       n=len(records), measured=kinds["measurement"], intervals=kinds["interval"],
                       minima=kinds["lower_limit"], vent_lon=records[0]["Vent Lon"], vent_lat=records[0]["Vent Lat"],
                       reported_sha256=sha256(reported).hexdigest(), fitting_sha256=sha256(fitting).hexdigest())
