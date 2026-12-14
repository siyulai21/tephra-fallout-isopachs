"""Prespecified, signed field challenges. No fitted estimates enter these decisions."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.european_airfall import COLUMNS
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks import spurr_1992_geodesy as geo
from src.empirical_isopach.core.fitting import fitting_bytes


def cases(fig):
    """Each scenario starts from the principal observations."""
    yield "principal", "baseline", "Reviewed primary field survey", {}
    if fig == 8:
        yield "literal-join", "first", "Apply the station numbers literally in both tables.", {"literal": [2, 3]}
        yield "late-ranges", "first", "Treat the two percolated snow spans as literal deposit ranges.", {"restore": [9, 10]}
        yield "without-late", "first", "Withhold both 1993 snow observations.", {"omit": [9, 10]}
        yield "without-finger", "first", "Withhold the rounded community report at Finger Lake.", {"omit": ["FL"]}
        yield "without-manley", "first", "Withhold the two-place summary at Manley Hot Springs.", {"omit": ["MHS"]}
        yield "manley-upper", "first", "Relax the shared Manley interval to its upper endpoint.", {"weaken": ["MHS"]}
        yield "without-communities", "first", "Remove both named June reports.", {"omit": ["FL", "MHS"]}
        yield "july-only", "second", "Restrict support to the 3 July 1992 transect.", {"omit": [9, 10, "FL", "MHS"]}
        yield "denali-kantishna", "second", "Test Kantishna as one possible place for the Denali report.", {"denali": "1404435"}
        yield "denali-lake", "second", "Test Wonder Lake as another possible place for the same report.", {"denali": "1412242"}
        yield "without-j1", "first", "Test leverage of the north-flank thickness closest to the vent.", {"omit": [1]}
    if fig == 11:
        yield "granular-snow", "first", "Read the full diffuse snow span as tephra.", {"restore": [8]}
        yield "wellhead", "first", "Accept the depth despite the loading discrepancy at the wellhead.", {"restore": [22]}
        yield "porch", "first", "Treat the possibly reworked porch thickness as intact.", {"restore": [27]}
        yield "literal-depths", "second", "Use all numerical stations as printed.", {"restore": [8, 22, 27]}
        yield "rock-only", "second", "Limit the Capps Glacier depth to the two selected rock samples.", {"rock": True}
        yield "without-uneven", "second", "Omit the uneven proximal deposit.", {"omit": [2]}
        yield "without-ridge", "first", "Withhold the CRP ridge depths with discordant heights.", {"omit": [3, 4]}
        yield "anchorage-map", "second", "Place the picnic table at the Anchorage symbol.", {"map": [47]}
        yield "without-anchorage", "second", "Withhold the locally reported Anchorage depth.", {"omit": [47]}
    if fig == 16:
        yield "snow-depth", "first", "Restore the anomalous half millimetre in snow.", {"restore": [6]}
        yield "metal-depth", "first", "Restore the half millimetre on metal.", {"restore": [49]}
        yield "literal-depths", "second", "Use all numerical stations as printed.", {"restore": [6, 49]}
        yield "straight-map", "first", "Test the plate's western location for the east glacier site.", {"map": [3]}
        yield "crowded-map", "first", "Use the displaced 51 symbol next to 7.", {"map": [51]}
        yield "northwest-map", "first", "Relocate the northwestern 0.5 mm upper limit to Figure 16.", {"map": [54]}
        yield "without-northwest", "first", "Omit the northwestern limit with discordant positions.", {"omit": [54]}
        yield "without-s1", "first", "Check the thickest position near the direct-emplacement zone.", {"omit": [1]}
        yield "without-high-loading", "second", "Omit the high-loading frozen-surface site.", {"omit": [51]}
        yield "without-divide", "second", "Withhold the thickness at the uncertain Capps–Straight divide.", {"omit": [5]}
    yield "scale-origin", "second", "Use the scale bar and nearest tics for the vent.", {"origin": "scale"}
    yield "feature-origin", "second", "Use the Smithsonian Crater Peak feature coordinate.", {"origin": "feature"}


def possible_denali(gnis):
    """One regional observation, alternative placements for sensitivity only."""
    from benchmarks.spurr_1992 import BULLETIN

    if gnis not in ("1404435", "1412242"):
        raise ValueError("Review hypothetical Denali location")
    name, (x, y) = geo.gazetteer()[gnis]
    return dict(id="CP92-J-DNP", site=f"Denali National Park (hypothesis at {name})",
                longitude=f"{x:.8f}", latitude=f"{y:.8f}", kind="interval", value_cm="0.1", upper_cm="0.2",
                reference=f"Eichelberger et al. (1995), USGS Bulletin 2139, p. 11. Approximate 1–2 mm "
                          f"at Denali National Park. Speculative placement at GNIS {gnis}. {BULLETIN}")


def scenario(fig, rows, stations, vent, delta):
    from benchmarks.spurr_1992 import FINGER, MANLEY, assemble, normalized, readings

    def ids(group):
        named = {"FL": FINGER, "MHS": MANLEY}
        return {geo.key(fig, n) if isinstance(n, int) else named[n] for n in delta.get(group, [])}

    chosen = set()
    base = {s.id: s for s in stations if s.figure == fig}
    lines = readings() if "restore" in delta else None
    changes = ids("omit") | ids("restore") | ids("map") | ids("literal") | ids("weaken")
    if "denali" in delta:
        dnp = possible_denali(delta["denali"])
        if fig != 8 or any(r["id"] == dnp["id"] for r in rows):
            raise ValueError("A possible Denali location belongs to one June challenge only")
        rows = [*rows, dnp]
        changes.add(dnp["id"])
    if delta.get("rock"):
        changes.add(geo.key(11, 13))
    source = {"scale": vent["scale_only_lonlat"], "feature": (-152-14/60, 61+16/60),
              None: vent["accepted_lonlat"]}[delta.get("origin")]
    records = []
    for field in rows:
        r = deepcopy(field)
        k = r["id"]
        if k in changes:
            chosen.add(k)
        if k in ids("omit"):
            if not r["kind"]:
                raise ValueError(f"Cannot omit an unfitted site {k}")
            continue
        if k in ids("restore"):
            s = base[k]
            kind, a, b = assemble(lines[s.figure, s.number])
            r.update(kind=kind, value_cm=normalized(a), upper_cm=normalized(b) if kind == "interval" else "")
        if delta.get("rock") and k == geo.key(11, 13):
            r.update(value_cm="0.4", upper_cm="0.8")
        if k in ids("weaken"):
            if r["kind"] != "interval":
                raise ValueError(f"Cannot relax lower interval endpoint at {k}")
            r.update(kind="upper_limit", value_cm=r["upper_cm"], upper_cm="")
        if k in ids("literal") or k in ids("map"):
            x, y = geo.modern(base[k].original) if k in ids("literal") else base[k].plot
            r.update(longitude=f"{x:.8f}", latitude=f"{y:.8f}")
        kind, v = r["kind"], r["value_cm"]
        if not kind:
            continue
        comment = ""
        if k in ids("literal"):
            comment = f" Challenge uses Table 2 row {base[k].number} literally."
        if k in ids("map"):
            comment = f" Challenge uses location from Figure {fig}."
        if k in ids("restore"):
            comment = " Challenge uses the printed thickness literally."
        if k in ids("weaken"):
            comment = " Challenge retains only the reported upper endpoint."
        records.append({"EvidenceID": k, "Site": r["site"], "Lon": r["longitude"], "Lat": r["latitude"],
                        "Vent Lon": f"{source[0]:.9f}", "Vent Lat": f"{source[1]:.9f}", "Kind": kind,
                        "Thickness": v if kind == "measurement" else "",
                        "Limit_cm": v if kind in ("lower_limit", "upper_limit") else "",
                        "Lower_cm": v if kind == "interval" else "", "Upper_cm": r["upper_cm"],
                        "Reference": r["reference"]+comment})
    if chosen != changes:
        raise ValueError(f"Unknown sensitivity targets {changes-chosen}")
    return records, sorted(changes) or (["vent"] if delta else [])


def challenges(fig, rows, stations, vent, reported, fitting, output=None):
    signatures = set()
    with TemporaryDirectory() as temp:
        path = Path(temp) / "reported.csv"
        for name, priority, reason, delta in cases(fig):
            records, edited = scenario(fig, rows, stations, vent, delta)
            source = csv_bytes(COLUMNS, records)
            path.write_bytes(source)
            effective = fitting_bytes(path)
            signature = sha256(effective).hexdigest()
            if name == "principal" and (source != reported or effective != fitting):
                raise ValueError("Sensitivity baseline differs from the accepted input")
            if signature in signatures:
                raise ValueError(f"Duplicate challenge {name}")
            signatures.add(signature)
            if output is not None:
                folder = Path(output) / geo.MONTH[fig]
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{name}-reported.csv").write_bytes(source)
                (folder / f"{name}-fitting.csv").write_bytes(effective)
            kinds = Counter(r["Kind"] for r in records)
            yield dict(scenario=name, priority=priority, reason=reason, changed=" ".join(edited),
                       n=len(records), measurements=kinds["measurement"], intervals=kinds["interval"],
                       upper_limits=kinds["upper_limit"], reported_sha256=sha256(source).hexdigest(),
                       fitting_sha256=signature)
