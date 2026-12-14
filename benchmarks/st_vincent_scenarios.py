"""Encode alternative St Vincent source interpretations and expose the spatial support.

No model output is read. Recreate the exact candidate CSVs on demand using --export.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.european_airfall import COLUMNS
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.st_vincent_airfall import (
    COLE, N, SOURCE, build, candidates, case, evidence_id, path, site,
)
from benchmarks.st_vincent_crater import LL, RADAR
from benchmarks.st_vincent_evidence import GEOD, ORIGIN, PAIRS
from benchmarks.st_vincent_panels import ALT73, survey
from benchmarks.st_vincent_sources import AUDIT, csv_rows, json_bytes
from src.empirical_isopach.core.observations import read_observations

# Alternative data, never substitutions selected by model predictions.
PINS = {"U1": "af169dd87ff302ed2d5b785449445986e72648ac4d8564a8cc5448e442235fa2",
        "U2": "8ab420a61b4602bd0c600b541b7aeebca0f125256419a6ba6e740f2355f10406"}
PROBES = (3, 4, 7, 11, 15, 16, 20, 23, 24, 27, 28, 29, 37, 40, 48, 58, 62, 65, 69, 70,
          71, 73, 75, 76, 77, 78, 79)
SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
EDGES = (0, 2.5, 4, 6, 10, 15, 25, 75, 200)


def cm_from_load(mass_kg_m2, density, fraction=1, retained=1):
    """Uniform area, fraction of catch assigned to U2, and captured share of total U2."""
    m, d, f, r = map(lambda x: Decimal(str(x)), (mass_kg_m2, density, fraction, retained))
    if not (m > 0 and d > 0 and 0 < f <= 1 and 0 < r <= 1):
        raise ValueError("Check mass, density, phase and retention")
    return f"{100 * m * f / (d * r):.12f}"


def reading(unit, i, r, cm, reference, location=None):
    xy = LL.transform(int(r["E_m"]), int(r["N_m"])) if location is None else location
    return dict(EvidenceID=evidence_id(unit, i), Site=site(i), Lon=f"{xy[0]:.8f}", Lat=f"{xy[1]:.8f}",
                Thickness=str(cm), Kind="measurement", Limit_cm="", Lower_cm="", Upper_cm="",
                Reference=reference, **{"Vent Lon": f"{ORIGIN[0]:.9f}", "Vent Lat": f"{ORIGIN[1]:.9f}"})


def station_no(row):
    return int(row["EvidenceID"].rsplit("-", 1)[-1])


def direction(rows):
    azimuth = []
    distances = []
    for r in rows:
        vent = tuple(float(r[key]) for key in ("Vent Lon", "Vent Lat"))
        angle, _, metres = GEOD.inv(*vent, float(r["Lon"]), float(r["Lat"]))
        azimuth.append(angle % 360)
        distances.append(metres / 1000)
    a = sorted(azimuth)
    lo, hi = max(zip(a, a[1:] + [360 + a[0]]), key=lambda pair: pair[1] - pair[0])
    return dict(min_km=round(min(distances), 3), max_km=round(max(distances), 3),
                gap_deg=round(hi - lo, 2), clockwise_from=round(lo, 2), to=round(hi % 360, 2))


def principal(unit):
    source = build(unit)[path(unit)]
    if sha256(source).hexdigest() != PINS[unit] or source != path(unit).read_bytes():
        raise ValueError("Run the evidence rebuild and recheck the principal edition first")
    return list(csv.DictReader(io.StringIO(source.decode())))


def alternatives(unit):
    raw = survey()
    base = {station_no(r): r for r in principal(unit)}
    outputs = {}

    def add(label, reason, *, new=None, drop=(), vent=None):
        changed = {i: dict(r) for i, r in base.items() if i not in drop}
        if new:
            changed.update(new)
        rows = [changed[i] for i in sorted(changed)]
        if vent:
            lon, lat = LL.transform(*vent)
            for r in rows:
                r["Vent Lon"], r["Vent Lat"] = f"{lon:.9f}", f"{lat:.9f}"
        data = csv_bytes(COLUMNS, rows)
        metadata = dict(reason=reason, n=len(rows), sha256=sha256(data).hexdigest(),
                        dropped=sorted(drop), assigned=sorted(new or ()), **direction(rows))
        if metadata["sha256"] in {m["sha256"] for m, _ in outputs.values()}:
            raise ValueError("Duplicate scenario")
        outputs[label] = metadata, data

    def source(i, location=None, reason=""):
        r = raw[i - 1]
        return reading(unit, i, r, r[unit + "_cm"], f"{SOURCE}, {unit}, sample {r['sample']}. {reason}".strip(),
                       location)

    def assign(i, cm, reason):
        return reading(unit, i, raw[i - 1], cm, reason)

    def swap(i, j):
        reason = f"Exchange S1-{i} and S1-{j} assignments at touching or adjacent marks."
        changed, drop = {}, []
        for target, donor in ((i, j), (j, i)):
            if donor in base:
                changed[target] = assign(target, base[donor]["Thickness"], f"{COLE}, Fig. 10. {reason}")
            elif target in base:
                drop.append(target)
        add(f"swap-{i}-{j}", reason, new=changed, drop=drop)

    add("principal", "Reviewed Table S1 and published-map cross-check.")
    if outputs["principal"][0]["sha256"] != PINS[unit]:
        raise ValueError("Principal order or formatting changed")
    if unit == "U1":
        add("28-as-printed", "Use 4 cm at S1-28 as supplied.", new={28: source(28)})
        add("28-omit", "Remove the disputed early layer at S1-28.", drop=[28])
        add("29-map", "Tentative 5 mm reading instead of S1 4 mm.",
            new={29: assign(29, "0.5", f"{COLE}, Fig. 10a. Tentative assignment.")})
    if unit == "U2":
        swap(7, 27)
        add("48-map", "Tentative 35 mm allocation in a western cluster.",
            new={48: assign(48, "3.5", f"{COLE}, Fig. 10b. Tentative assignment.")})
        add("71-77-csv", "Two separate inversion CSVs give a tenth of S1 for 71–77. S1-73 still omitted.",
            new={i: assign(i, Decimal(r["Thickness"]) / 10, "Alternative U2/svg_u2_data.csv. Load at 1500 kg/m³.")
                 for i, r in base.items() if 71 <= i <= 77})
    swap(11, 16)
    swap(23, 24)
    add("73-print", "Restore the disputed printed position.", new={73: source(73)})
    for mark, utm in ALT73.items():
        add("73-" + mark.lower(), f"Assign S1-73 to {mark} at rounded mapped coordinates.",
            new={73: source(73, LL.transform(*utm), f"{COLE}, Fig. 2. Tentative alternative {mark}.")})
    add("repeat", "All four extra grain sites treated as independent.",
        new={i: source(i) for i in PAIRS})
    add("coast", "Omit S1-4 and S1-76 at the unstable west shore.", drop=[4, 76])
    add("surfaces", "Omit possible table or wall collections linked by Horwell.",
        drop=[i for i in (3, 20, 32) if i in base])
    add("outer", "Omit sites within 4 km of PEST. A geometric proxy, dates unknown by site.",
        drop=[i for i, r in base.items() if GEOD.inv(*ORIGIN, float(r["Lon"]), float(r["Lat"]))[2] < 4000])
    for name, vent in RADAR.items():
        add(name, "Alternative terrain-matched explosive crater centre. Same observations.", vent=vent)
    if unit == "U2":
        for name, stations, rho, phase in (
                ("distal-78", (78,), 1500, 1),
                ("distal-both", (78, 79), 1500, 1),
                ("distal-density", (78, 79), 750, 1),
                ("distal-mixed", (78, 79), 1500, 0.5)):
            reason = f"Assign {phase:g} of each load to U2 at {rho} kg/m³ with unit recovery."
            new = {i: assign(i, cm_from_load(raw[i - 1]["U2_kg_m2"], rho, phase),
                             f"{SOURCE}, sample {i}. {reason}") for i in stations}
            if name == "distal-density":
                reason += " Equivalent to 1500 kg/m³ with half recovery."
            add(name, reason, new=new)
    return outputs


def support(unit):
    grid = Counter()
    for row in candidates(unit):
        if row["accepted_id"] and not row["kind"]:
            continue
        bearing = float(row["bearing_deg"])
        band = EDGES[bisect_right(EDGES, float(row["distance_km"])) - 1]
        sector = SECTORS[int((bearing + 22.5) % 360 // 45)]
        event = "measured" if row["kind"] else "unfitted"
        grid[sector, band, event] += 1
    return [dict(sector=s, from_km=r, to_km_exclusive=EDGES[i+1] if i+1 < len(EDGES) else "",
                 measured=grid[s, r, "measured"], unfitted=grid[s, r, "unfitted"])
            for s in SECTORS for i, r in enumerate(EDGES)]


def inventory(unit, outputs):
    return json_bytes(dict(unit=unit, field_probes=list(PROBES), scenarios={k: m for k, (m, _) in outputs.items()}))


def write_or_check(unit, write=False, export=None):
    outputs = alternatives(unit)
    for filename, data in (("scenarios.json", inventory(unit, outputs)), ("radial-support.csv", csv_rows(support(unit)))):
        target = AUDIT / unit.lower() / filename
        if write:
            target.write_bytes(data)
        if target.read_bytes() != data:
            raise ValueError(f"Check {target}")
    if export:
        export = export / case(unit)
        export.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        for name, (meta, data) in outputs.items():
            dst = (export or Path(temp)) / f"{name}.csv"
            dst.write_bytes(data)
            obs, _ = read_observations(dst)
            if len(obs.xy) != meta["n"]:
                raise ValueError("Unexpected effective input count")
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--export", type=Path, help="Write principal and alternate inputs outside publication paths")
    args = p.parse_args()
    for unit in N:
        outputs = write_or_check(unit, args.write, args.export)
        print(f"{unit} principal + {len(outputs)-1} alternative tables")


if __name__ == "__main__":
    main()
