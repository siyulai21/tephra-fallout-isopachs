"""Test the positions of the 18 Idaho SW rows without moving the 206 input sites.

Register only the Wood corridor of four related USGS plates. An order match
is a hypothesis. Neither contour values nor the observations' thicknesses
enter registration, point selection, or the one-skipped-station challenge.
"""
import argparse
import cmath
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from benchmarks import helens_reinspection as h
from benchmarks.european_airfall import COLUMNS, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes

SOURCE = h.SOURCE / "wood"
AUDIT = h.AUDIT / "wood"
RESULT = AUDIT / "wood-wrapped-sensitivity.csv"
SCENARIO = "without-SW328-SW344"
DISPUTED = ("MSH-SW328", "MSH-SW344")
CHECKS = {*DISPUTED, "MSH-SW282", "MSH-SW379", "MSH-SW370"}
# Sorted by position in the IAVCEI station file. The table reverses 379 and 370.
ORDER = (230, 242, 264, 282, 328, 344, 356, 365, 379, 370, 390, 400, 412, 424, 431, 440, 450, 463)
FIGURES = ("1", "2", "336", "338")
INPUT_HASH = "abb47e6ee40811288e1a4537c7fdde727841125d92344cb4aac39d83bc4e28ca"
REPORTED_HASH = "43671fc7bebc1a43d0326d1154093fea987102a7dcf659e9ff1f76e93d567edd"
OFR_HASH = "55c9ba80d69b019ee95ee032606547b80d137340823502a31a53d021a432a602"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sensitivity():
    """Additional challenge declared after the original eleven scenarios."""
    threshold, keys, _ = h.sensitivity()
    if not set(DISPUTED).issubset(keys):
        raise ValueError("Retain both disputed positions as prediction targets")
    return threshold, keys, {SCENARIO: (list(DISPUTED), {})}


def signed_inputs():
    """Sign the omission against the frozen edition before running any fit."""
    from benchmarks.wrapped_angular.toya_caulle_sensitivity import scenario_table

    if digest(h.FITTING) != INPUT_HASH or digest(h.REPORTED) != REPORTED_HASH:
        raise ValueError("Wood sensitivity requires the frozen 206-site survey")
    source = read_csv(h.REPORTED)
    _, _, variants = sensitivity()
    rows = scenario_table(source, {}, *variants[SCENARIO])
    if rows != [r for r in source if r["EvidenceID"] not in DISPUTED]:
        raise ValueError("Unexpected edit beyond the two specified omissions")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "reported.csv"
        path.write_bytes(csv_bytes(COLUMNS, rows))
        declared = digest(path)
        effective = sha256(fitting_bytes(path)).hexdigest()
    counts = Counter(r["Kind"] for r in rows)
    if len(rows) != 204 or counts != {"measurement": 178, "lower_limit": 20, "interval": 6}:
        raise ValueError("Incorrect mix of events in the paired omission")
    return [dict(scenario=SCENARIO, observations=len(rows), measurements=counts["measurement"],
                 minima=counts["lower_limit"], intervals=counts["interval"], omitted=2, changed=0,
                 reported_sha256=declared, input_sha256=effective)]


def run_fit(verify, checkpoints):
    """Use the shared sensitivity engine and a separate destination."""
    from benchmarks.wrapped_angular.toya_caulle_sensitivity import run_scenarios
    from src.empirical_isopach.core.catalog import resolve_dataset

    signed = signed_inputs()
    if h.table(signed) != (AUDIT / "wood-scenario-inputs.csv").read_bytes():
        raise ValueError("Regenerate the Wood audit and review the input signatures")
    if resolve_dataset(h.SLUG).resolve() != h.FITTING.resolve():
        raise ValueError("The registry must select the 206-site survey to fit this challenge")
    threshold, keys, scenarios = sensitivity()
    run_scenarios(h.SLUG, verify, scenarios, keys, threshold, output=RESULT, checkpoints=checkpoints)
    records = read_csv(RESULT)
    if len(records) != 1 or records[0]["input_sha256"] != signed[0]["input_sha256"]:
        raise ValueError("Unexpected resulting edition for the Wood fit")


def names():
    towns = {}
    for state in ["idaho", "montana"]:
        with (SOURCE / f"gnis-{state}.txt").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="|"):
                towns[row["feature_name"]] = float(row["prim_long_dec"]), float(row["prim_lat_dec"])
    return towns


def endpoints():
    """Check the two named ends in Durant Table 5, including the adjoining non-SW row."""
    towns = names()
    sites = h.indexed(h.original.survey()[1], "id")
    checks = []
    for station, town in [("SW230", "White Bird"), ("SW463", "Libby"), ("WH_UNKNOWN", "Libby")]:
        row = sites["MSH-" + station]
        point = h.position(row)
        checks.append(dict(id=row["id"], line=row["source_line"], town=town,
                           source_lon=point[0], source_lat=point[1], town_lon=towns[town][0],
                           town_lat=towns[town][1], distance_m=f"{h.distance(point, towns[town]):.1f}"))
    return checks


def xy(origin, place):
    """Equidistant from the Moscow place point, with east + i north in km."""
    direction, _, metres = h.GEOD.inv(*origin, *place)
    return cmath.rect(.001 * metres, math.radians(90 - direction))


def lonlat(origin, offset):
    return h.GEOD.fwd(*origin, 90 - math.degrees(cmath.phase(offset)), abs(offset) * 1000)[:2]


def mark(row):
    return complex(int(row["x_px"]), -int(row["y_px"]))


@lru_cache(maxsize=4)
def templates(kind):
    """A repeatability check against ink in a ±4-pixel search window."""
    y, x = np.mgrid[-23:24, -23:24]
    dy, dx = np.mgrid[-4:5, -4:5]
    a = np.abs(y - dy.reshape(-1, 1, 1))
    b = np.abs(x - dx.reshape(-1, 1, 1))
    radius = np.hypot(a, b)
    if kind == "dot":
        on = radius <= 13.6
        off = (radius > 14.8) & (radius <= 18.5)
    elif kind == "large":
        on = (radius > 8.3) & (radius <= 14.6)
        off = ((radius > 15.6) & (radius <= 19.5)) | (radius <= 7.5)
    elif kind == "plus":
        square = np.maximum(a, b) < 13
        on = square & (np.minimum(a, b) < 1.6)
        off = square & (np.minimum(a, b) > 3)
    elif kind == "circle":
        on = (radius >= 4.9) & (radius < 7.5)
        off = ((radius > 8.5) & (radius <= 10)) | (radius < 4)
    else:
        raise ValueError(f"Unknown symbol {kind}")
    return (dx.ravel(), dy.ravel(), on.reshape(81, -1), off.reshape(81, -1))


def reread(scan, row):
    """Contrast inside the expected symbol stroke minus adjacent paper."""
    x, y = int(row["x_px"]), int(row["y_px"])
    image = scan[y-23:y+24, x-23:x+24].ravel()
    dx, dy, on, off = templates("large" if row["figure"] == "2" else row["mark"])
    contrast = (on & image).sum(1) / on.sum(1) - (off & image).sum(1) / off.sum(1)
    j = int(contrast.argmax())
    return dict(ink_x=x+int(dx[j]), ink_y=y+int(dy[j]), picked_contrast=f"{contrast[40]:.3f}",
                peak_contrast=f"{contrast[j]:.3f}", search_edge=max(abs(dx[j]), abs(dy[j])) == 4)


def transform(pixels, targets, controls):
    """Least-squares similarity from pixels (imaginary up) to local km."""
    z, w = pixels[controls], targets[controls]
    scale = ((w-w.mean()) * (z-z.mean()).conj()).sum() / np.sum(abs(z-z.mean())**2)
    return scale, w.mean() - scale*z.mean()


def alternatives(fig, sites, points, projected, coords):
    """Allow one missing mark and one missing row, ordered without replacement."""
    count = len(points)
    kept = [np.delete(np.arange(count), i) for i in range(count)]
    results = []
    for i, j in product(range(count), repeat=2):
        row = sites[i]["id"]
        delta = abs(projected[kept[j]] - coords[kept[i]])
        assigned = {sites[a]["id"]: points[b]["id"] for a, b in zip(kept[i], kept[j], strict=True)}
        results.append(dict(figure=fig, skipped_row=row, skipped_mark=points[j]["id"],
                            linked_SW328=assigned.get(DISPUTED[0], ""), linked_SW344=assigned.get(DISPUTED[1], ""),
                            sum_km=f"{sum(delta):.4f}", maximum_km=f"{max(delta):.4f}"))
    return sorted(results, key=lambda r: float(r["sum_km"]))


def inspect(plate, picks, sites, towns):
    """One local registration with five withheld SW positions and separate town checks."""
    fig = plate["figure"]
    if plate["quantity"] == "mass":
        sites = sites[3:]
    path = SOURCE / plate["file"]
    if digest(path) != plate["image_sha256"]:
        raise ValueError(f"Source scan changed at {path}")
    with Image.open(path) as image:
        if image.size != (int(plate["width_px"]), int(plate["height_px"])):
            raise ValueError(f"Source dimensions changed at {path}")
        scan = np.asarray(image.convert("L")) < 128
    z = np.array([mark(r) for r in picks])
    left, top, right, bottom = [int(plate[key]) for key in ("left", "top", "right", "bottom")]
    if len(sites) != len(picks) or not np.all(np.diff(z.imag) > 0):
        raise ValueError(f"Unexpected station count or order in Fig. {fig}")
    for n, r in enumerate(picks, 1):
        if r["id"] != f"F{fig}-W{n:02}" or int(r["south_to_north"]) != n:
            raise ValueError("Inconsistent source mark ID")
        if not (left <= mark(r).real < right and top <= -mark(r).imag < bottom):
            raise ValueError(f"Mark outside the survey corridor at {r['id']}")
    mos = towns["Moscow"]
    coords = np.array([xy(mos, (float(r["longitude"]), float(r["latitude"]))) for r in sites])
    signs = np.array([xy(mos, (float(r["suffix_lon"]), float(r["suffix_lat"]))) for r in sites])
    keep = np.array([r["id"] not in CHECKS for r in sites])
    scale, offset = transform(z, coords, keep)
    projected = scale*z + offset
    first = complex(int(plate["start_x"]), -int(plate["start_y"]))
    last = complex(int(plate["end_x"]), -int(plate["end_y"]))
    bar = float(plate["bar_km"]) / abs(last-first)
    moscow = complex(int(plate["moscow_x"]), -int(plate["moscow_y"]))
    # Leave one of the eligible controls out of the local alignment each time.
    crosscheck = []
    for omit in np.where(keep)[0]:
        a, b = transform(z, coords, keep & (np.arange(len(z)) != omit))
        crosscheck.append(a*z+b)
    gaps = abs(np.array(crosscheck) - coords)
    loo = dict(zip(np.flatnonzero(keep), gaps[:, keep].diagonal(), strict=True))
    rows = []
    for i, (entry, site) in enumerate(zip(picks, sites, strict=True)):
        x, y = lonlat(mos, projected[i])
        site_id = site["id"]
        role = "control" if keep[i] else ("disputed" if site_id in DISPUTED else "withheld")
        rows.append(dict(id=entry["id"], figure=fig, x_px=entry["x_px"], y_px=entry["y_px"],
                         mark=entry["mark"], proposed_id=site_id, role=role, source_mm=site["source_mm"],
                         source_lon=site["longitude"], source_lat=site["latitude"],
                         source_to_moscow_km=f"{abs(coords[i]):.3f}",
                         sign_to_moscow_km=f"{abs(signs[i]):.3f}",
                         bar_to_moscow_km=f"{bar * abs(z[i]-moscow):.3f}",
                         inferred_lon=f"{x:.6f}", inferred_lat=f"{y:.6f}",
                         position_gap_km=f"{abs(projected[i]-coords[i]):.3f}",
                         sign_gap_km=f"{abs(projected[i]-signs[i]):.3f}",
                         omitted_gap_min_km=f"{min(gaps[:, i]):.3f}",
                         omitted_gap_max_km=f"{max(gaps[:, i]):.3f}",
                         loo_gap_km=f"{loo[i]:.3f}" if keep[i] else "",
                         **reread(scan, entry), note=entry["note"]))
    coeur_error = ""
    if plate["coeur_x"]:
        coeur = complex(int(plate["coeur_x"]), -int(plate["coeur_y"]))
        town_xy = xy(mos, towns["Coeur d'Alene"])
        coeur_error = f"{abs(scale*coeur + offset - town_xy):.3f}"
    summary = dict(figure=fig, quantity=plate["quantity"], n=len(rows), controls=sum(keep),
                   bar_km_per_px=f"{bar:.7f}", fitted_km_per_px=f"{abs(scale):.7f}",
                   alpha_real=f"{scale.real:.10f}", alpha_imag=f"{scale.imag:.10f}",
                   beta_real=f"{offset.real:.10f}", beta_imag=f"{offset.imag:.10f}",
                   control_max_km=f"{max(abs(projected[keep]-coords[keep])):.3f}",
                   loo_max_km=f"{max(loo.values()):.3f}", moscow_gap_km=f"{abs(scale*moscow+offset):.3f}",
                   coeur_gap_km=coeur_error, total_gap_km=f"{sum(abs(projected-coords)):.3f}")
    return summary, rows, alternatives(fig, sites, picks, projected, coords)


def inventory():
    plates = read_csv(SOURCE / "plates.csv")
    picks = read_csv(SOURCE / "picks.csv")
    if tuple(p["figure"] for p in plates) != FIGURES or {p["figure"] for p in picks} != set(FIGURES):
        raise ValueError("Expected four Wood corridor maps")
    _, archive = h.original.survey()
    sites = h.wood_comparison(archive)
    if h.table(sites) != (h.AUDIT / "wood-comparison.csv").read_bytes():
        raise ValueError("The Wood source/sign crosswalk changed")
    if tuple(s["suffix"] for s in sites) != ORDER:
        raise ValueError("Unexpected IAVCEI sample order")
    towns = names()
    registrations, observations, challenges = [], [], []
    for plate in plates:
        group = [p for p in picks if p["figure"] == plate["figure"]]
        data, rows, alternatives_ = inspect(plate, group, sites, towns)
        registrations.append(data)
        observations.extend(rows)
        challenges.extend(alternatives_)
    return registrations, observations, challenges


def build():
    ofr = h.original.FOLDER / "USGS-OFR-80-1078.pdf"
    if digest(ofr) != OFR_HASH:
        raise ValueError("Unexpected Open-File Report 80-1078")
    registrations, observations, challenges = inventory()
    sources = [ofr, h.original.FOLDER / h.original.FIELD, h.SOURCE / "idaho-us95.geojson",
               h.SOURCE / "pp1250-p583.png", h.SOURCE / "pp1250-p585.png",
               h.AUDIT / "wood-comparison.csv", h.AUDIT / "scenario-inputs.csv",
               h.REPORTED, h.FITTING, *sorted(p for p in SOURCE.iterdir() if p.suffix != ".md")]
    threshold, sentinels, _ = sensitivity()
    receipt = dict(marks=len(observations), ordered_omissions=len(challenges), disputed=list(DISPUTED),
                   primary_input=h.FITTING.name, threshold_cm=threshold, sentinels=sentinels,
                   source_sha256={str(p.relative_to(h.ROOT)): digest(p) for p in sources})
    return {"provenance.json": json_bytes(receipt),
            "endpoints.csv": h.table(endpoints()),
            "registration.csv": h.table(registrations),
            "marks.csv": h.table(observations),
            "order-challenge.csv": h.table(challenges),
            "wood-scenario-inputs.csv": h.table(signed_inputs())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify saved sources and derived records")
    parser.add_argument("--figures", action="store_true", help="Include numbered plates and station cards")
    parser.add_argument("--fit", action="store_true", help="Also run or verify the separate 204-site fit")
    parser.add_argument("--checkpoints", type=Path, help="Optional working directory for the additional fit")
    args = parser.parse_args()
    if args.checkpoints and not args.fit:
        parser.error("--checkpoints requires --fit")
    for name, payload in build().items():
        target = AUDIT / name
        if args.verify:
            if target.read_bytes() != payload:
                raise ValueError(f"Wood replay differs at {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    if args.figures:
        from benchmarks.helens_wood_figures import figures

        figures(SOURCE, AUDIT, args.verify)
    if args.fit:
        run_fit(args.verify, args.checkpoints)


if __name__ == "__main__":
    main()
