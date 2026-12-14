"""Reconcile the Tajogaite stratigraphic outcrops with the later specimen inventory."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import hypot
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import least_squares

from benchmarks.european_airfall import ROOT, accept, hold, read_csv, record
from benchmarks.sakurajima_satsuma import sheet

SLUG = "tajogaite-2021"
SRC = ROOT / "data/sources" / SLUG
GSD = SRC / "bonadonna-gsd.xlsx"
GSD_SHA = "b477ff7eade91266903788543f17a0b9bff1e777206882364f6d1a3b7a55615c"
GSD_DOI = "https://doi.org/10.3389/feart.2023.1166073.s001"
PAPER = "Bonadonna et al. (2022), https://doi.org/10.1029/2022JB025302"
PROJECT = Transformer.from_crs(4326, 32628, always_xy=True)
INVERSE = Transformer.from_crs(32628, 4326, always_xy=True)
GEOD = Geod(ellps="WGS84")
# Embedded JPEG pixel centres in Fig. 1, measured at the labelled graticule ticks.
EAST_TICKS = ((105.8, 215000), (667.5, 220000), (1228.5, 225000))
NORTH_TICKS = ((443.25, 3170000), (1004.6, 3165000), (1566, 3160000), (2127.1, 3155000))


def specimens():
    """Collapse samples to sites only after checking all worksheet coordinates."""
    if sha256(GSD.read_bytes()).hexdigest() != GSD_SHA:
        raise ValueError("Unexpected grainsize workbook")
    with ZipFile(GSD) as z:
        pages = [x.get("name") for x in ET.fromstring(z.read("xl/workbook.xml")).find("{*}sheets")]
    if pages != ["TOT", "UU", "MU", "LU", "MU6", "MU5", "MU4", "MU3", "MU2",
                 "MU1", "LU3", "LU2", "LU1", "GSD data"]:
        raise ValueError("Recheck the specimen worksheet order")
    stations = defaultdict(list)
    aliases = defaultdict(list)
    for page, name in enumerate(pages, 1):
        for n, cells in sheet(GSD, page, expected_sha256=GSD_SHA):
            if n == 1:
                if [cells[c] for c in "ABCD"] != ["site", "latitude", "longitude", "layer/unit"]:
                    raise ValueError("Missing field headings")
                if not cells["E"].startswith("distance from vent"):
                    raise ValueError("Missing distance field")
                continue
            site, lat, lon, unit, distance = [cells[k] for k in "ABCDE"]
            address = f"{name}!{n}"
            if page != 14:
                aliases[site, unit].append((address, float(lon), float(lat)))
                continue
            stations[site].append(dict(site=site, row=n, layer=unit, latitude=lat, longitude=lon,
                                       radius_km=distance, F1_percent_lt_1mm=cells["H"]))
    for site, rows in stations.items():
        if len({(r["longitude"], r["latitude"]) for r in rows}) != 1:
            raise ValueError(f"Resolve repeated sample coordinates at {site}")
        for r in rows:
            copies = aliases.pop((site, r["layer"]), [])
            for address, lon, lat in copies:
                if abs(lon - float(r["longitude"])) > 1e-6 or abs(lat - float(r["latitude"])) > 1e-6:
                    raise ValueError(f"Specimen position changed at {address}")
            r["other_sheet_rows"] = " ".join(a for a, _, _ in copies)
    if aliases or sum(map(len, stations.values())) != 154 or len(stations) != 33:
        raise ValueError(f"Specimen crosswalk requires review: {list(aliases)}")
    return stations


def radial_fit(stations):
    """Recover the survey's distance reference without any thickness data."""
    readings = []
    for site, rows in stations.items():
        # Some positions have both a kilometre radius rounded to 0.01 and a
        # longer value in the same sheet. Take one, never weight by specimens.
        coords = {(float(r["longitude"]), float(r["latitude"])) for r in rows}
        (xy,) = coords
        radii = sorted({float(r["radius_km"]) for r in rows})
        radius = max(radii, key=lambda value: len(str(value)))
        if max(abs(other - radius) for other in radii) > .005:
            raise ValueError(f"Non-equivalent distance readings at {site}")
        readings.append((site, xy, radius * 1000))

    def residuals(origin, omitted=()):
        return np.array([GEOD.inv(*origin, *xy)[2] - r for label, xy, r in readings if label not in omitted])

    fits = []
    for scale, omit in ((5, ()), (1, ()), (20, ()), (5, ("LP1", "LP2"))):
        result = least_squares(residuals, x0=(-17.865, 28.613), args=(omit,), loss="soft_l1", f_scale=scale)
        if not result.success:
            raise ValueError("Survey radius inversion failed")
        origin = result.x
        fits.append(dict(scale_m=scale, omitted=list(omit), longitude=round(float(origin[0]), 7),
                         latitude=round(float(origin[1]), 7),
                         median_abs_residual_m=round(float(np.median(np.abs(result.fun))), 2)))
    reference = (fits[0]["longitude"], fits[0]["latitude"])
    residuals_by_site = {label: (r / 1000, round(GEOD.inv(*reference, *xy)[2] - r, 1))
                         for label, xy, r in readings}
    return fits, residuals_by_site


def axes(pairs):
    """Independent linear scales, with image y positive downward."""
    result = []
    for px, metres in pairs:
        x = np.asarray(px, dtype=float)
        y = np.asarray(metres, dtype=float)
        m = ((x - x.mean()) @ (y - y.mean())) / ((x - x.mean()) @ (x - x.mean()))
        result.append((m, y.mean() - m * x.mean()))
    return np.array(result)


def map_fit(pixel, points, controls):
    return axes([([pixel[key][axis] for key in controls], [points[key][axis] for key in controls])
                 for axis in (0, 1)])


def transform(fit, pixel):
    return tuple(fit[:, 0] * np.array(pixel, dtype=float) + fit[:, 1])


def discrepancy(first, second):
    return round(hypot(first[0] - second[0], first[1] - second[1]), 1)


def registration(stations):
    mapped = read_csv(SRC / "bonadonna-outcrops.csv")
    readings = {r["site"]: r for r in read_csv(SRC / "bonadonna-totals.csv")}
    if (len(mapped) != 58 or len(readings) != 9 or len({r["map_label"] for r in mapped}) != len(mapped)
            or Counter(r["panel"] for r in mapped) != {"main": 35, "c": 23}):
        raise ValueError("Revisit the Fig. 1 outcrops and Fig. 4a station labels")
    pixel = {r["map_label"]: (float(r["x_pixel"]), float(r["y_pixel"])) for r in mapped}
    assigned = {site: PROJECT.transform(float(rows[0]["longitude"]), float(rows[0]["latitude"]))
                for site, rows in stations.items()}
    main = axes([list(zip(*EAST_TICKS)), list(zip(*NORTH_TICKS))])
    # Keep the disputed LP35/LP64 cluster out of the inset registration.
    controls = [r["map_label"] for r in mapped if r["panel"] == "c"
                and r["map_label"] in assigned and r["map_label"] != "LP35"]
    inset = map_fit(pixel, assigned, controls)
    fp = {site: (int(r["marker_x"]), int(r["marker_y"])) for site, r in readings.items()}
    f4 = map_fit(fp, assigned, ["LP24", "LP26", "LP27", "LP34", "LP45"])
    registrations = []
    for row in mapped:
        site = row["map_label"]
        is_main = row["panel"] == "main"
        fit = main if is_main else inset
        point = transform(fit, pixel[site])
        lon, lat = INVERSE.transform(*point)
        check = ""
        if site in assigned:
            if site in controls:
                other = map_fit(pixel, assigned, [k for k in controls if k != site])
                check = discrepancy(transform(other, pixel[site]), assigned[site])
            else:
                check = discrepancy(point, assigned[site])
            if check > 12:
                raise ValueError(f"Check registration at {site}")
        f4_check = discrepancy(transform(f4, fp[site]), assigned.get(site, point)) if site in fp else ""
        closest = min(assigned, key=lambda label: discrepancy(point, assigned[label]))
        registrations.append(dict(**row, mapped_lon=f"{lon:.7f}", mapped_lat=f"{lat:.7f}",
            easting=f"{point[0]:.1f}", northing=f"{point[1]:.1f}",
            control="withheld for check" if site not in controls else "inset",
            independent_error_m=check, fig4_difference_m=f4_check,
            nearest_gsd=closest, nearest_gsd_m=discrepancy(point, assigned[closest])))
    if set(readings) - set(pixel):
        raise ValueError("Unmapped Fig. 4a label")
    fits = {"main_fig1": main, "inset_fig1c": inset, "crosscheck_fig4a": f4}
    return registrations, readings, {k: np.round(v, 6).tolist() for k, v in fits.items()}


def outcrops():
    stations = specimens()
    fits, radii = radial_fit(stations)
    plates, totals, coefficients = registration(stations)
    picks = {x["map_label"]: x for x in plates}
    rows = []
    for site in sorted(set(stations) | set(picks), key=lambda s: int(s[2:])):
        sources = []
        sample = stations.get(site, [])
        mapping = picks.get(site)
        if sample:
            lon, lat = (f"{float(sample[0][key]):.6f}" for key in ("longitude", "latitude"))
            first, last = sample[0]["row"], sample[-1]["row"]
            position = f"GSD data, rows {first}–{last}"
            sources.append(f"Bonadonna et al. (2023), Data Sheet 1, {position}, {GSD_DOI}")
        else:
            lon, lat = (f"{float(mapping[key]):.5f}" for key in ("mapped_lon", "mapped_lat"))
            position = f"Fig. 1 {mapping['panel']} outcrop centre"
        raw = totals[site]["thickness_cm"] if site in totals else ""
        if mapping:
            sources.insert(0, f"{PAPER}, Fig. 1" + (" and Fig. 4a" if raw else "") + f", {site}")
        if site == "LP35":
            sources.append("Da Mommio et al. (2025), Fig. 1c caption, https://doi.org/10.1007/s00445-025-01829-w")
        row = record(site, site, lon, lat, raw, "stratigraphic outcrop" if mapping else "grainsize sample",
                     " / ".join(sources), " ".join(s["layer"] for s in sample))
        row.update(stage="2021 eruption sequence", position_source=position, related_id="")
        if raw:
            reason = "Printed total in cm next to the named section in Fig. 4a."
            if not sample:
                reason += " Position from Fig. 1 UTM grid and outcrop centre."
            if site == "LP35":
                reason += " Da Mommio et al. independently identify the printed 182 cm section as LP35. See the San Nicolás comparison."
            if site == "LP26":
                reason += " Prefer the direct section total over a fragmentation classification bracket."
            accept(row, "measurement", raw, reason)
        elif site in ("LP38", "LP40", "LP49"):
            peer = {"LP38": "LP2", "LP40": "LP16", "LP49": "LP10"}[site]
            row["related_id"] = peer
            hold(row, "", f"Different later identifier {peer} at the same plotted position. No second probe or numerical transfer.")
        elif sample:
            reason = "Grainsize sampling establishes occurrence. No matched field thickness recovered."
            if site == "LP66":
                reason += " Walker bracket 53 cm is ambiguous and the stated F disagrees with the specimen value."
            if site in ("LP2", "LP16", "LP10"):
                row["related_id"] = {"LP2": "LP38", "LP16": "LP40", "LP10": "LP49"}[site]
                reason += " The earlier map uses another label within symbol precision."
            hold(row, "occurrence_only", reason)
        else:
            hold(row, "unclear_thickness", "Named outcrop only. The map symbol gives no site total or bound.")
        rows.append(row)
    radial = [dict(site=site, radius_km=f"{rad:.6f}", geodesic_minus_reported_m=delta)
              for site, (rad, delta) in radii.items()]
    auxiliary = {"outcrop-registration": plates, "grain-size-records": [r for group in stations.values() for r in group],
                 "survey-distances": radial}
    return rows, auxiliary, dict(origin_fits=fits, map_axis_coefficients=coefficients)
