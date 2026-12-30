"""Reconstruct the V1477 field surveys and their common point source."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import least_squares

from benchmarks.european_airfall import COLUMNS, ROOT, json_bytes, read_csv
from benchmarks.phase_sources import phase_bytes, reported_bed
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes

SLUG = "veidivotn-1477"
AUDIT = ROOT / "data/audits" / SLUG
SOURCE = ROOT / "data/sources" / SLUG / "sections.csv"
PROFILES = SOURCE.with_name("profiles.csv")
PLATE = AUDIT / "layer-a.csv"
CONTROLS = AUDIT / "coast.csv"
CHAPTER = "19cb446b34f138233cb39e8b43ee95a7efd1964a0f3827906921b93cae1021cf"
BASE = ROOT / "data/inputs" / f"{SLUG}-payet-clerc-2026"
REPORTED = BASE.with_name(BASE.name + "-reported.csv")
FITTING = BASE.with_name(BASE.name + "-fitting.csv")
DOCUMENT = "7265051914286900fdacdaabd994068ba31662df7fe0c94b4793d6c89d4a35be"
FIELDS = ("section", "latitude", "longitude", "distance_km", "thickness_cm", "comment")
GEOD = Geod(ellps="WGS84")
VENT = (-18.811, 64.118)  # Fig. 1 caption, point used by the field authors
DEFINITION = ("Veiðivötn 1477 CE, preserved basaltic primary fallout across units, "
              "Payet–Clerc et al. (2026), Table S.1 with Askja, southern soils and "
              "Daðastaðaleiti and selected soil profiles from Benjamínsson (1981), "
              "Fig. 1. Exclude reworked ash, the silicic "
              "segment and section 6 with a disputed minimum. Six lower limits "
              "enter at their reported endpoints.")


def extract(path):
    """Check the original publisher file before reading its first Word table."""
    if sha256(path.read_bytes()).hexdigest() != DOCUMENT:
        raise ValueError("Unexpected edition of supplementary material")
    with ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    table = root.find(".//{*}tbl")
    rows = [["".join(node.text or "" for node in cell.iterfind(".//{*}t"))
             for cell in row.findall("{*}tc")] for row in table.findall("{*}tr")]
    if rows[0] != ["Outcrops label", "latitude", "longitude", "Distance from the source (km)",
                   "Deposit thickness (cm)", "Comment"]:
        raise ValueError("Check S.1 header and units")
    return csv_bytes(FIELDS, [dict(zip(FIELDS, row, strict=True)) for row in rows[1:]])


def source_check(rows):
    """Radial inversion, independent of the thickness column and map contours."""
    lon, lat, radius = np.array([[r[k] for k in ("longitude", "latitude", "distance_km")]
                                 for r in rows], dtype=float).T

    def errors(p, geod=GEOD):
        d = geod.inv(np.full_like(lon, p[0]), np.full_like(lat, p[1]), lon, lat)[2]
        return d / 1000 - radius

    def solve(mask=slice(None), geod=GEOD):
        result = least_squares(lambda p: errors(p, geod)[mask], [-18.8, 64.14],
                               loss="soft_l1", ftol=1e-13, xtol=1e-13, gtol=1e-13)
        if not result.success:
            raise ArithmeticError("Source inversion failed")
        return result.x

    p = solve()

    def offset(q):
        return GEOD.inv(*p, *q)[2] / 1000

    # The comment cell beginning at 32 spans all five missing tops in the original.
    proximal = solve([i for i, r in enumerate(rows) if r["comment"].startswith("Proximal")
                      or int(r["section"]) >= 32])
    sphere = solve(geod=Geod(a=6371000, f=0))
    residual = np.abs(errors(p))
    if (offset(VENT) > 1 or np.median(residual) > 1
            or residual.max() > 3 or offset(proximal) > 2):
        raise ValueError("Recheck distance assumptions and effective vent")
    direct = np.abs(errors(VENT))
    return dict(caption_offset_km=round(offset(VENT), 3),
                caption_median_abs_km=round(float(np.median(direct)), 3),
                caption_max_abs_km=round(float(direct.max()), 3),
                inversion_lonlat=p.round(5).tolist(), median_abs_km=round(float(np.median(residual)), 3),
                max_abs_km=round(float(residual.max()), 3), sphere_shift_km=round(offset(sphere), 3),
                proximal_shift_km=round(offset(proximal), 3),
                max_leave_one_out_km=round(max(offset(solve(np.arange(len(rows)) != i))
                                               for i in range(len(rows))), 3))


def observation(identity, site, lon, lat, reference, raw):
    """Keep both endpoints and strict source notation in the station register."""
    obs = dict.fromkeys(COLUMNS, "")
    obs.update(EvidenceID=identity, Site=site, Lon=lon, Lat=lat, Reference=reference)
    obs["Vent Lon"], obs["Vent Lat"] = VENT
    if raw.startswith(">"):
        obs.update(Kind="lower_limit", Limit_cm=raw[1:])
    elif raw.startswith(("0-", "up to ")):
        obs.update(Kind="upper_limit", Limit_cm=raw.removeprefix("0-").removeprefix("up to "))
    elif "-" in raw:
        lo, hi = raw.split("-")
        obs.update(Kind="interval", Lower_cm=lo, Upper_cm=hi)
    else:
        obs.update(Kind="measurement", Thickness=raw)
    return obs


def profile(row):
    lat = float(row["lat_deg"]) + float(row["lat_min"] or 0)/60
    west = float(row["west_deg"]) + float(row["west_min"] or 0)/60
    return observation(row["id"], row["site"], f"{-west:.8f}", f"{lat:.8f}",
                       row["reference"], row["thickness_cm"])


def phase_register(observations):
    """Preserve the surveyed basaltic package without correlating local laminae."""
    beds = []
    for obs in observations:
        key, ref = obs["EvidenceID"], obs["Reference"]
        if obs["Kind"] == "lower_limit":
            # Only S.1, sections 32–36, specifies why a minimum was given.
            suffix = ", missing top" if key.startswith("V1477-") else ""
            beds.append(reported_bed(obs, VENT, ref + suffix, scope="phase_subset"))
        elif key in {"H16-C117", "H16-X101"}:
            beds.append(reported_bed(obs, VENT, ref + ", discontinuous ash"))
        else:
            beds.append(reported_bed(obs, VENT, ref, "ALL"))
    # The trench spans the undisturbed bed even though only its maximum is given.
    return phase_bytes(beds, complete={"F09-DL"}, partial={"H16-C117", "H16-X101"})


def layer_a():
    """Register measured soil-profile symbols on the 600 dpi clockwise plate."""
    controls = read_csv(CONTROLS)
    xy = np.array([(r["x_px"], r["y_px"], 1) for r in controls], dtype=float)
    lon, lat = np.array([(r["lon"], r["lat"]) for r in controls], dtype=float).T
    fit = np.array([r["role"] == "fit" for r in controls])
    crs = Transformer.from_crs(4326, 3057, always_xy=True)
    target = np.column_stack(crs.transform(lon, lat))
    affine = np.linalg.lstsq(xy[fit], target[fit], rcond=None)[0]
    errors = np.linalg.norm(xy @ affine - target, axis=1)
    if not np.allclose(errors, [1000 * float(r["error_km"]) for r in controls], atol=0.51):
        raise ValueError("Check layer a coastline registration")
    for mark in read_csv(PLATE):
        if not mark["accepted_cm"]:
            continue
        key, raw = mark["id"], mark["accepted_cm"]
        if (mark["mark"] != "filled" or mark["review"] not in {"secure", "greater-than"}
                or mark["label_cm"] != raw or raw.lstrip(">") != mark["independent_cm"]
                or float(mark["old_km"]) < 3 or mark["close_pick"]):
            raise ValueError(f"Check layer a symbol and neighbours at {key}")
        x, y = int(mark["x_px"]), int(mark["y_px"])
        location = crs.transform(float(mark["lon"]), float(mark["lat"]))
        if np.linalg.norm([x, y, 1] @ affine - location) > 0.1:
            raise ValueError(f"Check field mark location at {key}")
        ref = (f'J. Benjamínsson (1981), Tephra layer "a", pp. 331–332, Fig. 1, '
               f'doi:10.1007/978-94-009-8537-7_20. Soil profile {key}, {raw} cm. '
               f'Map position ({x}, {y} px), approximate. V1477 attribution follows '
               'Payet–Clerc et al. (2026), Fig. S.1, doi:10.1007/s00445-026-01966-w.')
        yield observation(key, f"Layer a, soil profile {key}", mark["lon"], mark["lat"], ref, raw)


def build(rows):
    if ([r["section"] for r in rows] != list(map(str, range(1, 37)))
            or len({(r["longitude"], r["latitude"]) for r in rows}) != 36
            or rows[5]["thickness_cm"] != ">2.5"):
        raise ValueError("Reconcile V1477 outcrop identities or edition")
    position = source_check(rows)
    ledger, observations, archive = [], [], []
    for row in rows:
        n = int(row["section"])
        obs = observation(f"V1477-{n:02d}", f"Section {n}", row["longitude"], row["latitude"],
                          f"Payet–Clerc et al. (2026), Table S.1, outcrop {n}", row["thickness_cm"])
        if n == 6:
            decision = ("Occurrence. Table minimum has a suspected unit error given Fig. 3B. "
                        "Test >2.5 cm and >250 cm separately.")
            archive.append(dict(id=obs["EvidenceID"], name=obs["Site"], longitude=float(obs["Lon"]),
                                latitude=float(obs["Lat"]), reading="unclear_thickness",
                                confidence="reviewed", reference=obs["Reference"], inspection=decision))
        else:
            decision = ("Missing top. Preserve minimum." if n >= 32 else
                        "Reported range." if obs["Kind"] == "interval" else "Reported thickness.")
            observations.append(obs)
        residual = GEOD.inv(*VENT, float(obs["Lon"]), float(obs["Lat"]))[2]/1000 - float(row["distance_km"])
        ledger.append(dict(id=obs["EvidenceID"], latitude=obs["Lat"], longitude=obs["Lon"],
                           reported_cm=row["thickness_cm"], distance_residual_km=f"{residual:.3f}",
                           reference=obs["Reference"], decision=decision,
                           accepted_id=obs["EvidenceID"] if n != 6 else ""))
    for row in read_csv(PROFILES):
        obs = profile(row)
        include = row["reading"] in {"measurement", "interval", "upper_limit"}
        if include:
            if obs["Kind"] != row["reading"]:
                raise ValueError(f"Check field event for {row['id']}")
            observations.append(obs)
        else:
            archive.append(dict(id=row["id"], name=row["site"], longitude=float(obs["Lon"]),
                                latitude=float(obs["Lat"]), reading=row["reading"],
                                confidence="reviewed", reference=obs["Reference"], inspection=row["decision"]))
        ledger.append(dict(id=row["id"], latitude=obs["Lat"], longitude=obs["Lon"],
                           reported_cm=row["thickness_cm"], distance_residual_km="",
                           reference=obs["Reference"], decision=row["decision"],
                           accepted_id=row["id"] if include else ""))
    if (len({r["id"] for r in ledger}) != 48 or len(archive) != 5
            or len({(float(r["Lat"]), float(r["Lon"])) for r in observations}) != 43):
        raise ValueError("Reconcile the four field surveys")
    # The comparison tests retain the four surveys as they were before layer a.
    earlier = sha256(csv_bytes(COLUMNS, observations)).hexdigest()
    profiles = {r["EvidenceID"]: r for r in layer_a()}
    observations.extend(profiles.values())
    for mark in read_csv(PLATE):
        key = mark["id"]
        reading = profiles.get(key)
        ledger.append(dict(id=key, latitude=mark["lat"], longitude=mark["lon"],
                           reported_cm=mark["label_cm"], distance_residual_km="",
                           reference=reading["Reference"] if reading else
                           f"Benjamínsson (1981), Fig. 1, {key}. See layer-a.csv.",
                           decision=mark["decision"], accepted_id=key if reading else ""))
    if len({(float(r["Lon"]), float(r["Lat"])) for r in observations}) != len(observations):
        raise ValueError("Repeated field coordinate in V1477")
    reported = csv_bytes(COLUMNS, observations)
    phases = phase_register(observations)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / REPORTED.name
        path.write_bytes(reported)
        fitting = fitting_bytes(path)
    survey = csv_bytes(FIELDS, rows)
    inventory = json_bytes(dict(schema="tephra-archive-evidence-v1", sites=archive, scenarios=[]))
    cases = {
        "principal": dict(definition=DEFINITION, sha256=sha256(reported).hexdigest()),
        "pre_layer_a": dict(definition="Basaltic fall across units in the original four surveys "
                                      "(Payet–Clerc, Hartley, Bonatotzky and Friðriksson).",
                            sha256=earlier),
    }
    audit = dict(cases=cases,
                 fitting_sha256=sha256(fitting).hexdigest(), phases_sha256=sha256(phases).hexdigest(),
                 rows_reviewed=len(ledger),
                 chapter_sha256=CHAPTER, plate_sha256=sha256(PLATE.read_bytes()).hexdigest(),
                 controls_sha256=sha256(CONTROLS.read_bytes()).hexdigest(),
                 rows_fitted=len(observations), vent_lonlat=VENT, distance_check=position,
                 reported_events=Counter(o["Kind"] for o in observations),
                 supplement_sha256=DOCUMENT, sections_sha256=sha256(survey).hexdigest(),
                 profiles_sha256=sha256(PROFILES.read_bytes()).hexdigest(),
                 archive_sha256=sha256(inventory).hexdigest())
    return {REPORTED: reported, FITTING: fitting, AUDIT / "archive-sites.json": inventory,
            BASE.with_name(f"{SLUG}-phases.csv"): phases,
            AUDIT / "localities.csv": csv_bytes(list(ledger[0]), ledger),
            AUDIT / "provenance.json": json_bytes(audit)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document", type=Path, help="Also compare the original Word supplement")
    parser.add_argument("--write", action="store_true", help="Create missing derived files only")
    args = parser.parse_args()
    if args.document and extract(args.document) != SOURCE.read_bytes():
        raise ValueError("Source transcription differs from S.1")
    for path, payload in build(read_csv(SOURCE)).items():
        if args.write and not path.exists():
            path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError(f"Check V1477 evidence at {path}")
    print(f"V1477 verified, {len(read_csv(REPORTED))} accepted")


if __name__ == "__main__":
    main()
