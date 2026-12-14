"""Audit the Ōsawa field marks on GSJ maps of 2014, 2016 and 2020."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import label

from benchmarks.european_airfall import accept, hold, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import HISTORY, TO_WGS84

DIGESTS = {
    "osawa-marks.csv": "dffd5d83c3251c63eb1a114ffb0a340979812469c0eeaba93c304eea5e0688cf",
    "osawa-plates.json": "c6a79d23e5a349b13ef93781f163169a32f0dae2abf09722e54ba297a4ab4f1a",
}
SOURCE14 = "Yamamoto (2014), GSJ OFR 606 Fig. 21 / Takada et al. (2016), p. 14 Fig. 10"
SOURCE20 = "Yamamoto et al. (2020), doi:10.9795/bullgsj.71.517, p. 541 Fig. 16"
NEW = ("YA20-O038", "YA20-O082")
EARLY = ("YA14-O015", "YA14-O019")
PLACES = {
    "YA14-O015": "Forest road west of Hinokizuka",
    "YA14-O019": "Kamiide",
    "YA14-O039": "Road north of Togami",
    "YA20-O019": "Northwest flank near Loc. 69",
    "YA20-O028": "Northwest summit mark",
    "YA20-O038": "East of Kamiide",
    "YA20-O082": "South of Loc. 88",
    "YA20-O085": "Northwest of Fuji interchange",
}


def sources():
    for file, expected in DIGESTS.items():
        if sha256((HISTORY/file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Review Ōsawa source {file}")
    return read_csv(HISTORY/"osawa-marks.csv"), json.loads((HISTORY/"osawa-plates.json").read_bytes())


def point(r):
    return float(r["longitude"]), float(r["latitude"])


def pixels(r):
    return float(r["x_px"]), float(r["y_px"])


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def registration(panel, marks, table, control, vent):
    """Estimate two affine maps independently, conditional on the proposed correspondences."""
    keys = [m["id"] for m in marks if m["control"] == "1"]
    tied = [m for m in marks if m["control"] == "1"]
    if len(set(keys)) != len(keys) or len({m["loc_702"] for m in tied}) != len(tied):
        raise ValueError("Registration requires one-to-one survey ties")
    pixels1 = np.array([[*pixels(m), 1] for m in marks])
    p = np.array([[*pixels(m), 1] for m in tied])
    q = np.array([point(table[m["loc_702"]]) for m in tied])
    if any(m["label_cm"] != table[m["loc_702"]]["thickness_702_cm"] for m in tied):
        raise ValueError("Check original survey control values")

    def fit(use):
        matrix, _, rank, _ = np.linalg.lstsq(p[use], q[use], rcond=None)
        if rank != 3:
            raise ValueError("Singular Ōsawa map registration")
        return matrix

    which = np.arange(len(keys))
    matrix = fit(which)
    projected = pixels1@matrix
    omitted = np.asarray([pixels1@fit(which != i) for i in which])
    errors = []
    check = []
    for j, (m, pt) in enumerate(zip(marks, projected, strict=True)):
        k = m["id"]
        if k in keys:
            i = keys.index(k)
            errors.append(distance(omitted[i, j], q[i]))
        compare = table.get(m["loc_702"])
        nearest, loc = min((distance(pt, point(r)), int(v)) for v, r in table.items())
        if compare:
            residual = distance(pt, point(compare))
            if m["status"] == "agreement" and m["label_cm"] != compare["thickness_702_cm"]:
                raise ValueError(f"Review {k} table comparison")
        check.append(dict(**m, longitude=f"{pt[0]:.5f}", latitude=f"{pt[1]:.5f}",
                          paired_702_cm=compare["thickness_702_cm"] if compare else "",
                          paired_distance_m=round(residual, 1) if compare else "",
                          nearest_702=loc, nearest_distance_m=round(nearest, 1),
                          omitted_control_error_m=round(errors[-1], 1) if k in keys else "",
                          max_shift_omit_one_m=round(max(distance(pt, alt) for alt in omitted[:, j]), 1)))

    # Graticule, crater symbol and graphic scale are checks held out of both fits.
    xy = control["xy"]
    origin = np.array([*xy, 1])@matrix
    west = np.array([xy[0]-control["two_km_px"], xy[1], 1])@matrix
    datum = control.get("lonlat")
    summary = dict(panel=panel, marks=len(marks), controls=len(keys),
                   loo_median_m=round(float(np.median(errors)), 1), loo_max_m=round(max(errors), 1),
                   graphic_2km_m=round(distance(west, origin), 1),
                   reference="graticule" if datum else "C036 centre",
                   modern_error_m=round(distance(origin, datum or vent), 1),
                   tokyo_error_m=round(distance(origin, TO_WGS84.transform(*datum)), 1) if datum else "")
    return check, summary


def terrain_check(lookup, terrain, folder=None):
    for key, z in terrain["at_station"].items():
        lon, lat = point(lookup[key])
        n = 256*2**14
        x = int(n*(lon+180)/360)
        y = int(n*(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2)
        if ([x//256, y//256], y % 256, x % 256) != (z["tile"], z["row"], z["column"]):
            raise ValueError(f"Check modern elevation at {key}")
        if folder is not None:
            file = folder/"dem"/f"dem-14-{x//256}-{y//256}.txt"
            if sha256(file.read_bytes()).hexdigest() != terrain["dem_sha256"][f"{x//256}/{y//256}"]:
                raise ValueError(f"Check GSI tile {file}")
            if np.loadtxt(file, delimiter=",")[y % 256, x % 256] != z["elevation_m"]:
                raise ValueError(f"Check GSI elevation at {key}")
    if folder is not None:
        for tile, expected in terrain["std_sha256"].items():
            file = folder/"osmap"/(tile.replace("/", "-")+".png")
            if sha256(file.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Check GSI map {file}")


def apply_osawa(rows, extra, vent):
    marks, info = sources()
    table = {str(r["loc"]): r for r in rows if r["loc"]}
    if len(table) != 233:
        raise ValueError("Incomplete Ōsawa survey reference")
    summary, positions = [], {}
    for code, frame in [("YA14", "graticule"), ("YA20", "crater")]:
        selected = [m for m in marks if m["id"].startswith(code)]
        checked, result = registration(code, selected, table, info[frame], vent)
        summary.append(result)
        positions.update((r["id"], r) for r in checked)
    if len(positions) != len(marks):
        raise ValueError("Duplicated or unknown Ōsawa marks")
    older = {r["status"]: r for r in positions.values() if r["status"].startswith("YA20-")}
    for r in positions.values():
        key = r["id"]
        twin = older.get(key)
        if r["status"] in positions:
            twin = positions[r["status"]]
        if twin and twin["label_cm"] != r["label_cm"]:
            raise ValueError("Conflicting map-only labels")
        r.update(other_mark=twin["id"] if twin else "",
                 separation_m=round(distance(point(r), point(twin)), 1) if twin else "")
    for key, place in PLACES.items():
        m = positions[key]
        ref = (SOURCE14 if key.startswith("YA14-") else SOURCE20)+", "+key
        if key in older:
            ref += " / "+SOURCE14+", "+older[key]["id"]
        row = dict.fromkeys(rows[0], "")
        row.update(record(key, f"{place} ({key})", m["longitude"], m["latitude"],
                          m["label_cm"], "GSJ field map", ref))
        row.update(site_id=key, history_group="GSJ field map")
        if key in NEW:
            if m["status"] != "field" or m["separation_m"] > 30:
                raise ValueError("Review recovered Ōsawa field dot")
            row.update(alternate_longitude=older[key]["longitude"], alternate_latitude=older[key]["latitude"])
            accept(row, "measurement", m["label_cm"], m["review"])
        elif m["status"] in ("unresolved", "superseded", "zero"):
            hold(row, "attribution_uncertain" if key in {"YA20-O019", "YA20-O028"} else "unresolved_horizon",
                 m["review"])
        else:
            raise ValueError(f"Unexpected Ōsawa map decision {key}")
        rows.append(row)
    lookup = {r["id"]: r for r in rows}
    terrain_check(lookup, info["terrain"])
    lookup["FJ702-006"].update(alternate_longitude=lookup["YA05-88"]["longitude"],
                               alternate_latitude=lookup["YA05-88"]["latitude"])
    extra["map-checks.csv"] = list(positions.values())
    extra["map-registration.csv"] = summary


def paper(path, spec):
    reference = json.loads((HISTORY.parent/"upstream.json").read_bytes())["literature"][spec["citation"]]
    if sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError(f"Check original paper {path}")
    with TemporaryDirectory() as tmp:
        page = str(spec["page_pdf"])
        subprocess.run(["pdfimages", "-png", "-f", page, "-l", page, str(path), str(Path(tmp)/"raw")],
                       check=True)
        image = Image.open(Path(tmp)/"raw-000.png").convert("L")
    if list(image.size) != spec["dimensions_px"] or sha256(image.tobytes()).hexdigest() != spec["luminance_sha256"]:
        raise ValueError(f"Check native raster {path}")
    return np.asarray(image)


def verify_artwork(papers):
    marks, info = sources()
    if set(papers) != set(info["artwork"]):
        raise ValueError("Expected all three original maps")
    images = {key: paper(path, info["artwork"][key]) for key, path in papers.items()}
    for m in marks:
        key = m["id"]
        x, y = pixels(m)
        i, j = int(x), int(y)
        window = images[key[:4]][j-15:j+15, i-15:i+15]
        if window[15, 15] >= 100:
            raise ValueError(f"Missing field dot {key}")
        if m["pick"] == "centroid":
            components = label(window < 100)[0]
            rows, cols = np.where(components == components[15, 15])
            if max(abs(cols.mean()+i-14.5-x), abs(rows.mean()+j-14.5-y)) > .050001:
                raise ValueError(f"Dot centre changed {key}")
        if key.startswith("YA14-"):
            loc = (slice(j-18, j+18), slice(i-20, i+60))
            different = (images["YA14"][loc] < 80) != (images["TA16"][loc] < 80)
            if different.mean() > .05:
                raise ValueError(f"Review reprinted dot {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="append", nargs=2, metavar=("CODE", "PDF"))
    parser.add_argument("--terrain", type=Path, help="Directory with dem/ and osmap/ tiles")
    args = parser.parse_args()
    if args.paper:
        verify_artwork({k: Path(p) for k, p in args.paper})
    if args.terrain:
        ledger = HISTORY.parents[2]/"audits"/"fuji-osawa"/"localities.csv"
        terrain_check({r["id"]: r for r in read_csv(ledger)}, sources()[1]["terrain"], args.terrain)
    if not args.paper and not args.terrain:
        parser.error("Provide the papers or terrain to verify")


if __name__ == "__main__":
    main()
