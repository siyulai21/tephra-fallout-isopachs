"""Independent authalic projection and training-direction audit of recorded split modes."""

from argparse import ArgumentParser
import csv
from io import StringIO
from itertools import combinations
import json
from math import atanh, cos, fsum, hypot, isclose, isfinite, radians, sin, sqrt
from pathlib import Path

from .calibration_lineage import BASE, LOCAL, POLAR, PACKET, encode
from .calibration_lineage_source import digest, read_files, require, tree

KM = 1e-7
DET = 1e-7
SUPPORT = 1e-8
FLATTENING = 1/298.257223563
ECCENTRICITY = sqrt(FLATTENING*(2-FLATTENING))


def area_coordinate(s):
    e = ECCENTRICITY
    return (1-e**2)*(s/(1-(e*s)**2)+atanh(e*s)/e)


QP = area_coordinate(1.)
RADIUS = 6378.137*sqrt(QP/2)


def latitude_trig(lat):
    require(-90 <= lat <= 90, "Invalid latitude")
    s = area_coordinate(sin(radians(lat)))/QP
    return s, sqrt(1-s*s)


def disk(vent, position):
    """Kilometres on the authalic Lambert disk, with no ellipsoidal x/y rescaling."""
    lon0, lat0 = vent
    lon, lat = position
    require(abs(lon) <= 180 and abs(lon0) <= 180, "Invalid longitude")
    s, c = latitude_trig(lat)
    a, b = latitude_trig(lat0)
    delta = radians(lon-lon0)
    centre = s*a+c*b*cos(delta)
    require(centre > -1+1e-12, "Degenerate antipodal chart")
    k = RADIUS*sqrt(2/(1+centre))
    return k*c*sin(delta), k*(b*s-a*c*cos(delta))


def points(payload, report):
    table = csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""))
    vent = report["vent_lonlat"]
    found, xy = False, {}
    for row_id, row in enumerate(table, 2):
        coords = (row["Vent Lon"], row["Vent Lat"])
        if any(v.strip() for v in coords):
            require(all(abs(float(v)-ref) <= 1e-8 for v, ref in zip(coords, vent, strict=True)),
                    "Inconsistent vent")
            found = True
        pseudo = row.get("Pseudo", "").lower().strip()
        if pseudo in ("yes", "true", "1", "1.0"):
            continue
        require(pseudo in ("", "no", "false", "0", "0.0"), "Unknown row type")
        xy[row_id] = disk(vent, (float(row["Lon"]), float(row["Lat"])))
    require(found and set(xy) == set(report["fit"]["training_rows"]), "Unmatched full fit rows")
    return xy


def information(sites):
    """Compute det(A) using both a centered scatter and independent positive triple terms."""
    total = fsum(w for x, y, w in sites)
    if total == 0.:
        return 0., 0., 0.
    p = fsum(w*x for x, y, w in sites)/total
    q = fsum(w*y for x, y, w in sites)/total
    m = fsum(w*(x-p)**2 for x, y, w in sites)
    n = fsum(w*(y-q)**2 for x, y, w in sites)
    h = fsum(w*(x-p)*(y-q) for x, y, w in sites)
    triangles = fsum(a*b*c*((u-x)*(t-y)-(s-x)*(v-y))**2
                     for (x, y, a), (u, v, b), (s, t, c) in combinations(sites, 3))/total
    return m*n-h*h, triangles, m+n


def activation(sites):
    unique = sorted(set(sites))
    require(unique and all(isfinite(x) and isfinite(y) for x, y in unique), "Invalid projected rows")
    local = []
    radii = []
    for x, y in unique:
        r = hypot(x, y)
        radii.append(r)
        if r < 12.:
            local.append((x/hypot(3., r), y/hypot(3., r), (1-(r/12.)**2)**2))
    determinant, triangles, trace = information(local)
    if len(local) < 3:
        activity = 0.
    else:
        activity = max(0., (triangles-4.)/(triangles+2.*trace+4.))
    near_pair = any(hypot(x-u, y-v) <= KM for (x, y), (u, v) in combinations(unique, 2))
    near_edge = any(abs(r-12.) <= KM for r in radii)
    boundary = (min(abs(determinant-4.), abs(triangles-4.)) <= DET or
                (determinant > 4.) != (triangles > 4.))
    disagreement = not isclose(determinant, triangles, abs_tol=1e-10, rel_tol=1e-10)
    return dict(distinct=len(unique), interior=len(local), inner_km=min(radii),
                determinant=determinant, triangles=triangles, local_support=activity,
                near_pair=int(near_pair), near_edge=int(near_edge), near_threshold=int(boundary),
                arithmetic_flag=int(disagreement))


def audit(slug, name, fit, xy, model_default):
    rows = fit["training_rows"]
    require(len(rows) == len(set(rows)) and model_default in (LOCAL, POLAR), "Unexpected row set or default")
    info = activation([xy[i] for i in rows])
    expected = LOCAL if model_default == LOCAL and info["local_support"] > 0. else POLAR
    implied = info["local_support"] if expected == LOCAL else 0.
    actual = fit["continuation"]
    km_error = abs(info["inner_km"]-fit["inner_radius_km"])
    support_error = abs(implied-fit.get("directional_support", 0.))
    failures = (actual != expected or support_error > SUPPORT or km_error > KM or info["arithmetic_flag"])
    sensitive = info["near_pair"] or info["near_edge"] or info["near_threshold"]
    return dict(slug=slug, split=name, model_default=model_default, recorded_mode=actual,
                expected_mode=expected, rows=len(rows), **info, radius_abs_error_km=km_error,
                support_abs_error=support_error, status="discrepancy" if failures else
                "sensitive" if sensitive else "consistent")


def checks(root, output):
    def load(name):
        with (output/(name+".csv")).open(newline="", encoding="utf-8") as source:
            return list(csv.DictReader(source))

    reports = load("reports")
    roster = {r["roster"]: r["model_default"] for r in load("rosters")}
    archive = tree(root, BASE, "eruptions/") | tree(root, BASE, "data/inputs/")
    paths = {}
    for row in reports:
        prefix = f'eruptions/{row["slug"]}/{PACKET}/'
        for name in (prefix+"report.json", prefix+"partitions.json", row["input_path"]):
            paths[name] = archive[name]
    files = read_files(root, paths)
    rows = []
    for row in reports:
        slug = row["slug"]
        prefix = f"eruptions/{slug}/{PACKET}/"
        fit, partitions = files[prefix+"report.json"], files[prefix+"partitions.json"]
        inputs = files[row["input_path"]]
        require(digest(fit) == row["report_sha256"] and digest(inputs) == row["input_sha256"] and
                digest(partitions) == row["partitions_sha256"], f"Receipt mismatch at {slug}")
        report, folds = json.loads(fit), json.loads(partitions)
        xy = points(inputs, report)
        mode = roster[row["matched_roster"]]
        rows.append(audit(slug, "full", report["fit"], xy, mode))
        for key, value in sorted(folds.items()):
            require(value["train"] == value["fit"]["training_rows"], "Training order mismatch")
            rows.append(audit(slug, key, value["fit"], xy, mode))
    require(len(reports) == 29 and len(rows) == 274, "Incomplete roster")
    return rows


def compare(rows, archived):
    """Permit small platform effects on floating-point columns only. Status flags must agree."""
    require(len(rows) == len(archived), "Different direction row counts")
    for row, published in zip(rows, archived, strict=True):
        require(list(row) == list(published), "Inconsistent column roster")
        for key, value in row.items():
            if isinstance(value, float):
                require(isclose(value, float(published[key]), abs_tol=1e-9, rel_tol=1e-10),
                        f"Floating-point difference at {key}")
            else:
                require(str(value) == published[key], f"Directional status differs at {key}")


def run(root, output, verify):
    rows = checks(root, output)
    path = output/"directions.csv"
    if verify:
        with path.open(newline="", encoding="utf-8") as f:
            compare(rows, list(csv.DictReader(f)))
    else:
        with path.open("xb") as f:
            f.write(encode(rows))
    for status in ("consistent", "sensitive", "discrepancy"):
        print(status, sum(r["status"] == status for r in rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."), help="Local Git clone with 61df518f")
    parser.add_argument("--output", type=Path, required=True, help="Existing lineage inventory")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.repo, args.output, args.verify)
