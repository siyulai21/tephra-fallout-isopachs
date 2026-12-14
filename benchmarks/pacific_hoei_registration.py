"""Test local Hōei station correspondences on the original 1984 graticule.

The robust correction is a registration hypothesis. A numerical tie is neither a
confirmation of identity nor an independent local thickness.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product

import numpy as np
from pyproj import Transformer

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import lake_boundary
from benchmarks.pacific_hoei_magill import KMZ, SOURCES, literal, records
from benchmarks.pacific_hoei_miyaji import REVIEW, as_csv, kml_ll, require

OUTPUT = REVIEW/"station-registration"
MAPS = REVIEW/"miyaji-review"
SOURCES_REVIEWED = {
    MAPS/"marks.csv": "ba0b854b0648918afb04980e70945df51f78a07a34c83e06cd427a8aac9368a5",
    MAPS/"particle-density.csv": "5b0d5472af7412ea9193167a13a547121ca41d25eddaa94df39ebe05d59da4da",
    MAPS/"controls.csv": "4d23795775d1b51cb7f82810569c7784289ebaf3f37b935605f9b2eebc673eba",
    REVIEW/"makuiwa/registration.csv": "4650029e7f441b99c76b61d01f8452962cea75e30a95419507847740f1ec7831",
    REVIEW/"magill-review/whole-sequence.csv": "31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14",
}
TO_GRID = Transformer.from_crs(4326, 32654, always_xy=True)
FROM_GRID = Transformer.from_crs(32654, 4326, always_xy=True)
CENTRE = (138.90, 35.36)
ORIGIN = np.array(TO_GRID.transform(*CENTRE))
LIMIT = 175.
DISTANCE = 1500
MODES = ("graticule", "translation", "affine", "bilinear")
MAKUIWA = ["B060", "B065", "B067"]


def grid(ll):
    return np.array(TO_GRID.transform(*ll))-ORIGIN


def ll(xy):
    return FROM_GRID.transform(*(xy+ORIGIN))


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def rounded(x, decimals=2):
    return round(float(x), decimals)+0.


def load():
    for path, checksum in SOURCES_REVIEWED.items():
        require(sha256(path.read_bytes()).hexdigest() == checksum, f"Check survey {path.name}")
    by_mark = {r["mark"]: r for r in read_csv(MAPS/"marks.csv") if r["mark"][0] in "AB"}
    by_mark.update({r["mark"]: r for r in read_csv(MAPS/"particle-density.csv") if not r["linked"]})
    return by_mark, records()


def pairs(marks, survey):
    """Every pair with the same literal A reading, before any model correction."""
    return {(m, key): distance(kml_ll(r), kml_ll(entry))
            for m, r in marks.items() if m[0] == "B" for key, entry in survey.items()
            if r["printed"] == literal(entry, "A")}


def controls(potential, radius=DISTANCE):
    nearby = [(m, key) for (m, key), d in potential.items() if d < radius]
    counts = Counter(x for pair in nearby for x in pair)
    return {m: key for m, key in nearby if counts[m] == counts[key] == 1}


def design(x, mode):
    first = [1., *x]
    if mode == "bilinear":
        first.append(x[0]*x[1])
    return np.array(first)


def solve(p, q, ties, mode="affine", limit=LIMIT):
    """Fit metric displacements with radial Huber weights. Each iteration uses both axes."""
    x = np.stack([p[m] for m in ties])
    d = np.stack([q[key] for key in ties.values()])-x
    if mode in ("graticule", "translation"):
        offset = np.median(d, axis=0) if mode == "translation" else np.zeros(2)
        return np.vstack([offset, np.zeros((2, 2))])
    a = np.stack([design(r, mode) for r in x])
    w = np.ones(len(ties))
    for _ in range(8):
        sw = np.sqrt(w)
        fit, _, rank, _ = np.linalg.lstsq(a*sw[:, None], d*sw[:, None], rcond=None)
        require(rank == a.shape[1], "Degenerate registration")
        residual = np.linalg.norm(a@fit-d, axis=1)
        if limit:
            w = np.minimum(1., limit/np.maximum(1., residual))
    return fit


def apply(fit, point):
    return point + design(point, "bilinear" if len(fit) == 4 else "affine")@fit


def register_panels(p, marks):
    """Translate A into B's coordinate frame via the 34 independent cross-panel pairs."""
    ties = {r["total_mark"]: m for m, r in marks.items() if m[0] == "B" and r["total_mark"]}
    require(len(ties) == 34, "Revisit A to B links")
    fit = solve(p, p, ties, limit=None)
    return {m: apply(fit, pos) if m[0] == "A" else pos for m, pos in p.items()}, ties, fit


def leave_out(ties, p, mark, block):
    return {m: j for m, j in ties.items() if m != mark and np.linalg.norm(p[m]-p[mark]) > block}


def validation(p, q, ties):
    errors, summary = [], []
    for radius, mode in product((0, 1250, 2500), MODES):
        data = []
        for m, j in ties.items():
            training = leave_out(ties, p, m, radius)
            fit = solve(p, q, training, mode)
            placed = apply(fit, p[m])
            e = np.linalg.norm(placed-q[j])
            data.append(e)
            nearest = min(q, key=lambda k: np.linalg.norm(placed-q[k]))
            errors.append(dict(block_m=radius, method=mode, training_count=len(training),
                               mark=m, reference=j, nearest=nearest, error_m=rounded(e),
                               east_m=rounded(placed[0]-q[j][0]), north_m=rounded(placed[1]-q[j][1])))
        summary.append(dict(block_m=radius, method=mode, n=len(data), median_m=rounded(np.median(data)),
                            mean_m=rounded(np.mean(data)), rms_m=rounded(np.sqrt(np.mean(np.square(data)))),
                            p90_m=rounded(np.quantile(data, .9)), max_m=rounded(np.max(data)),
                            nearest_agrees=sum(r["nearest"] == r["reference"] for r in errors[-len(data):])))
    return errors, summary


def terrain(fit, shore, features):
    for row in features:
        point = ll(apply(fit, grid(kml_ll(row))))
        shore_check = row["check"].startswith("shore")
        if shore_check:
            _, _, d = GEOD.inv(np.full_like(shore[0], point[0]), np.full_like(shore[1], point[1]), *shore)
            idx = int(np.argmin(d))
            target = float(shore[0][idx]), float(shore[1][idx])
        else:
            target = float(row["target_lon"]), float(row["target_lat"])
        yield dict(check=row["check"], longitude=rounded(point[0], 7), latitude=rounded(point[1], 7),
                   nearest_lon=rounded(target[0], 7), nearest_lat=rounded(target[1], 7),
                   difference_m=rounded(distance(point, target)))


def variations(p, q, candidates):
    forest = {r["place"]: kml_ll(r) for r in read_csv(REVIEW/"makuiwa/registration.csv")}
    features = [r for r in read_csv(MAPS/"controls.csv") if r["panel"] == "B" and r["datum"] == "Tokyo"]
    shore = lake_boundary()
    detail, scores = [], []
    for radius in (1000, 1250, 1500, 1750, 2000):
        selected = controls(candidates, radius)
        # At large radii B065 can match an unrelated 45 at Tarōbō. It must never
        # help register its own location when testing proximity to the forest.
        for mode in MODES:
            fit = solve(p, q, selected, mode)
            checks = list(terrain(fit, shore, features))
            detail += [dict(radius_m=radius, method=mode, **r) for r in checks]
            lake = [v["difference_m"] for v in checks if v["check"].startswith("shore")]
            scores.append(dict(radius_m=radius, method=mode, training_count=len(selected),
                               summit_m=checks[0]["difference_m"], crater_m=checks[1]["difference_m"],
                               lake_median_m=rounded(np.median(lake)), lake_mean_m=rounded(np.mean(lake))))
    trials = []
    for radius, held in product((1000, 1250, 1500, 1750, 2000), (0, 2500, 5000, 7500)):
        selected = leave_out(controls(candidates, radius), p, "B065", held)
        for threshold in (100., LIMIT, 300., None):
            fit = solve(p, q, selected, limit=threshold)
            mk4, mk5, mk2 = [ll(apply(fit, p[m])) for m in MAKUIWA]
            trials.append(dict(radius_m=radius, exclude_m=held, training_count=len(selected),
                               huber_m=threshold if threshold else "ordinary",
                               b060_to_loc40_m=rounded(distance(mk4, ll(q[40]))),
                               b067_to_loc60_m=rounded(distance(mk2, ll(q[60]))),
                               b065_lon=rounded(mk5[0], 7), b065_lat=rounded(mk5[1], 7),
                               b065_to_mk5_m=rounded(distance(mk5, forest["MK5"])),
                               b065_to_loc60_m=rounded(distance(mk5, ll(q[60]))),
                               b065_to_loc61_m=rounded(distance(mk5, ll(q[61]))),
                               b065_to_loc62_m=rounded(distance(mk5, ll(q[62])))))
    return detail, scores, trials


def positions(p, q, marks, ties, links):
    """Withhold a control position from its own prediction and from that of its A counterpart."""
    fit = solve(p, q, ties)
    for m, pos in p.items():
        anchor = links.get(m, m)
        training = leave_out(ties, p, anchor, 0)
        estimate = ll(apply(solve(p, q, training), pos))
        loc = ll(apply(fit, pos))
        block = leave_out(ties, p, anchor, 2500)
        other = ll(apply(solve(p, q, block), pos))
        raw = kml_ll(marks[m])
        paired = links.get(m, "") if m[0] == "A" else marks[m].get("total_mark", "")
        yield dict(mark=m, reading=marks[m].get("printed", "+"), paired_panel=paired,
                   control_key=ties.get(anchor, ""), original_lon=raw[0], original_lat=raw[1],
                   longitude=rounded(estimate[0], 7), latitude=rounded(estimate[1], 7),
                   all_lon=rounded(loc[0], 7), all_lat=rounded(loc[1], 7), block_lon=rounded(other[0], 7),
                   block_lat=rounded(other[1], 7), block_distance_m=rounded(distance(estimate, other)),
                   correction_m=rounded(distance(raw, estimate)))


def compare(locations, survey, ties):
    """Give every nearby station as a possible alternative, including later zero and presence marks."""
    hs = {int(r["loc_id"]): r["measured_axis_cm"] for r in read_csv(REVIEW/"magill-review/whole-sequence.csv")
          if r["loc_id"]}
    for row in locations:
        m, pos = row["mark"], kml_ll(row)
        raw = float(row["original_lon"]), float(row["original_lat"])
        ranked = sorted((distance(pos, kml_ll(r)), j) for j, r in survey.items())
        for rank, (d, j) in enumerate(ranked, 1):
            prev = distance(raw, kml_ll(survey[j]))
            if rank > 3 and min(d, prev) > DISTANCE and j != ties.get(m):
                continue
            a = literal(survey[j], "A")
            full = hs.get(j, "")
            same = (a == row["reading"]) if m[0] == "B" else ""
            compatible = ""
            if full and m[0] == "A":
                compatible = (float(full) > 450 if row["reading"] == ">450" else
                              abs(float(full)-float(row["reading"])) <= .383294)
            yield dict(mark=m, reading=row["reading"], rank=rank, key=j, site=survey[j]["site"],
                       a_kml=a, b_kml=literal(survey[j], "B"), hs_axis_cm=full, same_a=same,
                       compatible_whole=compatible, control=ties.get(m) == j,
                       nominal_m=rounded(prev), registered_m=rounded(d))


def build():
    marks, survey = load()
    potential = pairs(marks, survey)
    ties = controls(potential)
    require(len(ties) == 31 and "B065" not in ties, "Revisit candidate criteria")
    p, links, cross = register_panels({m: grid(kml_ll(r)) for m, r in marks.items()}, marks)
    q = {k: grid(kml_ll(r)) for k, r in survey.items()}
    errors, summary = validation(p, q, ties)
    detail, scores, forest = variations(p, q, potential)
    placed = list(positions(p, q, marks, ties, links))
    compared = list(compare(placed, survey, ties))
    data = {
        "positions.csv": placed, "stations.csv": compared, "held-out.csv": errors,
        "validation.csv": summary, "landmarks.csv": detail, "terrain.csv": scores,
        "makuiwa.csv": forest,
    }
    files = {OUTPUT/name: as_csv(rows) for name, rows in data.items()}
    info = dict(surveys_sha256={p.name: h for p, h in SOURCES_REVIEWED.items()} | {KMZ: SOURCES[KMZ]},
                projected_crs="EPSG:32654", origin_lon_lat=CENTRE, tie_radius_m=DISTANCE,
                huber_radius_m=LIMIT, iterations=8, panel_links=len(links), registration_controls=ties,
                panel_displacement=np.round(cross, 9).tolist(),
                station_displacement=np.round(solve(p, q, ties), 9).tolist(),
                tables_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    files[OUTPUT/"provenance.json"] = json_bytes(info)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            require(data == path.read_bytes(), f"Review {path.name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
