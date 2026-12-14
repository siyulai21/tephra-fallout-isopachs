"""Forensic checks of the published Shatto et al. IDW surface.

This reconstruction is a diagnostic of the source interpolation. It never
supplies observations to the field analysis. A GDAL rebuild fingerprints the
raster at two offsets and measures the additive contribution of the inferred
DSM records. A normal offline run can check the two retained sample grids,
the site diagnostics and leave-location-out errors.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from benchmarks.tajogaite_sources import ASH_HASH, ROOT, SOURCE, check

AUDIT = ROOT / "data/audits/tajogaite-2021"
POINTS = AUDIT / "shatto-points.csv"
PIXELS = AUDIT / "idw-check-cells.csv"
SUMMARY = AUDIT / "idw-check.json"
HOLDOUTS = AUDIT / "idw-location-holdouts.csv"
# Pilot used for inference and a disjoint set frozen before confirmation.
SAMPLE = {"pilot": (63, 63), "confirmation": (17, 87)}
FOOTPRINT = json.loads((SOURCE / "idw-footprint.json").read_text())
SEMIMAJOR_M = 12161.79
CELLS = FOOTPRINT["masks"]["valid"]["cells"]


def pixels(cache):
    from osgeo import gdal
    gdal.UseExceptions()
    gdal.SetCacheMax(32 * 2**20)
    ds = gdal.Open(str(check(cache / "ash.tif", ASH_HASH)))
    gt, h, w = ds.GetGeoTransform(), ds.RasterYSize, ds.RasterXSize
    if (list(gt) != FOOTPRINT["geotransform"] or w != FOOTPRINT["columns"]
            or h != FOOTPRINT["rows"] or ds.GetRasterBand(1).GetNoDataValue() != FOOTPRINT["nodata"]):
        raise ValueError("Unexpected raster grid")
    # Two sets of 32 m lattices. Each subsumes its own 64, 128 and 256 m grids.
    arrays = []
    for i in range(0, h, 128):
        z = ds.ReadAsArray(0, i, w, min(128, h-i))
        for j, k in SAMPLE.values():
            a = j % 16
            b = k % 16
            rows, cols = np.nonzero(z[a::16, b::16] != FOOTPRINT["nodata"])
            rows, cols = a + rows * 16, b + cols * 16
            arrays.append(np.column_stack((i + rows, cols, z[rows, cols])))
    raw = np.vstack(arrays)
    return raw[np.lexsort((raw[:, 1], raw[:, 0]))]


def subset(cells, name, stride=128):
    j, k = SAMPLE[name]
    return cells[((cells[:, 0] - j) % stride == 0) & ((cells[:, 1] - k) % stride == 0)]


def cell_text(cells):
    f = io.StringIO()
    f.write("row_0,col_0,raster_cm\n")
    for name in SAMPLE:
        for row, col, value in subset(cells, name):
            f.write(f"{int(row)},{int(col)},{value:.9g}\n")
    return f.getvalue().encode()


def unpack(cells):
    x, dx, _, y, _, dy = FOOTPRINT["geotransform"]
    return np.column_stack((x + dx*(cells[:, 1] + .5), y + dy*(cells[:, 0] + .5))), cells[:, 2].astype("<f4")


def locations(*, duplicates="mean", s248=0., omit_dsm=False):
    with POINTS.open() as handle:
        sites = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for s in sites:
        if omit_dsm and int(s["fid"]) > 415:
            continue
        if s["id"] == "S248":
            if s["ash_field"] != "45?":
                raise ValueError("Unrecognized S248")
            if s248 is None:
                continue
            value = float(s248)
        else:
            value = float(s["ash_field"])
        xy = tuple(float(s[k]) for k in ("utm28n_east_m", "utm28n_north_m"))
        groups[xy].append((s["id"], value))
    positions, attributes = [], []
    for xy, values in groups.items():
        if duplicates == "omit_conflicts" and len({v for _, v in values}) > 1:
            continue
        if duplicates == "all":
            positions.extend([xy] * len(values))
            attributes.extend(values)
        else:
            one = values[-1] if duplicates == "last" else values[0]
            value = np.mean([v for _, v in values]) if duplicates == "mean" else one[1]
            positions.append(xy)
            attributes.append((one[0], value))
    labels, z = zip(*attributes)
    return cKDTree(positions), np.array(z), np.array([int(s[1:]) for s in labels])


def interpolate(xy, model, k=15, power=2.):
    tree, values, _ = model
    d, indices = tree.query(xy, k=k)
    if not np.all(d > 0):
        raise ValueError("Unexpected exact coincidence at a pixel centre")
    weights = d**(-power)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights * values[indices]).sum(axis=1), d, indices, weights


def alternatives(cells):
    xy, observed = unpack(cells)
    recovered = locations()
    prediction, d, ids, w = interpolate(xy, recovered)
    solved = np.sum(w * (recovered[2][ids] == 248), axis=1)
    zone = solved > 0
    # All other contributions held fixed. The inferred implicit value for this
    # one record is bounded by the rounding interval of each deposited float32.
    implied = (observed[zone] - prediction[zone]) / solved[zone]
    ulp = np.nextafter(observed[zone], np.float32(np.inf)).astype(float) - observed[zone]
    down = observed[zone] - np.nextafter(observed[zone], np.float32(-np.inf)).astype(float)
    lower, upper = implied - .5 * down / solved[zone], implied + .5 * ulp / solved[zone]
    tests = {
        "recovered": prediction, "s248_as_45": prediction + 45 * solved,
        "s248_omitted": interpolate(xy, locations(s248=None))[0],
        "k12": interpolate(xy, recovered, k=12)[0],
        "power1": interpolate(xy, recovered, power=1)[0],
        "power3": interpolate(xy, recovered, power=3)[0],
        "omit_dsm": interpolate(xy, locations(omit_dsm=True))[0],
    }
    for key in ("first", "last", "all", "omit_conflicts"):
        tests[key] = interpolate(xy, locations(duplicates=key))[0]
    counts = {}
    for name, z in tests.items():
        error = z.astype("<f4") != observed
        counts[name] = dict(changed_pixels=int(error.sum()),
                            max_abs_cm=round(float(np.max(abs(z.astype("<f4") - observed))), 6))
    return dict(cells=len(xy), positive=int((observed > 0).sum()),
                furthest_15th_m=round(float(d.max()), 3),
                beyond_radius_pixels=int((d[:, -1] > SEMIMAJOR_M).sum()),
                s248_influence_pixels=int(zone.sum()),
                s248_implied_median_cm=round(float(np.median(implied)), 12),
                s248_intersection_cm=[round(float(lower.max()), 12), round(float(upper.min()), 12)],
                comparisons=counts)


def site_checks():
    with POINTS.open() as handle:
        sites = list(csv.DictReader(handle))
    cells = np.array([[int(r["row_0"]), int(r["col_0"]), float(r["raster_cm"])] for r in sites])
    xy, observed = unpack(cells)
    results = {}
    focus = [182, 196, 247, 320]
    for label, s248 in (("recovered", 0.), ("s248_as_45", 45.), ("s248_omitted", None)):
        z = interpolate(xy, locations(s248=s248))[0].astype("<f4")
        results[label] = dict(changed_pixels=int((observed != z).sum()),
                              predicted_cm={sites[i]["id"]: float(f"{z[i]:.9g}") for i in focus})
    mismatch = np.flatnonzero(interpolate(xy, locations())[0].astype("<f4") != observed)
    if mismatch.tolist() != [295] or sites[295]["id"] != "S296":
        raise ValueError("Review station pixel disagreement")
    p = xy[[295]].copy()
    shifted = p.copy()
    shifted[0, 1] = np.nextafter(p[0, 1], np.inf)
    values = interpolate(np.vstack((p, shifted)), locations())[0]
    step = float(np.spacing(observed[295]))
    results["S296_precision_test"] = dict(
        raster_ulp_cm=step, unrounded_minus_source_ulp=np.round((values-observed[295])/step, 8).tolist(),
        northing_ulp_m=float(shifted[0, 1]-p[0, 1]),
        match_after_one_northing_step=bool(np.float32(values[1]) == observed[295]))
    return results


def holdouts() -> tuple[dict, bytes]:
    """Leave all coincident records and optional neighbours out together."""
    tree, z, labels = locations()
    distance = cdist(tree.data, tree.data)
    # Evaluate on unambiguous positive and zero locations plus inferred DSMs.
    # Keep controversial records in training to diagnose the archived raster.
    eligible = ~np.isin(labels, [183, 197, 248, 254])
    masks = {"recovered_all": labels > 0, "dsm": labels > 415,
             "ground_positive": (z > 0) & (labels <= 415) & eligible,
             "ground_zero": (z == 0) & eligible}
    out, rows = {}, []
    for label, value, ok in zip(labels, z, eligible, strict=True):
        group = ("disputed" if not ok else "dsm" if label > 415 else
                 "ground_positive" if value > 0 else "ground_zero")
        rows.append(dict(first_id=f"S{label:03}", group=group, interpolation_target_cm=f"{value:g}"))
    for buffer in (0, 5, 100, 500):
        d = np.where(distance <= buffer, np.inf, distance)
        ids = np.argsort(d, axis=1)[:, :15]
        chosen = np.take_along_axis(d, ids, axis=1)
        if not (np.isfinite(chosen).all() and (chosen[:, -1] <= SEMIMAJOR_M).all()):
            raise ValueError("Insufficient neighbours within the reported search radius")
        weights = chosen**-2
        estimate = np.sum(weights * z[ids], axis=1) / weights.sum(axis=1)
        for i, row in enumerate(rows):
            row.update({f"n_removed_{buffer}m": int((distance[i] <= buffer).sum()),
                        f"nearest_m_{buffer}m": f"{chosen[i, 0]:.3f}",
                        f"estimate_cm_{buffer}m": f"{estimate[i]:.6f}"})
        for key, mask in masks.items():
            error = (estimate - z)[mask]
            out[f"{key}_{buffer}m"] = dict(
                locations=len(error), radius_exceeded=int((chosen[mask, -1] > SEMIMAJOR_M).sum()),
                signed_mean_cm=round(float(np.mean(error)), 5),
                rmse_cm=round(float(np.sqrt(np.mean(error**2))), 5),
                median_abs_cm=round(float(np.median(np.abs(error))), 5),
                p95_abs_cm=round(float(np.percentile(np.abs(error), 95)), 5))
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out, text.getvalue().encode()


def volume_checks(cells, strides=(16, 32, 64, 128)):
    """Approximate projected support sums from regularly spaced pixel centres."""
    full, no_dsm = locations(), locations(omit_dsm=True)
    out = {}
    for name in SAMPLE:
        for stride in strides:
            fine = subset(cells, name, stride)
            xy, observed = unpack(fine)
            sums = np.zeros(6)
            disagreement = 0
            extended = 0
            for j in range(0, len(xy), 32768):
                place = xy[j:j+32768]
                actual = observed[j:j+32768]
                z, d, ids, weights = interpolate(place, full)
                dsm = full[2][ids] > 415
                s248 = full[2][ids] == 248
                s254 = full[2][ids] == 254
                properties = weights * full[1][ids]
                alt, _, _, _ = interpolate(place, no_dsm)
                sums += [np.sum(actual, dtype=float), z.sum(), (properties*dsm).sum(),
                         alt.sum(), 45.*(weights*s248).sum(), (properties*s254).sum()]
                disagreement += int((actual != z.astype("<f4")).sum())
                extended += int((d[:, -1] > SEMIMAJOR_M).sum())
            values = [round(float(value) * .04 * stride**2, 2) for value in sums]
            out[f"{name}_step_{2*stride}m"] = dict(
                pixels=len(xy), changed_pixels=disagreement, beyond_radius_pixels=extended,
                projected_m2=len(xy) * 4 * stride**2, observed_m3=values[0],
                reconstructed_m3=values[1], dsm_contribution_m3=values[2],
                refilled_without_dsm_m3=values[3], s248_as_45_change_m3=values[4],
                s254_contribution_m3=values[5])
    return out


def summary(cells, *, offline):
    grids = {k: alternatives(subset(cells, k)) for k in SAMPLE}
    if offline:
        full = json.loads(SUMMARY.read_text())["projected_support"]
        coarse = volume_checks(cells, (128,))
        if any(full[key] != row for key, row in coarse.items()):
            raise ValueError("Coarse reconstructed support differs")
    else:
        full = volume_checks(cells)
    errors, table = holdouts()
    return dict(raster_sha256=ASH_HASH, points_sha256=sha256(POINTS.read_bytes()).hexdigest(),
                offsets_row_col=SAMPLE, stride_in_source_pixels=128,
                grids=grids, station_cells=site_checks(), held_out=errors,
                projected_support=full), table


def validate(b):
    if (not b["station_cells"]["S296_precision_test"]["match_after_one_northing_step"]
            or b["station_cells"]["recovered"]["changed_pixels"] != 1):
        raise ValueError("Review the S296 precision test")
    for grid in b["grids"].values():
        low, high = grid["s248_intersection_cm"]
        cases = grid["comparisons"]
        if (not low <= 0 <= high or high - low > 1e-4
                or cases["recovered"]["changed_pixels"] != 0
                or cases["s248_as_45"]["changed_pixels"] != grid["s248_influence_pixels"]
                or not all(v["changed_pixels"] for k, v in cases.items() if k != "recovered")):
            raise ValueError("Reassess the source interpolation")
    for case, row in b["projected_support"].items():
        if (row["changed_pixels"] != 0 or row["beyond_radius_pixels"] != 0
                or abs(row["projected_m2"] / (4 * CELLS) - 1.) > .02
                or abs(row["observed_m3"] - row["reconstructed_m3"]) > 10.
                or not 0 < row["dsm_contribution_m3"] < row["observed_m3"]
                or not 0 < row["refilled_without_dsm_m3"] < row["observed_m3"]):
            raise ValueError(f"Investigate source reconstruction for {case}")


def build(cache):
    if cache:
        cells = pixels(cache)
    else:
        cells = np.loadtxt(PIXELS, delimiter=",", skiprows=1, dtype=float)
    b, table = summary(cells, offline=not cache)
    validate(b)
    return {PIXELS: cell_text(cells), HOLDOUTS: table, SUMMARY: (json.dumps(b, indent=2) + "\n").encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Rebuild from a local hash-checked ash.tif with GDAL")
    parser.add_argument("--verify", action="store_true", help="Verify the retained checks without writing files")
    args = parser.parse_args()
    if not (args.cache or args.verify):
        parser.error("Specify --cache to recompute or --verify to replay sampled checks")
    for file, data in build(args.cache).items():
        if args.verify:
            if file.read_bytes() != data:
                raise ValueError(f"Source IDW audit changed at {file}")
        else:
            file.write_bytes(data)
