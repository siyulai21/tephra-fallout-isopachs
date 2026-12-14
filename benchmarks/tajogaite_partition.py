"""Compare the 2 m Shatto IDW and the wrapped median over identical support.

The normal-profile Python environment builds a phase-shifted, denser near-field
surface from the verified posterior. The optional GDAL stage sums both wrapped
interpolants and the actual IDW raster over exactly the same pixel centres.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from pyproj import Proj, Transformer
from scipy.ndimage import map_coordinates

from benchmarks import tajogaite_contours as contours
from benchmarks.tajogaite_sources import (
    ROOT, SOURCE, VENT, ASH_HASH, REMOTE, centre_mask, check, copernicus, ign_geometry,
)
from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.visualization.deposit_field import PolarField, digest, read_grid
from src.empirical_isopach.visualization.deposit_integrals import within_cells

AUDIT = ROOT / "data/audits/tajogaite-2021"
FITTING = ROOT / "data/inputs/tajogaite-2021-field-surveys-fitting.csv"
DEFAULT = ROOT / "eruptions/tajogaite-2021/results/wrapped-angular-covariance"
WGS = EarthDomain.wgs84(VENT[1])
SIZE = 40.  # km. Encloses all raster cells required for the island comparison.


def signed(folder):
    """Refuse an unsigned, stale or mismatched grid or Earth integral."""
    receipt = json.loads((folder / "deposit.json").read_text())
    report = json.loads((folder / "report.json").read_text())
    packet = folder / "posterior.npz"
    grid = folder / "median-grid.npz"
    integral = folder / "earth-integrals.json"
    sources = {"report.json": digest(folder / "report.json"), "posterior.npz": digest(packet)}
    sha = digest(FITTING)
    files = report["artifacts_sha256"]
    with np.load(grid, allow_pickle=False) as saved:
        if (receipt["input_sha256"] != sha or report["input_sha256"] != sha
                or str(saved["input_sha256"]) != sha or json.loads(str(saved["sources_json"])) != sources
                or receipt["sources_sha256"] != sources or receipt["median_grid_sha256"] != digest(grid)
                or files["posterior.npz"] != sources["posterior.npz"]
                or files["earth-integrals.json"] != digest(integral)):
            raise ValueError("Inputs, wrapped fit and mapped median must agree")
    earth = json.loads(integral.read_text())
    field = read_grid(grid)
    if (not np.isclose(field.axis, WGS.axis_scale, rtol=1e-12) or not np.isclose(field.radii[-1], WGS.rho_max)
            or not np.isclose(within_cells(field)[0], receipt["median_map_volume_km3"], rtol=1e-12)):
        raise ValueError("Field projection or integration differs")
    hashes = dict(sources, **{"input": sha, "median-grid.npz": digest(grid), "earth-integrals.json": digest(integral)})
    return field, hashes, earth


def refined_mesh(field):
    """Increase both the near-field radial density and angular count by at least 20 percent."""
    n = int(np.ceil(1.25 * np.searchsorted(field.radii, SIZE)))
    radii = np.r_[0., np.geomspace(field.radii[1] * .9, SIZE, n)]
    m = int(np.ceil(1.2 * len(field.angles))) + 1
    return radii, m


def refinement(folder, path):
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol
    from src.empirical_isopach.visualization.deposit_field import open_field

    field, sources, _ = signed(folder)
    data, meta = audited_data(FITTING)
    view, _ = open_field(folder, meta)
    report = json.loads((folder / "report.json").read_text())
    if report["protocol"] != protocol(effective_mode(data.xy, VENT[1])):
        raise ValueError("Unexpected all-site mode")
    radii, angles = refined_mesh(field)
    theta = (np.arange(angles) + .5) * (2 * np.pi / angles)
    unit = np.column_stack((np.sin(theta) * field.axis, np.cos(theta) / field.axis))
    values = np.empty((len(radii), angles))
    values[0] = view.central(np.zeros((1, 2)))[0]
    for i in range(1, len(radii)):
        xy = radii[i] * unit
        values[i] = np.concatenate([view.central(xy[j:j+96]) for j in range(0, angles, 96)])
        if i % 25 == 0:
            print(f"Posterior refinement radius {i} / {len(radii)-1}", flush=True)
    if not np.isfinite(values).all():
        raise ValueError("Unexpected mapped posterior value")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, radii_km=radii, log10_cm=values, axis=field.axis, phase=.5,
                            source_hashes=json.dumps(sources, sort_keys=True))


def refined_field(path, field, hashes):
    radii, angles = refined_mesh(field)
    with np.load(path, allow_pickle=False) as f:
        if json.loads(str(f["source_hashes"])) != hashes or float(f["phase"]) != .5:
            raise ValueError("Rebuild the refined local map for this posterior")
    dense = read_grid(path)
    if (not np.allclose(dense.radii, radii, rtol=1e-12) or len(dense.angles) != angles
            or dense.axis != field.axis or not np.isfinite(dense.log10_cm).all()):
        raise ValueError("Unexpected local mesh")
    return dense


def annulus(field, low, high):
    """Insert two radial knots without changing the log-bilinear surface between them."""
    r = field.radii
    z = field.log10_cm
    if not r[0] <= low < high <= r[-1]:
        raise ValueError("Annulus outside supported radii")

    def section(t):
        i = np.clip(np.searchsorted(r, t) - 1, 0, len(r) - 2)
        return z[i] + (t - r[i]) / (r[i+1] - r[i]) * (z[i+1] - z[i])

    inside = (r > low) & (r < high)
    layer = PolarField(np.r_[low, r[inside], high], np.vstack((section(low), z[inside], section(high))), field.axis)
    return within_cells(layer)[0]


def radial_totals(field, dense, earth):
    exterior = earth["farthest_station_radius_km"]
    edges = sorted({0., .5, 1., 3., 10., exterior, 30., SIZE, 100., 300., 1000., field.radii[-1]})
    rows = []
    for low, high in zip(edges, edges[1:]):
        value = annulus(field, low, high)
        row = dict(from_km=round(low, 6), to_km=round(high, 6), median_m3=round(1e9 * value, 2))
        if high <= SIZE:
            row["refinement_m3"] = round(1e9 * annulus(dense, low, high), 2)
        rows.append(row)
    total = within_cells(field)[0] * 1e9
    if abs(total - sum(r["median_m3"] for r in rows)) > max(1., total * 1e-9):
        raise ValueError("Subdivided annulus integrals changed the map total")
    return dict(grid_m3=round(total, 2), direct_quadrature_m3=round(earth["volumes_km3"][1] * 1e9, 2),
                direct_quadrature_passed=earth["passed"], annuli=rows)


def interpolate(field, rho, theta, shift=0.):
    """Evaluate precisely the periodic bilinear interpolant of log10 thickness."""
    if np.max(rho) > field.radii[-1]:
        raise ValueError("Location outside local refinement")
    radial = np.interp(rho, field.radii, np.arange(len(field.radii)))
    n = field.log10_cm.shape[1]
    angular = (theta * (n / (2*np.pi)) - shift) % n
    matrix = np.column_stack((field.log10_cm, field.log10_cm[:, 0]))
    values = map_coordinates(matrix, [radial, angular], order=1, mode="nearest", prefilter=False)
    # Compare to the published sampler on a sparse subset of each strip.
    ii = slice(None, None, max(1, len(theta) // 13))
    angle = theta[ii] - shift * 2*np.pi/n
    check_x = rho[ii] * np.sin(angle) * field.axis
    check_y = rho[ii] * np.cos(angle) / field.axis
    if not np.allclose(values[ii], field.at_xy(check_x, check_y), rtol=0, atol=2e-10):
        raise ValueError("Accelerated evaluation differs from the official map sampler")
    return np.power(10., values)


def matched(folder, cache, path):
    from osgeo import gdal, ogr
    gdal.UseExceptions()
    ogr.UseExceptions()
    gdal.SetCacheMax(64 * 2**20)
    field, hashes, earth = signed(folder)
    dense = refined_field(path, field, hashes)
    ds = gdal.Open(str(check(cache / "ash.tif", ASH_HASH)))
    _, flow = copernicus(check(cache / "lava.zip", REMOTE["lava.zip"][1]), ds.GetSpatialRef())
    island = ign_geometry(ds.GetSpatialRef())
    gt, h, w = ds.GetGeoTransform(), ds.RasterYSize, ds.RasterXSize
    nd = ds.GetRasterBand(1).GetNoDataValue()
    projection = Proj(32628)
    vx, vy = projection(*VENT)
    inverse = Transformer.from_crs(32628, 4326, always_xy=True)
    equal = Transformer.from_crs(32628, make_laea_transform(*VENT)[2], always_xy=True)
    x = gt[0] + 2 * (np.arange(w) + .5)
    # For each pixel sum 4 m² times each thickness, with local projection scale
    # sampled as in tajogaite_sources. Keep both map and approximate ground sums.
    totals = defaultdict(lambda: np.zeros(8))
    areas = defaultdict(lambda: np.zeros(len(contours.LEVELS)))
    for j in range(0, h, 256):
        n = min(256, h-j)
        z = ds.ReadAsArray(0, j, w, n)
        land = centre_mask(ds, island, j, n)
        lava = centre_mask(ds, flow, j, n)
        y = gt[3] - 2 * (j + np.arange(n) + .5)
        lon, lat = inverse.transform(x, np.full(w, y.mean()))
        scales = 1. / projection.get_factors(lon, lat).areal_scale
        for start in range(0, n, 32):
            a, b = np.nonzero(land[start:start+32] | (z[start:start+32] != nd))
            if not len(a):
                continue
            a += start
            u, v = x[b], y[a]
            east, north = equal.transform(u, v)
            dx, dy = east / field.axis, north * field.axis
            rho, theta = np.hypot(dx, dy), np.arctan2(dx, dy)
            published = interpolate(field, rho, theta)
            refined = interpolate(dense, rho, theta, .5)
            idw = z[a, b].astype(float)
            valid = idw != nd
            inside = land[a, b]
            common = valid & inside
            covered = lava[a, b]
            disk = (u - vx)**2 + (v - vy)**2 <= 500**2
            if common.any():
                weights = scales[b[common]]
                for label, surface in (("idw", idw), ("median", published), ("refinement", refined)):
                    areas[label] += contours.areas(surface[common], weights)
            masks = dict(idw_valid=valid, outside_ign=valid & ~inside, ign=inside,
                         ign_nodata=inside & ~valid, common=common, common_flow=common & covered,
                         common_nonflow=common & ~covered, common_disk=common & disk,
                         common_nonflow_outside_disk=common & ~(covered | disk))
            values = np.vstack((np.ones(len(a)), np.where(valid, idw, 0.), published, refined))
            wide = np.vstack((values, values * scales[b]))
            for key, mask in masks.items():
                if mask.any():
                    totals[key] += wide @ mask
        if j % 4096 == 0:
            print(f"Source raster row {j} / {h}", flush=True)
    records = {}
    for key, vector in sorted(totals.items()):
        grid, ground = vector.reshape(2, 4)
        row = dict(cells=int(grid[0]), projected_m2=int(grid[0]) * 4, ground_m2=round(ground[0] * 4, 2))
        for k, label in enumerate(("idw", "median", "refinement"), 1):
            if label == "idw" and key in ("ign_nodata", "ign"):
                continue  # A missing IDW cell is not a depth of zero.
            row[label + "_projected_m3"] = round(grid[k] * .04, 3)
            row[label + "_ground_m3"] = round(ground[k] * .04, 2)
        records[key] = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
    baseline = json.loads((SOURCE / "idw-footprint.json").read_text())["masks"]
    for key, origin in (("idw_valid", "valid"), ("common", "inside_ign"), ("outside_ign", "outside_ign")):
        if (records[key]["cells"] != baseline[origin]["cells"]
                or abs(records[key]["idw_projected_m3"] - baseline[origin]["projected_m3"]) > .0011
                or round(records[key]["idw_ground_m3"]) != baseline[origin]["estimated_m3"]):
            raise ValueError(f"Support or raster sum changed at {key}")
    return dict(sources_sha256=hashes, raster_sha256=ASH_HASH,
                original_shape=list(field.log10_cm.shape), refinement_shape=list(dense.log10_cm.shape),
                refinement_phase=.5, local_max_radius_km=SIZE, masks=records,
                contours=contours.compare(field, dense, areas),
                maximum_cm=round(float(10.**field.log10_cm.max()), 6),
                local_refinement_maximum_cm=round(float(10.**dense.log10_cm.max()), 6),
                earth=radial_totals(field, dense, earth))


def verify(summary):
    masks, planet = summary["masks"], summary["earth"]
    contours.verify(summary["contours"])
    if summary["sources_sha256"]["input"] != digest(FITTING) or summary["raster_sha256"] != ASH_HASH:
        raise ValueError("Unexpected raster or input identity")
    for whole, first, second in (("idw_valid", "outside_ign", "common"),
                                 ("common", "common_flow", "common_nonflow"), ("ign", "ign_nodata", "common")):
        for k, v in masks[whole].items():
            if abs(v - masks[first][k] - masks[second][k]) > .021:
                raise ValueError(f"Unbalanced {whole} support for {k}")
    if abs(planet["grid_m3"] - sum(r["median_m3"] for r in planet["annuli"])) > 1.:
        raise ValueError("Unbalanced radial partition")
    if "idw_ground_m3" in masks["ign_nodata"] or not 0 < masks["common"]["median_ground_m3"] < planet["grid_m3"]:
        raise ValueError("Check missing pixels or the full map")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT, help="Directory of the verified principal edition")
    parser.add_argument("--refinement", type=Path, required=True, help="Location of an ignored, derived NPZ")
    parser.add_argument("--sample", action="store_true", help="Build the independent denser local posterior mesh")
    parser.add_argument("--cache", type=Path, help="IDW raster and lava.zip cache for the GDAL stage")
    parser.add_argument("--verify", action="store_true", help="Compare the complete common-footprint calculation")
    args = parser.parse_args()
    if args.sample:
        refinement(args.folder, args.refinement)
    if args.cache:
        result = matched(args.folder, args.cache, args.refinement)
        verify(result)
        out = AUDIT / "common-footprint.json"
        raw = (json.dumps(result, indent=2) + "\n").encode()
        if args.verify:
            if raw != out.read_bytes():
                raise ValueError("Common-footprint calculation changed")
        else:
            out.write_bytes(raw)
    elif not args.sample or args.verify:
        parser.error("--cache is required for the GDAL comparison or verification")
