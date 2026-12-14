"""Physical checks of two signed Mount St. Helens map packets, without refitting."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

from benchmarks import helens_reinspection as h
from src.Laea import make_laea_transform
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.visualization.deposit_field import PolarField, digest, open_field, read_grid
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def superlevel(field, cm, order):
    """Area and *full* thickness integral where median thickness is at least cm.

    At each angular node, clip every radial cell at the crossing in log10 cm.
    Include detached pieces. The equal-area element is r dr dθ in km².
    """
    r = field.radii[:, None]
    dr = np.diff(r, axis=0)
    z = field.log10_cm
    change = np.roll(z, -1, axis=1) - z
    nodes, weights = roots_legendre(order)
    rule = list(zip((nodes + 1)/2, weights/2, strict=True))
    area, total = 0., 0.
    t = np.log10(cm)
    for theta, w in rule:
        y = z + theta * change
        a, b = y[:-1], y[1:]
        cut = np.divide(t-a, b-a, out=np.zeros_like(a), where=(a >= t) != (b >= t))
        left = np.where(a >= t, 0., cut)
        right = np.where(b >= t, 1., cut)
        radius = r[:-1] + dr * left
        width = dr * (right-left)
        area += w * np.sum(width * (radius + width/2))
        for x, wx in rule:
            height = 10.**(a + (b-a) * (left + x * (right-left)))
            total += w * wx * np.sum(width * (radius + x * width) * height)
    factor = 2 * np.pi / z.shape[1]
    return dict(area_km2=float(area*factor), volume_km3=float(total*factor*1e-5))


def within_radius(grid, km):
    """Use the stored equal-area chart radius, inserting the requested edge."""
    k = np.searchsorted(grid.radii, km)
    t = (km-grid.radii[k-1]) / (grid.radii[k]-grid.radii[k-1])
    edge = (1-t) * grid.log10_cm[k-1] + t * grid.log10_cm[k]
    part = PolarField(np.r_[grid.radii[:k], km], np.vstack((grid.log10_cm[:k], edge)), grid.axis)
    return within_cells(part)[0]


def check_grid(grid, packet):
    levels = [.01, .05, .25, .5, 1., 2., 4., 8., 16., 20.]
    whole, areas = within_cells(grid, levels)
    np.testing.assert_allclose(whole, packet["median_map_volume_km3"], rtol=1e-10)
    checks = {}
    for cm in [.01, .05, .25, 20.]:
        low, high = (superlevel(grid, cm, n) for n in (4, 8))
        np.testing.assert_allclose(low["area_km2"], areas[levels.index(cm)], rtol=1e-10)
        checks[f"{cm:g}"] = dict(order4=low, order8=high)
    peak = np.unravel_index(grid.log10_cm.argmax(), grid.log10_cm.shape)
    return dict(volume_km3=whole, grid_peak_cm=float(10.**grid.log10_cm[peak]),
                peak_radius_km=float(grid.radii[peak[0]]),
                area_km2_by_cm={f"{k:g}": float(a) for k, a in zip(levels, areas, strict=True)},
                superlevel_by_cm=checks,
                cumulative_km3_by_chart_km={str(k): within_radius(grid, k) for k in (3, 10, 30, 200, 350)},
                density_kg_m3_if_same_mass=[round(kg/(1e9*whole), 2) for kg in (4.88e11, 5.5e11)])


def external(fields, view, grid, transform, label):
    """Test the map at six wheat fields and stress two stated scales."""
    points = [(float(row["longitude"]), float(row["latitude"])) for row in fields]
    fraction = 75000 / h.distance(points[0], points[-1])
    probes = np.column_stack(transform.transform(*zip(*points)))
    primary = 10.**view.values(probes, (.025, .5, .975))
    for j, (point, row) in enumerate(zip(points, fields, strict=True)):
        scan = [point]
        for radius in (.5, 1.):
            scan.extend(h.GEOD.fwd(*point, bearing, radius * float(row["screen_m"]))[:2]
                        for bearing in range(0, 360, 5))
        for anchor in (points[0], points[-1]):
            az, _, dist = h.GEOD.inv(*anchor, *point)
            scan.append(h.GEOD.fwd(*anchor, az, fraction*dist)[:2])
        values = 10.**grid.at_xy(*transform.transform(*zip(*scan)))
        results = [*primary[:, j], values[:-2].min(), values[:-2].max(), *values[-2:]]
        names = ("p025", "median", "p975", "screen_low", "screen_high", "shorten_from_A", "shorten_from_F")
        row.update({f"{label}_{k}_cm": f"{v:.6g}" for k, v in zip(names, results, strict=True)})


def compare(archived, new):
    previous = h.INPUT / f"{h.original.STEM}-fitting.csv"
    first, survey = h.read_csv(previous), h.read_csv(h.REPORTED)
    if digest(previous) != h.PREVIOUS_SHA256 or survey[:len(first)] != first:
        raise ValueError("The archived survey changed")
    data, meta = read_observations(h.FITTING)
    if h.fitting_bytes(h.REPORTED) != h.FITTING.read_bytes():
        raise ValueError("Fitting policy disagrees with the surveyed layers")
    sites = []
    for r in survey:
        az, _, distance = h.GEOD.inv(*meta["vent_lonlat"], float(r["Lon"]), float(r["Lat"]))
        sites.append(dict(id=r["EvidenceID"], range_km=f"{distance/1000:.3f}", bearing_deg=f"{az%360:.3f}",
                          kind=r["Kind"], measurement_cm=r["Thickness"], threshold_cm=r["Limit_cm"],
                          lower_cm=r["Lower_cm"], upper_cm=r["Upper_cm"]))
    fields = h.read_csv(h.AUDIT / "ritzville-external.csv")
    stations = h.read_csv(h.AUDIT / "observer-locations.csv")
    records = h.read_csv(h.AUDIT / "localities.csv")
    probes = list(h.observers.scenarios(h.SOURCE, stations, meta["vent_lonlat"], records))
    if h.table([row for row, _, _ in probes]) != (h.AUDIT / "observer-scenarios.csv").read_bytes():
        raise ValueError("Observer placement differs from registration")
    comparison = dict(ritzville_sha256=digest(h.AUDIT / "ritzville-external.csv"),
                      observer_scenarios_sha256=digest(h.AUDIT / "observer-scenarios.csv"),
                      observer_depths_sha256=digest(h.AUDIT / "observer-depths.csv"),
                      reported_sha256=digest(h.REPORTED))
    for label, folder, source in [("archived", archived, previous), ("new", new, h.FITTING)]:
        sample, meta = read_observations(source)
        view, sources = open_field(folder, meta)
        packet = json.loads((folder / "deposit.json").read_text())
        report = json.loads((folder / "report.json").read_text())
        grid_path, beds = folder / "median-grid.npz", folder / "measured-sites.csv.gz"
        if (packet["input_sha256"] != digest(source) or packet["sources_sha256"] != sources or
                packet["median_grid_sha256"] != digest(grid_path) or
                report["artifacts_sha256"][beds.name] != digest(beds)):
            raise ValueError(f"Mixed map files for {label}")
        grid = read_grid(grid_path)
        with gzip.open(beds, "rt") as stream:
            measured = h.indexed(list(csv.DictReader(stream)), "row_id")
        if set(map(int, measured)) != set(sample.row_ids):
            raise ValueError("Disagreement between measurements and input")
        comparison[label] = dict(input_sha256=digest(source), protocol=report["protocol"],
                                 engine_sha256=report["engine_sha256"],
                                 sources={**sources, grid_path.name: digest(grid_path), beds.name: digest(beds)},
                                 **check_grid(grid, packet))
        for i, primary in zip(data.row_ids, 10.**view.central(data.xy), strict=True):
            row = measured.get(str(i))
            if row:
                np.testing.assert_allclose(primary, float(row["primary_median_cm"]), rtol=1e-6)
            sites[i-2].update({f"{label}_primary_cm": f"{primary:.7g}",
                               f"{label}_fitted_bed_cm": f"{float(row['bed_median_cm']):.7g}" if row else ""})
        forward, _, _ = make_laea_transform(*meta["vent_lonlat"])
        external(fields, view, grid, forward, label)
        for row, lon, lat in probes:
            mm = 10. * 10.**grid.at_xy(*forward.transform(lon, lat))
            row[label+"_map_min_mm"] = f"{np.min(mm):.6g}"
            row[label+"_map_max_mm"] = f"{np.max(mm):.6g}"
            center = row["scenario"].startswith("map-")
            row[label+"_at_marker_mm"] = f"{mm[0]:.6g}" if center else ""
    products = {"field-sites.csv": h.table(sites), "field-ritzville.csv": h.table(fields),
                "field-observers.csv": h.table([row for row, _, _ in probes])}
    comparison["products_sha256"] = {name: sha256(blob).hexdigest() for name, blob in products.items()}
    return {**products, "field-comparison.json": h.json_bytes(comparison)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", type=Path, required=True, help="180-station wrapped map directory")
    parser.add_argument("--new", type=Path, required=True, help="206-station wrapped map directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, data in compare(args.archived, args.new).items():
        path = args.output / name
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Field comparison differs at {path}")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
