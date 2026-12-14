"""Paired reference and accelerated survey fits, including the former n=81 S-18 input.

This checks the computations used for sensitivity analysis. Full validation of a
published release, including its holdouts, is a separate task.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from benchmarks.european_airfall import json_bytes
from benchmarks.pacific_fuji_sensitivity import (
    KM, LEVELS, PROBES, RAYS, ROOT, WORK, Fuji, alternate, build, checkpoint_field, digest,
    effective, layout, make_laea_transform, numerical_checks, protocol, read_csv,
)
from benchmarks.wrapped_angular.backend_compare import (
    CDF_TOL, LOG_TOL, VOL_TOL, gap, posterior_differences, require, same_structure,
)
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.numerics import REFERENCE, using_numerics
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256

TRIALS = {
    "fuji-s18": {
        "without-ohnuma": "prior survey with Earth integration",
        "without-lower-guide": "remove graphical intervals",
        "compiler-summit": "remove and replace",
        "printed-dainichido": "replace thickness",
        "historical-wgs84": "relocate stations",
        "outer-rim": "change vent",
        "looser-repeat": "add graphical interval",
    },
    "fuji-s22": {"without-77": "remove lower limit fitted at threshold"},
    "fuji-osawa": {"without-gsj-maps-and-o060": "change survey retaining upper limits"},
}
PROBABILITIES = np.array([.25, .5, .75])


def posterior_gaps(left, right):
    """Reuse the release comparisons with temporary aliases for the checkpoints."""
    with TemporaryDirectory() as tmp:
        paths = []
        for i, path in enumerate([left, right]):
            parent = Path(tmp)/str(i)
            parent.mkdir()
            copyfile(path/"field.npz", parent/"posterior.npz")
            paths.append(parent)
        return posterior_differences(*paths)


def integral_gaps(a, b):
    """Test every quadrature rule including the coherent regional bank."""
    same_structure(a, b, "integration")
    for key in ("probabilities", "annulus_edges_km", "farthest_station_radius_km"):
        require(a[key] == b[key], "Domain identity differs")
    maps, realizations = [], []
    for x, y in zip(a["rules"], b["rules"], strict=True):
        for key in ("radial_order", "bearings", "phase", "earth_area_km2"):
            require(x[key] == y[key], "Rule identity differs")
        for key in ("volumes_km3", "annulus_quartile_volumes_km3"):
            maps.append(gap(x[key], y[key], relative=True))
        for key in ("coherent_draws_km3", "draw_population_medians_km3", "draw_interval95_km3"):
            realizations.append(gap(x[key], y[key], relative=True))
    require(bool(maps) and bool(realizations), "Missing Earth integration")
    return dict(relative_maps=max(maps), relative_bank=max(realizations),
                relative_final=gap(a["volumes_km3"], b["volumes_km3"], relative=True),
                refinement_delta=gap(a["relative_refinement"], b["relative_refinement"]),
                reference_km3=a["volumes_km3"], accelerated_km3=b["volumes_km3"],
                integration_passed=a["passed"] and b["passed"])


def query(post, points):
    """Evaluate raw log cm and verify the weighted Gaussian mixture CDF at those roots."""
    require(post.source is None, "A local source prior would require a separate CDF check")
    q = post.quantiles(points, PROBABILITIES)
    require(q.shape == (3, len(points)) and np.isfinite(q).all() and np.all(np.diff(q, axis=0) > 0),
            "Nonfinite or unordered log quartiles")
    residual = 0.
    for i in range(0, len(points), 96):
        law = post.regional.distribution(points[i:i+96])
        cdf = np.array([law.cdf(values) for values in q[:, i:i+96]])
        residual = max(residual, gap(cdf, np.broadcast_to(PROBABILITIES[:, None], cdf.shape)))
    return q, residual


def comparisons(q, r, labels, n_rays):
    require(q.shape == r.shape == (3, len(labels)), "Different query locations")
    stop = len(labels)-len(KM)*n_rays
    require(stop > 0, "Missing survey locations")
    delta = np.abs(q-r)
    level, ix = np.unravel_index(delta.argmax(), delta.shape)
    absolute = [gap(a, b) for a, b in zip(q, r, strict=True)]
    flips = 0
    for threshold in np.log(LEVELS):
        flips += int(np.count_nonzero((q[:, stop:] >= threshold) != (r[:, stop:] >= threshold)))
    return dict(max_abs_log_cm=absolute, sites_maximum=float(delta[:, :stop].max()),
                rays_maximum=float(delta[:, stop:].max()), worst_label=labels[ix],
                worst_q=float(PROBABILITIES[level]), ray_threshold_changes=flips)


def design(slug, source, data, meta):
    records = {r["id"]: r for r in read_csv(ROOT/"data/audits"/slug/"localities.csv")}
    ordinary, rays = layout(slug, source.vent, records)
    known = [r for r in records.values() if r["longitude"] and r["latitude"]]
    all_sites = np.array([(float(r["longitude"]), float(r["latitude"])) for r in known])
    forward = make_laea_transform(*meta["vent_lonlat"])[0]
    ll = np.vstack([all_sites, ordinary])
    xy = np.vstack([data.xy, np.column_stack(forward.transform(*ll.T))])
    labels = [f"training line {i}" for i in data.row_ids]
    labels.extend(r["id"] for r in known)
    labels.extend(f"probe {key}" for key in PROBES[slug])
    labels.extend(f"ray {key} {d:g} km" for key in rays for d in KM)
    require(len(labels) == len(xy), "Missing trial probes")
    return xy, labels


def case(slug, name, source, files, work, resume):
    start, cpu = perf_counter(), process_time()
    path = work/"variants"/slug/f"{name}-fitting.csv"
    require(files[path] == path.read_bytes(), "Stale variant inputs")
    data, meta = audited_data(path)
    mode = effective(data, meta)
    earth = (slug, name) == ("fuji-s18", "without-ohnuma")
    points, labels = design(slug, source, data, meta)
    queries, checks, folders, identities, fits, volumes = [], {}, [], {}, [], []
    for backend in ("accelerated", REFERENCE):
        folder = work/"checkpoints"/backend/slug/name
        folders.append(folder)
        with using_numerics(backend):
            if earth:
                post, _, earth_table = alternate(data, meta, folder, resume)
                volumes.append(earth_table)
            else:
                post, _ = checkpoint_field(data, meta, folder, resume)
            current = json.loads((folder/"fit.json").read_bytes())
            require(current["protocol"] == protocol(mode)
                    and current["input_sha256"] == meta["input_sha256"]
                    and current["packet"] == digest(folder/"field.npz"),
                    "Checkpoint identity mismatch")
            fits.append(current["fit"])
            identities[backend] = dict(packet=current["packet"], fit=digest(folder/"fit.json"))
            if earth:
                identities[backend]["integral"] = digest(folder/"integral.json")
            q, residual = query(post, points)
            queries.append(q)
            checks[backend] = dict(max_cdf_residual=residual, regional=numerical_checks(current["fit"]))
    same_structure(fits[1], fits[0], "fit", numeric_tol=LOG_TOL)
    posterior = posterior_gaps(folders[1], folders[0])
    results = comparisons(queries[1], queries[0], labels, len(RAYS[slug]))
    integral = integral_gaps(volumes[1], volumes[0]) if earth else None
    passed = (max(results["max_abs_log_cm"]) <= LOG_TOL and results["ray_threshold_changes"] == 0
              and max(posterior.values()) <= LOG_TOL
              and all(item["max_cdf_residual"] <= CDF_TOL for item in checks.values())
              and (not earth or max(integral[k] for k in ("relative_maps", "relative_bank",
                                                         "relative_final", "refinement_delta")) <= VOL_TOL))
    output = dict(slug=slug, scenario=name, operation=TRIALS[slug][name], protocol=protocol(mode),
                  input_sha256=meta["input_sha256"], inputs=len(data.xy), query_points=len(points),
                  query_xy_sha256=sha256(np.ascontiguousarray(points, dtype="<f8").tobytes()).hexdigest(),
                  packets=identities, tolerances=dict(log=LOG_TOL, cdf=CDF_TOL, volume=VOL_TOL),
                  checks=checks, posterior=posterior, log_quantiles=results, integration=integral,
                  arithmetic_passed=bool(passed))
    print(slug, name, "arithmetic", passed, "max log", max(results["max_abs_log_cm"]),
          f"{process_time()-cpu:.2f} cpu s, {perf_counter()-start:.2f} elapsed s", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="*", help="Selected scenario names, default all")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--resume", action="store_true", help="Reuse verified scratch fits and integrals")
    parser.add_argument("--verify", action="store_true", help="Compare to prior scratch receipts")
    args = parser.parse_args()
    by_name = {k: slug for slug, items in TRIALS.items() for k in items}
    names = args.trials or list(by_name)
    if len(set(names)) != len(names) or set(names)-by_name.keys():
        parser.error("Unknown or duplicated trial")
    work, source = args.work.resolve(), Fuji()
    engine = engine_sha256()
    for slug in dict.fromkeys(by_name[k] for k in names):
        files = build(slug, survey=source, proposal_dir=work)
        if any(p.read_bytes() != data for p, data in files.items()):
            raise ValueError("Rebuild and check survey inputs first")
        for name in names:
            if by_name[name] != slug:
                continue
            output = case(slug, name, source, files, work, args.resume or args.verify)
            output.update(replay_engine_sha256=engine)
            dest = work/"paired"/slug/f"{name}.json"
            if args.verify:
                same_structure(json.loads(dest.read_bytes()), output, "receipt", numeric_tol=1.e-12)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(json_bytes(output))
                tmp.replace(dest)
            require(output["arithmetic_passed"], f"Review solver discrepancies for {slug} {name}")


if __name__ == "__main__":
    main()
