"""Refit the predeclared Fuji survey variants. Reuse each signed principal field."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.pacific_fuji import CASES, GEOD, ROOT, Fuji, build, csv_bytes, read_csv, registry
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import BACKENDS, REFERENCE, current_backend, using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, Continuation
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import protocol, read, write
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.visualization.deposit_field import open_field

# Fixed places on the principal geometry. A vent perturbation moves the projection,
# never the sites or the transects. Probe results are regional sheet quantiles.
PROBES = {
    "fuji-s22": ("FJ702-055", "FJ702-056", "FJ702-095", "FJ702-075", "FJ702-175",
                 "FJ702-193", "FJ702-230", "FJ702-218", "FJ702-179", "FJTK-A04", "FJ702-188",
                 "MY88-Y007", "MY88-Y053", "FJ702-115", "FJ702-071", "FJ702-114",
                 "MS86-923", "MS86-951", "MS86-361", "MS86-927", "MS86-953",
                 "KO98-58", "KO98-67", "KO98-77", "FJ702-147", "NK07-04032501",
                 "JA96-KT23", "JA96-KT39", "JA96-CB15", "TJ89-AK", "EN89-NZ", "FJ702-173", "FJ702-143"),
    "fuji-s18": ("FJ702-056", "FJ702-060", "FJ702-091", "FJ702-092", "FJ702-124", "FJ702-125",
                 "FJ702-075", "FJ702-175", "FJ702-202", "FJ702-213", "FJTK-B01",
                 "MY88-L100", "MY88-L917", "MY88-L980", "FJ702-115", "FJ702-071",
                 "MS86-923", "MS86-951", "MS86-361", "MS86-927", "KO98-67", "TJ89-AK", "EN89-NZ",
                 "FJ702-173", "FJ702-143"),
    "fuji-osawa": ("FJ626-10", "FJ626-18", "FJ702-006", "FJ702-176", "FJ702-191",
                   "FJ702-194", "FJ702-200", "FJ702-178", "FJ702-188", "FJTK-A03",
                   "MY88-O060", "MY88-O062", "MY88-O066", "MY88-O091", "MY88-O038",
                   "YA14-O015", "YA14-O019", "YA14-O039", "YA20-O019", "YA20-O028", "YA20-O038",
                   "YA20-O082", "YA20-O085", "FJ702-088", "FJ702-166", "YA05-88"),
}
RAYS = {
    "fuji-s22": ("FJ702-075", "FJ702-230", "FJ702-193", "FJ702-179", "FJ702-056", "MY88-Y007", "MY88-Y053",
                 "KO98-77", "JA96-KT23", "FJ702-173"),
    "fuji-s18": ("FJ702-075", "FJ702-124", "FJ702-213", "FJ702-202", "FJ702-178", "MY88-L917", "MY88-L100",
                 "FJ702-173", "FJ702-143"),
    "fuji-osawa": ("FJ702-176", "FJ702-078", "FJ702-194", "FJ702-200", "FJ702-178",
                   "MY88-O062", "MY88-O060", "YA20-O038", "YA20-O085", "YA20-O019"),
}
LEVELS = (1, 4, 16, 64)
KM = np.r_[np.arange(0, 30, .25), np.arange(30, 60, .5), np.arange(60, 200), np.arange(200, 501, 5)]
WORK = ROOT/"results/pacific"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def effective(data, meta):
    axis = EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
    return Continuation.from_training(DEFAULT_CONTINUATION, data.xy, axis).mode


def layout(slug, origin, rows):
    def point(key):
        return tuple(float(rows[key][field]) for field in ("longitude", "latitude"))
    points = [point(key) for key in PROBES[slug]]
    rays = {}
    for key in RAYS[slug]:
        bearing = GEOD.inv(*origin, *point(key))[0] % 360
        rays[key] = bearing
        points.extend(GEOD.fwd(*origin, bearing, float(d)*1000)[:2] for d in KM)
    return np.asarray(points), rays


def survey_quantiles(slug, post, ll, rays, vent):
    forward = make_laea_transform(*vent)[0]
    points = np.column_stack(forward.transform(*ll.T))
    q = np.concatenate([post.quantiles(points[i:i+96], [.25, .5, .75]) for i in range(0, len(ll), 96)], axis=1)
    if not np.isfinite(q).all() or np.any(np.diff(q, axis=0) < 0):
        raise ValueError("Unordered inferred quartiles")
    q = np.exp(q)
    records = []
    n = len(PROBES[slug])
    for key, qs in zip(PROBES[slug], q[:, :n].T, strict=True):
        records.append(dict(kind="thickness_cm", site=key, bearing_deg="", level_cm="",
                            q25=float(qs[0]), median=float(qs[1]), q75=float(qs[2])))
    for (key, bearing), track in zip(rays.items(), q[:, n:].reshape(3, len(rays), -1).transpose(1, 0, 2), strict=True):
        for level in LEVELS:
            reach = [float(KM[values >= level][-1]) if np.any(values >= level) else -1.0 for values in track]
            records.append(dict(kind="last_reach_km", site=key, bearing_deg=float(bearing), level_cm=level,
                                q25=reach[0], median=reach[1], q75=reach[2]))
    return records


def principal(folder, meta, mode):
    view, _ = open_field(folder, meta)
    report = json.loads((folder/"report.json").read_bytes())
    if report["protocol"] != protocol(mode) or digest(folder/"earth-integrals.json") != report["artifacts_sha256"]["earth-integrals.json"]:
        raise ValueError("The signed principal field differs")
    if view.deposit.regional.continuation.mode != mode:
        raise ValueError("Principal continuation differs from the survey")
    return view.deposit, report["fit"], json.loads((folder/"earth-integrals.json").read_bytes())


def save(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(csv_bytes(list(table[0]), table))
    tmp.replace(path)


def checkpoint_field(data, meta, checkpoint, resume):
    """Read or compute the regional fit, independently of whole-Earth integration."""
    mode = effective(data, meta)
    checkpoint.mkdir(parents=True, exist_ok=True)
    packet, identity = checkpoint/"field.npz", checkpoint/"fit.json"
    if resume and identity.exists():
        info = json.loads(identity.read_bytes())
        if (info["input_sha256"], info["protocol"], info["packet"]) != (meta["input_sha256"], protocol(mode), digest(packet)):
            raise ValueError(f"Stale field checkpoint at {checkpoint}")
        post, detail = read(packet, meta), info["fit"]
    else:
        post, _, _, detail = fit(data, meta["vent_lonlat"][1], continuation=mode)
        write(packet, post, meta)
        info = dict(input_sha256=meta["input_sha256"], protocol=protocol(mode), packet=digest(packet), fit=detail)
        tmp = identity.with_suffix(".partial")
        tmp.write_text(json.dumps(info, allow_nan=False))
        tmp.replace(identity)
    if post.regional.continuation.mode != mode or post.numerical_backend != current_backend().name:
        raise ValueError("Unexpected regional field mode or numerical backend")
    return post, detail


def alternate(data, meta, checkpoint, resume):
    """Re-use a fitted field only if the matching packet digest is available."""
    post, detail = checkpoint_field(data, meta, checkpoint, resume)
    identity, integral = checkpoint/"fit.json", checkpoint/"integral.json"
    if resume and integral.exists():
        doc = json.loads(integral.read_bytes())
        if doc["fit_sha256"] != digest(identity):
            raise ValueError(f"Stale integral at {checkpoint}")
        volume = doc["integral"]
    else:
        volume = integrate(post, data.xy, meta["vent_lonlat"][1])
        tmp = integral.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(fit_sha256=digest(identity), integral=volume), allow_nan=False))
        tmp.replace(integral)
    return post, detail, volume


def summarize(name, data, meta, fit_detail, volume, backend):
    checks = numerical_checks(fit_detail)
    a, b, c = volume["volumes_km3"]
    mode = effective(data, meta)
    if fit_detail.get("continuation", "original") != mode:
        raise ValueError("Unexpected training mode")
    return dict(scenario=name, input_sha256=meta["input_sha256"], protocol=protocol(mode), continuation=mode,
                numerical_backend=backend,
                observations=len(data.xy), vent_lon=meta["vent_lonlat"][0], vent_lat=meta["vent_lonlat"][1],
                q25_map_km3=a, median_map_km3=b, q75_map_km3=c,
                screen_retained=checks["screen_retained"], min_relative_ess=checks["min_relative_ess"],
                max_ep_residual=checks["max_ep_residual"], log_evidence_scramble_range=checks["log_evidence_scramble_range"],
                regional_numerics_passed=checks["passed"], max_relative_refinement=max(volume["relative_refinement"]),
                integration_passed=volume["passed"])


def check(row, expected, local, slug, rays):
    if (row["protocol"] != protocol(expected["mode"]) or row["continuation"] != expected["mode"]
            or row["numerical_backend"] not in BACKENDS
            or int(row["observations"]) != expected["n"]
            or row["input_sha256"] != expected["fitting_sha256"]
            or not np.allclose([float(row["vent_lon"]), float(row["vent_lat"])], expected["vent_lonlat"], rtol=0, atol=1e-9)):
        raise ValueError("Sensitivity input or protocol mismatch")
    v = np.asarray([float(row[k+"_map_km3"]) for k in ("q25", "median", "q75")])
    if not np.all(np.isfinite(v)) or v[0] <= 0 or np.any(np.diff(v) <= 0):
        raise ValueError("Invalid three map volumes")
    valid = (float(row["screen_retained"]) >= 0.99998 and float(row["max_ep_residual"]) < 3.e-6
             and float(row["min_relative_ess"]) >= .1 and float(row["log_evidence_scramble_range"]) < .1)
    if (str(row["regional_numerics_passed"]) != str(valid)
            or str(row["integration_passed"]) != str(float(row["max_relative_refinement"]) < .01)):
        raise ValueError("Incorrect numerical flags")
    labels = [("thickness_cm", key, "") for key in PROBES[slug]] + [
        ("last_reach_km", key, str(k)) for key in RAYS[slug] for k in LEVELS]
    if [(r["kind"], r["site"], str(r["level_cm"])) for r in local] != labels:
        raise ValueError("Probe inventory is incomplete")
    prior = {}
    for r in local:
        values = np.asarray([float(r[k]) for k in ("q25", "median", "q75")])
        if not np.isfinite(values).all() or np.any(np.diff(values) < 0) or r["scenario"] != row["scenario"]:
            raise ValueError("Invalid site or ray quartile")
        if r["kind"] == "thickness_cm":
            if values[0] <= 0 or r["bearing_deg"]:
                raise ValueError("Invalid survey probe")
        else:
            if (not np.isclose(float(r["bearing_deg"]), rays[r["site"]])
                    or not np.isin(values, np.r_[-1, KM]).all() or np.any(values > prior.get(r["site"], np.inf))):
                raise ValueError("Invalid ray reach")
            prior[r["site"]] = values


def run(slug, source, work, release, *, verify, skip_principal, resume, trials=(), previous=None,
        signed_trials=None):
    files = build(slug, survey=source, proposal_dir=work)
    for path, data in files.items():
        if (work not in path.parents or not verify) and path.read_bytes() != data:
            raise ValueError(f"Unreplayed inputs at {path}")
    archive = ROOT/"data/audits"/slug
    records = {r["id"]: r for r in read_csv(archive/"localities.csv")}
    ll, rays = layout(slug, source.vent, records)
    cases = {}
    if not skip_principal or "principal" in trials:
        meta = json.loads((archive/"provenance.json").read_bytes())
        cases["principal"] = dict(n=meta["rows_fitted"], fitting_sha256=meta["fitting_sha256"])
    cases.update(json.loads((archive/"sensitivity-plan.json").read_bytes()))
    if trials:
        if not set(trials) <= cases.keys() or len(set(trials)) != len(trials):
            raise ValueError("Invalid trial selection")
        cases = {k: cases[k] for k in trials}
    if signed_trials and (not signed_trials.keys() <= cases.keys() or "principal" in signed_trials):
        raise ValueError("A signed replay must refer to a named variant")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)/"trial.csv"
        for name, spec in cases.items():
            spec.setdefault("vent_lonlat", source.vent)
            path = ROOT/"data"/registry(slug)["file"] if name == "principal" else work/"variants"/slug/f"{name}-fitting.csv"
            tmp.write_bytes(files[path])
            spec["mode"] = effective(*audited_data(tmp))
    backend = current_backend().name
    destination = archive if verify or not skip_principal else work/"sensitivity"/backend/slug
    totals, probes = destination/"wrapped-sensitivity.csv", destination/"wrapped-probes.csv"
    if verify:
        summary, payload = read_csv(totals), read_csv(probes)
        if [r["scenario"] for r in summary] != list(cases) or set(r["scenario"] for r in payload) != set(cases):
            raise ValueError("Unexpected sensitivity rows")
        for r in summary:
            check(r, cases[r["scenario"]], [q for q in payload if q["scenario"] == r["scenario"]], slug, rays)
        return
    summary, payload = [], []
    for name, spec in cases.items():
        start, cpu = perf_counter(), process_time()
        path = ROOT/"data"/registry(slug)["file"] if name == "principal" else work/"variants"/slug/f"{name}-fitting.csv"
        data, meta = audited_data(path)
        if name == "principal" and not trials:
            post, detail, volumes = principal(release, meta, spec["mode"])
        elif signed_trials and name in signed_trials:
            post, detail, volumes = principal(signed_trials[name], meta, spec["mode"])
        elif name == "without-historical" and previous is not None:
            post, detail, volumes = principal(previous/slug, meta, spec["mode"])
        else:
            checkpoint = work/"checkpoints"/backend/slug/name
            post, detail, volumes = alternate(data, meta, checkpoint, resume)
        row = summarize(name, data, meta, detail, volumes, post.numerical_backend)
        values = [dict(scenario=name, **r) for r in survey_quantiles(slug, post, ll, rays, meta["vent_lonlat"])]
        check(row, spec, values, slug, rays)
        summary.append(row)
        payload.extend(values)
        print(slug, name, len(data.xy), row["median_map_km3"], row["regional_numerics_passed"], row["integration_passed"],
              post.numerical_backend, f"{process_time()-cpu:.2f} cpu s", f"{perf_counter()-start:.2f} elapsed s", flush=True)
        if trials:
            save(destination/name/totals.name, [row])
            save(destination/name/probes.name, values)
        elif skip_principal or len(summary) == len(cases):
            save(totals, summary)
            save(probes, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--principal-root", type=Path, help="Path to local signed <slug>/report.json directories.")
    parser.add_argument("--previous-root", type=Path, help="Optional signed prior survey for without-historical.")
    parser.add_argument("--signed-trial", action="append", nargs=2, default=[], metavar=("VARIANT", "PATH"),
                        help="Reuse a matching signed <slug>/ directory in a single-case run.")
    parser.add_argument("--numerics", default=REFERENCE, choices=BACKENDS)
    parser.add_argument("--trial", action="append", default=[], help="Run selected cases in scratch only. Repeat for multiple trials.")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-principal", action="store_true")
    args = parser.parse_args()
    if set(args.cases)-CASES.keys() or (args.verify and (args.skip_principal or args.trial)):
        parser.error("Check case selection and verification mode")
    signed = {k: Path(v) for k, v in args.signed_trial}
    if signed and (len(args.cases) != 1 or len(args.signed_trial) != len(signed) or args.verify):
        parser.error("Supply distinct signed variants for one named case")
    source = Fuji()
    for slug in args.cases or CASES:
        principal_path = args.principal_root/slug if args.principal_root else ROOT/"eruptions"/slug/"results/wrapped-angular-covariance"
        with using_numerics(args.numerics):
            run(slug, source, args.work.resolve(), principal_path, verify=args.verify,
                skip_principal=args.skip_principal or bool(args.trial), resume=args.resume,
                trials=args.trial, previous=args.previous_root, signed_trials=signed)


if __name__ == "__main__":
    main()
