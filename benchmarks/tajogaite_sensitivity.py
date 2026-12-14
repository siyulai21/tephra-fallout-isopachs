"""Compare Tajogaite source decisions under the current wrapped fit.

Use --skip-principal to prepare alternatives while the release runs.
Repeat with --resume and the completed --principal directory to evaluate the
released posterior, check the two artifact hashes and attach the reference.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.tajogaite_airfall import AUDIT, FITTING, GEOD, REPORTED, SLUG, VENT, build, sensitivity_inputs
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.visualization.deposit_field import open_field


# Chosen before fitting. The sections, two early sites, nearest field
# reading, questioned exposure, shoreline discrepancies and one field zero.
PROBES = ("LP24", "LP26", "LP27", "LP31", "LP34", "LP35", "LP42", "LP45", "LP55",
          "R08", "R13", "S263", "S254", "S016", "S336", "S341", "S025", "S031")
# The main SW and NE lobes, S and N shoulders, and WNW shoreline. Rays
# extend offshore. A 75 km result is right censored at the sampling edge.
RAYS = ("LP35", "LP31", "LP42", "LP55", "S016")
KM = np.arange(301) * .25
LEVELS = ("1", "0.1")


def geometry():
    rows = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    coords = {k: (float(rows[k]["longitude"]), float(rows[k]["latitude"])) for k in PROBES}
    forward = make_laea_transform(*VENT)[0]
    points = [forward.transform(*coords[k]) for k in PROBES]
    directions = {}
    for key in RAYS:
        azimuth = GEOD.inv(*VENT, *coords[key])[0] % 360
        directions[key + "_azimuth_deg"] = azimuth
        points.extend(forward.transform(*GEOD.fwd(*VENT, azimuth, 1000 * float(r))[:2]) for r in KM)
    return np.asarray(points), directions


def measures(post, points, directions):
    medians = np.concatenate([np.exp(post.quantiles(points[i:i+64], [.5])[0])
                              for i in range(0, len(points), 64)])
    if not (np.isfinite(medians).all() and (medians > 0).all()):
        raise ValueError("Invalid posterior at the fixed check positions")
    result = {k + "_median_cm": float(v) for k, v in zip(PROBES, medians[:len(PROBES)], strict=True)}
    result.update(directions)
    for k, values in zip(RAYS, medians[len(PROBES):].reshape(len(RAYS), -1), strict=True):
        for level in LEVELS:
            above = KM[values >= float(level)]
            result[f"{k}_{level}cm_last_km"] = float(above[-1]) if len(above) else -1.
    return result


def reference(folder, meta, mode):
    view, verified = open_field(folder, meta)
    report = json.loads((folder / "report.json").read_text())
    raw = (folder / "earth-integrals.json").read_bytes()
    if (sha256(raw).hexdigest() != report["artifacts_sha256"]["earth-integrals.json"]
            or report["protocol"] != protocol(mode)):
        raise ValueError("Principal protocol or Earth integral digest changed")
    return view.deposit, report["fit"], json.loads(raw), verified["posterior.npz"]


def evaluate(name, path, folder, points, directions):
    data, meta = audited_data(path)
    if tuple(meta["vent_lonlat"]) != VENT or data.lower_censored.any():
        raise ValueError(f"Check the Tajogaite source or public minimum policy in {name}")
    mode = effective_mode(data.xy, VENT[1])
    print(f"{name}: {len(data.xy)} observations, {protocol(mode)}", flush=True)
    packet = ""
    if name == "principal":
        post, detail, volume, packet = reference(folder, meta, mode)
    else:
        post, _, _, detail = fit(data, VENT[1], continuation=mode)
        print(f"{name}: integrating posterior", flush=True)
        volume = integrate(post, data.xy, VENT[1])
    if detail.get("continuation", "original") != mode or post.regional.continuation.mode != mode:
        raise ValueError(f"Unexpected effective continuation in {name}")
    checks = numerical_checks(detail)
    low, middle, high = volume["volumes_km3"]
    return dict(scenario=name, input_sha256=meta["input_sha256"], observations=len(data.xy),
                protocol=protocol(mode), principal_packet_sha256=packet,
                q25_map_km3=low, median_map_km3=middle, q75_map_km3=high,
                regional_numerics_passed=checks["passed"], integration_passed=volume["passed"],
                screen_retained=checks["screen_retained"], max_ep_residual=checks["max_ep_residual"],
                min_relative_ess=checks["min_relative_ess"],
                log_evidence_scramble_range=checks["log_evidence_scramble_range"],
                max_relative_refinement=float(max(volume["relative_refinement"])),
                **measures(post, points, directions))


def check_result(row, name, payload, count, directions):
    with TemporaryDirectory() as temp:
        path = Path(temp) / f"{name}.csv"
        path.write_bytes(payload)
        data, meta = audited_data(path)
    if (row["scenario"] != name or row["protocol"] != protocol(effective_mode(data.xy, VENT[1]))
            or tuple(meta["vent_lonlat"]) != VENT or len(data.xy) != count
            or row["input_sha256"] != sha256(payload).hexdigest() or int(row["observations"]) != count
            or len(row["principal_packet_sha256"]) != (64 if name == "principal" else 0)):
        raise ValueError(f"Scenario or input changed at {name}")
    volumes = np.array([float(row[k + "_map_km3"]) for k in ("q25", "median", "q75")])
    probes = np.array([float(row[k + "_median_cm"]) for k in PROBES])
    if not (np.isfinite(volumes).all() and (np.diff(volumes) > 0).all() and volumes[0] > 0
            and np.isfinite(probes).all() and (probes > 0).all()
            and all(np.isclose(float(row[k]), v, atol=1e-9, rtol=0.) for k, v in directions.items())):
        raise ValueError(f"Invalid volumes or fixed checks for {name}")
    for key in RAYS:
        a, b = (float(row[f"{key}_{v}cm_last_km"]) for v in LEVELS)
        if a > b or any(r != -1 and r not in KM for r in (a, b)):
            raise ValueError(f"Invalid distance on the {key} ray for {name}")
    if (str(row["regional_numerics_passed"]) != "True" or str(row["integration_passed"]) != "True"
            or not (0 <= float(row["max_relative_refinement"]) < .01
                    and .99998 <= float(row["screen_retained"]) <= 1 + 1e-10
                    and 0 <= float(row["max_ep_residual"]) < 3e-6
                    and .1 <= float(row["min_relative_ess"]) <= 1 + 1e-10
                    and 0 <= float(row["log_evidence_scramble_range"]) < .1)):
        raise ValueError(f"Numerical review needed for {name}")


def run(output, folder, *, verify=False, skip_principal=False, resume=False):
    for path, actual in build().items():
        if path.read_bytes() != actual:
            raise ValueError(f"Rebuild source audit before fitting {path}")
    points, directions = geometry()
    variants, design = sensitivity_inputs(REPORTED.read_bytes())
    cases = {} if skip_principal else {"principal": (FITTING.read_bytes(), len(read_csv(FITTING)))}
    cases.update({key: (pair["fitting.csv"], design[key]["n"]) for key, pair in variants.items()})
    previous = read_csv(output) if verify or (resume and output.exists()) else []
    results = {row["scenario"]: row for row in previous}
    if len(previous) != len(results) or not results.keys() <= cases.keys():
        raise ValueError("Duplicate or unexpected Tajogaite sensitivity rows")
    if verify and list(results) != list(cases):
        raise ValueError("Incomplete Tajogaite sensitivity rows")
    for key, row in results.items():
        check_result(row, key, *cases[key], directions)
    if verify:
        return
    with TemporaryDirectory() as temp:
        for name, (payload, count) in cases.items():
            if name in results and name != "principal":
                continue
            path = FITTING if name == "principal" else Path(temp) / (name + ".csv")
            if path != FITTING:
                path.write_bytes(payload)
            row = evaluate(name, path, folder, points, directions)
            print(name, row["median_map_km3"], row["regional_numerics_passed"], row["integration_passed"], flush=True)
            check_result(row, name, payload, count, directions)
            results[name] = row
            ordered = [results[k] for k in cases if k in results]
            output.parent.mkdir(parents=True, exist_ok=True)
            pending = output.with_suffix(".partial")
            pending.write_bytes(csv_bytes(list(row), ordered))
            pending.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT / "wrapped-sensitivity.csv")
    parser.add_argument("--principal", type=Path, default=ROOT / f"eruptions/{SLUG}/results/wrapped-angular-covariance")
    parser.add_argument("--verify", action="store_true", help="Verify stored identities and checks without fitting")
    parser.add_argument("--resume", action="store_true", help="Reuse checked rows and re-evaluate the released packet")
    parser.add_argument("--skip-principal", action="store_true", help="Prepare alternatives before the release exists")
    args = parser.parse_args()
    run(args.output, args.principal, verify=args.verify, skip_principal=args.skip_principal, resume=args.resume)
