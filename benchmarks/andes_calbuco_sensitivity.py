"""Check the influence of competing Calbuco field interpretations under the wrapped model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.andes_calbuco import AUDIT, FLAGGED, GEOD, INPUT, LAKE, SLUG, TRACE, VENT, build, localities, near_pairs
from benchmarks.european_airfall import COLUMNS, ROOT, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.wrapped_angular.toya_caulle_sensitivity import scenario_table
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, DEFAULT_CONTINUATION
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import protocol
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.visualization.deposit_field import open_field

# Fix locations before any refit. Values at probes do not enter the likelihood.
CHECKS = ("V-Cz.9", "R-C18", "R-C23", "R-C11", "V-Cz.18", "V-CAL002", "V-Cz.19",
          "M-LPT06", "S-PSM", "RO-DF07", "R-C41")
RAYS = {"junin": "V-Cz.9", "puerto_montt": "R-C18", "concepcion": "R-C23"}
KM = np.arange(0, 1501, 5)


def scenarios(records):
    accepted = {k for k, r in records.items() if r["kind"]}
    close = {p[f] for p in near_pairs(list(records.values())) for f in ("first_id", "second_id")
             if p["first_id"] in accepted and p["second_id"] in accepted}
    mud = {k for k in LAKE if records[k]["review_flag"] == "mud"}

    def restore(keys, kind="measurement"):
        return {k: (kind, records[k]["source_value_cm"], "") for k in sorted(keys)}

    return {
        "principal": ([], {}),
        "nominal-traces": ([], restore(TRACE)),
        "include-flagged-ones": ([], restore(FLAGGED)),
        "without-van-eaton-0.01": (["V-Cz.19", "V-Cz.n.a.1"], {}),
        "without-cz": (sorted(k for k in accepted if k.startswith("V-Cz.")), {}),
        "without-lakes": (sorted(LAKE), {}),
        "mud-as-ceiling": ([], restore(mud, "upper_limit")),
        "without-ports": (["S-PC", "S-PSM", "S-PT"], {}),
        "without-df07": (["RO-DF07"], {}),
        "include-cal026": ([], restore({"V-CAL026"})),
        "without-near-pairs": (sorted(close), {}),
        "without-northernmost": (["R-C11"], {}),
        "without-proximal-maxima": (["R-C4", "V-DB290415-5"], {}),
        "without-vla-estimates": (["V-Cz.14", "V-Cz.15", "V-Cz.16"], {}),
    }


def tables(records):
    original = read_csv(INPUT)
    for name, (omit, changes) in scenarios(records).items():
        rows = scenario_table(original, records, omit, changes)
        payload = csv_bytes(COLUMNS, rows)
        if name == "principal" and payload != INPUT.read_bytes():
            raise ValueError("Sensitivity baseline differs from accepted Calbuco data")
        yield name, payload, len(rows)


def geometry(records):
    forward = make_laea_transform(*VENT)[0]

    def point(key):
        r = records[key]
        return float(r["longitude"]), float(r["latitude"])

    points = [forward.transform(*point(key)) for key in CHECKS]
    bearings = {}
    for direction, key in RAYS.items():
        azimuth = GEOD.inv(*VENT, *point(key))[0] % 360
        bearings[direction + "_azimuth_deg"] = azimuth
        points.extend(forward.transform(*GEOD.fwd(*VENT, azimuth, 1000 * float(r))[:2]) for r in KM)
    return np.asarray(points), bearings


def measures(post, points, bearings):
    # Small batches avoid allocating full-grid mixture work arrays.
    median = np.concatenate([np.exp(post.quantiles(part, [.5])[0]) for part in np.array_split(points, 12)])
    if not np.all(np.isfinite(median)) or not np.all(median > 0):
        raise ValueError("Unusable sensitivity predictions")
    result = {k + "_median_cm": float(v) for k, v in zip(CHECKS, median[:len(CHECKS)], strict=True)}
    result.update(bearings)
    for direction, values in zip(RAYS, median[len(CHECKS):].reshape(len(RAYS), -1), strict=True):
        for level in (1, 0.1):
            above = KM[values >= level]
            result[f"{direction}_{level}cm_last_km"] = int(above[-1]) if len(above) else -1
    return result


def effective_mode(data):
    # Full and changed surveys can have different resolved proximal directions.
    axis = EarthDomain.wgs84(VENT[1]).axis_scale
    return Continuation.from_training(DEFAULT_CONTINUATION, data.xy, axis).mode


def reference(folder, meta, mode):
    # A completed, signed principal packet is required. Do not round-trip its data through a refit.
    view, _ = open_field(folder, meta)
    report = json.loads((folder / "report.json").read_text())
    raw = (folder / "earth-integrals.json").read_bytes()
    if (sha256(raw).hexdigest() != report["artifacts_sha256"]["earth-integrals.json"]
            or report["protocol"] != protocol(mode) or view.deposit.regional.continuation.mode != mode
            or report["fit"]["continuation"] != mode):
        raise ValueError("Principal integral or protocol mismatch")
    return view.deposit, report["fit"], json.loads(raw)


def refit(name, data, meta, folder, points, bearings):
    mode = effective_mode(data)
    if name == "principal":
        post, detail, volume = reference(folder, meta, mode)
    else:
        post, _, _, detail = fit(data, VENT[1], continuation=mode)
        volume = integrate(post, data.xy, VENT[1])
    if detail["continuation"] != mode or post.regional.continuation.mode != mode:
        raise ValueError(f"Fitted continuation changed for {name}")
    checks = numerical_checks(detail)
    low, central, high = volume["volumes_km3"]
    return dict(scenario=name, input_sha256=meta["input_sha256"], observations=len(data.xy),
                continuation=mode, protocol=protocol(mode), q25_map_km3=low, median_map_km3=central, q75_map_km3=high,
                regional_numerics_passed=checks["passed"], integration_passed=volume["passed"],
                max_ep_residual=float(checks["max_ep_residual"]),
                min_relative_ess=float(checks["min_relative_ess"]),
                log_evidence_scramble_range=float(checks["log_evidence_scramble_range"]),
                max_relative_refinement=float(max(volume["relative_refinement"])), **measures(post, points, bearings))


def check_row(row, name, payload, count, bearings, mode):
    if (row["scenario"] != name or row["input_sha256"] != sha256(payload).hexdigest()
            or int(row["observations"]) != count or row["continuation"] != mode or row["protocol"] != protocol(mode)):
        raise ValueError(f"Scenario identity changed for {name}")
    volumes = np.array([float(row[k + "_map_km3"]) for k in ("q25", "median", "q75")])
    sentinels = np.array([float(row[k + "_median_cm"]) for k in CHECKS])
    if not (np.isfinite(volumes).all() and volumes[0] > 0 and np.all(np.diff(volumes) > 0)
            and np.isfinite(sentinels).all() and np.all(sentinels > 0)
            and all(np.isclose(float(row[k]), v) for k, v in bearings.items())):
        raise ValueError(f"Invalid field diagnostics for {name}")
    for key in RAYS:
        a, b = (int(row[f"{key}_{level}cm_last_km"]) for level in (1, 0.1))
        if a > b or any(r != -1 and r not in KM for r in (a, b)):
            raise ValueError(f"Invalid ray for {name}")
    flags = ("regional_numerics_passed", "integration_passed")
    if any(str(row[f]) not in {"True", "False"} for f in flags):
        raise ValueError(f"Missing numerical status for {name}")
    if (str(row["integration_passed"]) == "True") != (float(row["max_relative_refinement"]) < 0.01):
        raise ValueError(f"Quadrature inconsistency for {name}")


def run(output, folder, *, verify=False, skip_principal=False, resume=False):
    for path, content in build().items():
        if path.read_bytes() != content:
            raise ValueError(f"Rebuild Calbuco evidence before testing sensitivity: {path}")
    records = {r["id"]: r for r in localities()}
    points, bearings = geometry(records)
    expected = list(tables(records))
    if skip_principal:
        expected = expected[1:]
    saved = read_csv(output) if verify or (resume and output.exists()) else []
    prior = {r["scenario"]: r for r in saved}
    if len(saved) != len(prior) or not set(prior) <= {name for name, _, _ in expected}:
        raise ValueError("Unexpected sensitivity rows")
    if verify and list(prior) != [name for name, _, _ in expected]:
        raise ValueError("Incomplete sensitivity results")
    results = []
    with TemporaryDirectory() as temp:
        for name, payload, n in expected:
            path = Path(temp) / f"{name}.csv"
            path.write_bytes(payload)
            data, meta = audited_data(path)
            if name in prior and (verify or name != "principal"):
                row = prior[name]
            else:
                row = refit(name, data, meta, folder, points, bearings)
            check_row(row, name, payload, n, bearings, effective_mode(data))
            results.append(row)
            if not verify:
                print(name, n, row["median_map_km3"], row["regional_numerics_passed"],
                      row["integration_passed"], flush=True)
                # Preserve all completed cases on restart, even when inserting the reference row.
                output.parent.mkdir(parents=True, exist_ok=True)
                progress = results + [prior[x] for x, _, _ in expected[len(results):] if x in prior]
                temporary = output.with_suffix(".partial")
                temporary.write_bytes(csv_bytes(list(progress[0]), progress))
                temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT / "wrapped-sensitivity.csv")
    parser.add_argument("--principal", type=Path, default=ROOT / f"eruptions/{SLUG}/results/wrapped-angular-covariance")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-principal", action="store_true", help="Prepare alternate fits before the release exists")
    args = parser.parse_args()
    run(args.output, args.principal, verify=args.verify, skip_principal=args.skip_principal, resume=args.resume)
