"""Compare signed principal fits of identical evidence under two arithmetic implementations."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.numerics import REFERENCE
from src.empirical_isopach.models.wrapped_angular.report import digest, verified_release
from src.empirical_isopach.visualization.deposit_field import open_field

LOG_TOL = 1.0e-7
CDF_TOL = 1.0e-8
VOL_TOL = 1.0e-6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder, name):
    raw = (folder / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def signed(folder, expected):
    packet = load(folder, "artifacts.json")
    info = packet["identity"]
    report = load(folder, "report.json")
    require(verified_release(folder, info), f"Failed fit receipt for {folder}")
    require(
        all(
            report.get(key) == info.get(key)
            for key in ("input_sha256", "observation_model", "protocol", "engine_sha256", "numerical_backend")
        ),
        f"Mismatched fit identity at {folder}",
    )
    require(
        info.get("numerical_backend", REFERENCE) == expected,
        f"Expected {expected} implementation at {folder}",
    )
    require(
        all(packet["artifacts_sha256"].get(f) == v for f, v in report["artifacts_sha256"].items()),
        "Inner and outer receipts disagree",
    )
    hold = folder / "volume-methods"
    volume = load(hold, "volume-methods.json")
    require(
        volume["native_manifest_sha256"] == digest(folder / "artifacts.json")
        and volume["native_median_grid_sha256"] == digest(folder / "median-grid.npz")
        and volume["training_rows"] == report["fit"]["training_rows"]
        and volume["input_sha256"] == info["input_sha256"]
        and all(digest(hold / f) == v for f, v in volume["artifacts_sha256"].items()),
        "Failed volume-methods receipt",
    )
    view, sources = open_field(folder, report)
    require(view.deposit.numerical_backend == expected, "Unexpected packet solver")
    result = {key: info[key] for key in info if key not in {"engine_sha256", "numerical_backend"}}
    return report, result, sources, view


def same_structure(a, b, path="", *, numeric_tol=None):
    """Compare all discrete decisions and optionally compare floating-point leaves."""
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), f"Object keys differ at {path}")
        for k, v in a.items():
            same_structure(v, b[k], f"{path}.{k}", numeric_tol=numeric_tol)
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), f"Different series at {path}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same_structure(x, y, f"{path}[{i}]", numeric_tol=numeric_tol)
    elif isinstance(a, float):
        require(
            type(b) is float and math.isfinite(a) and math.isfinite(b), f"Nonfinite or changed type at {path}"
        )
        if numeric_tol is not None:
            require(abs(a - b) <= numeric_tol * (1.0 + abs(a)), f"Numerical change at {path}")
    else:
        require(type(a) is type(b) and a == b, f"Discrete decision differs at {path}: {a!r} and {b!r}")


def gap(x, y, *, relative=False, log=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid comparison array")
    if log:
        require((x > 0.0).all() and (y > 0.0).all(), "Log check requires positive values")
        x, y = np.log(x), np.log(y)
    if relative:
        require((x >= 0.0).all() and (y >= 0.0).all(), "Volume cannot be negative")
        return float(np.max(np.abs(x - y) / np.maximum(x, 1.0e-300), initial=0.0))
    return float(np.max(np.abs(x - y), initial=0.0))


def positive_log_gap(x, y):
    """Treat matching zeros as underflow, reject any one-sided disappearance."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.shape == y.shape and np.array_equal(x == 0, y == 0), "Different zero support")
    return gap(x[x != 0], y[y != 0], log=True)


def archive_differences(a, b):
    same_structure(a, b, "archive-probes")
    largest = probability = 0.0
    zeros = thresholds = 0
    for x, y in zip(a["sites"], b["sites"], strict=True):
        largest = max(largest, positive_log_gap(x["latent_cm"], y["latent_cm"]))
        zeros += int((np.asarray(x["latent_cm"]) == 0).sum())
    for key, x in a["scenarios"].items():
        y = b["scenarios"][key]
        require(
            list(x["effective_limit_cm"].items()) == list(y["effective_limit_cm"].items())
            and len(x["effective_limit_cm"]) == len(x["probability_below"]),
            f"Archive event identity or position differs at {key}",
        )
        probability = max(probability, gap(x["probability_below"], y["probability_below"]))
        thresholds += len(x["probability_below"])
    return dict(
        probes=len(a["sites"]),
        scenario_thresholds=thresholds,
        matching_zeros=zeros,
        log_latent=largest,
        cdf=probability,
    )


def contour_differences(first, other):
    """Match every accepted or rejected contour and every alternative volume fit."""
    folders = [p / "volume-methods" for p in (first, other)]
    a, b = [load(p, "volume-methods.json") for p in folders]
    for key in ("protocol", "input_sha256", "observation_model", "training_rows", "principal_screen"):
        require(a[key] == b[key], f"Volume subject differs for {key}")
    same_structure(a["fits"], b["fits"], "volume-fits")
    x, y = [pd.read_csv(p / "contour-selection.csv", keep_default_na=False) for p in folders]
    columns = [
        "rank",
        "thickness_cm",
        "reaches_earth_rim",
        "thicker_sites",
        "thinner_sites",
        "thicker_row_ids",
        "thinner_row_ids",
        "survey-majority",
        "survey-90",
        "site-brackets-only",
    ]
    require(x[columns].equals(y[columns]), "Contour identity, evidence or admissibility changed")
    areas = gap(x.area_km2, y.area_km2, relative=True)
    u, v = [pd.read_csv(p / "volume-methods.csv") for p in folders]
    columns = [
        "method",
        "input_sha256",
        "principal",
        "screen",
        "infinite_plane_tail_diverges",
        "distal_shape_status",
        "ranks",
        "segments",
    ]
    require(u[columns].equals(v[columns]), "Alternative law identity or decision changed")
    return dict(
        ranks=len(x),
        estimates=len(u),
        relative_area=areas,
        relative_volume=gap(u.volume_km3, v.volume_km3, relative=True),
    )


def row_errors(first, other, name):
    left, right = [pd.read_csv(p / name) for p in (first, other)]
    require(list(left.columns) == list(right.columns), f"Different output columns in {name}")
    keys = [k for k in ("row_id", "kind", "design", "fold") if k in left]
    require(
        left[keys].equals(right[keys]) and not left.duplicated(keys).any(), f"Different targets in {name}"
    )
    return dict(
        rows=len(left),
        cdf=gap(left.cdf, right.cdf),
        score=gap(left.log_score, right.log_score),
        log_bed=positive_log_gap(left.bed_median_cm, right.bed_median_cm),
        log_primary=positive_log_gap(left.primary_median_cm, right.primary_median_cm),
    )


def posterior_differences(first, other):
    maximum = dict(beta=0.0, covariance=0.0, bank_beta=0.0)
    with (
        np.load(first / "posterior.npz", allow_pickle=False) as a,
        np.load(other / "posterior.npz", allow_pickle=False) as b,
    ):
        require(set(a.files) == set(b.files) - {"numerical_backend"}, "Changed posterior members")
        for k in a.files:
            if k == "weights":
                maximum["weight_tv"] = float(np.abs(a[k] - b[k]).sum() / 2.0)
                continue
            for kind in ("beta", "bank_beta", "covariance"):
                if k.startswith(kind + "_"):
                    maximum[kind] = max(maximum[kind], gap(a[k], b[k]))
                    break
            else:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    return maximum


def grid_differences(first, other):
    with (
        np.load(first / "median-grid.npz", allow_pickle=False) as a,
        np.load(other / "median-grid.npz", allow_pickle=False) as b,
    ):
        for k in ("radii_km", "axis", "input_sha256"):
            np.testing.assert_array_equal(a[k], b[k])
        return dict(
            grid_nodes=a["log10_cm"].size, log_grid=float(np.log(10.0) * gap(a["log10_cm"], b["log10_cm"]))
        )


def volume_differences(a, b):
    same_structure(a, b, "integrals")
    for k in ("probabilities", "annulus_edges_km", "farthest_station_radius_km"):
        require(a[k] == b[k], f"Different domain or probabilities for {k}")
    maps, realizations = [], []
    for left, right in zip(a["rules"], b["rules"], strict=True):
        for k in ("radial_order", "bearings", "phase", "earth_area_km2"):
            require(left[k] == right[k], f"Different rule for {k}")
        for k in ("volumes_km3", "annulus_quartile_volumes_km3"):
            maps.append(gap(left[k], right[k], relative=True))
        realizations.append(gap(left["coherent_draws_km3"], right["coherent_draws_km3"], relative=True))
    left, right = a["joint_volume"], b["joint_volume"]
    realizations.append(gap(left["final_draws_km3"], right["final_draws_km3"], relative=True))
    quantiles = [gap(left["quantiles_km3"], right["quantiles_km3"], relative=True)]
    for x, y in zip(left["refinement"], right["refinement"], strict=True):
        for k in ("quantiles_km3", "population_quantiles_km3"):
            quantiles.append(gap(x[k], y[k], relative=True))
    return dict(
        relative_maps=max(maps),
        relative_draws=max(realizations),
        relative_quantiles=max(quantiles),
        reference_map_median_km3=a["volumes_km3"][1],
        reference_interval95_km3=[left["quantiles_km3"][i] for i in (0, -1)],
    )


def all_nodes(domain, rules, alternative, left, right):
    count = 0
    log_maps = 0.0
    for i, rule in enumerate(rules["rules"]):
        # Match the independently scrambled near-source prior of each rule.
        seed = 67957 if i == 0 else 81119
        cells = earth_cells(
            domain, rules["annulus_edges_km"], rule["radial_order"], rule["bearings"], 8.0, rule["phase"]
        )
        for j, (xy, area) in enumerate(cells):
            a, b = [
                field.deposit.quantiles(xy, rules["probabilities"], prior_seed=seed)
                for field in (left, right)
            ]
            for values, record in ((a, rule), (b, alternative["rules"][i])):
                integrals = np.exp(values) @ area * 1.0e-5
                require(
                    gap(record["annulus_quartile_volumes_km3"][j], integrals, relative=True) <= VOL_TOL,
                    f"Failed map integral replay at rule {i}, annulus {j}",
                )
            count += a.size
            log_maps = max(log_maps, gap(a, b))
    return dict(quadrature_quartiles=count, log_quartiles=log_maps)


def compare(first, other, *, replay_nodes=False):
    """Fail on changed decisions. Preserve the measured discrepancies for numerical review."""
    a, ia, sa, left = signed(first, REFERENCE)
    b, ib, sb, right = signed(other, "accelerated")
    require(ia == ib, "Different evidence, model or archive edition")
    for key in (
        "observations",
        "validation",
        "fit",
        "draw_checks_passed",
        "prior_sensitivity",
        "regional_numerics",
        "joint_volume_refinement",
    ):
        same_structure(a[key], b[key], key, numeric_tol=LOG_TOL)
    for name in ("partitions.json", "support.json.gz"):
        same_structure(load(first, name), load(other, name), name, numeric_tol=VOL_TOL)
    archives = archive_differences(*[load(p, "archive-probes.json") for p in (first, other)])
    contours = contour_differences(first, other)
    x, y = a["prior_sensitivity"], b["prior_sensitivity"]
    sensitivity = dict(
        log_primary=positive_log_gap(x["primary_median_cm"], y["primary_median_cm"]),
        score=gap(x["bed_log_score"], y["bed_log_score"]),
    )
    events = {
        name: row_errors(first, other, file)
        for name, file in (("training", "measured-sites.csv.gz"), ("heldout", "heldout.csv.gz"))
    }
    posterior = posterior_differences(first, other)
    grid = grid_differences(first, other)
    ref = load(first, "earth-integrals.json")
    alt = load(other, "earth-integrals.json")
    volumes = volume_differences(ref, alt)
    if replay_nodes:
        grid.update(all_nodes(EarthDomain.wgs84(a["vent_lonlat"][1]), ref, alt, left, right))
    passed = bool(
        all(
            v["cdf"] <= CDF_TOL and max(v["log_bed"], v["log_primary"], v["score"]) <= LOG_TOL
            for v in events.values()
        )
        and archives["cdf"] <= CDF_TOL
        and archives["log_latent"] <= LOG_TOL
        and max(contours["relative_area"], contours["relative_volume"]) <= VOL_TOL
        and max(sensitivity.values()) <= LOG_TOL
        and max(grid["log_grid"], grid.get("log_quartiles", 0.0)) <= LOG_TOL
        and max(volumes[k] for k in ("relative_maps", "relative_draws", "relative_quantiles")) <= VOL_TOL
        and max(posterior.values()) <= LOG_TOL
    )
    return dict(
        identity=ia,
        engines=[a["engine_sha256"], b["engine_sha256"]],
        packets=[sa, sb],
        counts=a["observations"],
        effective=a["fit"]["continuation"],
        heldout_partitions=len(load(first, "partitions.json")),
        **events,
        posterior=posterior,
        grid=grid,
        archives=archives,
        contours=contours,
        prior=sensitivity,
        volumes=volumes,
        release_draw_checks=a["draw_checks_passed"],
        passed=passed,
        complete_quartile_replay=bool(replay_nodes),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("accelerated", type=Path)
    cli.add_argument("--replay-nodes", action="store_true")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = compare(args.reference, args.accelerated, replay_nodes=args.replay_nodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    require(result["passed"], "Numerical limits exceeded. Inspect the discrepancy receipt.")
