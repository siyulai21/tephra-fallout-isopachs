"""Run and resume the registered partial-exposure comparison under the pinned engine."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode
from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions

from . import partial_exposure as partial


ENGINE = "4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571"
INPUTS = {
    "mount-st-helens-1980": (
        "mount-st-helens-1980-reinspection-fitting.csv",
        "abb47e6ee40811288e1a4537c7fdde727841125d92344cb4aac39d83bc4e28ca",
        206,
        20,
    ),
    "tajogaite-2021": (
        "tajogaite-2021-field-surveys-fitting.csv",
        "8a8cecf35cfec06baba2ceb60fc9f4d50d2214a2974dbc24b6c8d74705c48cfe",
        282,
        20,
    ),
    "chaiten-2008": (
        "chaiten-2008-composite-fitting.csv",
        "ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b",
        328,
        36,
    ),
}
DESIGNS = ("geographic", "quadrants", "distal")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def identity(slug, meta, mode, law, power, name, training, target):
    return dict(
        case=slug,
        engine_sha256=ENGINE,
        study={Path(file).name: digest(Path(file).read_bytes()) for file in (__file__, partial.__file__)},
        backend="accelerated",
        input_sha256=meta["input_sha256"],
        continuation=mode,
        law=law,
        power=power,
        fold=name,
        training_rows=training.row_ids.tolist(),
        target_rows=target.row_ids.tolist(),
    )


def subjects(folder, slug):
    file, expected, sites, minima = INPUTS[slug]
    if folder is None:
        folder = Path("data/inputs" if slug == "mount-st-helens-1980" else "data/replay")
    path = folder / file
    data, meta = read_observations(path)
    if (
        meta["input_sha256"] != expected
        or len(data.xy) != sites
        or data.reported_minimum.sum() != minima
        or len(set(data.row_ids)) != sites
        or (data.lower_censored & ~data.interval).any()
    ):
        raise ValueError(f"Expected the fixed survey for {slug}")
    mode = effective_mode(data.xy, meta["vent_lonlat"][1])
    yield meta, mode, "all", data, data
    for design in DESIGNS:
        for k, train, test in partitions(data, meta, path, design):
            if train is not None and len(train.xy) and len(test.xy):
                if set(train.row_ids) & set(test.row_ids):
                    raise ValueError(f"Invalid training mask for {slug}/{design}/{k}")
                yield meta, mode, f"{design}-{k}", train, test


def predictions(deposit, posterior, target):
    report = target.reported_bounds()
    bed = posterior.distribution(target.xy, True, target.log_sd)
    latent = deposit.quantiles(target.xy, [0.5])[0]
    kinds = np.select(
        [target.reported_minimum, target.interval, target.censored], ["minimum", "interval", "upper"], "point"
    )
    return dict(
        kind=kinds.tolist(),
        observed=target.log_value.tolist(),
        primary=latent.tolist(),
        bed=bed.quantile(0.5).tolist(),
        score=bed.score(report).tolist(),
        historical_score=bed.score(target).tolist(),
        cdf=bed.cdf(target.log_value).tolist(),
    )


def compute(info, meta, train, test):
    lat = meta["vent_lonlat"][1]
    with using_numerics(info["backend"]):
        deposit, post = partial.posterior_for(train, lat, info["continuation"], info["law"], info["power"])
        checks = numerical_checks(post.detail)
        result = dict(detail=post.detail, checks=checks, predictions=predictions(deposit, post, test))
        if info["fold"] == "all":
            volume = integrate(deposit, train.xy, lat)
            result.update(
                volumes=volume["volumes_km3"],
                map_passed=volume["passed"],
                refinement=volume["relative_refinement"],
                vent_log_cm=float(deposit.quantiles(np.zeros((1, 2)), [0.5])[0, 0]),
                annuli=volume["annulus_edges_km"],
                maps=[r["annulus_quartile_volumes_km3"] for r in volume["rules"]],
            )
    return result


def check(result, info, test):
    if not isinstance(result, dict) or not isinstance(result.get("predictions"), dict):
        raise ValueError("Missing partial-exposure predictions")
    p = result["predictions"]
    n = len(test.xy)
    if (
        set(p) != {"kind", "observed", "primary", "bed", "score", "historical_score", "cdf"}
        or any(len(v) != n for v in p.values())
        or not all(np.isfinite(p[k]).all() for k in p if k != "kind")
        or p["observed"] != test.log_value.tolist()
        or not np.array_equal(np.array(p["kind"]) == "minimum", test.reported_minimum)
        or not np.array_equal(np.array(p["kind"]) == "upper", test.censored & ~test.interval)
        or not np.array_equal(np.array(p["kind"]) == "interval", test.interval)
        or not set(p["kind"]).issubset({"point", "minimum", "upper", "interval"})
        or max(p["cdf"]) > 1.0 + 1.0e-12
        or min(p["cdf"]) < 0.0
    ):
        raise ValueError("Partial-exposure observation identity or arithmetic changed")
    if numerical_checks(result["detail"]) != result["checks"]:
        raise ValueError("Inconsistent numerical status")
    if info["fold"] == "all":
        v = np.asarray(result["volumes"])
        if (
            v.shape != (3,)
            or not np.isfinite(v).all()
            or v[0] <= 0.0
            or (np.diff(v) <= 0.0).any()
            or not np.allclose(np.sum(result["maps"][-1], axis=0), v, rtol=1.0e-10, atol=0.0)
        ):
            raise ValueError("Invalid partial-exposure integrals")
    canonical(result)


def load(path, info, test):
    envelope = json.loads(gzip.decompress(path.read_bytes()))
    data = envelope["data"]
    if envelope["sha256"] != digest(canonical(data)) or data["identity"] != info:
        raise ValueError(f"Changed checkpoint or mismatched experiment at {path}")
    check(data["result"], info, test)
    return data["result"]


def save(path, info, result, test):
    check(result, info, test)
    data = {"identity": info, "result": result}
    raw = canonical(dict(data=data, sha256=digest(canonical(data))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(gzip.compress(raw, mtime=0))
    Path(f.name).replace(path)
    load(path, info, test)


def filename(base, slug, law, name, power=12):
    return base / slug / f"p{power}" / law / (name + ".json.gz")


def run(inputs, base, cases, laws, stage, power, verify):
    if engine_sha256() != ENGINE:
        raise ValueError("Use the pinned 5570b366 source in PYTHONPATH")
    for part in ("all", "holdouts"):
        if stage not in ("both", part):
            continue
        for slug in cases:
            for meta, mode, name, train, test in subjects(inputs, slug):
                if (part == "all") != (name == "all"):
                    continue
                for law in laws:
                    info = identity(slug, meta, mode, law, power, name, train, test)
                    path = filename(base, slug, law, name, power)
                    if path.exists() or verify:
                        result = load(path, info, test)
                    else:
                        result = compute(info, meta, train, test)
                        if (
                            engine_sha256() != ENGINE
                            or identity(slug, meta, mode, law, power, name, train, test) != info
                        ):
                            raise ValueError("Fit source or experiment code changed in flight")
                        save(path, info, result, test)
                    print(
                        slug,
                        name,
                        law,
                        result["checks"]["passed"],
                        result.get("map_passed"),
                        result.get("volumes"),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, help="Override the catalogue and historical input directories")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=INPUTS, action="append")
    p.add_argument("--law", choices=partial.LAWS, action="append")
    p.add_argument("--stage", choices=("all", "holdouts", "both"), default="both")
    p.add_argument("--power", type=int, choices=(12, 14, 16), default=12)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(
        args.inputs,
        args.output,
        args.case or list(INPUTS),
        args.law or list(partial.LAWS),
        args.stage,
        args.power,
        args.verify,
    )
