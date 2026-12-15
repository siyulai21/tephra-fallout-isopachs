"""Check historical footprints and coverage of the unsampled disk without using simulated map medians."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import qmc

from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from .calibration_checkpoint import require_restored
from .calibration_design import MODES
from .calibration_receipts import bundle, require
from .calibration_reference import METRIC, log_fields, vertices
from .calibration_replay import check_historical, check_truth, historical_table, inputs, validated_modes, volume_files
from .calibration_runs import FROZEN, digest, survey_hash, write_json
from .calibration_storage import fit_files, release_files, setup_run

SCRAMBLES = (51071, 68389)
DISK_SCRAMBLES = (179623, 837619)
PROBABILITIES = (.025, .5, .975)
LEVELS = (.5, 2., 8., 32.)


def grid(folder, seed):
    with np.load(folder / f"quadrature-13-{seed}.npz", allow_pickle=False) as arrays:
        return dict(arrays)


def disk(seed):
    """Independent uniform-area quadrature concentrated on the unobserved compact anomaly."""
    u, v = qmc.Sobol(2, scramble=True, seed=seed).random_base2(11).T
    return (vertices(50. * np.sqrt(u), 2. * np.pi * v) + [100., 100.] / METRIC).round(8)


def locations(name):
    meta, _ = check_truth(FROZEN / name)
    parts = [grid(FROZEN / name, seed)["xy"] for seed in SCRAMBLES]
    if meta["design"] == "invisible_sector":
        parts.extend(disk(seed) for seed in DISK_SCRAMBLES)
    return np.vstack(parts)


def identity(model, data, xy):
    return dict(
        engine_sha256=model, survey_sha256=survey_hash(data),
        xy_sha256=sha256(np.asarray(xy, dtype="<f8").tobytes()).hexdigest(),
        probabilities=list(PROBABILITIES),
    )


def refit(output, modes):
    modes = check_historical(output, modes)
    tasks = inputs()
    for mode in modes:
        folder = output / mode
        model = setup_run(folder, mode)
        for name, data in tasks:
            xy = locations(name)
            expected = identity(model, data, xy)
            with fit_files(folder, f"{name}.map", model) as stage:
                path = stage / f"{name}.map.json"
                archive = stage / f"{name}.map.npz"
                if path.exists():
                    record = json.loads(path.read_text())
                    require(record["identity"] == expected and record["archive_sha256"] == digest(archive),
                            f"Different map inputs or predictions for {name}")
                    continue
                deposit, _, _, diag = fit(data, 0., continuation=mode)
                require(diag["training_rows"] == data.row_ids.tolist(), "Different training data")
                log_cm = deposit.quantiles(xy, PROBABILITIES)
                np.savez_compressed(archive, log_cm=log_cm)
                write_json(path, dict(identity=expected, fit_checks=numerical_checks(diag),
                                      archive_sha256=digest(archive)))
            print(f"{mode} {name} complete", flush=True)
    check_historical(output, modes)


def summary(log_cm, target, weights):
    lo, med, hi = log_cm
    thick = target >= np.log(.5)
    require(thick.any(), "Unresolved 0.5 cm region")
    covered = (lo <= target) & (target <= hi)
    record = dict(coverage95=(weights @ (thick & covered)) / (weights @ thick))
    for level in LEVELS:
        real, forecast = target >= np.log(level), med >= np.log(level)
        union = weights @ (real | forecast)
        # A double absence supplies no overlap test. Keep its missing denominator visible.
        record[f"iou_{level:g}"] = (weights @ (real & forecast)) / union if union else np.nan
    return record


def parts(name, log_cm):
    folder = FROZEN / name
    meta, _ = check_truth(folder)
    for i, scramble in enumerate(SCRAMBLES):
        arrays = grid(folder, scramble)
        n = len(arrays["weights"])
        q = log_cm[:, i * n:(i + 1) * n]
        for j, label in enumerate(meta["truth_labels"]):
            record = summary(q, arrays["truth_log_cm"][j], arrays["weights"])
            if meta["design"] == "invisible_sector":
                points = disk(DISK_SCRAMBLES[i])
                start = 2 * n + i * len(points)
                lo, med, hi = log_cm[:, start:start + len(points)]
                actual = log_fields(meta["design"], points)[j]
                record.update(
                    disk_coverage95=np.mean((lo <= actual) & (actual <= hi)),
                    disk_map_km3=np.pi * 50.**2 * np.exp(med).mean() * 1e-5,
                    disk_truth_km3=np.pi * 50.**2 * np.exp(actual).mean() * 1e-5,
                )
            yield dict(survey=name, truth=label, scramble=scramble, **record)


def results(release, mode):
    with ZipFile(release / f"{mode}-maps.zip") as maps, ZipFile(release / f"{mode}.zip") as volumes:
        engine = maps.read("engine.json")
        require(engine == volumes.read("engine.json") and json.loads(engine)["transport"] == mode,
                "Different map and volume model versions")
        model = sha256(engine).hexdigest()
        names = {"engine.json"}
        for name, data in inputs():
            xy = locations(name)
            names.update((f"{name}.map.json", f"{name}.map.npz"))
            record = json.loads(maps.read(f"{name}.map.json"))
            volume = json.loads(volumes.read(f"{name}.json"))
            require(record["fit_checks"] == volume["fit_checks"], "Different inference diagnostics")
            require(record["identity"] == identity(model, data, xy), "Map provenance changed")
            raw = maps.read(f"{name}.map.npz")
            require(record["archive_sha256"] == sha256(raw).hexdigest(), "Map forecasts changed")
            with np.load(BytesIO(raw), allow_pickle=False) as fields:
                log_cm = fields["log_cm"]
            require(log_cm.shape == (3, len(xy)) and np.isfinite(log_cm).all()
                    and np.all(np.diff(log_cm, axis=0) >= 0.), "Invalid log quantiles")
            for item in parts(name, log_cm):
                yield dict(mode=mode, **item, passed=int(volume["passed"]))
        require(sorted(names) == sorted(maps.namelist()), "Unexpected map files")


def pair_scores(volumes, maps):
    keys = ["survey", "truth", "mode"]
    columns = ["coverage95", "disk_coverage95"] + [f"iou_{level:g}" for level in LEVELS]
    grouped = maps.groupby(keys)[columns]
    require((grouped.size() == 2).all(), "Need both spatial grids for every case")
    spatial = grouped.mean().where(grouped.count() == 2)
    scores = volumes.merge(spatial, on=keys, validate="one_to_one")
    require(len(scores) == len(volumes), "Missing historical contour scores")
    indexed = scores.set_index(keys)
    columns += ["covered", "abs_log_error", "log_error", "log_width", "interval_score",
                "draw_abs_log_error", "passed"]
    for row in scores.to_dict("records"):
        if row["mode"] == MODES[0]:
            continue
        other = indexed.loc[row["survey"], row["truth"], MODES[0]]
        require(row["observations_sha256"] == other.observations_sha256, "Different paired data")
        yield dict(
            survey=row["survey"], truth=row["truth"], mode=row["mode"], control=MODES[0],
            both_pass=int(row["passed"] and other.passed),
            **{f"delta_{key}": row[key] - other[key] for key in columns},
        )


def table(release, source=None, modes=MODES):
    require_restored(release)
    modes = validated_modes(modes)
    if source is None:
        return _table(release, source, modes)
    require_restored(source)
    volumes = volume_files(modes)
    names = volumes | {"footprints.csv", *(f"{mode}-maps.zip" for mode in modes)}
    if MODES[0] in modes and len(modes) > 1:
        names.add("pairs.csv")
    with release_files(release, names, required=volumes) as stage:
        return _table(stage, source, modes)


def _table(release, source, modes):
    volumes = historical_table(release, modes=modes)
    if source is not None:
        for mode in modes:
            bundle(source / mode, [f"{name}.map" for name, _ in inputs()], release / f"{mode}-maps.zip")
    rows = pd.DataFrame([r for mode in modes for r in results(release, mode)])
    outputs = {"footprints": rows}
    if MODES[0] in modes and len(modes) > 1:
        outputs["pairs"] = pd.DataFrame(pair_scores(volumes, rows))
    for label, data in outputs.items():
        path = release / f"{label}.csv"
        if source is not None:
            data.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(data, pd.read_csv(path), rtol=1e-10, atol=1e-12, check_dtype=False)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--bundle", type=Path, help="Destination containing the published volume bundles")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.bundle:
        table(args.bundle, args.output, args.modes)
    elif args.verify:
        table(args.output, modes=args.modes)
    else:
        if MODES[0] in args.modes and len(args.modes) > 1:
            parser.error("Refit the control alone on the base snapshot, then run challengers on the candidate")
        refit(args.output, args.modes)
