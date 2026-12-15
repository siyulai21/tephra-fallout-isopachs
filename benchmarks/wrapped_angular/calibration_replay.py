"""Re-estimate frozen historical networks and compare with the original small-draw screen."""

import argparse
from contextlib import redirect_stdout
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.empirical_isopach.core.observations import Observations
from .calibration_checkpoint import check_engine, require_restored
from .calibration_design import MODES
from .calibration_metrics import volume_scores
from .calibration_receipts import bundle, replay, require
from .calibration_reference import check_grid, check_survey, independent_totals
from .calibration_runs import FROZEN, digest
from .calibration_snapshots import BASE, CANDIDATE, check_loaded
from .calibration_storage import private_folder, publish, regular, release_files, run_once, setup_run

SCREEN_SHA256 = "4282c780ca4046e4d2d5dc837a314862552441e4fd22c150e58278ad8e494617"


def coverage_bounds(draws, total, per_population=128):
    """Bound inclusion after empirical stratified thinning of coefficient draws.

    CoherentFields retains mixture-quantile order within each population. Draw
    one member uniformly from each adjacent block, independently. The count
    below the true volume has a Poisson-binomial distribution. Adjacent order
    statistics can straddle the target at either interpolated endpoint.
    """
    if per_population < 1 or draws.ndim != 2 or draws.shape[0] != 2 or draws.shape[1] % per_population:
        raise ValueError("Strata must partition both populations exactly")
    if np.any(draws == total):
        raise ValueError("This calculation assumes no ties at the target")
    n = 2 * per_population
    strata = (draws < total).reshape(n, -1).mean(axis=1)
    mass = np.ones(1)
    for p in strata:
        mass = np.convolve(mass, [1. - p, p])
    np.testing.assert_allclose(mass.sum(), 1., atol=1e-11, rtol=0.)
    q = (n - 1) * .025
    certain = int(np.ceil(q)) + 1
    possible = int(np.floor(q)) + 1
    return mass[certain:-certain].sum(), mass[possible:-possible].sum()


def old_data(folder):
    path = folder / "observations.npz"
    meta = json.loads((folder / "identity.json").read_text())
    if digest(path) != meta["frozen_input_npz_sha256"]:
        raise ValueError(f"Historical survey changed at {path}")
    with np.load(path, allow_pickle=False) as arrays:
        data = Observations(**dict(arrays))
    check_survey(meta, data)
    return data


def inputs():
    tasks = [(p.parent.name, old_data(p.parent)) for p in sorted(FROZEN.glob("*/identity.json"))]
    require(len(tasks) == 12, "Expected all twelve historical networks")
    return tasks


def validated_modes(modes):
    modes = tuple(modes)
    require(modes and len(set(modes)) == len(modes) and set(modes) <= set(MODES), "Invalid historical modes")
    return modes


def check_historical(output, modes):
    require_restored(output)
    modes = validated_modes(modes)
    if MODES[0] in modes:
        require(len(modes) == 1, "Run the historical control from its separate source snapshot")
        check_loaded(BASE)
    else:
        check_loaded(CANDIDATE)
    return modes


def refit(output, modes):
    modes = check_historical(output, modes)
    tasks = inputs()
    for transport in modes:
        folder = output / transport
        signature = setup_run(folder, transport)
        for name, data in tasks:
            run_once(folder, name, data, 0., transport, signature)
    check_historical(output, modes)


def repeat_screen(output):
    from .known import run as small_draw_screen

    check_loaded(CANDIDATE)
    private_folder(output)
    dest = output / "small-draw.csv"
    require(not regular(dest), "Preserve the existing short screen")
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / dest.name
        tables = [small_draw_screen(FROZEN / name, MODES[0]) for name, _ in inputs()]
        pd.concat(tables, ignore_index=True).to_csv(path, index=False, lineterminator="\n")
        check_loaded(CANDIDATE)
        publish(path, dest)


def check_truth(folder):
    meta = json.loads((folder / "identity.json").read_text())
    np.testing.assert_allclose(independent_totals(meta["design"]), meta["truth_volume_km3"], rtol=1e-7)
    errors = []
    for scramble in (51071, 68389):
        path = folder / f"quadrature-13-{scramble}.npz"
        require(digest(path) == meta["evaluation_sha256"][path.name], "Changed evaluation field")
        with np.load(path, allow_pickle=False) as f:
            volume = np.exp(f["truth_log_cm"]) @ f["weights"] * 1.e-5 / len(f["weights"])
            check_grid(meta["design"], scramble, f)
        errors.append(abs(volume / np.asarray(meta["truth_volume_km3"]) - 1.))
    return meta, np.max(errors, axis=0)


def historical_results(package, mode, archived, repeat):
    for network, receipt, arrays in replay(package, inputs(), 0., mode):
        meta, errors = check_truth(FROZEN / network)
        draws = arrays["draws"]
        totals = independent_totals(meta["design"])
        for label, total, error, independent in zip(meta["truth_labels"], meta["truth_volume_km3"],
                                                     errors, totals, strict=True):
            short = {}
            for key, data in (("archived", archived), ("repeated", repeat)):
                rows = data.loc[(data.network == network) & (data.truth == label)]
                keys = set(zip(rows.scramble, rows.level_cm))
                expected = {(s, level) for s in (51071, 68389) for level in (.5, 2., 8., 32.)}
                require(len(rows) == 8 and keys == expected, "Missing screening replicates")
                require(set(rows.input_sha256) == {meta["frozen_input_npz_sha256"]}, "Mismatched survey")
                require(set(rows.continuation) == {MODES[0]}, "Wrong screen transport")
                np.testing.assert_allclose(rows.truth_km3, total, rtol=1e-12)
                require((rows.volume_covered == ((rows.draw_q025 <= total) & (total <= rows.draw_q975))).all(),
                        "Wrong screen classifications")
                require(rows.volume_covered.nunique() == 1, "Scrambles disagree on screen coverage")
                short[f"{key}_baseline_covered"] = int(rows.volume_covered.iloc[0])
                short[f"{key}_baseline_low"] = rows.draw_q025.mean()
                short[f"{key}_baseline_high"] = rows.draw_q975.mean()
            certain, possible = coverage_bounds(draws, total)
            scores = volume_scores(receipt, total)
            yield dict(
                survey=network, truth=label, mode=mode, effective_mode=receipt["mode"],
                observations_sha256=meta["frozen_input_npz_sha256"],
                independent_truth_km3=independent, max_truth_grid_relative_error=error,
                **short, **scores,
                draw_abs_log_error=abs(np.log(scores["draw_q50"] / total)),
                cdf_population_1=np.mean(draws[0] <= total), cdf_population_2=np.mean(draws[1] <= total),
                thinning_coverage_min=certain, thinning_coverage_max=possible, **receipt["tail"],
                fit_ok=int(receipt["fit_checks"]["passed"]), map_ok=int(receipt["map_passed"]),
                draw_ok=int(receipt["joint_volume"]["passed"]), passed=int(receipt["passed"]),
            )


def volume_files(modes):
    return {"small-draw.csv", "production.csv", *(f"{mode}.zip" for mode in modes)}


def historical_table(release, source=None, modes=MODES):
    require_restored(release)
    modes = validated_modes(modes)
    if source is None:
        return _historical_table(release, source, modes)
    require_restored(source)
    with release_files(release, volume_files(modes)) as stage:
        return _historical_table(stage, source, modes)


def _historical_table(release, source, modes):
    if source is not None:
        for mode in modes:
            bundle(source / mode, [name for name, _ in inputs()], release / f"{mode}.zip")
        (release / "small-draw.csv").write_bytes((source / "small-draw.csv").read_bytes())
    runtime = None
    for mode in modes:
        with ZipFile(release / f"{mode}.zip") as archive:
            signature = check_engine(archive.read("engine.json"), mode, historical=True)
        environment = signature["python"], signature["packages"]
        require(runtime is None or runtime == environment, "Different historical runtimes")
        runtime = environment
    original = FROZEN.parent / "known-volume.csv"
    require(digest(original) == SCREEN_SHA256, "Changed historical screen")
    archived = pd.read_csv(original)
    repeated = pd.read_csv(release / "small-draw.csv")
    require(len(archived) == len(repeated) == 112, "Expected 14 targets on both grids at four levels")
    rows = [r for mode in modes for r in historical_results(release / f"{mode}.zip", mode, archived, repeated)]
    table = pd.DataFrame(rows)
    path = release / "production.csv"
    if source is not None:
        table.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), rtol=1e-10, atol=1e-12, check_dtype=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--repeat-screen", action="store_true")
    action.add_argument("--bundle", type=Path, help="Publish an existing output directory into this location")
    action.add_argument("--verify", action="store_true", help="Verify an already packaged output")
    args = parser.parse_args()
    if args.bundle:
        historical_table(args.bundle, args.output, args.modes)
    elif args.verify:
        historical_table(args.output, modes=args.modes)
    else:
        if MODES[0] in args.modes and (args.repeat_screen or len(args.modes) > 1):
            parser.error("Refit the control alone on the base snapshot, then run challengers on the candidate")
        # The historical estimator announces a staged file before publication.
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            refit(args.output, args.modes)
        if args.repeat_screen:
            repeat_screen(args.output)
        print("Selected historical volume tasks finished. Verify the packaged receipts before use.")
