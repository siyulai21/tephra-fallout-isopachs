"""Publish or replay the synthetic score tables from archived predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration_checkpoint import require_complete
from .calibration_design import CONTRASTS, LATITUDE, MODES
from .calibration_inputs import freeze, read
from .calibration_metrics import COMPARISONS, deltas, score
from .calibration_receipts import bundle, replay
from .calibration_runs import STUDY
from .calibration_storage import release_files

# Keep the prespecified comparisons, report the other contour levels too, and
# label the alternative volume point estimate as an exploratory diagnostic.
EXTRA = ("iou_0.5", "iou_8", "iou_32", "draw_abs_log_error")


def paired_metrics(left, right):
    return {**deltas(left, right), **{f"delta_{key}": left[key] - right[key] for key in EXTRA}}


def trial_results(release, trials, mode, xy, weights):
    inputs = [(name, data) for name, _, _, _, data in trials]
    labels = {name: (shape, seed, arm) for name, shape, seed, arm, _ in trials}
    for name, row, arrays in replay(release / f"{mode}.zip", inputs, LATITUDE, mode, xy):
        shape, seed, arm = labels[name]
        scores = score(shape, seed, row, arrays["log_cm"], xy, weights)
        yield dict(
            shape=shape, seed=seed, arm=arm, mode=mode, effective_mode=row["mode"],
            survey_sha256=row["identity"]["survey_sha256"],
            sites=row["sites"], upper=row["upper"], minima=row["minima"],
            max_radius_km=row["max_radius_km"],
            fit_ok=int(row["fit_checks"]["passed"]), map_ok=int(row["map_passed"]),
            draw_ok=int(row["joint_volume"]["passed"]),
            **row["tail"], **scores,
            draw_abs_log_error=abs(np.log(scores["draw_q50"] / scores["truth_km3"])),
        )


def pair_scores(table):
    """Make each paired contrast once per shape and layout, before any aggregation."""
    indexed = table.set_index(["shape", "seed", "arm", "mode"])
    if not indexed.index.is_unique:
        raise ValueError("Duplicate model and synthetic survey")
    for row in table.to_dict("records"):
        shape, seed, arm, mode = (row[k] for k in ("shape", "seed", "arm", "mode"))
        for source, control in CONTRASTS:
            if source == arm:
                other = indexed.loc[shape, seed, control, mode]
                yield dict(
                    effect="sampling", shape=shape, seed=seed, arm=arm, mode=mode, control=control,
                    both_pass=int(row["passed"] and other.passed), **paired_metrics(row, other),
                )
        if mode != MODES[0]:
            other = indexed.loc[shape, seed, arm, MODES[0]]
            if row["survey_sha256"] != other.survey_sha256:
                raise ValueError(f"Different input in model comparison for {shape}, {seed}, {arm}")
            yield dict(
                effect="transport", shape=shape, seed=seed, arm=arm, mode=mode, control=MODES[0],
                both_pass=int(row["passed"] and other.passed), **paired_metrics(row, other),
            )


def summaries(table, paired=False):
    """Weight available blocks equally. Empty converged subsets have counts but no score."""
    if paired:
        groups = ["effect", "mode", "arm", "control"]
        columns = [f"delta_{k}" for k in COMPARISONS + EXTRA]
        status = "both_pass"
    else:
        groups = ["mode", "arm"]
        columns = list(COMPARISONS + EXTRA)
        status = "passed"
    for labels, part in table.groupby(groups, sort=False):
        for which, mask in (("all", part), ("converged", part.loc[part[status] == 1])):
            yield dict(**dict(zip(groups, labels, strict=True)), subset=which, blocks=len(mask),
                       **mask[columns].mean().to_dict())


def tables(release, source=None):
    if source is None:
        require_complete(release, release=True)
        return _tables(release, source)
    require_complete(source)
    names = {"inputs.npz", *(f"{m}.zip" for m in MODES), "trials.csv", "pairs.csv", "summary.csv", "contrasts.csv"}
    with release_files(release, names, optional={"inputs.npz"}) as stage:
        return _tables(stage, source)


def _tables(release, source):
    if source is not None and not (release / "inputs.npz").exists():
        freeze(release / "inputs.npz")
    trials, xy, weights = read(release / "inputs.npz")
    if source is not None:
        for mode in MODES:
            bundle(source / mode, [t[0] for t in trials], release / f"{mode}.zip")
        # Protect the scoring boundary even if a source changes during copying.
        require_complete(release, release=True)
    table = pd.DataFrame([r for mode in MODES for r in trial_results(release, trials, mode, xy, weights)])
    paired = pd.DataFrame(pair_scores(table))
    outputs = dict(
        trials=table, pairs=paired, summary=pd.DataFrame(summaries(table)),
        contrasts=pd.DataFrame(summaries(paired, paired=True)),
    )
    for name, frame in outputs.items():
        path = release / f"{name}.csv"
        if source is None:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1e-9, atol=1e-11, check_dtype=False)
        else:
            frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
    return outputs


def main():
    from .calibration_private_cli import private_call

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, help="Required for writing. Verification defaults to the study.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path, help="Directory of completed synthetic trials")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.bundle is not None and args.release is None:
        parser.error("--bundle requires an explicit --release in a fresh location")
    private_call(parser, tables, args.release or STUDY / "synthetic", args.bundle)


if __name__ == "__main__":
    main()
