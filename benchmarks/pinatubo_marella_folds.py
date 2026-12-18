"""Challenge the local residual result on all published Pinatubo splits.

The second stage of comparisons/phase-fields/pinatubo/marella/FOLLOWUP.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmarks.pinatubo_marella import FITTING, OUT, PACKET, evidence
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import fitting, regional
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.models.wrapped_angular.validation import partitions

FILES = {
    "partitions.json": "fd736623c33fc86ed867234601c64f91d7476a30b39886fd2871b3ac1f595e4d",
    "heldout.csv.gz": "f5637297539faf7149519e1564675578c064e159da610a6c9625904e07df5cc7",
}
POWERS = (12, 13)
KEYS = ["design", "fold", "row_id"]
OUTPUTS = ["log_score", "primary_median_cm", "bed_median_cm"]


def splits():
    data, meta, sites = evidence()
    report = json.loads((PACKET / "report.json").read_text())
    for name, digest in FILES.items():
        if (sha256((PACKET / name).read_bytes()).hexdigest() != digest
                or report["artifacts_sha256"][name] != digest):
            raise ValueError(f"Wrong edition of {name}")
    frozen = json.loads((PACKET / "partitions.json").read_text())
    archived = pd.read_csv(PACKET / "heldout.csv.gz")
    if len(frozen) != 9 or len(archived) != 529 or archived.duplicated(KEYS).any():
        raise ValueError("Unexpected publication roster")
    tasks = []
    for design in ("geographic", "quadrants", "distal"):
        for k, train, test in partitions(data, meta, FITTING, design):
            record = frozen.pop(f"{design}-{k}")
            np.testing.assert_array_equal(record["train"], train.row_ids)
            np.testing.assert_array_equal(record["test"], test.row_ids)
            if np.intersect1d(train.row_ids, test.row_ids).size:
                raise ValueError("Split overlap")
            rows = archived[(archived.design == design) & (archived.fold == k)].set_index("row_id")
            rows = rows.join(sites.set_index("row")[["Kind", "EvidenceID"]], validate="one_to_one")
            np.testing.assert_array_equal(rows.index, test.row_ids)
            tasks.append((train, test, rows, meta["vent_lonlat"][1]))
    if frozen or sum(len(t[2]) for t in tasks) != len(archived):
        raise ValueError("Incomplete splits")
    return tasks


def evaluate(args):
    (train, test, published, latitude), powers = args
    diagnostics, events = [], []
    bounded = test.reported_bounds()
    np.testing.assert_array_equal(bounded.lower_censored & ~bounded.interval, published.Kind == "lower_limit")
    for power in powers:
        # The archived log scores at minima are densities. First replay them,
        # then score the original observation under that very same posterior.
        rows = published[["design", "fold", "EvidenceID", "Kind"]].copy()
        for name, prior in (("default", regional.ARCHIVES), ("independent", ((0., 1., 1.),))):
            with using_numerics("accelerated"), patch.object(regional, "ARCHIVES", prior):
                _, post, pred, diag = fitting.fit(train, latitude, target=test, bound_power=power)
                obs = post.distribution(test.xy, True, test.log_sd)
                scores = obs.score(bounded)
            np.testing.assert_array_equal(pred["row_id"], rows.index)
            np.testing.assert_array_equal(pred["kind"], published.kind)
            mask = published.Kind != "lower_limit"
            np.testing.assert_allclose(scores[mask], pred["log_score"][mask], rtol=0., atol=1e-10)
            record = dict(design=rows.design.iloc[0], fold=rows.fold.iloc[0], model=name, power=power,
                          train=len(train.xy), held=len(test.xy), **numerical_checks(diag))
            if power == 12 and name == "default":
                for field in OUTPUTS:
                    error = abs(pred[field]-published[field].to_numpy())
                    record["replay_"+field] = error.max()
                    if not (error <= (1e-4 if field == "log_score" else .01)).all():
                        raise ArithmeticError(f"Publication discrepancy in {field}")
            diagnostics.append(record)
            rows[name+"_log_score"] = scores
            for field in OUTPUTS[1:]:
                rows[name+"_"+field] = pred[field]
        rows["gain"] = rows.independent_log_score - rows.default_log_score
        events.append(rows.assign(power=power).reset_index())
    return pd.concat(events, ignore_index=True), pd.DataFrame(diagnostics)


def summarize(events):
    if (events.duplicated([*KEYS, "power"]).any() or len(events) != 1058
            or events.isna().any().any() or not np.isfinite(events.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete score pairs")
    ref, fine = [events[events.power == p].set_index(KEYS) for p in POWERS]
    pd.testing.assert_frame_equal(ref[["Kind", "EvidenceID"]], fine[["Kind", "EvidenceID"]])
    checks = []
    for field in OUTPUTS:
        columns = [name+"_"+field for name in ("default", "independent")]
        delta = abs(ref[columns]-fine[columns]).max(axis=1)
        checks.append(delta.rename("delta_"+field))
    comparisons = pd.concat(checks, axis=1)
    comparisons["sensitive"] = (comparisons.delta_log_score > .01) | (
        comparisons[["delta_primary_median_cm", "delta_bed_median_cm"]].max(axis=1) > .5)
    frame = events.merge(comparisons, how="left", on=KEYS, validate="many_to_one")
    grouped = frame.groupby(["design", "fold", "Kind", "power"])
    summary = grouped.agg(count=("gain", "size"), default=("default_log_score", "mean"),
                          independent=("independent_log_score", "mean"), gain=("gain", "mean"),
                          improved=("gain", lambda x: (x > 0).sum()), sensitive=("sensitive", "sum"),
                          max_score_change=("delta_log_score", "max"),
                          max_field_change_cm=("delta_primary_median_cm", "max"),
                          max_bed_change_cm=("delta_bed_median_cm", "max"))
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--refine", action="store_true", help="Replay four sensitive folds at power 14")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    tasks = splits()
    if args.refine:
        flagged = {("geographic", 2), ("geographic", 3), ("quadrants", 3), ("distal", 0)}
        tasks = [t for t in tasks if (t[2].design.iloc[0], t[2].fold.iloc[0]) in flagged]
        if len(tasks) != 4:
            raise ValueError("Missing refinement group")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(evaluate, [(task, (14,) if args.refine else POWERS) for task in tasks]))
    events, fits = [pd.concat(group, ignore_index=True) for group in zip(*runs, strict=True)]
    if args.refine:
        if len(events) != 217 or events.isna().any().any() or not np.isfinite(events.select_dtypes("number")).all().all():
            raise ValueError("Incomplete refinement")
        tables = [("refined-events", events), ("refined-fits", fits)]
    else:
        summary = summarize(events)
        tables = [("events", events), ("folds", summary), ("fold-fits", fits)]
    for name, table in tables:
        path = args.output / (name+".csv")
        content = table.to_csv(index=False, float_format="%.10g", lineterminator="\n")
        if args.write:
            path.write_text(content, encoding="utf-8")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(StringIO(content)), rtol=0., atol=2e-6)
    print(f"{len(fits)} fits, {(~fits.passed).sum()} failed checks")
    if not args.refine:
        print(f"{summary[summary.power == 13].sensitive.sum()} sensitive forecasts")


if __name__ == "__main__":
    main()
