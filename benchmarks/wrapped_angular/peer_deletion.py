"""Refit one published comparison family on a signed geographic deletion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.lower_limit_spherical import partition as spherical_partition
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.directional.ensemble.members import splits
from src.empirical_isopach.models.directional.multiscale.validation import run_partition
from src.empirical_isopach.models.extent_release import predictive_summary
from src.empirical_isopach.models.extent_review import ExtentFields
from src.empirical_isopach.models.extent_validation import scores
from src.empirical_isopach.models.extent_weights import calibration
from src.empirical_isopach.models.mass_mixture.bearings.field import (
    BearingField,
    BearingSupport,
    phases,
    selected,
)
from src.empirical_isopach.models.nested.footprints.release import fit_part


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def calculate(slug, family, fold, output):
    record = next(r for r in datasets() if r["slug"] == slug)
    data, meta = audited_data(record["path"])
    latitude = meta["vent_lonlat"][1]
    _, train, test = next(v for v in splits(data, latitude, "geographic") if v[0] == fold)
    key = f"fold-{fold}"
    work = output / "fits"
    work.mkdir(parents=True, exist_ok=True)
    if family == "directional":
        run_partition(data, latitude, work, "geographic", fold, resume=True)
        folder = work / f"geographic-{fold}"
        path = folder / "fit.json"
        fit = json.loads(path.read_text())
        assert fit["train_row_ids"] == train.row_ids.tolist() and fit["test_row_ids"] == test.row_ids.tolist()
        raw = pd.read_csv(folder / "scores.csv.gz")
        assert fit["packet_sha256"] == fingerprint(folder / "field.npz")
        assert fit["scores_sha256"] == fingerprint(folder / "scores.csv.gz")
        passed = fit["passed"]
    elif family == "nested-isopachs":
        fit = fit_part(work, key, train, test, meta)
        paths = [
            p
            for p in work.rglob(key + ".json")
            if json.loads(p.read_text()).get("posterior_sha256") == fit["posterior_sha256"]
        ]
        path = next(p for p in paths if fingerprint(p.with_suffix(".npz")) == fit["posterior_sha256"])
        assert (
            fit["identity"]["train"] == train.row_ids.tolist()
            and fit["identity"]["test"] == test.row_ids.tolist()
        )
        raw = pd.DataFrame(fit["heldout"])
        passed = fit["numerics"]["passed"]
    else:
        spherical_partition(record, key, work)
        path = sorted((work / "validation" / key).glob("attempt-*.json"))[-1]
        fit = json.loads(path.read_text())
        passed = fit["diagnostics"]["passed"]
        assert fit["posterior_sha256"] == fingerprint(path.with_suffix(".npz"))
        with np.load(path.with_suffix(".npz")) as packet:
            draws, _, shape = selected(dict(packet), 256)
        regional = BearingField(draws, BearingSupport(train, latitude), phases(shape))
        field = ExtentFields(family, regional, train, latitude)
        raw = pd.DataFrame(
            dict(
                design="geographic",
                fold=fold,
                row_id=test.row_ids,
                exact=~test.censored,
                **scores(field, test),
            )
        )
        raw, _ = predictive_summary(
            raw,
            [dict(design="geographic", fold=fold, fit_passed=passed)],
            calibration(family, meta["input_sha256"], exclude_slug=slug),
        )
    raw = raw.set_index("row_id").loc[test.row_ids]
    np.testing.assert_array_equal(raw.index, test.row_ids)
    source = "principal_" if "principal_log_score" in raw else ""
    frame = pd.DataFrame(
        dict(
            row_id=test.row_ids,
            log_score=raw[source + "log_score"].to_numpy(),
            cdf=raw[source + "cdf"].to_numpy(),
            kind=np.where(test.interval, "interval", np.where(test.censored, "upper", "point")),
        )
    )
    frame.to_csv(output / "events.csv", index=False)
    (output / "evidence.json").write_text(
        json.dumps(
            dict(
                case=slug,
                family=family,
                design="geographic",
                fold=fold,
                input_sha256=meta["input_sha256"],
                train=train.row_ids.tolist(),
                test=test.row_ids.tolist(),
                fit_passed=bool(passed),
                fit_file=str(path.relative_to(output)),
                fit_sha256=fingerprint(path),
                events_sha256=fingerprint(output / "events.csv"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("family", choices=("directional", "spherical-mixture", "nested-isopachs"))
    p.add_argument("fold", type=int, choices=range(4))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    calculate(a.case, a.family, a.fold, a.output)
