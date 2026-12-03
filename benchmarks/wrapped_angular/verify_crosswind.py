"""Reconstruct the thickness events, withheld geography, turning angles and native volumes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.crosswind import STUDY, input_path, packet_for
from benchmarks.wrapped_angular.crosswind_evaluation import summarise
from benchmarks.wrapped_angular.crosswind_sites import gather as named_sections
from benchmarks.wrapped_angular.volume_replay import verify_volumes
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import source_for, source_mask, regional_source
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, ALL_BEARING
from src.empirical_isopach.models.wrapped_angular.packet import protocol, read
from src.empirical_isopach.models.wrapped_angular.report import (
    numerical_checks,
    verified_release,
    engine_sha256,
)
from src.empirical_isopach.models.wrapped_angular.validation import partitions


def verify_native(record, data, meta, mode, events):
    folder = packet_for(record)
    identity = json.loads((folder / "artifacts.json").read_text())["identity"]
    report = json.loads((folder / "report.json").read_text())
    assert verified_release(folder, identity)
    assert identity["protocol"] == report["protocol"] == protocol(mode)
    assert identity["engine_sha256"] == report["engine_sha256"] == engine_sha256()
    assert report["input_sha256"] == meta["input_sha256"]
    field = read(folder / "posterior.npz", meta)
    c = field.regional.continuation
    mapped = regional_source(source_for(meta, data), mode)
    inside = source_mask(data.xy, mapped)
    np.testing.assert_array_equal(np.sort(report["fit"]["source_rows"]), np.sort(data.row_ids[inside]))
    expected = Continuation.from_training(mode, data.xy, field.regional.axis, data.xy[~inside])
    assert c.mode == expected.mode
    np.testing.assert_allclose(c.inner_radius_km, expected.inner_radius_km, rtol=1.0e-8)
    np.testing.assert_allclose(c.upwind_variance, expected.upwind_variance, atol=1.0e-8)
    assert field.source == report["source_area"]
    sites = pd.read_csv(folder / "measured-sites.csv.gz").set_index("row_id").loc[data.row_ids]
    checks = np.unique(np.r_[np.flatnonzero(inside), np.linspace(0, len(data.xy) - 1, 11, dtype=int)])
    np.testing.assert_allclose(
        np.exp(field.quantiles(data.xy[checks], (0.5,))[0]),
        sites.primary_median_cm.to_numpy()[checks],
        rtol=5.0e-6,
    )
    saved = pd.read_csv(folder / "heldout.csv.gz")
    keys = ["design", "fold", "row_id"]
    a = saved.set_index(keys).sort_index()
    b = events.set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a[["log_score", "cdf"]], b[["log_score", "cdf"]], rtol=3.0e-6, atol=1.0e-6)
    assert numerical_checks(report["fit"]) == report["regional_numerics"]
    verify_volumes({**record, "path": input_path(record)}, folder)
    return field


def verify(case=None):
    config = json.loads((STUDY / "study.json").read_text())
    mode = config["candidate"]
    assert mode in ALL_BEARING
    events = pd.read_csv(STUDY / "heldout.csv.gz")
    volumes = pd.read_csv(STUDY / "global-volumes.csv")
    rims = pd.read_csv(STUDY / "sakurajima-128.csv")
    receipts = json.loads((STUDY / "partitions.json").read_text())
    groups = {r["case"]: r for r in receipts}
    assert len(groups) == len(receipts) == len(datasets())
    records = [r for r in datasets() if case is None or r["slug"] == case]
    if not records:
        raise ValueError(f"Unknown study case {case}")
    for record in records:
        slug = record["slug"]
        path = input_path(record)
        data, meta = audited_data(path)
        receipt = groups[slug]
        assert receipt["input_sha256"] == meta["input_sha256"] and receipt["sites"] == len(data.xy)
        actual = {}
        for design in ("geographic", "quadrants", "distal"):
            for k, tr, te in partitions(data, meta, path, design):
                if tr is not None and len(tr.xy) and len(te.xy):
                    actual[f"{design}-{k}"] = dict(train=tr.row_ids.tolist(), test=te.row_ids.tolist())
        assert receipt["folds"] == actual
        selected = events[(events.case == slug) & (events.family == mode)]
        idx = pd.Index(data.row_ids).get_indexer(selected.row_id)
        assert min(idx) >= 0
        np.testing.assert_array_equal(
            selected.kind,
            np.where(data.interval[idx], "interval", np.where(data.censored[idx], "upper", "point")),
        )
        if slug in config["native_cases"]:
            field = verify_native(record, data, meta, mode, selected)
            published = pd.read_csv(packet_for(record) / "volume-methods/volume-methods.csv")
            pd.testing.assert_frame_equal(
                published[published.principal].reset_index(drop=True),
                volumes[volumes.case == slug].drop(columns="case").reset_index(drop=True),
                check_dtype=False, rtol=1.0e-12,
            )
            rim = rims[(rims.case == slug) & (rims["mode"] == mode)]
            if slug in ("sakurajima-anei", "sakurajima-bunmei"):
                np.testing.assert_array_equal(rim.bearing_deg, np.arange(0.0, 360.0, 5.0))
                replay = field.quantiles(rim[["east_km", "north_km"]].values, (0.5,))[0]
                np.testing.assert_allclose(np.exp(replay), 128.0, rtol=1.0e-5)
            if slug == "sakurajima-anei":
                roots = pd.read_csv(STUDY / "anei-crossings.csv")
                roots = roots[roots["mode"] == config["section_label"]]
                assert len(roots) == 60
                replay = field.quantiles(roots[["east_km", "north_km"]].values, (0.5,))[0]
                np.testing.assert_allclose(np.exp(replay), roots.level_cm, rtol=8.0e-5)
                omission = pd.read_csv(STUDY / "anei-western-omission.csv")
                western = data.row_ids[data.xy[:, 0] < 0].tolist()
                assert len(western) == 1
                # This geographic quadrant contains exactly the one western
                # station. Its independently published predictions replay the refit.
                fold, = [key for key, v in actual.items() if key.startswith("quadrants-") and v["test"] == western]
                assert omission.row_id.unique().tolist() == western
                assert (omission.training_sites == len(data.xy) - 1).all()
                assert (omission.input_sha256 == meta["input_sha256"]).all() and omission.fit_passed.all()
                deletion = events[(events.case == slug) & (events.design == "quadrants")
                                  & (events.fold == int(fold.split("-")[1]))]
                for name, measured in omission.groupby("mode"):
                    independent = deletion[deletion.family == name]
                    assert len(independent) == 1
                    np.testing.assert_allclose(measured.log_score, independent.log_score.item(), atol=1.0e-7)
                    np.testing.assert_allclose(measured.cdf, independent.cdf.item(), atol=1.0e-7)
        print(slug, len(data.xy), len(selected), flush=True)
    if case is None:
        pd.testing.assert_frame_equal(
            pd.read_csv(STUDY / "named-sites.csv"), named_sections(), rtol=1.0e-11, atol=1.0e-12
        )
        with TemporaryDirectory() as output:
            summarise(events, receipts, Path(output), mode)
            for name in ("blocks.csv", "scores.csv", "paired-summary.csv"):
                pd.testing.assert_frame_equal(
                    pd.read_csv(STUDY / name), pd.read_csv(Path(output) / name), rtol=1.0e-10, atol=1.0e-12
                )
        # The original exploratory grid was interpolated when the rays were
        # saved. Its raw boundary lengths and the direct posterior must agree.
        reference = pd.read_csv(STUDY / "reference/anei-mixedgap-rays.csv")
        sections = pd.read_csv(STUDY / "anei-turns.csv")
        recovered = sections[(sections["mode"] == "Earlier mixedgap fit") & (sections.side == "north")]
        for row in recovered.itertuples():
            for bearing, radius in ((90.0, row.east_km), (270.0, row.west_km)):
                stored = reference[(reference.level == row.level_cm) & (reference.bearing == bearing)]
                assert len(stored) == 1 and stored.crossings.item() == 1
                np.testing.assert_allclose(radius, stored.km.item(), rtol=1.0e-3, atol=1.0e-3)
        for item in json.loads((STUDY / "peer-receipts.json").read_text()):
            r = groups[item["case"]]
            assert item["input_sha256"] == r["input_sha256"]
            assert r["folds"][f"geographic-{item['fold']}"] == {"train": item["train"], "test": item["test"]}
            with ZipFile(STUDY / "peer-diagnostics.zip") as archive:
                assert sha256(archive.read(item["diagnostic_file"])).hexdigest() == item["diagnostic_sha256"]
                assert (
                    sha256(
                        archive.read(f"{item['case']}/{item['family']}/fold-{item['fold']}/events.csv")
                    ).hexdigest()
                    == item["events_sha256"]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case")
    verify(p.parse_args().case)
