"""Replay the paired holdouts, portable fields and four volume estimates in the continuation study."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.continuation_scores import score_events
from benchmarks.wrapped_angular.source_continuation import NATIVE_CASES, STUDY, study_input
from benchmarks.wrapped_angular.volume_replay import verify_volumes
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from src.empirical_isopach.models.wrapped_angular.packet import read, protocol
from src.empirical_isopach.models.wrapped_angular.report import (
    numerical_checks,
    verified_release,
)
from src.empirical_isopach.models.wrapped_angular.validation import partitions


# Engine used for every native source-continuation packet at f84c217a.
SOURCE_CONTINUATION_ENGINE = "253be26a7aa85e2d0bbdc65491ebeb2f2c0668339b96ed4358d4b3410a672ca9"


def verify(case=None):
    events = pd.read_csv(STUDY / "heldout.csv.gz")
    blocks = pd.read_csv(STUDY / "blocks.csv")
    peers = pd.read_csv(STUDY / "peer-heldout.csv.gz")
    checks = pd.read_csv(STUDY / "fold-numerics.csv").set_index(["case", "design", "fold", "mode"])
    assert checks.index.is_unique
    receipts = json.loads((STUDY / "identities.json").read_text())
    for record in datasets():
        slug = record["slug"]
        if case is not None and slug != case:
            continue
        path = study_input(record)
        data, meta = audited_data(path)
        rows = events[events.case == slug]
        assert set(rows.continuation) == {"original", "upwind-continuation"}
        assert (rows.input_sha256 == meta["input_sha256"]).all()
        for receipt in (r for r in receipts if r["case"] == slug):
            assert receipt["input_sha256"] == meta["input_sha256"]
            assert not set(receipt["source_rows"]).intersection(receipt["regional_rows"])
            assert sorted(receipt["source_rows"] + receipt["regional_rows"]) == sorted(data.row_ids)
        for design in ("geographic", "quadrants", "distal"):
            for k, tr, te in partitions(data, meta, path, design):
                if tr is None or not len(tr.xy) or not len(te.xy):
                    continue
                part = rows[(rows.design == design) & (rows.fold == k)]
                assert set(part.continuation) == {"original", "upwind-continuation"}
                for mode in part.continuation.unique():
                    run = checks.loc[(slug, design, k, mode)]
                    assert run.input_sha256 == meta["input_sha256"]
                    assert run.passed == (
                        run.screen_retained >= 0.99998
                        and run.max_ep_residual < 3e-6
                        and run.min_relative_ess >= 0.1
                        and run.log_evidence_scramble_range < 0.1
                    )
                if design == "geographic" and slug != "ytt":
                    matched = peers[(peers.case == slug) & (peers.fold == k)]
                    assert set(matched.family) == {"directional", "spherical-mixture", "nested-isopachs"}
                    assert (matched.input_sha256 == meta["input_sha256"]).all()
                    part = pd.concat(
                        [part, matched.rename(columns={"family": "continuation"})], ignore_index=True
                    )
                for mode, values in part.groupby("continuation"):
                    np.testing.assert_array_equal(np.sort(values.row_id), np.sort(te.row_ids))
                    metrics = score_events(values)
                    scalar = blocks[
                        (blocks.case == slug)
                        & (blocks.design == design)
                        & (blocks.fold == k)
                        & (blocks.family == mode)
                    ].iloc[0]
                    for name, value in metrics.items():
                        np.testing.assert_allclose(scalar[name], value, atol=1.0e-10)
        if slug not in NATIVE_CASES:
            continue
        folder = Path("eruptions") / slug / "results/wrapped-source-continuation"
        identification = json.loads((folder / "artifacts.json").read_text())["identity"]
        assert verified_release(folder, identification)
        report = json.loads((folder / "report.json").read_text())
        field = read(folder / "posterior.npz", meta)
        regional = field.regional
        assert regional.continuation.mode == "upwind-continuation"
        assert identification["protocol"] == report["protocol"] == protocol(regional.continuation.mode)
        assert identification["engine_sha256"] == report["engine_sha256"] == SOURCE_CONTINUATION_ENGINE
        assert field.source == report["source_area"]
        earth = json.loads((folder / "earth-integrals.json").read_text())
        mapped = json.loads((folder / "deposit.json").read_text())
        np.testing.assert_allclose(earth["volumes_km3"], mapped["thickness_band"]["volumes_km3"], rtol=0.015)
        assert earth["passed"] and mapped["integration_passed"] and report["draw_checks_passed"]
        partitions_saved = json.loads((folder / "partitions.json").read_text())
        for key, block in partitions_saved.items():
            design, k = key.rsplit("-", 1)
            known = checks.loc[(slug, design, int(k), "upwind-continuation")]
            for name, value in numerical_checks(block["fit"]).items():
                np.testing.assert_allclose(known[name], value, atol=1e-12)
        exterior = np.isin(data.row_ids, report["fit"]["exterior_rows"])
        replay = Continuation.from_training("upwind-continuation", data.xy, regional.axis, data.xy[exterior])
        np.testing.assert_allclose(replay.upwind_variance, regional.continuation.upwind_variance, atol=1.0e-8)
        np.testing.assert_allclose(replay.inner_radius_km, regional.continuation.inner_radius_km)
        sites = pd.read_csv(folder / "measured-sites.csv.gz").set_index("row_id").loc[data.row_ids]
        idx = np.linspace(0, len(data.xy) - 1, 15, dtype=int)
        np.testing.assert_allclose(
            np.exp(field.quantiles(data.xy[idx], (0.5,))[0]),
            sites.primary_median_cm.to_numpy()[idx],
            rtol=3.0e-6,
        )
        verify_volumes({**record, "path": path}, folder)
        print("source continuation", slug, len(sites), flush=True)


if __name__ == "__main__":
    verify()
