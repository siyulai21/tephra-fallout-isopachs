"""Replay the two-reach comparison on its original thirteen surveyed inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import TWO_REACH
from src.empirical_isopach.models.wrapped_angular.packet import protocol
from src.empirical_isopach.models.wrapped_angular.report import (
    digest,
    summarise_folds,
    verified_release,
)
from src.empirical_isopach.visualization.deposit_field import open_field, read_grid
from .flank import CASE, HERE, RELEASED, STUDY_INPUT, reference_folder, study_records
from .flank_maps import sector_metrics
from .flank_validation import campanian_components


def verify_transport_evidence(native, events, evidence, scores):
    partitions = json.loads((native / "partitions.json").read_text())
    expected_training = {("full", -1): len(events[events.design == "geographic"])}
    for (design, fold), held in events.groupby(["design", "fold"]):
        partition = partitions[f"{design}-{fold}"]
        expected_training[design, fold] = len(partition["train"])
        assert set(held.row_id) == set(partition["test"])
        p = evidence.loc[(design, fold), "two_reach_probability"]
        for method in ("selected", "mixture"):
            ref = scores.loc[(design, fold, method)]
            assert ref.sites == len(held)
            if method == "selected":
                name = "two_reach" if p > 0.5 else "released"
                log_score, cdf = held[f"log_score_{name}"], held[f"cdf_{name}"]
            else:
                log_score = np.logaddexp(
                    np.log(p) + held.log_score_two_reach,
                    np.log1p(-p) + held.log_score_released,
                )
                cdf = p * held.cdf_two_reach + (1 - p) * held.cdf_released
            points = cdf[held.kind == "point"]
            np.testing.assert_allclose(
                [ref.negative_log_score, ref.coverage95, ref.coverage50],
                [
                    -log_score.mean(),
                    points.between(0.025, 0.975).mean(),
                    points.between(0.25, 0.75).mean(),
                ],
            )
    assert evidence.training_sites.to_dict() == expected_training
    np.testing.assert_allclose(
        evidence.two_reach_probability,
        np.exp(
            evidence.two_reach_log_evidence
            - np.logaddexp(evidence.released_log_evidence, evidence.two_reach_log_evidence)
        ),
    )


def verify():
    folder = Path("eruptions", CASE, "results/wrapped-two-reach")
    data, meta = audited_data(STUDY_INPUT)
    identity = json.loads((folder / "artifacts.json").read_text())["identity"]
    assert identity["protocol"] == protocol(TWO_REACH) and identity["continuation"] == TWO_REACH
    assert meta["input_sha256"] == identity["input_sha256"] and verified_release(folder, identity)
    volumes = folder / "volume-methods"
    legacy = json.loads((volumes / "volume-methods.json").read_text())
    assert legacy["protocol"] == "wrapped-regional-thickness-area-v1"
    assert legacy["native_manifest_sha256"] == digest(folder / "artifacts.json")
    assert all(digest(volumes / name) == sha for name, sha in legacy["artifacts_sha256"].items())
    field, sources = open_field(folder, meta)
    sample = data.xy[np.linspace(0, len(data.xy) - 1, 13, dtype=int)]
    reference = pd.read_csv(folder / "measured-sites.csv.gz").set_index("row_id").loc[data.row_ids]
    np.testing.assert_allclose(
        10 ** field.central(sample),
        reference.primary_median_cm.iloc[np.linspace(0, len(data.xy) - 1, 13, dtype=int)],
        rtol=5.0e-6,
    )
    report = json.loads((folder / "report.json").read_text())
    tests = pd.read_csv(folder / "heldout.csv.gz")
    partitions = json.loads((folder / "partitions.json").read_text())
    for name, stats in summarise_folds(tests, partitions).items():
        for key in ("negative_log_score", "coverage95_exact", "coverage50_exact"):
            np.testing.assert_allclose(stats[key], report["validation"][name][key])
    assert json.loads((folder / "deposit.json").read_text())["sources_sha256"] == sources
    cases = json.loads((HERE / "experiments.json").read_text())
    assert len(cases["earlier-original-full"]["training_ids"]) == 128
    assert len(cases["current-crosswind-polar-full"]["training_ids"]) == len(data.xy)
    assert cases["current-crosswind-polar-omit-P1-P2"]["omitted_ids"] == [
        "SP16-P1",
        "SP16-P2",
    ]
    sectors = pd.read_csv(HERE / "campanian-sectors.csv").set_index(["experiment", "level_cm"])
    components = pd.read_csv(HERE / "campanian-transport-components.csv")
    for mode, base in [
        (TWO_REACH, folder),
        (RELEASED, reference_folder(CASE)),
    ]:
        grid = read_grid(base / "median-grid.npz")
        pd.testing.assert_frame_equal(
            components[components.transport == mode].reset_index(drop=True),
            pd.DataFrame(campanian_components(base, mode)),
        )
        for row in sector_metrics(grid, meta["vent_lonlat"][1]):
            expected = sectors.loc[(f"current-{mode}-full", row["level_cm"])]
            np.testing.assert_allclose(row["sector_area_180_km2"], expected.sector_area_180_km2, rtol=2.0e-5)
    paired = pd.read_csv(HERE / "paired-heldout.csv.gz")
    summaries = pd.read_csv(HERE / "survey-validation.csv").set_index(["eruption", "design"])
    evidence = pd.read_csv(HERE / "transport-evidence.csv").set_index(["eruption", "design", "fold"])
    structures = pd.read_csv(HERE / "structural-validation.csv").set_index(
        ["eruption", "design", "fold", "method"]
    )
    receipts = json.loads((HERE / "survey-receipts.json").read_text())
    registry = {r["slug"]: r for r in study_records()}
    assert set(receipts) == set(registry) == set(paired.eruption)
    for slug, group in paired.groupby("eruption"):
        native = reference_folder(slug)
        assert digest(native / "artifacts.json") == receipts[slug][RELEASED]["manifest_sha256"]
        accepted = digest(registry[slug]["path"])
        assert {v["input_sha256"] for v in receipts[slug].values()} == {accepted}
        assert set(evidence.loc[slug].input_sha256) == {accepted}
        verify_transport_evidence(native, group, evidence.loc[slug], structures.loc[slug])
        assert (HERE / "atlas" / f"{slug}.png").is_file()
        for design, events in group.groupby("design"):
            stats = summaries.loc[(slug, design)]
            for method in ("released", "two_reach"):
                score = -events.groupby("fold")[f"log_score_{method}"].mean().mean()
                np.testing.assert_allclose(score, stats[f"nll_{method}"], rtol=1.0e-12)
    print(
        "Campanian alternative, two audit editions, sector areas, training evidences and paired forecasts on all thirteen inputs"
    )


if __name__ == "__main__":
    verify()
