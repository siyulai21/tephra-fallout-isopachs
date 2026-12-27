"""Replay the published wrapped posteriors, geographic scoring and volume calculations."""

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image

from benchmarks.wrapped_angular import wrapped_records
from benchmarks.wrapped_angular.catalogue import (
    CASE_INDEX, COMPARISONS, INPUTS, SUMMARY, catalogue_page, catalogue_row, comparison_page,
    input_page, result_home, split_archive,
)
from benchmarks.wrapped_angular.volume_replay import verify_volumes
from scripts.release_artifacts import ensure_artifacts
from scripts.wrapped_archive import archive_url, restore
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.fitting import map_observation_policy
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, Continuation
from src.empirical_isopach.models.wrapped_angular.packet import protocol
from src.empirical_isopach.models.wrapped_angular.report import OBSERVATION_MODEL, digest, summarise_folds, verified_release
from src.empirical_isopach.models.wrapped_angular.validation import OUTER_ONLY, buffer_plan, partitions
from src.empirical_isopach.visualization.contour_limits import inner_contour, outer_contour
from src.empirical_isopach.visualization.deposit_field import open_field, read_grid
from src.empirical_isopach.visualization.deposit_maps import regular_axes
from src.empirical_isopach.visualization.deposit_integrals import within_cells
from src.empirical_isopach.visualization.relief import ASSETS, verify_assets
from src.empirical_isopach.visualization.style import case_subtitle, case_summary


def verify_map(folder, data, meta, sources):
    receipt = json.loads((folder / "deposit.json").read_text())
    assert receipt["input_sha256"] == meta["input_sha256"]
    assert receipt["sources_sha256"] == sources
    assert receipt["median_grid_sha256"] == digest(folder / "median-grid.npz")
    assert receipt["thickness_area_sha256"] == digest(folder / "thickness-area.csv")
    assert receipt["figure_sha256"] == digest(folder / "deposit.png")
    assert receipt.get("observation_policy") == map_observation_policy(data, meta).get("observation_policy")
    presentation = meta["presentation"]
    assert receipt["presentation"] == presentation
    assert (folder / "README.md").read_text(encoding="utf-8").startswith(
        f"# {presentation['title']} · Wrapped angular covariance\n\n{case_summary(presentation)}\n"
    )
    field = read_grid(folder / "median-grid.npz")
    outer = outer_contour(field, data, archived=True)
    inner = inner_contour(field, data, outer)
    for key in ("level_cm", "target_fraction", "inside", "accepted_rows", "target_met", "minimum_enclosed"):
        assert receipt["outer_contour"][key] == outer[key]
    assert outer["target_fraction"] == 0.9 and outer["level_cm"] >= 1.0
    assert receipt["inner_contour"] == inner
    rows = pd.read_csv(folder / "thickness-area.csv")
    volume, area = within_cells(field, rows.thickness_cm)
    np.testing.assert_allclose(volume, receipt["median_map_volume_km3"], rtol=2e-10)
    np.testing.assert_allclose(area, rows.area_km2, rtol=2e-10, atol=1e-8)
    probes = np.asarray(receipt["check_points_x_y_km_log10_cm"])
    np.testing.assert_allclose(field.at_xy(*probes[:, :2].T), probes[:, 2], atol=1e-9)

    views = receipt["map_views"]
    assert set(views) == {"proximal", "intermediate", "full"}
    previous_span = 0
    previous_resolution = 0
    for scale in ("proximal", "intermediate", "full"):
        bounds = np.asarray(views[scale]["bounds_km"])
        span = np.max(bounds[2:] - bounds[:2])
        assert previous_span < span
        previous_span = span
        count = ((data.xy >= bounds[:2]) & (data.xy <= bounds[2:])).all(axis=1).sum()
        assert views[scale]["sites_in_frame"] == count
        dem = views[scale]["dem"]
        assert previous_resolution <= dem["arcseconds"]
        previous_resolution = dem["arcseconds"]
        if "file" in dem:
            assert digest(ASSETS / dem["file"]) == dem["sha256"]
        else:
            assert dem["arcseconds"] == 120 and digest(ASSETS / "source.json") == dem["inventory_sha256"]
        visible = np.asarray(views[scale]["visible_levels_cm"])
        for label in views[scale]["contour_labels"]:
            xy = np.array(label["xy_km"])
            assert label["thickness_cm"] in visible and -90 <= label["angle_deg"] <= 90
            assert np.all(bounds[:2] <= xy) and np.all(xy <= bounds[2:])
            np.testing.assert_allclose(field.at_xy(*xy), np.log10(label["thickness_cm"]), atol=.02)
        if inner["level_cm"] is None:
            assert not len(visible)
        else:
            assert np.all((outer["level_cm"] <= visible) & (visible <= inner["level_cm"]))
        levels = np.log10(visible)
        x, y = regular_axes(bounds, 650 if scale == "full" else 520)
        z = field.on_grid(x, y)
        assert np.all((np.nanmin(z) < levels) & (levels < np.nanmax(z)))
    for relative in ("deposit.png", "volume-methods/thickness-area.png"):
        with Image.open(folder / relative) as image:
            assert image.width >= 1400 and image.height >= 500
            assert image.info["Title"] == presentation["title"]
            assert image.info["Description"].startswith(case_subtitle(presentation))
            image.verify()


def check_sparse_support(saved, replay):
    """Bindings are exact. Reprojecting coordinates may change low distance bits."""
    if isinstance(replay, dict):
        assert saved.keys() == replay.keys()
        for key in replay:
            if key in {"proposed_km", "buffer_km"}:
                np.testing.assert_allclose(saved[key], replay[key], atol=1e-9, rtol=1e-10)
            else:
                check_sparse_support(saved[key], replay[key])
    elif isinstance(replay, list):
        for a, b in zip(saved, replay, strict=True):
            check_sparse_support(a, b)
    else:
        assert saved == replay


def verify_native(record, primary_presentation):
    folder = result_home(record)
    data, meta = audited_data(record["path"])
    # The shared page opens with the current survey. Its archive and signed maps use the earlier one.
    assert meta["presentation"] == record["presentation"]
    presentation = primary_presentation
    case_page = (folder.parents[1] / "README.md").read_text(encoding="utf-8")
    assert case_page.startswith(f"# {presentation['title']}\n\n{case_summary(presentation)}\n")
    assert f"(https://siyulai21.github.io/tephra-fallout-isopachs/#{record['slug']})" in case_page
    _, case_page = split_archive(case_page)
    assert "(results/wrapped-volumes.csv)" in case_page
    for section, image in [("Isopachs at three scales", "deposit.png"),
                           ("Thickness–√area extrapolations", "volume-methods/thickness-area.png")]:
        body = case_page.split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
        first_plate = next(line for line in body.splitlines() if line.startswith("!["))
        link = archive_url(folder.relative_to(folder.parents[3]) / image, raw=True)
        assert first_plate.endswith(f"({link})"), (record["slug"], section)
    identity = json.loads((folder / "artifacts.json").read_text())["identity"]
    report = json.loads((folder / "report.json").read_text())
    count_fields = ("sites", "measured", "at_reported_minimum", "upper", "interval")
    counts = " | ".join(str(report["observations"][field]) for field in count_fields)
    assert f"| {counts} |" in case_page.splitlines()
    assert verified_release(folder, identity)
    assert identity["input_sha256"] == report["input_sha256"] == meta["input_sha256"]
    assert identity["engine_sha256"] == report["engine_sha256"]
    from src.empirical_isopach.core.numerics import BACKENDS, REFERENCE
    assert identity.get("numerical_backend") == report.get("numerical_backend")
    assert identity.get("numerical_backend", REFERENCE) in BACKENDS
    assert identity["observation_model"] == report["observation_model"] == OBSERVATION_MODEL
    view, sources = open_field(folder, meta)
    field = view.deposit
    cfg = field.regional.continuation
    assert report["fit"]["training_rows"] == data.row_ids.tolist()
    expected = Continuation.from_training(DEFAULT_CONTINUATION, data.xy, field.regional.axis, data.xy)
    assert identity["protocol"] == report["protocol"] == protocol(expected.mode)
    assert identity["continuation"] == report["fit"]["continuation"] == expected.mode
    np.testing.assert_allclose(cfg.support, expected.support, atol=1e-12)
    np.testing.assert_allclose(report["fit"].get("directional_support", 0.), expected.support, atol=1e-12)
    assert cfg.mode == expected.mode
    np.testing.assert_allclose(cfg.inner_radius_km, expected.inner_radius_km, rtol=1e-8)
    np.testing.assert_allclose(cfg.upwind_variance, expected.upwind_variance, atol=1e-8)
    assert field.source is None and field.params is None
    sites = pd.read_csv(folder / "measured-sites.csv.gz").set_index("row_id").loc[data.row_ids]
    nearest = np.argsort(np.linalg.norm(data.xy, axis=1))[:6]
    sample = np.unique(np.r_[nearest, np.linspace(0, len(data.xy) - 1, 11, dtype=int)])
    np.testing.assert_allclose(
        np.exp(field.quantiles(data.xy[sample], (0.5,))[0]), sites.primary_median_cm.iloc[sample],
        rtol=5e-6,
    )
    folds = json.loads((folder / "partitions.json").read_text())
    _, validation_plan = buffer_plan(data, meta, record["path"])
    if validation_plan.get("design") == OUTER_ONLY:
        check_sparse_support(report["validation_support"], validation_plan)
    else:
        assert "validation_support" not in report
    events = pd.read_csv(folder / "heldout.csv.gz")
    actual = {}
    for design in ("geographic", "quadrants", "distal"):
        for k, train, test in partitions(data, meta, record["path"], design):
            if train is None or not len(train.xy) or not len(test.xy):
                continue
            key = f"{design}-{k}"
            assert folds[key]["train"] == train.row_ids.tolist()
            assert folds[key]["test"] == test.row_ids.tolist()
            assert folds[key]["fit"]["training_rows"] == train.row_ids.tolist()
            prior = Continuation.from_training(DEFAULT_CONTINUATION, train.xy, field.regional.axis)
            assert folds[key]["fit"]["continuation"] == prior.mode
            np.testing.assert_allclose(
                folds[key]["fit"].get("directional_support", 0.), prior.support, atol=1e-12
            )
            rows = events[(events.design == design) & (events.fold == k)].set_index("row_id")
            assert set(rows.index) == set(test.row_ids)
            np.testing.assert_array_equal(
                rows.loc[test.row_ids, "kind"], np.where(test.interval, "interval", np.where(test.censored, "upper", "point"))
            )
            actual[key] = folds[key]
    assert actual.keys() == folds.keys() and len(events) == sum(len(f["test"]) for f in folds.values())
    assert np.isfinite(events.log_score).all() and events.cdf.between(0.0, 1.0).all()
    for design, values in summarise_folds(events, folds).items():
        before = report["validation"][design]
        assert before["all_folds_passed"] == values["all_folds_passed"]
        for key in ("negative_log_score", "coverage95_exact", "coverage50_exact"):
            if values[key] is None:
                assert before[key] is None
            else:
                np.testing.assert_allclose(before[key], values[key], atol=1e-12)

    verify_map(folder, data, meta, sources)
    verify_volumes(record)
    from .catalogue import case_directions, support_page
    directions = case_directions(record)
    assert case_page == support_page(case_page, directions), record["slug"]
    row = catalogue_row(record, directions)
    pd.testing.assert_frame_equal(pd.DataFrame([row]), pd.read_csv(folder.parent / "wrapped-volumes.csv"))
    print(f"{record['slug']}: {len(data.xy)} observations, {len(events)} held-out forecasts, three map scales", flush=True)
    return row


def verify(case=None, *, offline=False):
    verify_assets()
    registered = sorted(datasets(), key=lambda r: r["slug"])
    records = [r for r in wrapped_records(registered) if case is None or case == r["slug"]]
    if not records:
        raise ValueError(f"No wrapped archive for {case}")
    restore(slugs=[case] if case else None, offline=offline)
    ensure_artifacts(case=case, offline=offline)
    primary = {r["slug"]: r["presentation"] for r in registered}
    rows = [verify_native(record, primary[record["slug"]]) for record in records]
    if case is None:
        pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.read_csv(SUMMARY))
        _, archive = split_archive(CASE_INDEX.read_text(encoding="utf-8"))
        assert archive == catalogue_page(records, rows)
        assert INPUTS.read_text(encoding="utf-8") == input_page(registered)
        comparisons = COMPARISONS.read_text(encoding="utf-8")
        assert comparisons == comparison_page(comparisons, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--offline", action="store_true", help="Do not download missing release files")
    args = parser.parse_args()
    verify(args.case, offline=args.offline)
