"""Exercise the primary edition independently of the wrapped archive."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from scripts import publish_catalogue as catalogue
from src.empirical_isopach import cli
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models import SMOOTH_NARROW, TRANSPORT_TREND
from src.empirical_isopach.models.wrapped_angular import gap_thinning, parsimonious, report as wrapped
from src.empirical_isopach.models import footprints, steered_survey
from src.empirical_isopach.publication import MODEL, packet, predictor
from src.empirical_isopach.publication.maps import thickness_band
from src.empirical_isopach.publication.segmented import displayed, target_root
from src.empirical_isopach.publication.surface import quantile_integrals
from src.empirical_isopach.visualization.deposit_field import read_grid
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def test_cli_primary_default_and_historical_opt_in(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(packet, "fit_dataset", lambda *a, **k: seen.append((k["method"], k["numerics"])))
    monkeypatch.setattr(wrapped, "wrapped_dataset", lambda *a, **k: seen.append(("archive", k["numerics"])))
    args = ["fit", "mazama", "--output", str(tmp_path)]
    assert predictor().name == MODEL == "steered-phase-shapes"
    assert predictor().fit is steered_survey.fit
    assert predictor(parsimonious.NAME).fit is parsimonious.fit
    assert predictor(gap_thinning.NAME).fit is gap_thinning.fit
    cli.main(args)
    cli.main(args + ["--model", MODEL])
    cli.main(args + ["--model", gap_thinning.NAME])
    cli.main(args + ["--model", "angular-reach", "--transport", "transport-trend"])
    cli.main(args + ["--model", TRANSPORT_TREND])
    cli.main(args + ["--model", SMOOTH_NARROW])
    cli.main(args + ["--model", "angular-reach", "--transport", "narrow-transport"])
    cli.main(args + ["--model", "wrapped-angular-covariance"])
    cli.main(["compare", *args[1:]])
    assert seen == ([(MODEL, "accelerated")]*2 + [(gap_thinning.NAME, "accelerated")]
                    + [(TRANSPORT_TREND, "accelerated")]*2
                    + [(SMOOTH_NARROW, "accelerated")]*2 + [("archive", "reference")]*2)
    assert predictor(SMOOTH_NARROW).fit.keywords == {"transport": "narrow-transport"}
    with pytest.raises(SystemExit):
        cli.main(args + ["--model", MODEL, "--transport", "narrow-transport"])


def test_equal_area_and_paired_quartiles():
    class Constant:
        def distribution(self, xy):
            self.n = len(xy)
            return self

        def quantiles(self, qs):
            return np.tile(np.log([.5, 1., 2.])[:, None], (1, self.n))

    domain = EarthDomain.wgs84(66.)
    trial = quantile_integrals(Constant(), domain, power=5)
    assert trial["points_per_scramble"] > 32
    assert trial["earlier_trials"][0]["points_per_scramble"] == 32
    volume = 1e-5 * np.pi * domain.rho_max**2
    np.testing.assert_allclose(np.asarray(trial["km3"])[:, 1], volume, rtol=.01)
    band = thickness_band(trial, volume)
    assert band["passed"]
    np.testing.assert_allclose(band["volumes_km3"], volume*np.array([.5, 1., 2.]))
    trial["km3"][0][2] *= 1.05
    assert not thickness_band(trial, volume)["passed"]


def test_refuse_mixed_editions_and_changed_splits(tmp_path):
    record = next(r for r in datasets() if r["slug"] == "fuji-1707")
    folder = tmp_path / "fit"
    shutil.copytree(catalogue.folder_for(record), folder)
    data, meta = audited_data(record["path"])
    with using_numerics("accelerated"):
        edition = packet.identity(record["path"], meta, record["name"])
        saved = json.loads((folder / "artifacts.json").read_bytes())["identity"]
        assert packet.verified(folder, saved)
        # A future code revision must refit into a clean destination.
        if saved["engine_sha256"] != edition["engine_sha256"]:
            with pytest.raises(FileExistsError):
                packet.fit_dataset(record["path"], folder, resume=True)
        else:
            assert packet.fit_dataset(record["path"], folder, resume=True)["identity"] == edition
        assert not packet.verified(folder, dict(edition, model="wrapped-angular-covariance"))
        with pytest.raises(FileExistsError):
            packet.fit_dataset(record["path"], folder, resume=True, method=SMOOTH_NARROW)
        scores = pd.read_csv(folder / "folds.csv")
        for key in ("radial_only", "minimum_support"):
            incorrect = scores.copy()
            incorrect.loc[0, key] = not incorrect.loc[0, key]
            with pytest.raises(ValueError, match="partition"):
                packet.folds(record["path"], data, meta, record["slug"], signed=incorrect)
        scores.loc[0, "split_sha256"] = "changed"
        with pytest.raises(ValueError, match="partition"):
            packet.folds(record["path"], data, meta, record["slug"], signed=scores)
    (folder / "volume-methods/volume-methods.json").write_text('{"protocol":"other"}')
    with pytest.raises(FileExistsError, match="another model"):
        packet.calculate(record["path"], folder, folder / "volume-methods")
    (folder / "sites.csv").write_text("unrelated")
    assert not packet.verified(folder, saved)
    with pytest.raises(FileExistsError):
        packet.fit_dataset(record["path"], folder, resume=True)


def test_only_explicit_primary_cases_can_publish_without_a_wrapped_archive(tmp_path):
    page = tmp_path / "README.md"
    old = {"slug": "historical"}
    new = {"slug": "new", "wrapped_archive": False}
    with pytest.raises(FileNotFoundError):
        catalogue.case_archive(old, page)
    with pytest.raises(ValueError, match="boolean"):
        catalogue.case_archive(dict(new, wrapped_archive="false"), page)
    assert catalogue.case_archive(new, page) == ""
    page.write_text("Primary only\n")
    with pytest.raises(ValueError):
        catalogue.case_archive(old, page)
    assert catalogue.case_archive(new, page) == ""
    archive = "## Wrapped angular covariance archive\n\nOriginal evidence\n"
    page.write_text("Primary\n\n" + archive)
    assert catalogue.case_archive(old, page) == archive
    with pytest.raises(ValueError, match="Refusing to remove"):
        catalogue.case_archive(new, page)


@pytest.mark.parametrize("stray", ["wrapped-volumes.csv", "wrapped-angular-covariance/report.json",
                                   "second-fit/artifacts.json"])
def test_missing_case_page_cannot_hide_existing_results(tmp_path, stray):
    record = {"slug": "new", "wrapped_archive": False}
    page = tmp_path / "README.md"
    primary = tmp_path / "results" / catalogue.MODEL
    primary.mkdir(parents=True)
    (primary / "artifacts.json").write_text("{}")
    assert catalogue.case_archive(record, page) == ""
    archived = tmp_path / "results" / stray
    archived.parent.mkdir(exist_ok=True)
    archived.write_text("historical output")
    with pytest.raises(ValueError, match="Unexpected archived results"):
        catalogue.case_archive(record, page)
    assert archived.read_text() == "historical output"


def test_primary_publication_matches_each_map_and_case():
    with using_numerics("accelerated"):
        for path, expected in catalogue.build().items():
            if path.suffix == ".csv":
                from io import StringIO
                pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(StringIO(expected)))
            else:
                assert path.read_text(encoding="utf-8") == expected, path
    for record in datasets():
        folder = catalogue.folder_for(record)
        receipt = json.loads((folder / "deposit.json").read_bytes())
        support = json.loads((folder / "support.json").read_bytes())
        field = read_grid(folder / "median-grid.npz")
        assert within_cells(field)[0] == pytest.approx(receipt["median_map_volume_km3"], rel=1e-10)
        shown = {cm for v in receipt["map_views"].values() for cm in v["visible_levels_cm"]}
        assert shown == {c["level_cm"] for c in support["contours"]}
        assert {c["level_cm"] for c in support["thin_contours"]} == {.1, .25, .5}
        data, meta = audited_data(record["path"])
        sites = pd.read_csv(folder / "sites.csv")
        np.testing.assert_array_equal(sites.row_id, data.row_ids)
        mapped = field.at_xy(*data.xy.T)
        np.testing.assert_allclose(mapped, np.log10(sites.interpolated_median_cm), atol=1e-9)
        np.testing.assert_allclose(sites.mapped_sps_cm,
                                   10.**np.asarray(receipt["outer_contour"]["mapped_log10_cm"]), rtol=1.e-9)
        gap = support["largest_gap"]
        assert gap["gap_km3"] + gap["remainder_km3"] == pytest.approx(receipt["terminal"]["volume_km3"], rel=1.e-4)
        report = json.loads((folder / "report.json").read_bytes())
        details = report["fit"]["steered"]
        assert report["fit"]["branch"] == "steered"
        assert details["contrast"] > 0 and min(details["radial_weights"]) >= 0
        assert details["bed_scatter_log"] > 0
        assert details["minimum_support"] == (not footprints.supported(data))
        error = np.max(abs(mapped - np.log10(sites.fitted_median_cm)))
        assert error == pytest.approx(report["fit"]["station_max_error_log10_cm"], abs=1e-9)


def test_standalone_training_and_volume_do_not_fit_regional_reach(monkeypatch):
    from src.empirical_isopach.models.review import Median
    from src.empirical_isopach.visualization.deposit_field import sample_field

    record = next(r for r in datasets() if r["slug"] == "cotopaxi-layer-3")
    data, meta = audited_data(record["path"])
    latitude = meta["vent_lonlat"][1]

    def unsupported(*args, **kwargs):
        pytest.fail("Standalone Steered Phase Shapes called its secondary comparator")

    monkeypatch.setattr(parsimonious, "fit", unsupported)
    fitted = predictor().fit(data, latitude)
    assert steered_survey.checks(fitted)
    assert not fitted.sparse
    grid = sample_field(Median(fitted), data, latitude, n_radii=65, n_angles=48)
    volume = within_cells(grid)[0]
    assert np.isfinite(volume) and volume > 0
    points = data.xy
    np.testing.assert_allclose(fitted.distribution(points).quantile(.5), fitted.median(points), atol=1e-10)


def test_transport_trend_and_smooth_narrow_share_archived_development_splits():
    keys = ["eruption", "design", "fold"]
    trend = pd.read_csv("comparisons/transport-trend.csv").set_index(keys).sort_index()
    smooth = pd.read_csv("comparisons/smooth-narrow.csv").set_index(keys).sort_index()
    assert trend.index.is_unique and smooth.index.is_unique
    assert len(trend) == len(smooth) == 320
    assert set(trend.model) == {TRANSPORT_TREND} and set(smooth.model) == {SMOOTH_NARROW}
    fields = ["input_sha256", "split_sha256", "training", "withheld", "measured", "minimum", "upper", "interval"]
    pd.testing.assert_frame_equal(trend[fields], smooth[fields])
    assert trend.checks.all() and smooth.checks.all()
    for scores, target in ((trend, 1.583), (smooth, 1.707)):
        distal = scores.xs("distal", level="design")
        assert distal.measured.sum() == 886
        assert distal.measured_nll.mean() == pytest.approx(target, abs=5e-4)
    crosswind = ["mount-st-helens-1980", "calbuco-2015"]
    pd.testing.assert_frame_equal(trend.xs("distal", level="design").loc[crosswind].drop(columns="model"),
                                  smooth.xs("distal", level="design").loc[crosswind].drop(columns="model"))


def test_published_volumes_from_rank_tables_and_independent_quadrature():
    """Reconstruct the fitted slope, units and outer integral without the area-law code."""
    for record in datasets():
        folder = catalogue.folder_for(record)
        estimate = json.loads((folder / "deposit.json").read_text())["terminal"]
        if estimate is None:
            continue
        methods = folder / "volume-methods"
        earth = json.loads((methods / "volume-methods.json").read_text())["whole_earth_area_km2"]
        ranks = pd.read_csv(methods / "contour-selection.csv")
        band = ranks.loc[ranks[estimate["screen"]]].head(9)
        x = np.sqrt(band.area_km2.to_numpy())
        t = band.thickness_cm.to_numpy()
        k, = np.linalg.lstsq((x[0] - x)[:, None], np.log(t / t[0]), rcond=None)[0]
        assert k == pytest.approx(estimate["rate_per_km"]), record["slug"]
        assert estimate["method"] == "anchored segmented exponential"
        table = pd.read_csv(folder / "thickness-area.csv")
        for row in table.itertuples():
            if row.thickness_cm >= estimate["outer_cm"]:
                assert row.native_threshold_cm == row.thickness_cm
                assert row.area_km2 == row.native_area_km2
                continue
            edge, height, slope = x[0], t[0], k
            while row.thickness_cm < height/4:
                edge += np.log(4.)/slope
                height /= 4
                slope /= np.sqrt(2.)
            area = (edge + np.log(height/row.thickness_cm)/slope)**2
            assert row.area_km2 == pytest.approx(min(earth, area), rel=1.e-4)
        # Integrate each interval independently, including the final partial segment.
        edge, height, total = x[0], t[0], band.enclosed_km3.iloc[0]
        while edge < np.sqrt(earth):
            end = min(np.sqrt(earth), edge + np.log(4.)/k)
            value, _ = quad(lambda u: 2*u*height*np.exp(-k*(u-edge)), edge, end)
            total += 1e-5 * value
            edge, height, k = end, height/4, k/np.sqrt(2.)
        assert total == pytest.approx(estimate["volume_km3"], rel=1e-8), record["slug"]

def test_segmented_map_preserves_native_order_and_all_patches():
    from src.empirical_isopach.thickness_area.terminal import SEGMENTED, segmented_drop
    from src.empirical_isopach.visualization.deposit_field import PolarField

    # An off-axis island separated from the vent by a trough, with a north seam.
    r = np.linspace(0., 140., 141)
    y, x = np.outer(r, np.cos(np.arange(120)*np.pi/60)), np.outer(r, np.sin(np.arange(120)*np.pi/60))
    surface = np.maximum(1.5 - np.hypot(x, y)/25, .6 - np.hypot(x-70., y-10.)/10)
    native = PolarField(r, surface, 1.)
    start = within_cells(native, [10.])[1][0]**.5
    law = dict(method=SEGMENTED, rate_per_km=.08, outer_cm=10., outer_sqrt_area_km=start)
    assert displayed(native, None) is native
    mapped = displayed(native, law)
    np.testing.assert_array_equal(mapped.log10_cm[surface >= 1], surface[surface >= 1])
    assert mapped.native_cm(10.) == 10. and mapped.native_cm(15.) == 15.
    values = 10./4.**np.arange(0, 3.5, .5)
    roots = target_root(values, law)
    np.testing.assert_allclose(segmented_drop(.08*(roots-start)), np.log(10./values), atol=1.e-12)
    np.testing.assert_allclose(within_cells(mapped, values)[1], roots**2, rtol=1.e-4)
    cm = 1.
    assert mapped.at_xy(70., 10.) > 0 > mapped.at_xy(54., 8.)
    np.testing.assert_array_equal(mapped.outer_crossings(cm), native.outer_crossings(mapped.native_cm(cm)))
    assert mapped.area(1.e-12) == pytest.approx(np.pi * r[-1]**2)
    with pytest.raises(ValueError, match="another surface"):
        displayed(native, dict(law, outer_sqrt_area_km=start*1.1))
