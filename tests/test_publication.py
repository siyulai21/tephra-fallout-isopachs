"""Exercise the primary edition independently of the wrapped archive."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from scripts import publish_catalogue as catalogue
from src.empirical_isopach import cli
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models import SMOOTH_NARROW, TRANSPORT_TREND
from src.empirical_isopach.models.wrapped_angular import gap_thinning, parsimonious, report as wrapped
from src.empirical_isopach.models.wrapped_angular.gap_thinning import Gap
from src.empirical_isopach.publication import MODEL, packet, predictor
from src.empirical_isopach.publication.maps import thickness_band
from src.empirical_isopach.publication.surface import quantile_integrals
from src.empirical_isopach.visualization.deposit_field import read_grid
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def test_cli_primary_default_and_historical_opt_in(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(packet, "fit_dataset", lambda *a, **k: seen.append((k["method"], k["numerics"])))
    monkeypatch.setattr(wrapped, "wrapped_dataset", lambda *a, **k: seen.append(("archive", k["numerics"])))
    args = ["fit", "mazama", "--output", str(tmp_path)]
    assert predictor().name == MODEL == "angular-reach+regional-flanks"
    assert predictor().fit is parsimonious.fit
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
        for key in ("flank_bands", "flank_test_positions"):
            incorrect = scores.copy()
            incorrect.loc[0, key] += 1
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
        report = json.loads((folder / "report.json").read_bytes())
        gap = Gap.from_training(data.xy, EarthDomain.wgs84(meta["vent_lonlat"][1]))
        prior = parsimonious.RegionalFlanks.from_training(data, meta["vent_lonlat"][1])
        # Trigonometric roundoff differs across numerical libraries.
        for saved, band in zip(report["fit"]["regional_flanks"], prior.summary(), strict=True):
            assert saved == pytest.approx(band, rel=0, abs=1e-9)
        assert not prior.pressure(data.xy).any()
        activation = report["fit"]["gap_thinning"]
        if gap is None:
            assert activation is None
        else:
            assert activation["width_deg"] == pytest.approx(np.degrees(gap.width))
            assert activation["centre_deg"] == pytest.approx(np.degrees(gap.centre) % 360)
        error = np.max(abs(mapped - np.log10(sites.regional_median_cm)))
        assert error == pytest.approx(report["fit"]["station_max_error_log10_cm"], abs=1e-9)


def test_expanded_publications_use_the_primary_method_on_their_own_survey():
    # Pin the pre-#340 input and map revisions. A later revision of the
    # same eruption must publish a full packet. verify_companions checks
    # the complete digests against the actual files.
    historical = {
        "aniakchak-1931-t1": ("4580f7b570d4e68f", "53c3deca"),
        "askja-1875": ("774e847a9c088155", "cd8975d7"),
        "cordon-caulle-2011": ("70cf71bded4733f3", "6ac49860"),
        "el-chichon-1982": ("3d95c0a816bcaa16", "490dc84f"),
        "hudson-1991": ("0f66302db96b8edf", "b1e1b343"),
        "hunga-2022": ("4fb6f7f6ec757d9c", "5c06c001"),
        "pinatubo-1991-layer-c": ("c5e17733371bafb0", "38dfdbd5"),
        "sakurajima-bunmei": ("998e42a913c46115", "2f0f226f"),
        "sakurajima-satsuma": ("a1535c27bb90b771", "d0a69d8c"),
        "taupo-232": ("9c874ab0437647d5", "bd1e8a20"),
    }
    for record in datasets():
        survey = record.get("expanded_survey")
        if not survey:
            continue
        if "model" not in survey:
            assert historical.get(record["slug"]) == (survey["input_sha256"][:16], survey["map_sha256"][:8])
            continue
        assert survey["model"] == MODEL
        folder = catalogue.expanded_folder(record)
        data, _, _, receipt, _ = catalogue.expanded_fit(record, folder, published=True)
        assert receipt["model"] == MODEL
        assert receipt["input_sha256"] == survey["input_sha256"]
        field = read_grid(folder / "median-grid.npz")
        assert within_cells(field)[0] == pytest.approx(receipt["median_map_volume_km3"], rel=1e-10)
        sites = pd.read_csv(folder / "sites.csv")
        np.testing.assert_array_equal(sites.row_id, data.row_ids)
        np.testing.assert_allclose(field.at_xy(*data.xy.T), np.log10(sites.interpolated_median_cm), atol=1e-9)
        case = (catalogue.CASES / record["slug"] / "README.md").read_text(encoding="utf-8")
        assert f"(results/expanded/{MODEL}/deposit.png)" in case
        assert "expanded-transport-trend.png" not in case


@pytest.mark.parametrize("key", ["model", "input_sha256", "map_sha256", "artifacts_sha256"])
def test_expanded_publication_rejects_a_stale_edition(key):
    record = next(r for r in datasets() if r["slug"] == "mazama")
    stale = dict(record["expanded_survey"], **{key: TRANSPORT_TREND if key == "model" else "0" * 64})
    with pytest.raises(ValueError):
        catalogue.expanded_fit(dict(record, expanded_survey=stale), catalogue.expanded_folder(record), published=True)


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
