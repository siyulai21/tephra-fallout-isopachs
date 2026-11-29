"""The model catalogue drives fitting and rendering, including future families."""
import json

import numpy as np
import pytest

from src.empirical_isopach.models import registry
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.reporting import compare_dataset, write_readme


def test_public_families_and_historical_imports(capsys):
    from src.empirical_isopach.cli import main
    from src.probabilistic_isopach.model import SpatialModel as old_gp
    from src.empirical_isopach.models.gaussian_process.model import SpatialModel
    from src.empirical_isopach.spline import TrendRegularizedSpline as old_spline
    from src.empirical_isopach.models.cubic_spline.model import TrendRegularizedSpline
    assert old_gp is SpatialModel
    assert old_spline is TrendRegularizedSpline
    assert registry.active_methods() == ("stacked", "spline")
    main(["methods"])
    output = capsys.readouterr().out
    assert "wrapped-angular-covariance" in output
    assert "GP ensemble" in output and "Trend-regularized cubic spline" in output
    with pytest.raises(ValueError, match="Unknown empirical method"):
        registry.method_spec("unregistered")


@pytest.mark.parametrize("module", ["src.empirical_isopach.cli", "src.probabilistic_isopach.cli"])
def test_retired_fit_command_does_not_dispatch_a_new_analysis(tmp_path, module):
    from importlib import import_module

    main = import_module(module).main

    output = tmp_path / "run"
    with pytest.raises(SystemExit) as error:
        main(["fit", "Minoan", "--output", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def test_cli_runs_global_companion_and_allows_explicit_regional_scope(tmp_path, monkeypatch):
    from src.empirical_isopach import cli, global_reporting
    from src.empirical_isopach.models.directional import reporting as directional
    from src.empirical_isopach.models.wrapped_angular import report as wrapped
    calls, destinations = [], {}
    from src.empirical_isopach.thickness_area import estimates
    monkeypatch.setattr(estimates, "calculate", lambda *a, **k: calls.append("volume-methods"))
    monkeypatch.setattr(wrapped, "wrapped_dataset", lambda *a, **kw: calls.append("wrapped"))
    def spherical_run(path, output, **kwargs):
        destinations["spherical"] = output
        calls.append(("global", kwargs.get("resume", False)))
    def directional_run(path, output, *args, **kwargs):
        destinations["directional"] = output
        calls.append("directional")
        return {"principal_estimate": "uncertain fan direction"}
    monkeypatch.setattr(directional, "directional_dataset", directional_run)
    monkeypatch.setattr(cli, "whole_area_dataset", lambda *a, **k: calls.append("nested"))
    def check_reach(path, output, **kwargs):
        assert "parent" not in kwargs
        assert output == tmp_path/"a/nested-isopachs"
        calls.append("geographic reach")
    monkeypatch.setattr(cli, "nested_dataset", check_reach)
    monkeypatch.setattr(cli, "review_continuations", lambda *a: calls.append("sensitivities"))
    monkeypatch.setattr(cli, "compare_dataset", lambda *a, **kw: calls.append("regional"))
    monkeypatch.setattr(global_reporting, "global_dataset", spherical_run)
    monkeypatch.setattr(cli, "saved_case_overview", lambda *a: calls.append("overview"))
    monkeypatch.setattr(cli, "add_comparison_to_run", lambda output: calls.append(("maps and table", output)))
    (tmp_path/"a").mkdir()
    cli.main(["compare", "YTT", "--output", str(tmp_path/"a")])
    assert calls == ["regional", ("global", False), "directional", "nested", "geographic reach", "wrapped", "volume-methods", "sensitivities", "overview", ("maps and table", tmp_path/"a")]
    assert destinations == {"spherical": tmp_path/"a/spherical-mixture", "directional": tmp_path/"a/directional"}
    assert not (tmp_path/"a/global").exists()
    calls.clear()
    cli.main(["compare", "YTT", "--output", str(tmp_path/"b"), "--regional-only"])
    assert calls == ["regional"]
    calls.clear()
    cli.main(["global", "YTT", "--output", str(tmp_path/"c"), "--resume"])
    assert calls == [("global", True)]
    calls.clear()
    assert cli.main(["global", "YTT", "--geometry", "directional", "--output", str(tmp_path/"d")]) is None
    assert calls == ["directional"]
    calls.clear()
    cli.main(["global", "YTT", "--geometry", "wrapped-angular-covariance", "--output", str(tmp_path/"wrapped"), "--resume"])
    assert calls == ["wrapped", "volume-methods"]


@pytest.mark.parametrize("geometry,expected", [
    ("nested-isopachs", "footprints"), ("nested-reach", "corridor"), ("nested-whole-area", "whole-area")])
def test_nested_geometry_selects_the_named_continuation(tmp_path, monkeypatch, geometry, expected):
    from src.empirical_isopach import cli
    calls = []
    from src.empirical_isopach.models.nested import report
    monkeypatch.setattr(cli, "nested_dataset", lambda *a, **k: calls.append(("footprints", k["resume"])))
    monkeypatch.setattr(report, "corridor_dataset", lambda *a, **k: calls.append(("corridor", k["resume"])))
    monkeypatch.setattr(cli, "whole_area_dataset", lambda *a, **k: calls.append(("whole-area", k["resume"])))
    cli.main(["global", "YTT", "--geometry", geometry, "--resume", "--output", str(tmp_path)])
    assert calls == [(expected, True)]


@pytest.mark.parametrize("dataset, override, focused", [
    ("B-Tm", None, True), ("Aso-4", None, False),
    ("B-Tm", "displaced", False), ("Aso-4", "source-fans", True),
])
def test_global_workflow_uses_reviewed_catalogue_geometry_and_explicit_override(
        tmp_path, monkeypatch, dataset, override, focused):
    from src.empirical_isopach import cli, global_reporting
    class ReachedFit(Exception):
        pass
    captured = {}
    def capture(path, output, settings, **kwargs):
        captured.update(kwargs)
        raise ReachedFit
    monkeypatch.setattr(global_reporting, "fit_study", capture)
    args = ["global", dataset, "--output", str(tmp_path/"run")]
    if override:
        args += ["--geometry", override]
    with pytest.raises(ReachedFit):
        cli.main(args)
    assert captured["baseline_prior"].source_anchored is focused
    assert len(captured["sensitivity_priors"]) == 7
    assert all(p.source_anchored is focused for p in captured["sensitivity_priors"])


def test_third_family_reaches_folds_volumes_figures_and_benchmark(tmp_path, monkeypatch):
    from benchmarks.regional import summarize
    calls = []

    class FixedField:
        """Test-only correlated Gaussian field; never a scientific registry entry."""
        def __init__(self, level):
            self.level = level

        def predict_log(self, xy, observation=False, log_sd=None, covariance=False):
            mean = np.full(len(xy), self.level)
            if covariance:
                return mean, np.full((len(xy), len(xy)), .04)
            variance = np.full(len(xy), .04 + (.1 if observation else 0))
            if observation and log_sd is not None:
                variance += np.asarray(log_sd)**2
            return mean, variance

        def describe(self):
            return {"test_only": True, "level": self.level}

    def fitter(key, level):
        def fit(data, bounds, folds, buffer_km):
            calls.append((key, set(data.row_ids)))
            return FixedField(level), {"candidates": [
                {"candidate": {"level": level}, "fold_scores": [1.]*folds, "failures": []}]}
        return fit

    methods = {key: registry.Method(label, fitter(key, level), "Dispatch test only")
               for key, label, level in (("stacked", "Test GP", 1.),
                                         ("spline", "Test spline", 1.1),
                                         ("future", "Test third family", 1.2))}
    monkeypatch.setattr(registry, "REGISTRY", methods)
    output = tmp_path/"tambora"
    report = compare_dataset(resolve_dataset("Tambora"), output, draws=100, progress=lambda _: None)
    assert tuple(report["methods"]) == ("stacked", "spline", "future")
    assert len(calls) == 15  # three methods, four outer fits plus all-data fits
    assert len(report["validation"]["paired_fold_score_differences"]) == 3
    for fold in range(4):
        assert calls[fold][1] == calls[4+fold][1] == calls[8+fold][1]
    for key in methods:
        result = report["methods"][key]
        assert result["regional_volume"]["converged"]
        assert result["joint_volume"]["expected_grid_converged"]
        assert (output/result["selection"]["candidate_table"]).is_file()
    for filename in ("isopachs.png", "diagnostics.png", "heldout_predictions.csv"):
        assert (output/filename).stat().st_size > 100
    assert "Test third family" in (output/"README.md").read_text()
    summarize(tmp_path)
    assert "Test third family" in (tmp_path/"README.md").read_text()
    assert "future" in (tmp_path/"comparison.csv").read_text()

    # Old reports remain readable if their method is later removed/renamed.
    methods.pop("future")
    saved = json.loads((output/"report.json").read_text())
    write_readme(output, "Tambora", saved)
    assert "Test third family" in (output/"README.md").read_text()
