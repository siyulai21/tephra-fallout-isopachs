# Reproducing the distal comparison

Use this study's edition of the repository. Its [design](PLAN.md) fixes the model, data and archived partitions. The two main programs are [map reconstruction](../../benchmarks/distal_maps.py) and [area ranks and scoring](../../benchmarks/distal_tails.py) at `7b789f2ff975aa2ac9c062c760f3eafe8c1e0800`. The [additional geographic blocks](GEOGRAPHY.md) use Novarupta only.

Later catalogues can add surveys without changing this experiment. The [roster check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/benchmarks/distal_tail_replay.py) selects the original 35 cases by name and verifies the full SHA-256 of the study catalogue reconstructed in its original order. It stops if an original row changes or disappears.

## Start with the published numbers

In a separate checkout of the [archived verification tools](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/benchmarks/distal_tail_replay.py), run

~~~sh
python -S -m benchmarks.distal_tail_replay --show novarupta-1912
~~~

Replace `novarupta-1912` with any survey slug for a station table in centimetres. Novarupta also shows the matched geographic predictions. Omit `--show` for just the checks and summary.

The [short check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/benchmarks/distal_tail_replay.py) joins each logical CSV row (header is 1) to the registered input and split. It recomputes the exponential from the stored area rank and anchor, checks classifications, errors, counts and survey averages, then compares the two weighting rules. It checks the order of the stored ranks at distinct outer site predictions. It takes the areas and direct predictions as given. It flags failed training checks, differences above 0.001 from archived log medians, and numerical controls that reverse a survey contrast or change it by more than 0.01. Inspect any flag before interpretation. Changed inputs or masks require the historical edition.

[Surveys](surveys.csv) and [sites](sites.csv) hold the distal comparison. [Blocks](geographic.csv) and [matched sites](geographic-sites.csv) hold the Novarupta follow-up. In the latter pair, `held` counts the full geographic test block, `measured` counts only measurements shared with the distal test. A block average and an average across matched measurements need not agree.

* Site logs are natural logs of thickness in cm. `direct_log_cm` uses the interpolated median grid and `native_log_cm` evaluates the posterior median at that point. `outer_sqrt_km` is the square root of the direct area at the site prediction, populated only for columns below an eligible anchor. A prediction at or above that anchor stays unchanged.
* Signed error is log prediction minus log measurement. `delta` is exponential minus direct **absolute** log error. Positive differences favour the direct map. Treat magnitudes at or below $10^{-9}$ as ties for counting site wins. `improved` counts reductions under the exponential. `tail_delta` uses only predictions below the anchor. Missing curves have blank comparison fields.
* `reaches_1cm` describes what the field record establishes, including a blank where unresolved. For a constraint, `satisfies` checks a forecast against the reported minimum, maximum or closed interval. A value of 1 means the point prediction is compatible. Measurements have no such column entry. See the [threshold rules](CHECKS.md#additional-descriptive-check-at-1-cm).
* `grid_km3` and `exponential_km3` are bulk volumes from **reduced training surveys**. `coarse_change` is the relative change of the direct integral on the coarser grid. `passed` refers to the wrapped training diagnostics only. `native_delta` uses native predictions in both methods with the same training area curve. `refined_delta` doubles angular quadrature for the site and anchor areas, retaining the fit. `max_log_archive_gap` compares the native values with the archived primary medians for the full test block.

## Recompute from the observations

Use the [tested environment](../../benchmarks/README.md) and a fresh destination. The reconstruction reads each audit, verifies the registered table against its source qualifiers, reproduces the published masks and uses only the retained training observations in the likelihood, mesh, support screen and segment selection. The membership check reads the archived predictions for comparison. The archived values never supply the geometry or thickness of the fitted surface.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.distal_tail_replay --perturb
python -m pytest -q tests/test_distal_tails.py
python -m benchmarks.distal_maps results/distal-maps
python -m benchmarks.distal_maps results/distal-maps --geographic 0 1 2 3
python -m benchmarks.distal_tails results/distal-maps --verify
~~~

The archived buffer is proposed from the full survey’s positions. Its feasibility can depend on which records supply point depths. The perturbation check covers all 1,123 distant targets and the 18 matched Novarupta targets in their geographic blocks. It uses [single-report changes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/holdout_response.py). Halve or double a reported value including both endpoints of a range, or exchange a fitted point and a censored observation. Re-sort, rerun partition selection and check the complete ordered training arrays and set of withheld IDs. This tests the actual sites, one change at a time. [Collective changes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/fold-independence/README.md) can behave differently.

The locally generated [training grids](../../benchmarks/distal_maps.py) use the accelerated backend with the release defaults and no new random draws for scoring. Resume with `--only` followed by missing survey slugs or `--geographic` followed by missing block numbers. Earlier grids should be checked against the same edition before combining. Each packet includes ordered row IDs and the input, engine and partition digests. Verify all 39 together. Numeric comparisons use $10^{-7}$ relative and $10^{-8}$ absolute tolerances on the result tables. Inspect discrepancies before accepting another platform.

To build new tables instead of checking the existing ones, replace `--verify` with `--output results/distal-tables`. Then use `python -m benchmarks.distal_tail_figure results/distal-tables` to [draw both figures](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/distal_tail_figure.py). No relief, scan or proprietary basemap is needed.
